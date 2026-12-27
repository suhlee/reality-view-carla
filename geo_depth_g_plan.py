#!/usr/bin/env python3
"""(깊이센서) G안 1차: 피드포워드 가우시안 헤드 본선 + 시간 누적
+ 결정론적 지면 처리 (2026-12-27, 서브1).

Gemini 추천 G안(피드포워드 3DGS+시간 누적+결정론적 지면)의
1차 팔. 전체 피드포워드 3DGS를 새로 구현하지 않고, 기존
가우시안 헤드 본체(color025_edge4, 메인 대표15 SSIM 0.6240)
위에 (1) 과거 지면 점 시간 누적, (2) 결정론적 지면 텍스처
채움을 얹어 쌍비교한다. 범위는 이 문장이 전부다.

결정론적 지면: 병합 점군에서 지면 높이(z<0.3m) 점 색을
0.1m BEV(위에서 본 지도) 격자에 평균해 텍스처를 만들고,
빈 셀은 확산으로 채운 뒤, z=0 지면 평면을 GT 카메라
(뒤 8m·위 5m)로 투영한다. 생성 모델 없음.
  hole  : 알파<0.05 구멍 픽셀만 지면 텍스처로 교체,
          남은 구멍은 기존 조화 채움.
  blend : 정규화 렌더를 알파만큼, 지면을 (1-알파)만큼 합성.

팔 (전부 같은 평가 대표15+표시50, 어안4+깊이센서,
시맨틱 GT 미사용, ego CARLA Model3 합성):
  body            본체 재현 (메인 가중치 그대로)
  g_ground        body + 지면 hole
  g_ground_blend  body + 지면 blend
  g_accum         body + 과거8 지면 누적(불투명도 0.3배)
  g_full          g_accum + 지면 hole
  g_full_blend    g_accum + 지면 blend
  g_retrain4      누적4 입력 재학습 헤드(메인 가중치)+누적4
  g_retrain4_ground  g_retrain4 + 지면 hole
게이트: body 대비 ΔSSIM>=+0.01, 엣지 유지>=80%,
커버리지>=0.85. 커버리지는 기존 정의(알파>=0.05 비율)
유지, 지면 채움 비율은 별도 병기.
"""
import json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT",
                        "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)  # b-depth-data 상대경로(DINO 특징)용

import geo_depth_common as C
C.DATA = os.path.join(G_ROOT, "b-depth-data")
import geo_depth_head as H
import geo_depth_head_div as DIV
DIV.DATA = C.DATA
import geo_depth_ground_accum as GA
GA.DATA = C.DATA
from geo_depth_common import DISP, EVAL15, REP, aggregate, label, \
    save_summary
from geo_depth_head_color2 import HeadC, head_gaussians_c
from geo_3dgs_render import GT_POS, gt_camera, render_gsplat
from geo_ego_separated import composite_ego_opaque, \
    coverage_with_ego
import geo_gaussian_head2 as GH2
GH2.ROOT = G_ROOT  # DINO 특징 경로 b-depth-data/... 기준
from geo_gaussian_head2 import DinoFeaturizer
from geo_inpaint import fill_holes
from sdxl_lora_train import image_metrics

OUT = os.path.join(G_ROOT, "out")
IMG = os.path.join(OUT, "img")
W, Hh = 768, 432
CELL = 0.1
GX, GY = (-25.0, 25.0), (-20.0, 20.0)

# arm -> (head_key, past_n, op_scale, ground_mode)
ARMS = {
    "body": ("body", 0, 1.0, None),
    "g_ground": ("body", 0, 1.0, "hole"),
    "g_ground_blend": ("body", 0, 1.0, "blend"),
    "g_accum": ("body", 8, 0.3, None),
    "g_full": ("body", 8, 0.3, "hole"),
    "g_full_blend": ("body", 8, 0.3, "blend"),
    "g_retrain4": ("retrain4", 4, 1.0, None),
    "g_retrain4_ground": ("retrain4", 4, 1.0, "hole"),
    "g_ground_near": ("body", 0, 1.0, "hole_near"),
    "g_full_near": ("body", 8, 0.3, "hole_near"),
    "g_retrain4_ground_near": ("retrain4", 4, 1.0, "hole_near"),
}


def ground_texture(means, colors):
    """지면 점 -> BEV 텍스처 (빈 셀 확산 채움). 반환 tex, filled_frac."""
    sel = (means[:, 2] < 0.3) & (means[:, 2] > -0.5) \
        & (means[:, 0] >= GX[0]) & (means[:, 0] < GX[1]) \
        & (means[:, 1] >= GY[0]) & (means[:, 1] < GY[1])
    pts, cols = means[sel], colors[sel].astype(np.float64)
    nx = int((GX[1] - GX[0]) / CELL)
    ny = int((GY[1] - GY[0]) / CELL)
    ix = ((pts[:, 0] - GX[0]) / CELL).astype(int)
    iy = ((pts[:, 1] - GY[0]) / CELL).astype(int)
    acc = np.zeros((nx, ny, 3))
    cnt = np.zeros((nx, ny))
    np.add.at(acc, (ix, iy), cols)
    np.add.at(cnt, (ix, iy), 1.0)
    filled = cnt > 0
    tex = np.zeros_like(acc)
    tex[filled] = acc[filled] / cnt[filled][:, None]
    frac = float(filled.mean())
    # 확산 채움: 채워진 이웃 평균으로 빈 셀을 반복 확장
    known = filled.copy()
    for _ in range(300):
        if known.all():
            break
        s = np.zeros_like(tex)
        n = np.zeros((nx, ny))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh_t = np.roll(tex, (dx, dy), axis=(0, 1))
            sh_k = np.roll(known, (dx, dy), axis=(0, 1))
            if dx == 1:
                sh_k[0, :] = False
            if dx == -1:
                sh_k[-1, :] = False
            if dy == 1:
                sh_k[:, 0] = False
            if dy == -1:
                sh_k[:, -1] = False
            s += sh_t * sh_k[..., None]
            n += sh_k
        new = (~known) & (n > 0)
        if not new.any():
            break
        tex[new] = s[new] / n[new][:, None]
        known |= new
    return tex, frac, filled


_rays = None


def ground_render(tex):
    """z=0 평면을 GT 카메라로 투영. 반환 (img uint8, valid mask)."""
    global _rays
    if _rays is None:
        viewmat, k = gt_camera(W, Hh)
        rot = viewmat[:3, :3].astype(np.float64)
        us, vs = np.meshgrid(np.arange(W), np.arange(Hh))
        cam = np.stack([(us - k[0, 2]) / k[0, 0],
                        (vs - k[1, 2]) / k[1, 1],
                        np.ones_like(us, dtype=np.float64)], axis=-1)
        rays = cam @ rot  # 카메라 축 -> 월드 (rot 행=카메라 축)
        _rays = rays
    pos = GT_POS.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -pos[2] / _rays[..., 2]
    hit = pos + _rays * t[..., None]
    valid = (t > 0) & (hit[..., 0] >= GX[0]) & (hit[..., 0] < GX[1]) \
        & (hit[..., 1] >= GY[0]) & (hit[..., 1] < GY[1])
    ix = np.clip(((hit[..., 0] - GX[0]) / CELL).astype(int),
                 0, tex.shape[0] - 1)
    iy = np.clip(((hit[..., 1] - GY[0]) / CELL).astype(int),
                 0, tex.shape[1] - 1)
    img = np.clip(tex[ix, iy] * 255.0, 0, 255).astype(np.uint8)
    return img, valid, hit, ix, iy


def finish(raw, alpha, gt, ground_mode, item):
    hole = alpha < 0.05
    img = raw
    gfrac = 0.0
    if ground_mode:
        tex, _tf, observed = ground_texture(item["g"]["means"],
                                            item["g"]["colors"])
        gimg, gvalid, hit, ix, iy = ground_render(tex)
        if ground_mode == "hole_near":
            # 자차 아래·옆 근거리(12m) 관측 셀만: 먼 확산 채움이
            # 건물/하늘 구멍을 회색 패치로 덮는 실패를 막는다
            gvalid = gvalid & observed[ix, iy] & (
                np.linalg.norm(hit[..., :2], axis=-1) <= 12.0)
            m = hole & gvalid
            img = raw.copy()
            img[m] = gimg[m]
            hole = hole & ~gvalid
            gfrac = float(m.mean())
        elif ground_mode == "hole":
            m = hole & gvalid
            img = raw.copy()
            img[m] = gimg[m]
            hole = hole & ~gvalid
            gfrac = float(m.mean())
        else:  # blend
            a = np.clip(alpha, 0.0, 1.0)[..., None]
            base = np.where(gvalid[..., None], gimg, raw)
            img = np.clip(raw * a + base * (1.0 - a),
                          0, 255).astype(np.uint8)
            hole = hole & ~gvalid
            gfrac = float((gvalid & (alpha < 0.95)).mean())
    if hole.any():
        img = fill_holes(img, hole, "harmonic_fast")
    final = composite_ego_opaque(img)
    m = image_metrics(final, gt, gt)
    m.pop("ssim_bev", None)
    cov = coverage_with_ego(float((alpha >= 0.05).mean()))
    return final, m, cov, gfrac


def evaluate(frames, cache, heads, torch, save_img=True):
    rows = []
    for run, idx in frames:
        cur = cache[(run, idx)]
        R_cur, t_cur = GA.pose(run, idx)
        past_by_n = {}
        for n in (4, 8):
            lst = []
            for pi in GA.past_indices(run, idx, n):
                R_p, t_p = GA.pose(run, pi)
                lst.append((cache[(run, pi)], R_cur.T @ R_p,
                            R_cur.T @ (t_p - t_cur)))
            past_by_n[n] = lst
        arms, cov, ms, pts, gfr = {}, {}, {}, {}, {}
        merged = {}
        for arm, (hk, n, op, gmode) in ARMS.items():
            t0 = time.perf_counter()
            key = (n, op)
            if key not in merged:
                merged[key] = GA.merge(cur, past_by_n.get(n, []),
                                       "ground", op) if n else cur
            item = merged[key]
            g = head_gaussians_c(item, "offset", heads[hk], torch)
            raw, _h, _z, alpha = render_gsplat(
                g, alpha_threshold=0.05, normalize=True)
            final, m, c, gf = finish(raw, alpha, cur["gt"],
                                     gmode, item)
            arms[arm], cov[arm], gfr[arm] = m, c, round(gf, 4)
            ms[arm] = round((time.perf_counter() - t0) * 1000, 1)
            pts[arm] = int(len(item["g"]["means"]))
            if save_img:
                Image.fromarray(final).save(os.path.join(
                    IMG, f"{run}_frame_{idx:06d}_{arm}.png"))
            del g
            torch.cuda.empty_cache()
        if save_img:
            Image.fromarray(cur["gt"]).save(os.path.join(
                IMG, f"{run}_frame_{idx:06d}_gt.png"))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": arms, "coverage": cov,
                     "ms": ms, "pts": pts, "ground_frac": gfr,
                     "past8": GA.past_indices(run, idx, 8)})
        print(rows[-1]["id"],
              {a: arms[a]["ssim_gt"] for a in arms}, flush=True)
    return rows


def enrich(agg, rows):
    base = agg["arms"]["body"]
    agg["delta_vs_body"] = {
        a: round(agg["arms"][a]["ssim_gt"] - base["ssim_gt"], 4)
        for a in agg["arms"]}
    agg["wins_vs_body"] = {
        a: int(sum(1 for r in rows
                   if r["arms"][a]["ssim_gt"]
                   > r["arms"]["body"]["ssim_gt"]))
        for a in agg["arms"]}
    agg["gate_vs_body"] = {}
    for a in agg["arms"]:
        x = agg["arms"][a]
        agg["gate_vs_body"][a] = {
            "delta_ssim": agg["delta_vs_body"][a],
            "edge_retention": round(
                x["edge_f1_gt"] / max(base["edge_f1_gt"], 1e-9), 4),
            "coverage": x["coverage"],
            "pass": bool(agg["delta_vs_body"][a] >= 0.01
                         and x["edge_f1_gt"]
                         >= 0.8 * base["edge_f1_gt"]
                         and x["coverage"] >= 0.85)}
    agg["mean_ms"] = {a: round(float(np.mean(
        [r["ms"][a] for r in rows])), 1) for a in agg["arms"]}
    agg["mean_ground_frac"] = {a: round(float(np.mean(
        [r["ground_frac"][a] for r in rows])), 4)
        for a in agg["arms"]}
    return agg


def make_media2(arm):
    """contact sheet GT|body|arm(진단용 3분할 사진) +
    GT|arm 2분할 영상(표시50, H.264/yuv420p/faststart)."""
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("body", "body"),
                            (arm, arm)):
            im = np.asarray(Image.open(os.path.join(
                IMG, f"{pid}_{suffix}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_sheet_{arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    frames = os.path.join(OUT, f"frames_{arm}")
    os.makedirs(frames, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(
            IMG, f"{pid}_gt.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            IMG, f"{pid}_{arm}.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        canvas = np.hstack([label(gt, f"GT {pid}"),
                            label(im, f"{arm} {pid}")])
        Image.fromarray(canvas).save(
            os.path.join(frames, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(frames, "%03d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18",
         "-movflags", "+faststart", video],
        check=True, capture_output=True)
    return sheet, video


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    heads = {}
    for key, wfile in (("body", "color025_edge4.pt"),
                       ("retrain4", "ground4_retrain.pt")):
        head = HeadC(torch, 32, offset_amp=0.15, color=True,
                     color_amp=0.25)
        head.net.load_state_dict(torch.load(
            os.path.join(G_ROOT, "weights", wfile)))
        head.net.eval()
        heads[key] = head
    dino = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    train_list, _val, _per = DIV.train_frames()
    print("dino_ok", dino.ok, "train_pool", len(train_list),
          flush=True)
    if dino.ok:
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20]
             if r == "town10_sunset"])
    eval_frames = EVAL15[:2] if args.smoke else EVAL15
    disp_frames = DISP[:2] if args.smoke else DISP
    needed = set()
    for run, idx in eval_frames + disp_frames:
        needed.add((run, idx))
        for pi in GA.past_indices(run, idx, 8):
            needed.add((run, pi))
    print("collect frames", len(needed), flush=True)
    t0 = time.time()
    cache = {}
    for n, (run, idx) in enumerate(sorted(needed)):
        cache[(run, idx)] = H.collect([(run, idx)], dino, "c")[0]
        if (n + 1) % 25 == 0:
            print("collected", n + 1, "/", len(needed),
                  round(time.time() - t0, 1), "s", flush=True)
    collect_sec = round(time.time() - t0, 1)
    print("collect sec", collect_sec, flush=True)
    summary = {"arms_def": {k: list(v) for k, v in ARMS.items()},
               "collect_frames": len(needed),
               "collect_sec": collect_sec,
               "gpu": torch.cuda.get_device_name(0),
               "condition": "fisheye4+depth sensor, no semantic GT, "
                            "ego Model3, GT rear 8m up 5m"}
    for name, frames in (("eval15", eval_frames),
                         ("disp50", disp_frames)):
        rows = evaluate(frames, cache, heads, torch,
                        save_img=not args.smoke)
        summary[name] = enrich(aggregate(rows), rows)
        summary[name + "_rows"] = rows
        print(name, summary[name]["arms"], "delta",
              summary[name]["delta_vs_body"], "gate",
              summary[name]["gate_vs_body"], flush=True)
        if name == "eval15":
            sub = [r for r in rows if r["past8"]]
            summary["eval15_with_past"] = enrich(
                aggregate(sub), sub)
            print("eval15_with_past n", len(sub),
                  summary["eval15_with_past"]["delta_vs_body"],
                  flush=True)
        if not args.smoke:
            save_summary(OUT, {**summary, "partial": name})
    if not args.smoke:
        for arm in ARMS:
            if arm != "body":
                print("media", arm, make_media2(arm), flush=True)
        save_summary(OUT, summary)
    print("DONE g-plan", flush=True)


if __name__ == "__main__":
    main()
