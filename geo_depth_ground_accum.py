#!/usr/bin/env python3
"""(깊이센서) 지면 시간 누적 (2026-12-26, 메인).

본체 가우시안 헤드(color025_edge4, 대표15 SSIM 0.6240) 입력
점군에 과거 프레임의 지면 높이 점(z<0.3m, 시맨틱 미사용)만
ego pose(meta.json)로 현재 좌표계에 변환해 합친다. 움직이는
차량 등 비지면 점은 높이 기준으로 제외해 잔상을 막는다.
헤드 가중치는 본체 그대로(재학습 없음).

팔 (같은 평가·같은 헤드·같은 과거 점 예산):
  body    : 현재 프레임만 (본체 재현)
  ground4 : 과거 4장(3틱 간격, 0.6초 창) 지면 점만
  ground8 : 과거 8장(3틱 간격, 1.2초 창) 지면 점만
  all8    : 과거 8장 전체 점 (잔상 비용 대조)
과거 프레임당 최대 75,000점 stride 표본, 현재 ego 반경 30m
이내만. 평가 런 저장 간격 3틱=0.15초·약1.22m, 표시 런
1틱이라 3틱 간격으로 뽑아 시간 창을 맞춘다. 대표15 중
3장(각 런 첫 프레임 index10)은 과거가 없어 body와 동일.
특징: 기본 특징(위치·거리·색·크기·지면 여부)은 병합 후
재계산, 법선은 상대 회전으로 회전, 밀도·DINO 특징은 촬영
프레임 값 유지(단일 프레임 분포 유지). 게이트 ΔSSIM>=+0.01
·엣지 유지>=80%·커버리지>=0.85 (body 대비).
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_depth_head as H
import geo_depth_head_div as DIV
from geo_depth_common import DATA, DISP, EVAL15, REP, aggregate, \
    finish_eval, label, save_summary
from geo_depth_head_color2 import HeadC, head_gaussians_c
from geo_3dgs_render import render_gsplat
from geo_gaussian_head import features as base_features
from geo_gaussian_head2 import DinoFeaturizer
from geo_reproject import EGO_HALF

OUT = "/mnt/data/geo-ground-accum-out"
IMG = os.path.join(OUT, "img")
H.IMG = IMG
BODY_W = "/mnt/data/geo-head-color2-out/color025_edge4.pt"
CAP = 75000
RADIUS = 30.0
GROUND_Z = 0.3
ARMS = {"body": (0, "ground", 1.0), "ground4": (4, "ground", 1.0),
        "ground8": (8, "ground", 1.0), "all8": (8, "all", 1.0),
        "ground4_fill": (4, "ground_fill", 1.0),
        "ground8_fill": (8, "ground_fill", 1.0),
        "ground8_op03": (8, "ground", 0.3)}


def rot_carla(pitch, yaw, roll):
    p, y, r = map(math.radians, (pitch, yaw, roll))
    cp, sp, cy, sy, cr, sr = (math.cos(p), math.sin(p), math.cos(y),
                              math.sin(y), math.cos(r), math.sin(r))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr]])


_pose_cache = {}


def pose(run, idx):
    key = (run, idx)
    if key not in _pose_cache:
        with open(os.path.join(DATA, run, f"frame_{idx:06d}",
                               "meta.json")) as f:
            m = json.load(f)
        R = rot_carla(m["ego_rotation"]["pitch"],
                      m["ego_rotation"]["yaw"],
                      m["ego_rotation"]["roll"])
        t = np.array([m["ego_location"][k] for k in "xyz"])
        _pose_cache[key] = (R, t)
    return _pose_cache[key]


def indices(run):
    return sorted(int(d.split("_")[1]) for d in
                  os.listdir(os.path.join(DATA, run))
                  if d.startswith("frame_"))


def past_indices(run, idx, n):
    """3틱 간격 과거 n장. 목표 인덱스 이하 가장 가까운 저장 프레임."""
    inds = [i for i in indices(run) if i < idx]
    out = []
    for k in range(1, n + 1):
        target = idx - 3 * k
        cand = [i for i in inds if i <= target]
        if cand and cand[-1] not in out:
            out.append(cand[-1])
    return out


def merge(cur, past_items, mode, op_scale=1.0):
    """past_items: [(item, Rrel, trel)]. 병합 item dict 반환."""
    g0, f0 = cur["g"], cur["feat"]
    means = [g0["means"]]; colors = [g0["colors"]]
    scales = [g0["scales"]]; quats = [g0["quats"]]
    opac = [g0["opacities"]]
    geom = [f0[:, 11:16]]; dino = [f0[:, 16:32]]
    n_past = 0
    cur_cells = None
    if mode == "ground_fill":
        cell = np.floor(g0["means"][:, :2] / 0.2).astype(np.int64)
        cur_cells = set((cell[:, 0] * 100003 + cell[:, 1]).tolist())
    for item, Rrel, trel in past_items:
        g, f = item["g"], item["feat"]
        m_new = (g["means"].astype(np.float64) @ Rrel.T
                 + trel).astype(np.float32)
        sel = np.ones(len(m_new), bool)
        if mode.startswith("ground"):
            sel &= g["means"][:, 2] < GROUND_Z
        if mode == "ground_fill":
            cell = np.floor(m_new[:, :2] / 0.2).astype(np.int64)
            keys = cell[:, 0] * 100003 + cell[:, 1]
            sel &= np.array([k not in cur_cells for k in keys.tolist()])
        sel &= np.linalg.norm(m_new[:, :2], axis=1) <= RADIUS
        in_box = ((np.abs(m_new[:, 0]) < EGO_HALF[0] + 0.25)
                  & (np.abs(m_new[:, 1]) < EGO_HALF[1] + 0.25)
                  & (m_new[:, 2] >= GROUND_Z)
                  & (m_new[:, 2] < EGO_HALF[2]))
        sel &= ~in_box
        idx = np.nonzero(sel)[0]
        if len(idx) > CAP:
            idx = idx[:: int(np.ceil(len(idx) / CAP))][:CAP]
        n_past += len(idx)
        means.append(m_new[idx]); colors.append(g["colors"][idx])
        scales.append(g["scales"][idx]); quats.append(g["quats"][idx])
        opac.append(g["opacities"][idx] * op_scale)
        normals = (f[idx, 11:14].astype(np.float64)
                   @ Rrel.T).astype(np.float32)
        geom.append(np.concatenate([normals, f[idx, 14:16]], axis=1))
        dino.append(f[idx, 16:32])
    means = np.concatenate(means); colors = np.concatenate(colors)
    scales = np.concatenate(scales)
    g = {"means": means, "colors": colors, "scales": scales,
         "quats": np.concatenate(quats),
         "opacities": np.concatenate(opac)}
    feat = np.concatenate(
        [base_features(means, colors * 255, scales),
         np.concatenate(geom), np.concatenate(dino)], axis=1
    ).astype(np.float32)
    return {"run": cur["run"], "index": cur["index"], "g": g,
            "feat": feat, "gt": cur["gt"], "n_past_pts": n_past}


def evaluate(frames, cache, head, torch, save_img=True):
    rows = []
    for run, idx in frames:
        cur = cache[(run, idx)]
        R_cur, t_cur = pose(run, idx)
        past_by_n = {}
        for n in (4, 8):
            lst = []
            for pi in past_indices(run, idx, n):
                R_p, t_p = pose(run, pi)
                lst.append((cache[(run, pi)], R_cur.T @ R_p,
                            R_cur.T @ (t_p - t_cur)))
            past_by_n[n] = lst
        arms, cov, ms, pts = {}, {}, {}, {}
        for arm, (n, mode, op_scale) in ARMS.items():
            t0 = time.perf_counter()
            item = merge(cur, past_by_n.get(n, []), mode, op_scale)
            t_merge = (time.perf_counter() - t0) * 1000
            g = head_gaussians_c(item, "offset", head, torch)
            raw, _h, _z, alpha = render_gsplat(
                g, alpha_threshold=0.05, normalize=True)
            final, m, c = finish_eval(raw, alpha < 0.05, cur["gt"])
            arms[arm], cov[arm] = m, c
            ms[arm] = {"merge_ms": round(t_merge, 1),
                       "total_ms": round(
                           (time.perf_counter() - t0) * 1000, 1)}
            pts[arm] = int(len(item["g"]["means"]))
            if save_img:
                Image.fromarray(final).save(os.path.join(
                    IMG, f"{run}_frame_{idx:06d}_{arm}.png"))
            del item, g
            torch.cuda.empty_cache()
        if save_img:
            Image.fromarray(cur["gt"]).save(os.path.join(
                IMG, f"{run}_frame_{idx:06d}_gt.png"))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": arms, "coverage": cov,
                     "ms": ms, "pts": pts,
                     "past8": past_indices(run, idx, 8)})
        print(rows[-1]["id"],
              {a: arms[a]["ssim_gt"] for a in arms},
              "pts", pts, flush=True)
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
                         and x["edge_f1_gt"] >= 0.8 * base["edge_f1_gt"]
                         and x["coverage"] >= 0.85)}
    agg["mean_pts"] = {a: int(np.mean([r["pts"][a] for r in rows]))
                       for a in agg["arms"]}
    agg["mean_ms"] = {a: {
        k: round(float(np.mean([r["ms"][a][k] for r in rows])), 1)
        for k in ("merge_ms", "total_ms")} for a in agg["arms"]}
    return agg


def make_media3(arm):
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("body", "body 0.6240"),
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
        cells = []
        for suffix, tag in (("gt", "GT"), ("body", "body"),
                            (arm, arm)):
            im = np.asarray(Image.open(os.path.join(
                IMG, f"{pid}_{suffix}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{tag} {pid}"))
        Image.fromarray(np.hstack(cells)).save(
            os.path.join(frames, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_body_{arm}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", video],
                   check=True, capture_output=True)
    return sheet, video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    head = HeadC(torch, 32, offset_amp=0.15, color=True,
                 color_amp=0.25)
    head.net.load_state_dict(torch.load(BODY_W)); head.net.eval()
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    train_list, _val, _per = DIV.train_frames()
    if dino.ok:
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
    eval_frames = EVAL15[:2] if args.smoke else EVAL15
    disp_frames = DISP[:2] if args.smoke else DISP
    needed = set()
    for run, idx in eval_frames + disp_frames:
        needed.add((run, idx))
        for pi in past_indices(run, idx, 8):
            needed.add((run, pi))
    print("collect frames", len(needed), flush=True)
    t0 = time.time()
    cache = {}
    for n, (run, idx) in enumerate(sorted(needed)):
        cache[(run, idx)] = H.collect([(run, idx)], dino, "c")[0]
        if (n + 1) % 25 == 0:
            print("collected", n + 1, "/", len(needed),
                  round(time.time() - t0, 1), "s", flush=True)
    print("collect sec", round(time.time() - t0, 1), flush=True)
    summary = {"arms_def": {k: list(v) for k, v in ARMS.items()},
               "cap_per_past_frame": CAP, "radius_m": RADIUS,
               "ground_z_m": GROUND_Z, "collect_frames": len(needed),
               "collect_sec": round(time.time() - t0, 1)}
    for name, frames in (("eval15", eval_frames),
                         ("disp50", disp_frames)):
        rows = evaluate(frames, cache, head, torch,
                        save_img=not args.smoke)
        summary[name] = enrich(aggregate(rows), rows)
        summary[name + "_rows"] = rows
        print(name, summary[name]["arms"], "delta",
              summary[name]["delta_vs_body"], "gate",
              summary[name]["gate_vs_body"], flush=True)
        if name == "eval15":
            sub = [r for r in rows if r["past8"]]
            summary["eval15_with_past"] = enrich(aggregate(sub), sub)
            print("eval15_with_past n", len(sub),
                  summary["eval15_with_past"]["delta_vs_body"],
                  flush=True)
        if not args.smoke:
            save_summary(OUT, {**summary, "partial": name})
    if not args.smoke:
        for arm in ("ground4", "ground8", "all8", "ground8_fill"):
            print("media", arm, make_media3(arm), flush=True)
        save_summary(OUT, summary)
    print("DONE ground-accum", flush=True)


if __name__ == "__main__":
    main()
