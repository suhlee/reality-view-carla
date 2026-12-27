#!/usr/bin/env python3
"""(깊이센서) G안 2차: 혼합 밀도 누적 재학습 + 비 조건부 누적
(2026-12-27, 서브1).

G안 1차(깊이 로그 #62) 판정: 결정론적 지면 텍스처 기각,
시간 누적+피드포워드 재학습만 살아 있음. 누적4 재학습 헤드는
표시50 +0.0119 게이트 통과, 대표15 +0.0010. 대표15가 안 오른
원인(메인 재학습 보고): 과거 없는 첫 프레임 붕괴(-0.0205),
비 이득 축소, 미학습 Town15 손해.

이번 팔은 그 원인에 직접 대응한다.
  g_mix_scratch : 처음부터, 스텝마다 과거 장수를
                  0/1/2/4/8(8장은 불투명도 0.3배)로 무작위
                  섞어 3000스텝(기존 1200의 2.5배), 코사인
                  학습률 1e-3->1e-4. 1500스텝 체크포인트도
                  평가해 길이 효과를 분리한다.
  g_mix_ft      : 본체 가중치(color025_edge4)에서 같은 혼합
                  분포로 미세조정 2000스텝, 학습률 5e-4->5e-5.
                  단일 프레임 능력을 유지한 채 밀도 적응만
                  배우는지 가른다.
  비 조건부 누적 : 비 프레임에서만 과거8·불투명도0.3, 그 외
                  과거4(또는 본체 단독). 날씨 라벨을 쓰는
                  오라클(정답 라벨) 진단 팔로, 실차에서는 비
                  감지가 따로 필요함을 명시한다. 행 단위 조합이라
                  추가 렌더 없이 계산한다.

조건: 어안4+깊이센서(깊이만, 시맨틱 GT 미사용), ego CARLA
Model3 합성(기존 경로 그대로), 대표15+표시50+검증29,
GT 뒤8m 위5m, 게이트 body 대비 ΔSSIM>=+0.01·엣지 유지>=80%
·커버리지>=0.85. 학습 풀은 다양화 546장 전체(서브1에 없던
town10_cloudy·town12_rain_tr를 메인에서 전송해 채움)에서
평가/표시 과거 창 누출 15장을 뺀 531장. town13_clear는 메인
데이터에도 없어 풀에 없음(기존과 동일).

메모리: 서브1 RAM 59GB라 프레임 캐시를 축소 저장한다.
기본 특징 11차원은 병합 때 재계산되므로 저장하지 않고,
색은 uint8, 크기(등방성)는 1차원, 회전은 항등, 불투명도는
상수 0.15라 저장하지 않는다. 병합 결과는 기존 merge와
동일해야 하며 smoke에서 원본 merge와 배열 비교로 검증한다.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT",
                        "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)

import geo_depth_common as C
C.DATA = os.path.join(G_ROOT, "b-depth-data")
import geo_depth_head as H
import geo_depth_head_div as DIV
DIV.DATA = C.DATA
import geo_depth_ground_accum as GA
GA.DATA = C.DATA
from geo_depth_common import DISP, EVAL15, REP, aggregate, \
    finish_eval, label, save_summary
from geo_depth_head_color2 import HeadC, head_gaussians_c
from geo_3dgs_render import gt_camera, render_gsplat
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as GH2
GH2.ROOT = G_ROOT
from geo_gaussian_head2 import DinoFeaturizer
from geo_reproject import EGO_HALF

OUT = os.path.join(G_ROOT, "out_g_mix")
IMG = os.path.join(OUT, "img")
TW, TH = 512, 288
CHUNK = 200000
CAP, RADIUS, GROUND_Z = GA.CAP, GA.RADIUS, GA.GROUND_Z
PAST_CHOICES = [0, 1, 2, 4, 8]
PAST_PROBS = [0.15, 0.10, 0.15, 0.35, 0.25]


def trim(item):
    g, f = item["g"], item["feat"]
    assert np.allclose(g["quats"][:, 0], 1.0)
    assert np.allclose(g["scales"][:, 0], g["scales"][:, 1])
    assert np.allclose(g["opacities"], 0.15)
    return {"run": item["run"], "index": item["index"],
            "means": g["means"],
            "colors_u8": np.rint(np.clip(g["colors"], 0, 1)
                                 * 255).astype(np.uint8),
            "scale": g["scales"][:, 0].copy(),
            "feat_tail": f[:, 11:32].copy(),
            "gt": item["gt"]}


def full_item(t):
    n = len(t["means"])
    quats = np.zeros((n, 4), np.float32); quats[:, 0] = 1.0
    colors = t["colors_u8"].astype(np.float32) / 255.0
    scales = np.repeat(t["scale"][:, None], 3, axis=1)
    g = {"means": t["means"], "colors": colors, "scales": scales,
         "quats": quats,
         "opacities": np.full(n, 0.15, np.float32)}
    feat = np.concatenate(
        [base_features(t["means"], colors * 255, scales),
         t["feat_tail"]], axis=1).astype(np.float32)
    return {"run": t["run"], "index": t["index"], "g": g,
            "feat": feat, "gt": t["gt"]}


def merge_fast(cur, past_items, op_scale=1.0):
    """GA.merge(cur, past, 'ground', op)와 동일 결과, 축소 캐시용.
    past_items: [(trim_item, Rrel, trel)]"""
    if not past_items:
        return full_item(cur)
    means = [cur["means"]]
    colors = [cur["colors_u8"].astype(np.float32) / 255.0]
    scales = [np.repeat(cur["scale"][:, None], 3, axis=1)]
    opac = [np.full(len(cur["means"]), 0.15, np.float32)]
    geom = [cur["feat_tail"][:, 0:5]]
    dino = [cur["feat_tail"][:, 5:21]]
    n_past = 0
    for item, Rrel, trel in past_items:
        m_new = (item["means"].astype(np.float64) @ Rrel.T
                 + trel).astype(np.float32)
        sel = item["means"][:, 2] < GROUND_Z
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
        means.append(m_new[idx])
        colors.append(item["colors_u8"][idx].astype(np.float32)
                      / 255.0)
        scales.append(np.repeat(item["scale"][idx][:, None], 3,
                                axis=1))
        opac.append(np.full(len(idx), 0.15 * op_scale, np.float32))
        normals = (item["feat_tail"][idx, 0:3].astype(np.float64)
                   @ Rrel.T).astype(np.float32)
        geom.append(np.concatenate(
            [normals, item["feat_tail"][idx, 3:5]], axis=1))
        dino.append(item["feat_tail"][idx, 5:21])
    means = np.concatenate(means); colors = np.concatenate(colors)
    scales = np.concatenate(scales)
    quats = np.zeros((len(means), 4), np.float32); quats[:, 0] = 1.0
    g = {"means": means, "colors": colors, "scales": scales,
         "quats": quats, "opacities": np.concatenate(opac)}
    feat = np.concatenate(
        [base_features(means, colors * 255, scales),
         np.concatenate(geom), np.concatenate(dino)],
        axis=1).astype(np.float32)
    return {"run": cur["run"], "index": cur["index"], "g": g,
            "feat": feat, "gt": cur["gt"], "n_past_pts": n_past}


def past_items(cache, run, idx, n):
    R_cur, t_cur = GA.pose(run, idx)
    lst = []
    for pi in GA.past_indices(run, idx, n):
        R_p, t_p = GA.pose(run, pi)
        lst.append((cache[(run, pi)], R_cur.T @ R_p,
                    R_cur.T @ (t_p - t_cur)))
    return lst


def merged(cache, run, idx, n):
    op = 0.3 if n == 8 else 1.0
    return merge_fast(cache[(run, idx)],
                      past_items(cache, run, idx, n), op)


def apply_chunked(head, gs, feat, torch):
    ds = []
    for s in range(0, len(feat), CHUNK):
        f = feat[s:s + CHUNK]
        ds.append(torch.utils.checkpoint.checkpoint(
            lambda x: head.net(x), f, use_reentrant=False))
    d = torch.cat(ds)
    gs.log_scales = gs.log_scales0 + \
        torch.tanh(d[:, 0:1]) * head.scale_amp
    gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
    gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * head.offset_amp
    gs.col_logit = gs.col_logit0 + \
        torch.tanh(d[:, 5:8]) * head.color_amp
    return d


def train_mix(head, frames, cache, schedule, lr0, lr1, torch,
              ckpt_at=()):
    opt = torch.optim.Adam(head.net.parameters(), lr=lr0)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    steps = len(schedule)
    losses, merge_ms, ckpts = [], [], {}
    past_hist = {}
    for step, (fi, n) in enumerate(schedule, 1):
        lr = lr1 + 0.5 * (lr0 - lr1) * (
            1 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
        for gp in opt.param_groups:
            gp["lr"] = lr
        past_hist[n] = past_hist.get(n, 0) + 1
        run, idx = frames[fi]
        t0 = time.perf_counter()
        item = merged(cache, run, idx, n)
        merge_ms.append((time.perf_counter() - t0) * 1000)
        gs, feat = H.make_gs(item, "offset", torch)
        d = apply_chunked(head, gs, feat, torch)
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
        loss = l1 + 4.0 * grad_loss(rgb, tgt, mask) + 0.05 * l_alpha
        loss = loss + 0.01 * (torch.tanh(d[:, 2:5]) ** 2).mean()
        loss = loss + 0.01 * (torch.tanh(d[:, 5:8]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print("step", step, "/", steps,
                  round(statistics.mean(losses[-100:]), 5),
                  "merge_ms", round(statistics.mean(merge_ms[-100:])),
                  "past_hist", past_hist, flush=True)
        if step in ckpt_at:
            ckpts[step] = {kk_: v.detach().cpu().clone()
                           for kk_, v in
                           head.net.state_dict().items()}
        del item, gs, feat, rgb, alpha, d
        torch.cuda.empty_cache()
    return losses, merge_ms, ckpts, past_hist


def evaluate(frames, cache, arms, torch, save_img=True):
    rows = []
    for run, idx in frames:
        cur = cache[(run, idx)]
        res, cov, ms, pts = {}, {}, {}, {}
        merged_cache = {}
        for arm, (n, head) in arms.items():
            t0 = time.perf_counter()
            if n not in merged_cache:
                merged_cache[n] = merged(cache, run, idx, n)
            item = merged_cache[n]
            g = head_gaussians_c(item, "offset", head, torch)
            raw, _h, _z, alpha = render_gsplat(
                g, alpha_threshold=0.05, normalize=True)
            final, m, c = finish_eval(raw, alpha < 0.05, cur["gt"])
            res[arm], cov[arm] = m, c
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
                     "index": idx, "arms": res, "coverage": cov,
                     "ms": ms, "pts": pts,
                     "past8": GA.past_indices(run, idx, 8)})
        print(rows[-1]["id"],
              {a: res[a]["ssim_gt"] for a in res}, flush=True)
        del merged_cache
    return rows


def add_conditional(rows):
    """비 조건부 오라클 팔을 행 조합으로 추가."""
    combos = {
        "rain_cond_body": ("body", "accum8_body"),
        "rain_cond_scratch": ("mix_scratch4", "mix_scratch8"),
        "rain_cond_ft": ("mix_ft4", "mix_ft8"),
    }
    for r in rows:
        rain = r["run"] == "town10_rain"
        for name, (clear_arm, rain_arm) in combos.items():
            src = rain_arm if rain else clear_arm
            r["arms"][name] = dict(r["arms"][src])
            r["coverage"][name] = r["coverage"][src]
            r["ms"][name] = r["ms"][src]
            r["pts"][name] = r["pts"][src]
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
    agg["mean_pts"] = {a: int(np.mean([r["pts"][a] for r in rows]))
                       for a in agg["arms"]}
    # 맑음(비 아님) 부분집합
    clear = [r for r in rows if r["run"] != "town10_rain"]
    if clear and len(clear) < len(rows):
        agg["clear_ssim"] = {
            a: round(float(np.mean(
                [r["arms"][a]["ssim_gt"] for r in clear])), 4)
            for a in agg["arms"]}
        agg["clear_n"] = len(clear)
    return agg


def make_media(arm, src_map=None):
    """contact sheet GT|body|arm + GT|arm 영상(표시50).
    src_map: 프레임 id -> 실제 이미지 팔 이름(조건부 팔용)."""
    def img_path(pid, suffix):
        if suffix == arm and src_map:
            suffix = src_map(pid)
        return os.path.join(IMG, f"{pid}_{suffix}.png")
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("body", "body"), (arm, arm)):
            im = np.asarray(Image.open(img_path(pid, suffix))
                            .convert("RGB")
                            .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_sheet_{arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    frames = os.path.join(OUT, f"frames_{arm}")
    os.makedirs(frames, exist_ok=True)
    for nn, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        cells = []
        for suffix, tag in (("gt", "GT"), (arm, arm)):
            im = np.asarray(Image.open(img_path(pid, suffix))
                            .convert("RGB")
                            .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{tag} {pid}"))
        Image.fromarray(np.hstack(cells)).save(
            os.path.join(frames, f"{nn:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(frames, "%03d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18",
         "-movflags", "+faststart", video],
        check=True, capture_output=True)
    return sheet, video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    train_list, val_list, per_run = DIV.train_frames()
    excl = {}
    for r, i in EVAL15 + DISP:
        excl.setdefault(r, set()).add(i)

    def leak(f):
        r, i = f
        return any(abs(p - e) <= 6
                   for p in GA.past_indices(r, i, 8)
                   for e in excl.get(r, ()))
    dropped = [f for f in train_list if leak(f)]
    train_list = [f for f in train_list if not leak(f)]
    print("per_run", per_run, "train", len(train_list),
          "dropped_leak", len(dropped), "val", len(val_list),
          flush=True)
    dino = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    all_train, _v, _p = DIV.train_frames()
    if dino.ok:
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in all_train[:20] if r == "town10_sunset"])
    if args.smoke:
        # 병합 동등성 검증: 원본 merge vs merge_fast
        frames = [("town10_rain", 64), ("town12_clear", 34)]
        needed = set(frames)
        for r, i in frames:
            for p in GA.past_indices(r, i, 8):
                needed.add((r, p))
        full, cache = {}, {}
        for r, i in sorted(needed):
            item = H.collect([(r, i)], dino, "c")[0]
            full[(r, i)] = item
            cache[(r, i)] = trim(item)
        for r, i in frames:
            for n, op in ((4, 1.0), (8, 0.3)):
                R_cur, t_cur = GA.pose(r, i)
                past_full, past_trim = [], []
                for pi in GA.past_indices(r, i, n):
                    R_p, t_p = GA.pose(r, pi)
                    rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
                    past_full.append((full[(r, pi)],) + rel)
                    past_trim.append((cache[(r, pi)],) + rel)
                a = GA.merge(full[(r, i)], past_full, "ground", op)
                b = merge_fast(cache[(r, i)], past_trim, op)
                for kk_ in ("means", "colors", "scales", "quats",
                            "opacities"):
                    d = float(np.abs(a["g"][kk_]
                                     - b["g"][kk_]).max())
                    print("equiv", r, i, n, kk_, d, flush=True)
                    assert d < 1e-5, (kk_, d)
                d = float(np.abs(a["feat"] - b["feat"]).max())
                print("equiv", r, i, n, "feat", d, flush=True)
                assert d < 1e-4
        print("SMOKE OK merge equivalence", flush=True)
        # 학습 렌더(gsplat 역전파) 경로까지 검증: ninja/CUDA 컴파일
        head = HeadC(torch, 32, offset_amp=0.15, color=True,
                     color_amp=0.25)
        head.net.train()
        item = merged(cache, "town10_rain", 64, 4)
        gs, feat = H.make_gs(item, "offset", torch)
        d = apply_chunked(head, gs, feat, torch)
        viewmat, k = gt_camera(TW, TH)
        vm = torch.tensor(viewmat[None], device="cuda")
        kk = torch.tensor(k[None], device="cuda")
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        loss = rgb.mean() + alpha.mean() + d.mean() * 0.0
        loss.backward()
        print("SMOKE OK train render backward", float(loss.detach()),
              flush=True)
        return
    needed = set(train_list + val_list + EVAL15 + DISP)
    for r, i in list(needed):
        for p in GA.past_indices(r, i, 8):
            needed.add((r, p))
    print("collect frames", len(needed), flush=True)
    # 축소 캐시를 HDD에 남겨 재시작 때 26분 수집을 반복하지 않는다
    cache_dir = os.path.join(OUT, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    cache = {}
    n_disk = 0
    for nn, (run, idx) in enumerate(sorted(needed)):
        path = os.path.join(cache_dir, f"{run}_{idx:06d}.npz")
        if os.path.exists(path):
            z = np.load(path)
            cache[(run, idx)] = {
                "run": run, "index": idx, "means": z["means"],
                "colors_u8": z["colors_u8"], "scale": z["scale"],
                "feat_tail": z["feat_tail"], "gt": z["gt"]}
            n_disk += 1
        else:
            t = trim(H.collect([(run, idx)], dino, "c")[0])
            np.savez(path, means=t["means"],
                     colors_u8=t["colors_u8"], scale=t["scale"],
                     feat_tail=t["feat_tail"], gt=t["gt"])
            cache[(run, idx)] = t
        if (nn + 1) % 50 == 0:
            print("collected", nn + 1, "/", len(needed),
                  round(time.time() - t0, 1), "s disk", n_disk,
                  flush=True)
    collect_sec = round(time.time() - t0, 1)
    print("collect sec", collect_sec, flush=True)

    def new_head(weights=None):
        torch.manual_seed(0)
        h = HeadC(torch, 32, offset_amp=0.15, color=True,
                  color_amp=0.25)
        if weights:
            h.net.load_state_dict(torch.load(weights))
        return h
    body_w = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
    retrain4_w = os.path.join(G_ROOT, "weights",
                              "ground4_retrain.pt")
    rng = np.random.default_rng(0)
    schedule = [(int(rng.integers(len(train_list))),
                 int(rng.choice(PAST_CHOICES, p=PAST_PROBS)))
                for _ in range(3000)]
    summary = {"train_frames": len(train_list),
               "dropped_leak": len(dropped),
               "val_frames": len(val_list), "per_run": per_run,
               "collect_frames": len(needed),
               "collect_sec": collect_sec,
               "past_choices": PAST_CHOICES,
               "past_probs": PAST_PROBS,
               "condition": "fisheye4+depth sensor, no semantic GT, "
                            "ego Model3, GT rear 8m up 5m",
               "gpu": torch.cuda.get_device_name(0), "loss": {}}
    heads = {}
    # 팔 1: 처음부터 혼합 3000스텝
    head = new_head(); head.net.train()
    t0 = time.time()
    losses, merge_ms, ckpts, hist = train_mix(
        head, train_list, cache, schedule, 1e-3, 1e-4, torch,
        ckpt_at=(1500,))
    head.net.eval()
    summary["loss"]["mix_scratch"] = {
        "steps": 3000, "lr": "1e-3->1e-4 cosine", "past_hist": hist,
        "first100": round(statistics.mean(losses[:100]), 5),
        "last100": round(statistics.mean(losses[-100:]), 5),
        "merge_ms_mean": round(statistics.mean(merge_ms), 1),
        "train_sec": round(time.time() - t0, 1)}
    torch.save(head.net.state_dict(),
               os.path.join(OUT, "mix_scratch3000.pt"))
    torch.save(ckpts[1500],
               os.path.join(OUT, "mix_scratch1500.pt"))
    heads["mix_scratch"] = head
    h1500 = new_head(); h1500.net.load_state_dict(ckpts[1500])
    h1500.net.eval(); heads["mix_scratch1500"] = h1500
    print("trained mix_scratch", summary["loss"]["mix_scratch"],
          flush=True)
    save_summary(OUT, {**summary, "partial": "mix_scratch"})
    # 팔 2: 본체에서 미세조정 2000스텝 (같은 스케줄 앞부분)
    head = new_head(body_w); head.net.train()
    t0 = time.time()
    losses, merge_ms, _c, hist = train_mix(
        head, train_list, cache, schedule[:2000], 5e-4, 5e-5, torch)
    head.net.eval()
    summary["loss"]["mix_ft"] = {
        "steps": 2000, "lr": "5e-4->5e-5 cosine", "past_hist": hist,
        "init": "color025_edge4 body weights",
        "first100": round(statistics.mean(losses[:100]), 5),
        "last100": round(statistics.mean(losses[-100:]), 5),
        "merge_ms_mean": round(statistics.mean(merge_ms), 1),
        "train_sec": round(time.time() - t0, 1)}
    torch.save(head.net.state_dict(),
               os.path.join(OUT, "mix_ft2000.pt"))
    heads["mix_ft"] = head
    print("trained mix_ft", summary["loss"]["mix_ft"], flush=True)
    save_summary(OUT, {**summary, "partial": "mix_ft"})

    body = new_head(body_w); body.net.eval()
    retrain4 = new_head(retrain4_w); retrain4.net.eval()
    arms = {"body": (0, body),
            "accum8_body": (8, body),
            "retrain4_prev": (4, retrain4),
            "mix_scratch1500_4": (4, heads["mix_scratch1500"]),
            "mix_scratch4": (4, heads["mix_scratch"]),
            "mix_scratch8": (8, heads["mix_scratch"]),
            "mix_scratch0": (0, heads["mix_scratch"]),
            "mix_ft4": (4, heads["mix_ft"]),
            "mix_ft8": (8, heads["mix_ft"]),
            "mix_ft0": (0, heads["mix_ft"])}
    for name, frames, save in (("val", val_list, False),
                               ("eval15", EVAL15, True),
                               ("disp50", DISP, True)):
        rows = add_conditional(
            evaluate(frames, cache, arms, torch, save_img=save))
        summary[name] = enrich(aggregate(rows), rows)
        summary[name + "_rows"] = rows
        print(name, summary[name]["arms"], "delta",
              summary[name]["delta_vs_body"], "gate",
              summary[name]["gate_vs_body"], flush=True)
        if name == "eval15":
            sub = [r for r in rows if r["past8"]]
            summary["eval15_with_past"] = enrich(
                aggregate(sub), sub)
            first = [r for r in rows if not r["past8"]]
            summary["eval15_first_frames"] = enrich(
                aggregate(first), first)
            print("eval15_with_past n", len(sub),
                  summary["eval15_with_past"]["delta_vs_body"],
                  "first n", len(first),
                  summary["eval15_first_frames"]["delta_vs_body"],
                  flush=True)
        save_summary(OUT, {**summary, "partial": name})
    for arm in ("mix_scratch4", "mix_ft4", "accum8_body"):
        print("media", arm, make_media(arm), flush=True)
    print("media rain_cond_ft", make_media(
        "rain_cond_ft",
        src_map=lambda pid: "mix_ft8" if "rain" in pid
        else "mix_ft4"), flush=True)
    print("media rain_cond_scratch", make_media(
        "rain_cond_scratch",
        src_map=lambda pid: "mix_scratch8" if "rain" in pid
        else "mix_scratch4"), flush=True)
    save_summary(OUT, summary)
    print("DONE g-mix-retrain", flush=True)


if __name__ == "__main__":
    main()
