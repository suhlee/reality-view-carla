#!/usr/bin/env python3
"""π³에 Camera3R 조합 적용 (2026-12-21, Lee 결정).

Camera3R에서 SSIM을 0.4892→0.5511로 올린 조합
(깊이 평활5 + scale80_tol70 렌더 + 누적 1.2초 + ema0.2)을
Fisheye3R+π³ 깊이(원본 SSIM 0.4634)에 그대로 적용해
같은 town10_day 구간에서 DA3 베이스 0.5745·Camera3R 조합
0.5511과 비교한다. π³ 가중치는 CC BY-NC 4.0 비상업이라
격리 실험에만 쓰고 GitHub에 올리지 않는다.
"""
import argparse, json, math, os, statistics, subprocess, time
import numpy as np
from PIL import Image
from da3_depth import CAMERAS
from geo_flicker import label_frame
from geo_night_gap import render_sequence, sequence_metrics
import geo_nosem
from geo_nosem import PointCacheGpu, warmup_splat_kernel
for _n, _sc, _tol in (("scale60_tol50", 6.0, 5.0),
                      ("scale70_tol60", 7.0, 6.0),
                      ("scale80_tol70", 8.0, 7.0)):
    geo_nosem._SPLAT_MODE_PARAMS[_n] = (
        geo_nosem.DEFAULT_SPLAT_CAP, geo_nosem.DEFAULT_SPLAT_PREAGG,
        geo_nosem.DEFAULT_SPLAT_KERNEL, _sc, _tol)
    geo_nosem.SPLAT_MODE_CHOICES += (_n,)
from geo_video import _load_gt, _load_meta, is_keyframe
from geo_pi3_fisheye3r import Pi3Fisheye3rDepth
from geo_camera3r_fix3 import post

A12 = (0, -4, -8, -12, -16, -20, -24)  # 누적 1.2초
VARIANTS = [
    # 이름, 깊이 후처리, 렌더, 누적 오프셋, ema 알파
    ("pi3_orig_repro", "base", "scale30_tol15", (0, -4, -8), None),
    ("combo_nosmooth", "base", "scale80_tol70", A12, 0.2),
    ("combo_scale60", "smooth5", "scale60_tol50", A12, 0.2),
    ("combo_scale70", "smooth5", "scale70_tol60", A12, 0.2),
    ("combo_scale80", "smooth5", "scale80_tol70", A12, 0.2),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    run, indices = "geo-night-ped-data/town10_day", list(range(20, 119, 2))
    gts = [_load_gt(args.data_root, run, i) for i in indices]
    metas = [_load_meta(args.data_root, run, i) for i in indices]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    src = Pi3Fisheye3rDepth(
        os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/fisheye3r"),
        os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/model/pi3"),
        392, 224)
    needed = sorted({indices[n] + o for n in range(len(indices))
                     if is_keyframe(n, len(indices))
                     for _, _, _, offs, _ in VARIANTS for o in offs
                     if indices[n] + o >= 0})
    raw = {}
    for idx in needed:
        fd = os.path.join(args.data_root, run, f"frame_{idx:06d}")
        src.preload_frame(fd)
        raw[fd] = {name: src._cache[fd][name].copy() for name in CAMERAS}
        raw[fd]["_anchor_frac"] = src._cache[fd]["_anchor_frac"]
        print("infer", idx, flush=True)
    infer_ms = src.infer_ms[1:]  # 첫 프레임 워밍업 제외
    results, combo_imgs = {}, None
    for name, mode, splat, offsets, ema_alpha in VARIANTS:
        src._cache = {fd: {**{c: post(raw[fd][c], mode) for c in CAMERAS},
                           "_anchor_frac": raw[fd]["_anchor_frac"]}
                      for fd in raw}
        src._rgb_small_cache = {}
        cache = PointCacheGpu(src)
        key_points, collect_ms = [], []
        for n, index in enumerate(indices):
            if not is_keyframe(n, len(indices)):
                continue
            t0 = time.perf_counter()
            key_points.append(cache.collect_gpu(
                args.data_root, run, index, offsets=offsets))
            collect_ms.append((time.perf_counter() - t0) * 1000)
        cache.clear()
        imgs, covs, render_ms, f1s = render_sequence(
            key_points, indices, gts, metas, ego=1.0, splat_mode=splat)
        if ema_alpha:
            out, prev = [], None
            for im in imgs:
                cur = im.astype(np.float32)
                prev = cur if prev is None else ema_alpha * cur + (1 - ema_alpha) * prev
                out.append(np.clip(prev, 0, 255).astype(np.uint8))
            imgs = out
        key_ms = [c + r for c, r in zip(collect_ms, render_ms)]
        m = sequence_metrics(imgs, gts, covs, key_ms); m.pop("rows", None)
        results[name] = {**m, "edge_f1": round(float(np.mean(f1s)), 4),
                         "post": mode, "splat": splat,
                         "offsets": list(offsets), "ema_alpha": ema_alpha}
        print(name, json.dumps(results[name]), flush=True)
        if name == "combo_scale80":
            combo_imgs = imgs
    summary = {
        "variants": results,
        "da3_base": {"ssim": 0.5745, "coverage": 0.9109, "edge_f1": 0.1776},
        "camera3r_combo": {"ssim": 0.5511, "coverage": 0.7974, "edge_f1": 0.1017},
        "pi3_orig_recorded": {"ssim": 0.4634, "coverage": 0.7562, "edge_f1": 0.1998},
        "infer_ms_median": round(statistics.median(infer_ms), 1),
        "peak_vram_mib": int(src.peak_mib),
        "depth_ground_log_mae_median": round(
            float(np.median(src.depth_log_mae)), 4) if src.depth_log_mae else None,
        "ground_scale_min": round(float(np.min(src.scales)), 3),
        "ground_scale_max": round(float(np.max(src.scales)), 3),
        "display_frames": len(indices),
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    imgs = combo_imgs
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"pi3-combo scale80 frame {indices[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    mid = len(indices) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"pi3-combo scale80 SSIM {results['combo_scale80']['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(args.out, "gt_vs_pi3_combo.mp4")],
                   check=True, capture_output=True)
    print("COMBO", results["combo_scale80"]["ssim_mean"],
          results["combo_scale80"]["edge_f1"])

if __name__ == "__main__":
    main()
