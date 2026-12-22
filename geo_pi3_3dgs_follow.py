#!/usr/bin/env python3
"""11번 π³+3DGS 후속: 경계 확장 (2026-12-22, 메인 트랙).

본 격자 균형 최고가 불투명도 상한(0.6)·크기 하한(0.006)
경계였다. 불투명도 0.6~1.0, 크기 0.003~0.006으로 넓히고
누적/신뢰도/평활을 최고 설정 주변에서 교차한다.
"""
import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys

sys.path.append(os.path.expanduser(
    "~/carla-work/vggt-fisheye3r-exp/venv/lib/python3.12/site-packages"))
import gsplat  # noqa: F401
from gsplat import rasterization as _r  # noqa: F401
import numpy as np
from PIL import Image

from geo_3dgs_render import render_3dgs
from geo_flicker import label_frame
from geo_nosem import warmup_splat_kernel
from geo_video import _load_gt, _load_meta
import geo_pi3_native as pi3
from geo_pi3_native import BASE, COV_FLOOR, INDICES, RUN, Cache, Pi3Native, collect
from geo_pi3_3dgs import evaluate, render_keys

pi3.ACCUM["a12"] = (0, -4, -8, -12, -16, -20, -24)
pi3.NEEDED = sorted({k + o for k in pi3.KEYS
                     for offs in pi3.ACCUM.values()
                     for o in offs if k + o >= 0})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(root, RUN, i) for i in INDICES]
    metas = [_load_meta(root, RUN, i) for i in INDICES]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    _pts = np.random.randn(1000, 3).astype(np.float32)
    _pts[:, 0] += 10
    _pts[:, 2] = np.abs(_pts[:, 2])
    render_3dgs(_pts, np.full((1000, 3), 128, np.uint8),
                backend="gsplat", ego=False, opacity=0.35,
                dist_coef=0.009)
    print("gsplat warm render ok", flush=True)
    net = Pi3Native()
    cache = Cache(net)
    cache.prefetch("surround", "ft")
    cache.prefetch("pair", "ft")
    results, images, pts_cache = {}, {}, {}

    def run(name, grouping, conf, accum, op, dc, alpha):
        key = (grouping, conf, accum)
        if key not in pts_cache:
            pts_cache[key] = collect(
                cache, grouping, "ft", "depth_ray", conf,
                "raw" if grouping == "pair" else "ema", accum)
        kp, cms = pts_cache[key]
        rend = render_keys(kp, gts, dict(scale_mode="iso_dist",
                                         opacity=op, dist_coef=dc))
        m, imgs = evaluate(name, rend, cms, gts, metas, alpha)
        m.update({"grouping": grouping, "conf_keep": conf,
                  "accum": accum, "opacity": op, "dist_coef": dc,
                  "ema_alpha": alpha,
                  "collect_median_ms": round(statistics.median(cms), 1)})
        results[name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary_partial.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        return m

    # 경계 확장: 최고 설정(surround cur conf0.6 ema0.2) 고정
    for op, dc in itertools.product((0.6, 0.7, 0.85, 1.0),
                                    (0.003, 0.0045, 0.006)):
        if op == 0.6 and dc == 0.006:
            continue
        run(f"f_surround_cur_conf0.6_op{op}_dc{dc}_ema0.2",
            "surround", 0.6, "cur", op, dc, 0.2)
    # 최고 경계 설정으로 누적/신뢰도/평활/묶음 교차
    ok = [n for n, m in results.items()
          if m["coverage_mean"] >= COV_FLOOR
          and m["edge_retention_disp"] >= 0.8
          and m["edge_retention_key"] >= 0.8]
    pool = ok or list(results)
    top = max(pool, key=lambda n: results[n]["ssim_mean"])
    op, dc = results[top]["opacity"], results[top]["dist_coef"]
    print("BOUNDARY_TOP", top, op, dc, flush=True)
    for grouping, accum, conf, alpha in itertools.product(
            ("surround", "pair"), ("cur", "a04", "a08"),
            (0.5, 0.6, 0.7), (0.2, 0.35)):
        if grouping == "surround" and accum == "cur" and conf == 0.6 \
                and alpha == 0.2:
            continue
        run(f"f2_op{op}_dc{dc}_{grouping}_{accum}_conf{conf}_ema{alpha}",
            grouping, conf, accum, op, dc, alpha)

    gated = [n for n, m in results.items() if m["gate_pass"]]
    ok = [n for n, m in results.items()
          if m["coverage_mean"] >= COV_FLOOR
          and m["edge_retention_disp"] >= 0.8
          and m["edge_retention_key"] >= 0.8]
    best = max(gated or ok or list(results),
               key=lambda n: results[n]["ssim_mean"])
    summary = {"base": BASE, "best": best, "best_result": results[best],
               "gate_pass_any": bool(gated),
               "peak_vram_mib": int(net.peak_mib),
               "infer_median_ms": round(statistics.median(net.infer_ms), 1)
               if net.infer_ms else None,
               "variants": results}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST", best, json.dumps(results[best]),
          "gate", bool(gated), flush=True)
    imgs = images[best]
    mid = len(INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"11 pi3-3dgs-follow {best} SSIM {results[best]['ssim_mean']}",
        smoothing="ego_separated")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames")
    os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"11 pi3-3dgs-follow frame {INDICES[n]}",
            smoothing="ego_separated")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(args.out,
                                 "gt_vs_pi3_3dgs_follow.mp4")],
                   check=True, capture_output=True)
    with open(os.path.join(args.out, "media_name.txt"), "w") as f:
        f.write(best + "\n")


if __name__ == "__main__":
    main()
