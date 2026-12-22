#!/usr/bin/env python3
"""10번 π³ 후속: 신뢰도·렌더 경계 좁히기 (2026-12-22).

본 격자 최고 게이트 후보 0.5784(베이스+0.0031), SSIM 최고
0.5840은 키 엣지 유지 68%로 게이트 실패. 경계가 격자 안에
있으므로 신뢰도 0.5~0.65, 렌더 scale40/50/60, 누적
0.8/1.2초, 평활 ema0.2/0.35를 동시·쌍 입력 모두에
같은 격자로 준다.
"""
import argparse
import itertools
import json
import os
import statistics
import subprocess

import numpy as np
from PIL import Image

import geo_nosem
import geo_pi3_native as base
from geo_flicker import label_frame
from geo_nosem import warmup_splat_kernel
from geo_video import _load_gt, _load_meta

geo_nosem._SPLAT_MODE_PARAMS["scale50_tol40"] = (
    geo_nosem.DEFAULT_SPLAT_CAP, geo_nosem.DEFAULT_SPLAT_PREAGG,
    geo_nosem.DEFAULT_SPLAT_KERNEL, 5.0, 4.0)
if "scale50_tol40" not in geo_nosem.SPLAT_MODE_CHOICES:
    geo_nosem.SPLAT_MODE_CHOICES += ("scale50_tol40",)
base.ACCUM["a12"] = (0, -4, -8, -12, -16, -20, -24)
base.NEEDED = sorted({k + o for k in base.KEYS
                      for offs in base.ACCUM.values()
                      for o in offs if k + o >= 0})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gts = [_load_gt(base.ROOT, base.RUN, i) for i in base.INDICES]
    metas = [_load_meta(base.ROOT, base.RUN, i) for i in base.INDICES]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    net = base.Pi3Native()
    print("model load s", net.load_s, flush=True)
    cache = base.Cache(net)
    results, images = {}, {}
    for grouping in ("surround", "pair"):
        cache.prefetch(grouping, "ft")
        for conf_keep, splat, accum, alpha in itertools.product(
                (0.5, 0.55, 0.6, 0.65),
                ("scale40_tol30", "scale50_tol40", "scale60_tol50"),
                ("a08", "a12"), (0.2, 0.35)):
            name = (f"f_{grouping}_conf{conf_keep}_{splat}_{accum}"
                    f"_ema{alpha}")
            key_points, collect_ms = base.collect(
                cache, grouping, "ft", "depth_ray", conf_keep,
                "raw" if grouping == "pair" else "ema", accum)
            m, imgs = base.evaluate(name, key_points, collect_ms,
                                    gts, metas, splat, alpha)
            m.update({"grouping": grouping, "token": "ft",
                      "source": "depth_ray", "conf_keep": conf_keep,
                      "splat": splat, "accum": accum,
                      "ema_alpha": alpha})
            results[name] = m
            images[name] = imgs
            with open(os.path.join(args.out, "summary_partial.json"),
                      "w") as fh:
                json.dump(results, fh, ensure_ascii=False, indent=2)
    gated = [n for n, m in results.items()
             if m["edge_retention_disp"] >= 0.8
             and m["edge_retention_key"] >= 0.8
             and m["coverage_mean"] >= base.COV_FLOOR]
    best_gated = max(gated, key=lambda n: results[n]["ssim_mean"]) \
        if gated else None
    best_ssim = max(results, key=lambda n: results[n]["ssim_mean"])
    summary = {"base_da3_ego_separated": base.BASE,
               "best_gated": best_gated, "best_ssim": best_ssim,
               "gate_pass_any": any(m["gate_pass"]
                                    for m in results.values()),
               "peak_vram_mib": int(net.peak_mib),
               "infer_ms_median": round(
                   statistics.median(net.infer_ms), 1),
               "variants": results}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("BEST_GATED", best_gated,
          results[best_gated]["ssim_mean"] if best_gated else None,
          flush=True)
    print("BEST_SSIM", best_ssim, results[best_ssim]["ssim_mean"],
          "edge_key_ret", results[best_ssim]["edge_retention_key"],
          flush=True)
    media_name = best_gated or best_ssim
    imgs = images[media_name]
    mid = len(base.INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"10 pi3-native-follow {media_name} SSIM "
        f"{results[media_name]['ssim_mean']}",
        smoothing="ego_separated")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames")
    os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"10 pi3-native-follow frame {base.INDICES[n]}",
            smoothing="ego_separated")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10",
         "-i", os.path.join(seg, "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(args.out, "gt_vs_pi3_native_follow.mp4")],
        check=True, capture_output=True)
    with open(os.path.join(args.out, "media_name.txt"), "w") as fh:
        fh.write(media_name + "\n")
    print("MEDIA", media_name, flush=True)


if __name__ == "__main__":
    main()
