#!/usr/bin/env python3
"""7번 후속: 신뢰도 유지율 x 렌더 반경 균형 격자.

본 격자에서 신뢰도 상위 50%가 SSIM을 크게 올렸지만 커버리지가
0.85 하한 아래였다. 유지율 0.5~0.65와 렌더 반경 scale40/60,
누적·평활을 교차해 커버리지 하한을 지키는 균형점을 찾는다.
"""
import itertools
import json
import os
import subprocess

from PIL import Image

from geo_flicker import label_frame
from geo_mapanything_native import (BASE, COV_FLOOR, INDICES, RUN, Cache,
                                    MapNative, collect, evaluate)
from geo_nosem import warmup_splat_kernel
from geo_video import _load_gt, _load_meta

ROOT = os.path.expanduser("~/carla-work")
OUT = os.path.join(ROOT, "mapanything-native7-follow-out")


def main():
    os.makedirs(OUT, exist_ok=True)
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    net = MapNative()
    cache = Cache(net)
    results, images = {}, {}
    for input_mode in ("rays", "rays_pose"):
        cache.prefetch("surround", "ft", input_mode)
        for conf, splat, accum, alpha in itertools.product(
                (0.5, 0.55, 0.6, 0.65),
                ("scale40_tol30", "scale60_tol50"),
                ("a04", "a08"), (0.5, 0.2)):
            name = (f"f_{input_mode}_conf{conf}_{splat}_{accum}"
                    f"_ema{alpha}")
            key_points, collect_ms = collect(
                cache, "surround", "ft", input_mode, "depth_ray",
                conf, "ema", accum)
            m, imgs = evaluate(name, key_points, collect_ms, gts, metas,
                               splat, alpha)
            m.update({"input_mode": input_mode, "conf_keep": conf,
                      "splat": splat, "accum": accum, "ema_alpha": alpha})
            results[name] = m
            images[name] = imgs
            with open(os.path.join(OUT, "summary_partial.json"), "w") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
    gated = [n for n, m in results.items()
             if m["edge_retention_disp"] >= 0.8
             and m["edge_retention_key"] >= 0.8
             and m["coverage_mean"] >= COV_FLOOR]
    best_gated = max(gated, key=lambda n: results[n]["ssim_mean"]) \
        if gated else None
    best_ssim = max(results, key=lambda n: results[n]["ssim_mean"])
    summary = {"base": BASE, "best_gated": best_gated,
               "best_ssim": best_ssim,
               "gate_pass_any": any(m["gate_pass"]
                                    for m in results.values()),
               "peak_vram_mib": int(net.peak_mib), "variants": results}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST_GATED", best_gated,
          results[best_gated]["ssim_mean"] if best_gated else None,
          flush=True)
    print("BEST_SSIM", best_ssim, results[best_ssim]["ssim_mean"],
          results[best_ssim]["coverage_mean"], flush=True)
    media_name = best_gated or best_ssim
    imgs = images[media_name]
    mid = len(INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"7 mapanything follow {media_name} SSIM "
        f"{results[media_name]['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(OUT, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(OUT, "frames")
    os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"7 mapanything follow frame {INDICES[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10",
         "-i", os.path.join(seg, "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(OUT, "gt_vs_mapanything_native_follow_best.mp4")],
        check=True, capture_output=True)
    with open(os.path.join(OUT, "media_name.txt"), "w") as f:
        f.write(media_name + "\n")
    print("MEDIA", media_name, flush=True)


if __name__ == "__main__":
    main()
