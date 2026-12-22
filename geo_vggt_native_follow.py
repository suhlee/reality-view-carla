#!/usr/bin/env python3
"""4번 후속: 신뢰도 유지율 경계 구간 + 점 지도 커버리지 확인.

본 격자에서 신뢰도 상위 50%는 SSIM 0.5913이나 커버리지 0.7939로
하한 0.85 아래, 70%는 커버리지 0.8612에 SSIM 0.5707이었다.
50~65% 구간을 최적 렌더 설정(scale40, 누적 0.8초)으로 메우고,
점 지도/래퍼 점은 신뢰도 100%에서도 커버리지가 회복되는지 본다.
"""
import argparse
import itertools
import json
import os
import subprocess

from PIL import Image

from geo_flicker import label_frame
from geo_vggt_native import (INDICES, RUN, Cache, VggtNative, collect,
                             evaluate)
from geo_video import _load_gt, _load_meta
from geo_nosem import warmup_splat_kernel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(root, RUN, i) for i in INDICES]
    metas = [_load_meta(root, RUN, i) for i in INDICES]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    net = VggtNative()
    cache = Cache(net)
    results, images = {}, {}

    def run(name, grouping, token, source, conf, scale_mode, accum,
            splat, alpha):
        cache.prefetch(grouping, token)
        key_points, collect_ms = collect(
            cache, grouping, token, source, conf, scale_mode, accum)
        m, imgs = evaluate(name, key_points, collect_ms, gts, metas,
                           splat, alpha)
        m.update({"grouping": grouping, "token": token, "source": source,
                  "conf_keep": conf, "scale_mode": scale_mode,
                  "accum": accum, "splat": splat, "ema_alpha": alpha})
        results[name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary_partial.json"),
                  "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    for grouping in ("surround", "pair"):
        for conf, alpha in itertools.product((0.5, 0.55, 0.6, 0.65),
                                             (0.5, 0.2)):
            run(f"f_{grouping}_ft_depth_conf{conf}_scale40_a08_ema{alpha}",
                grouping, "ft", "depth_ray", conf, "raw", "a08",
                "scale40_tol30", alpha)
    for source, conf in (("pointmap", 1.0), ("pointmap", 0.85),
                         ("wrapper", 1.0)):
        run(f"f_surround_orig_{source}_conf{conf}_scale40_a08_ema0.5",
            "surround", "orig", source, conf, "ema", "a08",
            "scale40_tol30", 0.5)

    gated = [n for n, m in results.items()
             if m["edge_retention_disp"] >= 0.8
             and m["edge_retention_key"] >= 0.8
             and m["coverage_mean"] >= 0.85]
    best = max(gated, key=lambda n: results[n]["ssim_mean"]) if gated \
        else max(results, key=lambda n: results[n]["ssim_mean"])
    summary = {"best_gated": best if gated else None,
               "gate_pass_any": any(m["gate_pass"]
                                    for m in results.values()),
               "peak_vram_mib": int(net.peak_mib),
               "variants": results}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST", best, results[best]["ssim_mean"],
          results[best]["coverage_mean"], flush=True)
    imgs = images[best]
    mid = len(INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"4 vggt-native follow {best} SSIM {results[best]['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames")
    os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"4 vggt-native follow frame {INDICES[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10",
         "-i", os.path.join(seg, "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(args.out, "gt_vs_vggt_native_follow_best.mp4")],
        check=True, capture_output=True)
    with open(os.path.join(args.out, "media_name.txt"), "w") as f:
        f.write(best + "\n")


if __name__ == "__main__":
    main()
