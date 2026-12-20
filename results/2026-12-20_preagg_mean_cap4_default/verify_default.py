#!/usr/bin/env python3
"""preagg_mean_cap4 기본 경로 실제 실행 검증 (2026-12-20)."""
import json
import os
import statistics
import time

from geo_da3 import image_metrics
from geo_nosem import (DEFAULT_DA3_BATCH, DEFAULT_DA3_COLLECTION,
                       DEFAULT_DA3_FUSED, DEFAULT_DA3_PREPROCESS,
                       DEFAULT_RENDER_MODE, DEFAULT_SPLAT_CAP,
                       DEFAULT_SPLAT_MODE, DEFAULT_SPLAT_PREAGG,
                       Da3DepthMode, collect_variant, render)


def main():
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    data_root = os.path.expanduser("~/carla-work/geo-nosem-data")
    model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
    da3 = Da3DepthMode(model, "geo")  # 전부 기본값
    by_anchor = {"geo": da3, "sem": da3}
    # 워밍업 (모델·ego 래스터·커널)
    p, c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(p, c, modes=("soft_r2",))
    render(p, c, modes=("soft_r2",), splat_mode="both_cap6")

    t0 = time.perf_counter()
    points, colors, gt, used, _extra = collect_variant(
        data_root, "town15_clear", 260, by_anchor, "geo_both")
    collect_s = time.perf_counter() - t0

    out = {}
    for mode in (DEFAULT_SPLAT_MODE, "both_cap6"):
        times = []
        img = cov = None
        for _ in range(5):
            t0 = time.perf_counter()
            img, cov = render(points, colors, modes=("soft_r2",),
                              splat_mode=mode)["soft_r2"]
            times.append(time.perf_counter() - t0)
        m = image_metrics(img, gt, img)
        out[mode] = {
            "ssim": round(m["ssim_gt"], 4),
            "coverage": round(cov, 4),
            "render_median_ms": round(statistics.median(times) * 1000, 1),
        }
    print(json.dumps({
        "defaults": {
            "splat_mode": DEFAULT_SPLAT_MODE,
            "splat_cap": DEFAULT_SPLAT_CAP,
            "splat_preagg": DEFAULT_SPLAT_PREAGG,
            "render_mode": DEFAULT_RENDER_MODE,
            "da3_collection": DEFAULT_DA3_COLLECTION,
            "da3_batch": DEFAULT_DA3_BATCH,
            "da3_preprocess": DEFAULT_DA3_PREPROCESS,
            "da3_fused": DEFAULT_DA3_FUSED,
        },
        "da3_instance": {"batch": da3.batch,
                         "preprocess": da3.preprocess,
                         "fused": da3.fused},
        "pair": "town15_clear_260",
        "used_frames": used,
        "n_points": int(len(points)),
        "collect_s": round(collect_s, 3),
        "renders": out,
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
