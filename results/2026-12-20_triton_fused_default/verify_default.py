#!/usr/bin/env python3
"""triton_fused 기본 경로 실제 실행 검증 (2026-12-20)."""
import json
import os
import statistics
import time

import numpy as np

import geo_nosem
from geo_da3 import image_metrics
from geo_nosem import (DEFAULT_DA3_BATCH, DEFAULT_DA3_COLLECTION,
                       DEFAULT_DA3_FUSED,
                       DEFAULT_DA3_PREPROCESS, DEFAULT_RENDER_MODE,
                       DEFAULT_SPLAT_CAP, DEFAULT_SPLAT_FALLBACK,
                       DEFAULT_SPLAT_KERNEL, DEFAULT_SPLAT_MODE,
                       DEFAULT_SPLAT_PREAGG, Da3DepthMode,
                       collect_variant, render, splat_gpu_offset,
                       splat_kernel_status, warmup_splat_kernel)


def main():
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    # 첫 실행 Triton 컴파일 흡수 (geo_video 기본 경로와 동일)
    warmup = warmup_splat_kernel()
    data_root = os.path.expanduser("~/carla-work/geo-nosem-data")
    model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
    da3 = Da3DepthMode(model, "geo")  # 전부 기본값
    by_anchor = {"geo": da3, "sem": da3}
    p, c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(p, c, modes=("soft_r2",))
    render(p, c, modes=("soft_r2",), splat_mode="preagg_mean_cap4")

    t0 = time.perf_counter()
    points, colors, gt, used, _extra = collect_variant(
        data_root, "town15_clear", 260, by_anchor, "geo_both")
    collect_s = time.perf_counter() - t0

    out = {}
    imgs = {}
    for mode in (DEFAULT_SPLAT_MODE, "preagg_mean_cap4"):
        times = []
        img = cov = None
        for _ in range(5):
            t0 = time.perf_counter()
            img, cov = render(points, colors, modes=("soft_r2",),
                              splat_mode=mode)["soft_r2"]
            times.append(time.perf_counter() - t0)
        imgs[mode] = img
        m = image_metrics(img, gt, img)
        out[mode] = {
            "ssim": round(m["ssim_gt"], 4),
            "coverage": round(cov, 4),
            "render_median_ms": round(
                statistics.median(times) * 1000, 1),
            "kernel_status": splat_kernel_status(),
        }
    pixdiff = float(np.abs(
        imgs[DEFAULT_SPLAT_MODE].astype(int)
        - imgs["preagg_mean_cap4"].astype(int)).mean())

    # 폴백 강제 검증: Triton 실행이 실패하면 expand_group으로
    orig = geo_nosem._splat_triton_fused

    def _boom(*a, **k):
        raise RuntimeError("forced fallback test")

    geo_nosem._splat_triton_fused = _boom
    try:
        rng = np.random.default_rng(0)
        pts = np.stack([rng.uniform(-5, 25, 2000),
                        rng.uniform(-12, 12, 2000),
                        rng.uniform(0, 4, 2000)],
                       axis=1).astype(np.float32)
        cols = rng.integers(0, 256, (2000, 3), dtype=np.uint8)
        img_f, _hole_f, _z_f = splat_gpu_offset(pts, cols, 2.0)
        fallback_status = splat_kernel_status()
    finally:
        geo_nosem._splat_triton_fused = orig

    print(json.dumps({
        "defaults": {
            "splat_mode": DEFAULT_SPLAT_MODE,
            "splat_cap": DEFAULT_SPLAT_CAP,
            "splat_preagg": DEFAULT_SPLAT_PREAGG,
            "splat_kernel": DEFAULT_SPLAT_KERNEL,
            "splat_fallback": DEFAULT_SPLAT_FALLBACK,
            "render_mode": DEFAULT_RENDER_MODE,
            "da3_collection": DEFAULT_DA3_COLLECTION,
            "da3_batch": DEFAULT_DA3_BATCH,
            "da3_preprocess": DEFAULT_DA3_PREPROCESS,
            "da3_fused": DEFAULT_DA3_FUSED,
        },
        "warmup": warmup,
        "pair": "town15_clear_260",
        "used_frames": used,
        "n_points": int(len(points)),
        "collect_s": round(collect_s, 3),
        "renders": out,
        "pixel_diff_mean_vs_base_loop": round(pixdiff, 4),
        "fallback_forced": {
            "status": fallback_status,
            "img_shape": list(img_f.shape),
        },
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
