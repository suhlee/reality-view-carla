#!/usr/bin/env python3
"""scale30_tol15+views4_down 기본 경로 실제 실행 검증."""
import json, os, statistics, time
import numpy as np
from geo_da3 import image_metrics
from geo_nosem import (DEFAULT_DA3_VIEW_MODE, DEFAULT_DA3_VIEWS,
    DEFAULT_RENDER_EXPR, DEFAULT_SPLAT_DEPTH_TOL,
    DEFAULT_SPLAT_MODE, DEFAULT_SPLAT_RADIUS_SCALE,
    Da3DepthMode, collect_variant, render, splat_kernel_status,
    warmup_splat_kernel)

def main():
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    warmup = warmup_splat_kernel()
    data_root = os.path.expanduser("~/carla-work/geo-nosem-data")
    model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
    da3 = Da3DepthMode(model, "geo")  # 전부 기본값
    compile_warmup = da3.warmup_compile()
    by_anchor = {"geo": da3, "sem": da3}
    p, c, _g, _u, _e = collect_variant(data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(p, c, modes=("soft_r2",))
    da3.infer_ms.clear()
    t0 = time.perf_counter()
    points, colors, gt, used, _extra = collect_variant(data_root, "town15_clear", 260, by_anchor, "geo_both")
    collect_s = time.perf_counter() - t0
    out, imgs = {}, {}
    for mode in (DEFAULT_SPLAT_MODE, "triton_fused"):
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            img, cov = render(points, colors, modes=("soft_r2",), splat_mode=mode)["soft_r2"]
            times.append(time.perf_counter() - t0)
        imgs[mode] = img
        m = image_metrics(img, gt, img)
        out[mode] = {"ssim": round(m["ssim_gt"], 4), "coverage": round(cov, 4),
                     "render_median_ms": round(statistics.median(times)*1000, 1),
                     "kernel_status": splat_kernel_status()}
    print(json.dumps({
        "defaults": {"render_expr": DEFAULT_RENDER_EXPR, "splat_mode": DEFAULT_SPLAT_MODE,
                     "radius_scale": DEFAULT_SPLAT_RADIUS_SCALE, "depth_tol": DEFAULT_SPLAT_DEPTH_TOL,
                     "da3_view_mode": DEFAULT_DA3_VIEW_MODE, "da3_views": list(DEFAULT_DA3_VIEWS),
                     "da3_views_actual": da3.views},
        "warmup": warmup, "compile_warmup": compile_warmup,
        "pair": "town15_clear_260", "used_frames": used,
        "n_points": int(len(points)), "collect_s": round(collect_s, 3),
        "infer_ms_per_frame": round(float(np.median(da3.infer_ms))*16, 1),
        "renders": out,
        "expected_scale30_tol15_town15_260": {"ssim": 0.5846, "coverage": 0.9935},
        "peak_vram_mib": round(torch.cuda.max_memory_allocated()/1024**2),
    }, ensure_ascii=False))

if __name__ == "__main__":
    main()
