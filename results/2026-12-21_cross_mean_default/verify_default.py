#!/usr/bin/env python3
"""cross_mean 기본 경로 실제 실행 검증 (2026-12-21 Lee 결정).

기본값 Da3DepthMode로 town15_clear frame260을 수집·렌더해
로그 96 cross_mean 같은 쌍 수치(SSIM 0.5941·커버리지 0.9931)를
재현하는지, depth_correction="none"이면 기존 base
(SSIM 0.5846·커버리지 0.9935)로 돌아가는지 확인한다.
"""
import json, os, statistics, time
import numpy as np
from geo_da3 import image_metrics
from geo_nosem import (DEFAULT_DEPTH_CORRECTION,
    DEPTH_CORRECTION_CHOICES, Da3DepthMode, collect_variant,
    render, splat_kernel_status, warmup_splat_kernel)
from geo_splat import edge_f1

def run_one(model, data_root, mode):
    da3 = Da3DepthMode(model, "geo", depth_correction=mode)
    da3.warmup_compile()
    by_anchor = {"geo": da3, "sem": da3}
    p, c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(p, c, modes=("soft_r2",))
    da3.infer_ms.clear()
    da3._depth_correction_ms.clear()
    da3._depth_correction_frac.clear()
    t0 = time.perf_counter()
    points, colors, gt, used, _extra = collect_variant(
        data_root, "town15_clear", 260, by_anchor, "geo_both")
    collect_s = time.perf_counter() - t0
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        img, cov = render(points, colors, modes=("soft_r2",))["soft_r2"]
        times.append(time.perf_counter() - t0)
    m = image_metrics(img, gt, img)
    return {"mode": mode, "ssim": round(m["ssim_gt"], 4),
            "edge_f1": round(edge_f1(img, gt), 4),
            "coverage": round(cov, 4),
            "n_points": int(len(points)), "used_frames": used,
            "collect_s": round(collect_s, 3),
            "infer_ms_per_frame": round(
                float(np.median(da3.infer_ms)) * 16, 1),
            "render_median_ms": round(
                statistics.median(times) * 1000, 1),
            "depth_correction_status":
                da3.depth_correction_status(),
            "kernel_status": splat_kernel_status()}

def main():
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    warmup = warmup_splat_kernel()
    data_root = os.path.expanduser("~/carla-work/geo-nosem-data")
    model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
    out = {"defaults": {"depth_correction":
                            DEFAULT_DEPTH_CORRECTION,
                        "choices": list(DEPTH_CORRECTION_CHOICES)},
           "warmup": warmup, "pair": "town15_clear_260",
           "expected": {
               "cross_mean": {"ssim": 0.5941, "coverage": 0.9931},
               "none": {"ssim": 0.5846, "coverage": 0.9935}},
           "runs": {}}
    for mode in (DEFAULT_DEPTH_CORRECTION, "none"):
        out["runs"][mode] = run_one(model, data_root, mode)
        print(mode, json.dumps(out["runs"][mode],
                               ensure_ascii=False), flush=True)
    out["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
