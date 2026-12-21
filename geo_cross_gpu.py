#!/usr/bin/env python3
"""교차 보정·점구름 구성 GPU 잔류 실험 (2026-12-21, Lee 결정).

정렬·합성 배치화 뒤에도 남아 있던 CPU 왕복(합성 깊이·색상
축소본 CPU 다운로드 -> 교차 보정 GPU 재업로드 -> 점구름 CPU
구성 -> 캐시 GPU 재업로드)을 없앤 경로와 기존 경로를 같은
구간에서 비교한다. 표시 50프레임, 키프레임 26장, 누적 간격4
기본값(키프레임마다 새 원본 1장)이다.

속도 수치는 오프라인 파일 입력 기준이라 PNG 디코딩
약 52ms/새 프레임이 포함되며 실차 입력에는 없다.
서버 부하가 높으면 속도 수치는 하한으로만 본다.
"""
import argparse
import json
import os
import statistics
import time

import numpy as np

import geo_rt_profile as rp
from geo_night_gap import (collect_key_points, render_sequence,
                           sequence_metrics)
from geo_night_tone import DEFAULT_NIGHT_TONE
from geo_nosem import (DEFAULT_NIGHT_TEMPORAL_OFFSETS,
                       DEFAULT_TEMPORAL_OFFSETS, Da3DepthMode,
                       warmup_splat_kernel)
from geo_video import _load_gt, _load_meta


def run_variant(args, cross_gpu, indices, gts, metas):
    night = bool(args.night)
    offsets = (DEFAULT_NIGHT_TEMPORAL_OFFSETS if night
               else DEFAULT_TEMPORAL_OFFSETS)
    da3 = Da3DepthMode(args.model, "geo", night=night,
                       cross_gpu=cross_gpu)
    da3.night_tone = DEFAULT_NIGHT_TONE if night else "identity"
    print("warmup", da3.warmup_compile(), flush=True)
    rp.TIMES.clear()
    rp.COUNTS.clear()
    t0 = time.perf_counter()
    key_points, collect_ms = collect_key_points(
        da3, args.data_root, args.run, indices, offsets)
    imgs, coverages, render_ms, f1s = render_sequence(
        key_points, indices, gts, metas,
        ego=0.5 if night else 1.0)
    wall_s = time.perf_counter() - t0
    key_ms = [c + r for c, r in zip(collect_ms, render_ms)]
    metrics = sequence_metrics(imgs, gts, coverages, key_ms)
    metrics.pop("rows", None)
    steady = key_ms[1:] if len(key_ms) > 1 else key_ms
    labels = ["preload_frame", "batch_predict", "da3_forward",
              "fused_batched_per_frame", "cross_correct",
              "cross_correct_gpu", "points_gpu",
              "frame_points_mode", "frame_points_gpu",
              "collect_gpu", "render"]
    n_new = (rp.COUNTS["frame_points_mode"]
             + rp.COUNTS["frame_points_gpu"])
    result = {
        "cross_gpu": cross_gpu,
        "offsets": list(offsets),
        "display_frames": len(indices),
        "keyframes": len(collect_ms),
        "new_frames_processed": n_new,
        "wall_s": round(wall_s, 2),
        "keyframe_median_ms": round(
            statistics.median(key_ms), 1),
        "keyframe_steady_median_ms": round(
            statistics.median(steady), 1),
        "collect_steady_median_ms": round(
            statistics.median(collect_ms[1:]), 1),
        "render_steady_median_ms": round(
            statistics.median(render_ms[1:]), 1),
        "metrics": metrics,
        "edge_f1_key_mean": round(float(np.mean(f1s)), 4),
        "depth_correction_status": da3.depth_correction_status(),
        "stages": {lb: rp.summarize(lb, len(collect_ms))
                   for lb in labels},
    }
    del da3
    import torch
    torch.cuda.empty_cache()
    return result, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--run", default="geo-night-ped-data/"
                    "town10_night_nopost")
    ap.add_argument("--night", type=int, default=1)
    ap.add_argument("--segment", default="20:118:2")
    ap.add_argument("--media", type=int, default=1)
    ap.add_argument("--reverse", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    start, end, stride = (int(v) for v in args.segment.split(":"))
    indices = list(range(start, end + 1, stride))
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i)
             for i in indices]
    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    print("splat warmup", warmup_splat_kernel(), flush=True)
    rp.install_wraps()
    rp.wrap(Da3DepthMode, "fused_depths_batched_tensors",
            "fused_batched_per_frame")
    results = {}
    imgs_by_variant = {}
    # 순서 효과(캐시·부하)를 줄이려고 기존 -> GPU 잔류 순으로 돈다.
    for cross_gpu in ((True, False) if args.reverse
                      else (False, True)):
        name = "gpu_resident" if cross_gpu else "cpu_roundtrip"
        result, imgs = run_variant(args, cross_gpu, indices,
                                   gts, metas)
        results[name] = result
        imgs_by_variant[name] = imgs
        print(name, json.dumps(result, ensure_ascii=False),
              flush=True)
    diffs = [np.abs(a.astype(np.float32)
                    - b.astype(np.float32)).mean()
             for a, b in zip(imgs_by_variant["cpu_roundtrip"],
                             imgs_by_variant["gpu_resident"])]
    summary = {
        "run": args.run, "night": bool(args.night),
        "segment": args.segment,
        "variants": results,
        "mean_abs_pixel_diff": round(float(np.mean(diffs)), 4),
        "max_frame_mean_abs_diff": round(float(np.max(diffs)), 4),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.media:
        import subprocess

        from PIL import Image

        from geo_flicker import label_frame
        tag = ("night" if args.night else "day") + " cross-gpu"
        seg_dir = os.path.join(args.out, "frames")
        os.makedirs(seg_dir, exist_ok=True)
        imgs = imgs_by_variant["gpu_resident"]
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"{tag} frame {indices[n]}",
                smoothing="slerp2_ema05")).save(
                os.path.join(seg_dir, f"frame_{n:04d}.png"))
        mid = len(indices) // 2
        Image.fromarray(label_frame(
            gts[mid], imgs[mid],
            f"{tag} SSIM "
            f"{results['gpu_resident']['metrics']['ssim_mean']}",
            smoothing="slerp2_ema05")).save(
            os.path.join(args.out, "contact_sheet.jpg"),
            quality=88)
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10",
             "-i", os.path.join(seg_dir, "frame_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18",
             os.path.join(args.out, "gt_vs_geo.mp4")],
            check=True, capture_output=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
