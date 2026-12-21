#!/usr/bin/env python3
"""실시간 속도 병목 재측정 (2026-12-21).

현재 기본 경로(어안4, 가상 핀홀 4뷰/대=16뷰, DA3 깊이,
cross_mean 교차 보정, 과거 누적, 스플랫 렌더)를 단계별로
계측한다. 각 단계 호출 전후 CUDA 동기화를 걸어 GPU 비동기
실행이 다음 단계 시간으로 새지 않게 한다(동기화 자체의
오버헤드는 단계 시간에 포함되므로 절대값은 상한이다).

분모를 함께 기록한다: 표시 프레임, 키프레임(실제 렌더),
새로 깊이를 계산한 원본 프레임 수. 야간 검증 구간은
표시 간격 2프레임·키프레임 간격 2표시라 키프레임마다
원본 4프레임이 지나가고, 누적 오프셋 간격 2라 새 프레임
2개를 처리한다.
"""
import argparse
import json
import os
import statistics
import time
from collections import defaultdict

import numpy as np

import geo_nosem as gn
from geo_night_gap import collect_key_points, render_sequence
from geo_night_tone import DEFAULT_NIGHT_TONE
from geo_nosem import (DEFAULT_NIGHT_TEMPORAL_OFFSETS,
                       DEFAULT_TEMPORAL_OFFSETS, Da3DepthMode,
                       warmup_splat_kernel)
from geo_video import _load_gt, _load_meta

TIMES = defaultdict(list)
COUNTS = defaultdict(int)


def wrap(obj, name, label):
    orig = getattr(obj, name)

    def timed(*a, **k):
        import torch
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig(*a, **k)
        torch.cuda.synchronize()
        TIMES[label].append((time.perf_counter() - t0) * 1000)
        COUNTS[label] += 1
        return out
    setattr(obj, name, timed)
    return orig


def install_wraps():
    wrap(Da3DepthMode, "preload_frame", "preload_frame")
    wrap(Da3DepthMode, "_batch_predict", "batch_predict")
    wrap(Da3DepthMode, "_forward", "da3_forward")
    wrap(Da3DepthMode, "_fused_gpu", "fused_gpu_per_cam")
    wrap(Da3DepthMode, "_anchor_mask_gpu", "anchor_mask")
    wrap(Da3DepthMode, "_align_gpu", "align")
    wrap(Da3DepthMode, "_joint_gpu", "joint")
    wrap(gn, "unfold_view", "unfold_view")
    wrap(gn, "gpu_preprocess", "gpu_preprocess")
    wrap(gn, "cross_correct_depths", "cross_correct")
    wrap(gn, "cross_correct_depths_gpu", "cross_correct_gpu")
    wrap(gn, "points_from_depths_gpu", "points_gpu")
    wrap(gn, "frame_points_mode", "frame_points_mode")
    wrap(gn, "frame_points_mode_gpu", "frame_points_gpu")
    wrap(gn.PointCacheGpu, "collect_gpu", "collect_gpu")
    wrap(gn, "splat_gpu_offset", "splat")
    wrap(gn, "draw_ego_gpu_or_default", "ego")
    wrap(gn, "fill_holes", "hole_fill")
    wrap(gn, "render", "render")


def summarize(label, per_keyframe):
    vals = TIMES.get(label, [])
    if not vals:
        return None
    return {
        "calls": len(vals),
        "median_ms_per_call": round(statistics.median(vals), 2),
        "mean_ms_per_call": round(float(np.mean(vals)), 2),
        "total_ms": round(float(np.sum(vals)), 1),
        "mean_ms_per_keyframe": round(
            float(np.sum(vals)) / per_keyframe, 2),
    }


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
    ap.add_argument("--offsets", default=None,
                    help="쉼표 구분. 생략하면 주/야간 기본")
    ap.add_argument("--compile-mode", default=None,
                    help="torch.compile mode 비교용")
    ap.add_argument("--media", type=int, default=0,
                    help="1이면 GT|결과 사진·영상 저장")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    start, end, stride = (int(v) for v in args.segment.split(":"))
    indices = list(range(start, end + 1, stride))
    night = bool(args.night)
    offsets = (tuple(int(v) for v in args.offsets.split(","))
               if args.offsets else
               DEFAULT_NIGHT_TEMPORAL_OFFSETS if night
               else DEFAULT_TEMPORAL_OFFSETS)
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i)
             for i in indices]

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    print("splat warmup", warmup_splat_kernel(), flush=True)
    da3 = Da3DepthMode(args.model, "geo", night=night)
    if args.compile_mode:
        da3.model = torch.compile(da3._raw_model,
                                  mode=args.compile_mode)
        da3._compile_used = True
        da3._compile_succeeded = False
    da3.night_tone = DEFAULT_NIGHT_TONE if night else "identity"
    print("da3 warmup", da3.warmup_compile(), flush=True)

    install_wraps()
    t0 = time.perf_counter()
    key_points, collect_ms = collect_key_points(
        da3, args.data_root, args.run, indices, offsets)
    imgs, coverages, render_ms, f1s = render_sequence(
        key_points, indices, gts, metas,
        ego=0.5 if night else 1.0)
    wall_s = time.perf_counter() - t0

    from geo_night_gap import sequence_metrics
    key_ms = [c + r for c, r in zip(collect_ms, render_ms)]
    metrics = sequence_metrics(imgs, gts, coverages, key_ms)
    metrics.pop("rows", None)
    n_key = len(collect_ms)
    # 첫 키프레임은 누적 구간 전체를 새로 계산하므로 정상
    # 상태(steady) 중앙값은 첫 키프레임을 뺀 값도 함께 낸다.
    steady = key_ms[1:] if len(key_ms) > 1 else key_ms
    labels = ["preload_frame", "batch_predict", "da3_forward",
              "unfold_view", "gpu_preprocess", "fused_gpu_per_cam",
              "anchor_mask", "align", "joint", "cross_correct",
              "cross_correct_gpu", "points_gpu",
              "frame_points_mode", "frame_points_gpu",
              "collect_gpu", "render",
              "splat", "ego", "hole_fill"]
    stages = {lb: summarize(lb, n_key) for lb in labels}
    result = {
        "run": args.run, "night": night, "segment": args.segment,
        "compile_mode": args.compile_mode,
        "offsets": list(offsets),
        "display_frames": len(indices),
        "keyframes": n_key,
        "new_frames_processed": COUNTS["frame_points_mode"],
        "wall_s": round(wall_s, 2),
        "collect_median_ms": round(statistics.median(collect_ms), 1),
        "render_median_ms": round(statistics.median(render_ms), 1),
        "keyframe_median_ms": round(statistics.median(key_ms), 1),
        "keyframe_steady_median_ms": round(
            statistics.median(steady), 1),
        "collect_steady_median_ms": round(
            statistics.median(collect_ms[1:]), 1),
        "render_steady_median_ms": round(
            statistics.median(render_ms[1:]), 1),
        "metrics": metrics,
        "edge_f1_key_mean": round(float(np.mean(f1s)), 4),
        "stages": stages,
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 2 ** 20),
    }
    with open(os.path.join(args.out, "profile.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if args.media:
        import subprocess

        from PIL import Image

        from geo_flicker import label_frame
        tag = ("night" if night else "day") + \
            f" offsets{offsets} key{result['keyframe_steady_median_ms']}ms"
        seg_dir = os.path.join(args.out, "frames")
        os.makedirs(seg_dir, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"{tag} frame {indices[n]}",
                smoothing="slerp2_ema05")).save(
                os.path.join(seg_dir, f"frame_{n:04d}.png"))
        mid = len(indices) // 2
        Image.fromarray(label_frame(
            gts[mid], imgs[mid],
            f"{tag} SSIM {metrics['ssim_mean']}",
            smoothing="slerp2_ema05")).save(
            os.path.join(args.out, "contact_sheet.jpg"), quality=88)
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10",
             "-i", os.path.join(seg_dir, "frame_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18",
             os.path.join(args.out, "gt_vs_geo.mp4")],
            check=True, capture_output=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
