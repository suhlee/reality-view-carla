#!/usr/bin/env python3
"""야간 격차 줄이기 실험 (2026-12-21, Lee 지시).

전이 검증에서 야간 SSIM 0.4478 vs 같은 궤적 주간 0.5780
(-0.1302)이었다. 현재 기본 경로(scale30_tol15 렌더 +
views4_down 깊이 + cross_mean 교차 평균 + 야간 톤
감마0.45+밝기0.60배 + ego 밝기 0.5배)를 기준선으로 두고,
야간 전용 변형만 같은 구간에서 비교한다.

변형 축:
- 입력 톤 매핑(깊이 입력+점구름 색상 동시): 밝기 배율
  0.50/0.55/0.65, 감마0.35+0.50배, 감마0.55+0.70배,
  CLAHE(지역 대비 평활화).
- 교차 깊이 보정: 없음/중앙값 (기본은 log 평균).
- 시간 누적: 짧게 0.2초 / 길게 0.8초 (기본 0.4초).
- 렌더만: ego 밝기 0.35/0.65배, 기존 스플랫
  (반경2.0·허용오차0.75m), 구멍 채움 nearest.
- 출력 후처리: 최종 화면 밝기 0.85/1.15배, 감마0.85,
  약한 CLAHE.

지표: 표시 프레임 SSIM 평균/최저, 커버리지, 키프레임
엣지 F1, 결과/GT 평균 밝기, 초과 깜빡임, 키프레임
중앙값 시간(오프라인, PNG 디코딩 포함).
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_da3 import image_metrics
from geo_flicker import label_frame
from geo_night_tone import apply_tone
from geo_nosem import (DEFAULT_TEMPORAL_OFFSETS, Da3DepthMode,
                       PointCacheGpu, render, warmup_splat_kernel)
from geo_splat import edge_f1
from geo_video import _load_gt, _load_meta, is_keyframe, \
    temporal_metrics
from geo_slerp import slerp2_ema05_sequence

BASE_TONE = "gamma0.45_s0.60"
BASE_EGO = 0.5

# (이름, 톤, 교차보정, 누적 오프셋)
COLLECT_VARIANTS = [
    ("base", BASE_TONE, "cross_mean", DEFAULT_TEMPORAL_OFFSETS),
    ("tone_s050", "gamma0.45_s0.50", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_s055", "gamma0.45_s0.55", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_s065", "gamma0.45_s0.65", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_g035s050", "gamma0.35_s0.50", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_g055s070", "gamma0.55_s0.70", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_clahe", "clahe", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("cross_none", BASE_TONE, "none", DEFAULT_TEMPORAL_OFFSETS),
    ("cross_median", BASE_TONE, "cross_median",
     DEFAULT_TEMPORAL_OFFSETS),
    ("accum_short02", BASE_TONE, "cross_mean", (0, -2, -4)),
    ("accum_long08", BASE_TONE, "cross_mean",
     tuple(range(0, -18, -2))),
    # 2차: 1차 승자 감마0.35+0.50배 주변 미세 조정.
    ("tone_g030s045", "gamma0.30_s0.45", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_g035s045", "gamma0.35_s0.45", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_g035s055", "gamma0.35_s0.55", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_g025s040", "gamma0.25_s0.40", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("combo_g035_long08", "gamma0.35_s0.50", "cross_mean",
     tuple(range(0, -18, -2))),
    # 3차: 감마0.25+0.40배가 최고라 더 낮은 감마와 조합 확인.
    # 극단 감마는 회색 뭉개짐(엣지 F1 하락)을 함께 본다.
    ("tone_g020s035", "gamma0.20_s0.35", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("tone_g015s030", "gamma0.15_s0.30", "cross_mean",
     DEFAULT_TEMPORAL_OFFSETS),
    ("combo_g025_long08", "gamma0.25_s0.40", "cross_mean",
     tuple(range(0, -18, -2))),
]

# 기준선 점구름 재사용 렌더 변형: (이름, ego밝기, 스플랫, 구멍채움, 후처리)
RENDER_VARIANTS = [
    ("ego035", 0.35, "scale30_tol15", "harmonic_fast", None),
    ("ego065", 0.65, "scale30_tol15", "harmonic_fast", None),
    ("splat_triton20", BASE_EGO, "triton_fused",
     "harmonic_fast", None),
    ("hole_nearest", BASE_EGO, "scale30_tol15", "nearest", None),
    ("post_s085", BASE_EGO, "scale30_tol15", "harmonic_fast",
     ("scale", 0.85)),
    ("post_s115", BASE_EGO, "scale30_tol15", "harmonic_fast",
     ("scale", 1.15)),
    ("post_gamma085", BASE_EGO, "scale30_tol15",
     "harmonic_fast", ("tone", "gamma0.85")),
    ("post_clahe1", BASE_EGO, "scale30_tol15", "harmonic_fast",
     ("tone", "clahe1")),
]


def post_apply(img, post):
    if post is None:
        return img
    kind, val = post
    if kind == "scale":
        return np.clip(np.rint(img.astype(np.float64) * val),
                       0, 255).astype(np.uint8)
    return apply_tone(img, val)


def sequence_metrics(imgs, gts, coverages, elapsed_key_ms):
    rows, prev = [], None
    for img, gt in zip(imgs, gts):
        m = image_metrics(img, gt, img)
        row = {"ssim": m["ssim_gt"],
               "brightness": round(float(img.mean()), 2),
               "gt_brightness": round(float(gt.mean()), 2)}
        if prev is not None:
            row.update({k: round(v, 3) for k, v in
                        temporal_metrics(prev[0], img, prev[1],
                                         gt).items()})
        prev = (img, gt)
        rows.append(row)
    temp = [r for r in rows if "excess_flicker" in r]
    return {
        "ssim_mean": round(float(np.mean(
            [r["ssim"] for r in rows])), 4),
        "ssim_min": round(float(np.min(
            [r["ssim"] for r in rows])), 4),
        "coverage_mean": round(float(np.mean(coverages)), 4),
        "brightness_mean": round(float(np.mean(
            [r["brightness"] for r in rows])), 2),
        "gt_brightness_mean": round(float(np.mean(
            [r["gt_brightness"] for r in rows])), 2),
        "excess_flicker_mean": round(float(np.mean(
            [r["excess_flicker"] for r in temp])), 3),
        "keyframe_median_ms": (round(statistics.median(
            elapsed_key_ms), 1) if elapsed_key_ms else None),
        "rows": rows,
    }


def render_sequence(key_points, indices, gts, metas,
                    ego=BASE_EGO, splat_mode="scale30_tol15",
                    hole_fill="harmonic_fast", post=None):
    """키프레임 점구름 목록 -> 표시 열 이미지/커버리지/렌더시간."""
    total = len(indices)
    renders, zbufs = [None] * total, [None] * total
    coverages = [None] * total
    render_ms, edge_f1s = [], []
    ki = 0
    for n, index in enumerate(indices):
        if not is_keyframe(n, total):
            continue
        points, colors = key_points[ki]
        ki += 1
        t0 = time.perf_counter()
        img, cov, zbuf = render(
            points, colors, modes=("soft_r2",), return_zbuf=True,
            ego_brightness=ego, splat_mode=splat_mode,
            hole_fill=hole_fill)["soft_r2"]
        img = post_apply(img, post)
        render_ms.append((time.perf_counter() - t0) * 1000)
        renders[n], zbufs[n], coverages[n] = img, zbuf, cov
        edge_f1s.append(edge_f1(img, gts[n]))
    imgs, holes = slerp2_ema05_sequence(renders, zbufs, metas)
    hole_iter = iter(holes)
    for n in range(total):
        if not is_keyframe(n, total):
            coverages[n] = 1.0 - next(hole_iter)
    return imgs, coverages, render_ms, edge_f1s


def collect_key_points(da3, data_root, run, indices, offsets):
    cache = PointCacheGpu(da3)
    key_points, collect_ms = [], []
    total = len(indices)
    for n, index in enumerate(indices):
        if not is_keyframe(n, total):
            continue
        t0 = time.perf_counter()
        points, colors = cache.collect_gpu(
            data_root, run, index, offsets=offsets)
        collect_ms.append((time.perf_counter() - t0) * 1000)
        key_points.append((points, colors))
    cache.clear()
    return key_points, collect_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--segment",
                    default="town10_night_nopost:20:118:2")
    ap.add_argument("--variants", default=None,
                    help="쉼표 구분. 생략하면 전체")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    run, start, end, stride = args.segment.split(":")
    indices = list(range(int(start), int(end) + 1, int(stride)))
    gts = [_load_gt(args.data_root, run, i) for i in indices]
    metas = [_load_meta(args.data_root, run, i) for i in indices]
    want = set(args.variants.split(",")) if args.variants else None

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    print("splat warmup", warmup_splat_kernel(), flush=True)
    t_start = time.time()
    da3 = Da3DepthMode(args.model, "geo", night=True)
    print("da3 warmup", da3.warmup_compile(), flush=True)

    results, frames_by_variant = {}, {}
    base_points = None
    need_base = (not want or "base" in want or any(
        v[0] in want for v in RENDER_VARIANTS))
    for name, tone, correction, offsets in COLLECT_VARIANTS:
        if want and name not in want and not (
                name == "base" and need_base):
            continue
        da3.night_tone = tone
        da3.depth_correction = correction
        t0 = time.time()
        key_points, collect_ms = collect_key_points(
            da3, args.data_root, run, indices, offsets)
        imgs, coverages, render_ms, f1s = render_sequence(
            key_points, indices, gts, metas)
        key_ms = [c + r for c, r in zip(collect_ms, render_ms)]
        entry = sequence_metrics(imgs, gts, coverages, key_ms)
        entry.update({
            "kind": "collect", "tone": tone,
            "depth_correction": correction,
            "offsets": list(offsets),
            "edge_f1_key_mean": round(float(np.mean(f1s)), 4),
            "collect_median_ms": round(
                statistics.median(collect_ms), 1),
            "render_median_ms": round(
                statistics.median(render_ms), 1),
            "elapsed_s": round(time.time() - t0, 1)})
        results[name] = entry
        frames_by_variant[name] = imgs
        if name == "base":
            base_points = key_points
        print(name, entry["ssim_mean"], entry["coverage_mean"],
              entry["keyframe_median_ms"], "ms", flush=True)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    if base_points is not None:
        for name, ego, splat_mode, hole_fill, post in \
                RENDER_VARIANTS:
            if want and name not in want:
                continue
            t0 = time.time()
            imgs, coverages, render_ms, f1s = render_sequence(
                base_points, indices, gts, metas, ego=ego,
                splat_mode=splat_mode, hole_fill=hole_fill,
                post=post)
            entry = sequence_metrics(imgs, gts, coverages,
                                     render_ms)
            entry.update({
                "kind": "render_only", "ego_brightness": ego,
                "splat_mode": splat_mode, "hole_fill": hole_fill,
                "post": post,
                "edge_f1_key_mean": round(float(np.mean(f1s)), 4),
                "render_median_ms": round(
                    statistics.median(render_ms), 1),
                "elapsed_s": round(time.time() - t0, 1)})
            results[name] = entry
            frames_by_variant[name] = imgs
            print(name, entry["ssim_mean"],
                  entry["coverage_mean"], flush=True)
            with open(os.path.join(args.out, "metrics.json"),
                      "w") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    ranked = sorted(results, key=lambda n: -results[n]["ssim_mean"])
    summary = {
        "segment": args.segment, "frames": len(indices),
        "base_ssim": results.get("base", {}).get("ssim_mean"),
        "ranked": [{"variant": n,
                    "ssim_mean": results[n]["ssim_mean"],
                    "ssim_min": results[n]["ssim_min"],
                    "coverage_mean": results[n]["coverage_mean"],
                    "edge_f1_key_mean":
                        results[n]["edge_f1_key_mean"],
                    "brightness_mean":
                        results[n]["brightness_mean"],
                    "gt_brightness_mean":
                        results[n]["gt_brightness_mean"],
                    "excess_flicker_mean":
                        results[n]["excess_flicker_mean"],
                    "keyframe_median_ms":
                        results[n]["keyframe_median_ms"]}
                   for n in ranked],
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 2 ** 20),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)

    # 콘택트 시트: 변형별 GT|결과 대표 프레임(표시 25번째).
    rep = min(24, len(indices) - 1)
    W, H = 384, 216
    sheet = Image.new("RGB", (W * 2, (H + 22) * len(ranked)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, name in enumerate(ranked):
        y = r * (H + 22)
        e = results[name]
        draw.text((6, y + 5),
                  f"{name} SSIM {e['ssim_mean']} "
                  f"F1 {e['edge_f1_key_mean']} "
                  f"cov {e['coverage_mean']} "
                  f"bright {e['brightness_mean']}/"
                  f"{e['gt_brightness_mean']}",
                  fill=(255, 255, 255))
        sheet.paste(Image.fromarray(gts[rep]).resize((W, H)),
                    (0, y + 22))
        sheet.paste(Image.fromarray(
            frames_by_variant[name][rep]).resize((W, H)),
            (W, y + 22))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
               quality=88)

    # 영상: 기준선 + 최고 변형 GT|결과 2분할.
    for name in dict.fromkeys(["base", ranked[0]]):
        if name not in frames_by_variant:
            continue
        seg_dir = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg_dir, exist_ok=True)
        for n, (gt, img) in enumerate(
                zip(gts, frames_by_variant[name])):
            frame = label_frame(gt, img,
                                f"{run} {name} frame "
                                f"{indices[n]}",
                                smoothing="slerp2_ema05")
            Image.fromarray(frame).save(os.path.join(
                seg_dir, f"frame_{n:04d}.png"))
        video = os.path.join(
            args.out, f"{run}_{name}_gt_vs_geo.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10",
             "-i", os.path.join(seg_dir, "frame_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18", video], check=True,
            capture_output=True)
        print("video", video, flush=True)


if __name__ == "__main__":
    main()
