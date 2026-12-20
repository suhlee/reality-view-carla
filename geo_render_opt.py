#!/usr/bin/env python3
"""구성 나머지·렌더 최적화 실험 (2026-12-20, Lee 결정).

어안 본선 현재 기본(batch_base336+gpu_area+gpu 깊이 합성)에서
남은 병목은 렌더 키프레임당 스플랫 약 188ms·ego 약 176ms와
구성 나머지 고유 프레임당 약 86ms다. 같은 7쌍 점구름에서
렌더 방식만 바꾼 변형 4종을 비교한다.

- base: 현행 기본 재현. 소프트 스플랫(torch 기여 펼침) +
  추출 ego CPU float64 슈퍼샘플 합성.
- ego_gpu: ego 래스터(고정 시점이라 캐시됨) 합성만 GPU
  float32로 수행. 배경 가림 판정·다운샘플 수식은 동일.
- splat_gpu: 점 투영부터 GPU에서 하고, 기여를 한 번에
  펼치는 대신 오프셋 13x13을 돌며 반경 내림차순 prefix만
  누적한다. 가중치·깊이 허용오차 수식은 동일.
- both: ego_gpu + splat_gpu.

구성은 영상 구간(town15 맑음 키프레임 25장)에서 프레임별
점구름 캐시(과거 프레임 재사용)를 현행 재구성과 비교한다.
깊이 합성 캐시가 데워진 상태라 차이는 구성 단계만이다.

2026-12-20 both+구성 GPU 기본 확정으로 본체(splat_gpu_offset,
EgoGpu, PointCache, PointCacheGpu)는 geo_nosem.py로 옮겼고
여기서는 별칭으로 재사용한다. 이 실험의 warm 캐시 비교를
재현하려고 캐시는 prune_window=False로 만든다. 기본 경로는
누적 구간 밖 프레임을 폐기한다. 2026-12-20
preagg_mean_cap4 기본 확정 이후에도 이 실험의 both 변형은
기존 both_cap6 조건(cap=6, 사전 집계 없음)을 명시해 재현한다.
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_da3 import image_metrics
from geo_ego import draw_ego_default
from geo_fused_gpu import PAIRS, FusedDa3
from geo_inpaint import fill_holes
from geo_nosem import (EgoGpu, PointCache, PointCacheGpu,
                       collect_variant, splat_gpu_offset)
from geo_splat import H, W, splat_soft

VARIANTS = ("base", "ego_gpu", "splat_gpu", "both")


def render_variant(points, colors, variant, ego_gpu):
    """(filled, coverage, stage_ms dict)"""
    stages = {}
    t0 = time.perf_counter()
    if variant in ("splat_gpu", "both"):
        img, _hole, zbuf = splat_gpu_offset(
            points, colors, 2.0, cap=6, preagg=None)
    else:
        img, _hole, zbuf = splat_soft(points, colors, 2.0)
    stages["splat_ms"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    if variant in ("ego_gpu", "both"):
        img, zbuf = ego_gpu(img, zbuf)
    else:
        img, zbuf = draw_ego_default(img, zbuf)
    stages["ego_ms"] = (time.perf_counter() - t0) * 1000
    hole = ~np.isfinite(zbuf)
    t0 = time.perf_counter()
    filled = fill_holes(img, hole)
    stages["hole_ms"] = (time.perf_counter() - t0) * 1000
    return filled, float((~hole).mean()), stages


def median_stage(rows, key):
    return round(float(np.median([r[key] for r in rows])), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--weights-root", default=os.path.expanduser(
        "~/carla-work/da3-weights"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()

    da3 = FusedDa3(os.path.join(args.weights_root, "DA3-BASE"), "geo",
                   eval_gt=False, process_res=336, fused_mode="gpu")
    by_anchor = {"geo": da3, "sem": da3}
    # 워밍업: 모델·ego 래스터·커널
    _p, _c, _g, _u, _e = collect_variant(
        args.data_root, "town15_clear", 100, by_anchor, "geo_both")
    ego_gpu = EgoGpu()
    for variant in VARIANTS:
        render_variant(_p, _c, variant, ego_gpu)

    # 같은 7쌍 점구름 수집 (깊이 합성은 현재 기본 gpu)
    pairs = []
    for run, idx in PAIRS:
        points, colors, gt, used, _extra = collect_variant(
            args.data_root, run, idx, by_anchor, "geo_both")
        pairs.append({"id": f"{run}_{idx}", "points": points,
                      "colors": colors, "gt": gt,
                      "n_points": int(len(points))})
    print("pairs collected", [p["n_points"] for p in pairs], flush=True)

    results = {"variants": {}}
    imgs = {}
    base_imgs = {}
    for variant in VARIANTS:
        rows = []
        for rep in range(args.repeats):
            for pair in pairs:
                img, cov, stages = render_variant(
                    pair["points"], pair["colors"], variant, ego_gpu)
                row = {"id": pair["id"], "rep": rep,
                       "coverage": round(cov, 4), **{
                           k: round(v, 1) for k, v in stages.items()}}
                if rep == 0:
                    m = image_metrics(img, pair["gt"], img)
                    row["ssim"] = round(m["ssim_gt"], 4)
                    imgs[(variant, pair["id"])] = img
                    if variant == "base":
                        base_imgs[pair["id"]] = img
                    else:
                        diff = np.abs(
                            img.astype(int)
                            - base_imgs[pair["id"]].astype(int))
                        row["pixel_diff_mean"] = round(float(diff.mean()), 3)
                        row["pixel_diff_max"] = int(diff.max())
                rows.append(row)
        first = [r for r in rows if r["rep"] == 0]
        summary = {
            "ssim_mean": round(float(np.mean(
                [r["ssim"] for r in first])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in first])), 4),
            "splat_ms_median": median_stage(rows, "splat_ms"),
            "ego_ms_median": median_stage(rows, "ego_ms"),
            "hole_ms_median": median_stage(rows, "hole_ms"),
        }
        summary["render_ms_median"] = round(
            summary["splat_ms_median"] + summary["ego_ms_median"]
            + summary["hole_ms_median"], 1)
        if variant != "base":
            summary["pixel_diff_mean"] = round(float(np.mean(
                [r["pixel_diff_mean"] for r in first])), 3)
            summary["pixel_diff_max"] = int(max(
                r["pixel_diff_max"] for r in first))
        summary["rows"] = first
        results["variants"][variant] = summary
        print(variant, json.dumps(
            {k: v for k, v in summary.items() if k != "rows"}),
            flush=True)

    # 구성: 영상 구간 재구성 비교 (깊이 캐시 데운 상태)
    video_idx = list(range(250, 300, 2))
    for idx in video_idx:  # 깊이 캐시 워밍업 (측정 제외)
        collect_variant(args.data_root, "town15_clear", idx,
                        by_anchor, "geo_both", load_gt=False)
    t0 = time.perf_counter()
    for idx in video_idx:
        collect_variant(args.data_root, "town15_clear", idx,
                        by_anchor, "geo_both", load_gt=False)
    base_collect_s = time.perf_counter() - t0
    cache = PointCache(da3, prune_window=False)
    t0 = time.perf_counter()
    cached_pairs = [cache.collect(args.data_root, "town15_clear", idx)
                    for idx in video_idx]
    cache_cold_s = time.perf_counter() - t0
    cold_timers = dict(cache.timers)
    cache.timers = {k: 0.0 for k in cache.timers}
    t0 = time.perf_counter()
    for idx in video_idx:
        cache.collect(args.data_root, "town15_clear", idx)
    cache_warm_s = time.perf_counter() - t0
    results["compose"] = {
        "keyframes": len(video_idx),
        "base_recollect_s": round(base_collect_s, 3),
        "base_per_keyframe_ms": round(
            base_collect_s / len(video_idx) * 1000, 1),
        "point_cache_cold_s": round(cache_cold_s, 3),
        "point_cache_cold_per_keyframe_ms": round(
            cache_cold_s / len(video_idx) * 1000, 1),
        "point_cache_warm_s": round(cache_warm_s, 3),
        "point_cache_warm_per_keyframe_ms": round(
            cache_warm_s / len(video_idx) * 1000, 1),
        "cache_misses": cache.misses,
        "cold_timers_s": {k: round(v, 3)
                          for k, v in cold_timers.items()},
        "warm_timers_s": {k: round(v, 3)
                          for k, v in cache.timers.items()},
        "cache_frames": len(cache.cache),
        "cache_mb": round(sum(
            p.nbytes + c.nbytes for p, c in cache.cache.values())
            / 1024 ** 2, 1),
    }
    print("compose", json.dumps(results["compose"]), flush=True)

    # GPU 구성: 점구름 캐시+자세 변환·동적 제외 GPU, 렌더 직결
    gpu_cache = PointCacheGpu(da3, prune_window=False)
    t0 = time.perf_counter()
    gpu_pairs = [gpu_cache.collect_gpu(args.data_root, "town15_clear",
                                       idx) for idx in video_idx]
    gpu_cold_s = time.perf_counter() - t0
    gpu_cold_timers = dict(gpu_cache.timers)
    gpu_cache.timers = {k: 0.0 for k in gpu_cache.timers}
    t0 = time.perf_counter()
    for idx in video_idx:
        gpu_cache.collect_gpu(args.data_root, "town15_clear", idx)
    gpu_warm_s = time.perf_counter() - t0
    # GPU 구성 점 수·렌더 품질이 CPU 구성과 같은지 확인
    gpu_counts = [int(len(p)) for p, _c in gpu_pairs]
    cpu_counts = [int(len(p)) for p, _c in cached_pairs]
    results["compose_gpu"] = {
        "keyframes": len(video_idx),
        "cold_s": round(gpu_cold_s, 3),
        "cold_per_keyframe_ms": round(
            gpu_cold_s / len(video_idx) * 1000, 1),
        "warm_s": round(gpu_warm_s, 3),
        "warm_per_keyframe_ms": round(
            gpu_warm_s / len(video_idx) * 1000, 1),
        "cold_timers_s": {k: round(v, 3)
                          for k, v in gpu_cold_timers.items()},
        "warm_timers_s": {k: round(v, 3)
                          for k, v in gpu_cache.timers.items()},
        "point_counts_match_cpu": gpu_counts == cpu_counts,
        "point_count_diff_max": int(max(
            abs(a - b) for a, b in zip(gpu_counts, cpu_counts))),
    }
    print("compose_gpu", json.dumps(results["compose_gpu"]), flush=True)
    # 영상은 GPU 구성+both 렌더로 만든다
    cached_pairs = gpu_pairs

    # 대표 이미지 GT|base|both, 영상 GT|both (ema05)
    sel = ["town15_clear_260", "town10_rain_320", "town12_clear_55"]
    gt_by_id = {p["id"]: p["gt"] for p in pairs}
    cw, ch = 512, 288
    sheet = Image.new("RGB", (cw * 3, (ch + 22) * len(sel)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, arr) in enumerate((
                ("GT", gt_by_id[pid]),
                ("base", imgs[("base", pid)]),
                ("both", imgs[("both", pid)]))):
            sheet.paste(Image.fromarray(arr).resize((cw, ch)),
                        (c * cw, r * (ch + 22) + 22))
            draw.text((c * cw + 6, r * (ch + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)

    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx, (points, colors) in zip(video_idx, cached_pairs):
        gt_dir = os.path.join(args.data_root, "town15_clear",
                              f"frame_{idx:06d}")
        gt = np.asarray(Image.open(os.path.join(gt_dir, "gt.png"))
                        .convert("RGB").resize((W, H), Image.LANCZOS))
        img, _cov, _stages = render_variant(points, colors, "both",
                                            ego_gpu)
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        ssims.append(image_metrics(img, gt, img)["ssim_gt"])
        frames.append(np.concatenate([gt, img], axis=1))
    elapsed = time.perf_counter() - t0
    import cv2
    h, w = frames[0].shape[:2]
    vpath = os.path.join(args.out, "town15_clear_gt_vs_both.mp4")
    writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    results["video"] = {
        "variant": "both+point_cache_gpu", "frames": len(frames),
        "ssim_mean_ema05": round(float(np.mean(ssims)), 4),
        "render_only_elapsed_s": round(elapsed, 1),
        "video": os.path.basename(vpath)}
    results["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps({"video": results["video"],
                      "peak_vram_mib": results["peak_vram_mib"]}),
          flush=True)


if __name__ == "__main__":
    main()
