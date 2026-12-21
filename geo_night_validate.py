#!/usr/bin/env python3
"""비+야간·고속 야간 검증 (2026-12-21, 원 계획 다음 단계).

야간 전용 기본(감마0.25+밝기0.40배 톤 + 과거 누적 0.8초 +
ego 밝기 0.5배, 로그 100)이 아직 검증 안 된 조건에서도
버티는지 본다.

조건:
- rain_night: 비+야간 (MidRainyNight, 어안 후처리 끔)
- rain_day: 비 주간 대조 (MidRainyNoon, 주간 기본)
- clear_night: 기존 맑은 야간 대조 (town10_night_nopost)
- highspeed_night: 고속 야간 (Town12 ClearNight, 목표
  80km/h, 어안 후처리 끔)

야간 조건은 누적 0.8초(기본)와 0.4초(주간 구간)를 같이
돌려, 긴 누적이 고속·비에서 잔상 비용을 만드는지 분리한다.
지표: 표시 프레임 SSIM(정답 화면과의 유사도) 평균/최저,
커버리지(관측으로 채워진 비율), 엣지 F1(윤곽선 일치도),
초과 깜빡임, 키프레임 중앙값 ms(오프라인, PNG 디코딩 포함),
구간 평균 속도.
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np
from PIL import Image

from geo_flicker import label_frame
from geo_night_gap import collect_key_points, render_sequence, \
    sequence_metrics
from geo_night_tone import DEFAULT_NIGHT_TONE
from geo_nosem import (DEFAULT_NIGHT_TEMPORAL_OFFSETS,
                       DEFAULT_TEMPORAL_OFFSETS, Da3DepthMode,
                       warmup_splat_kernel)
from geo_video import _load_gt, _load_meta

# 조건 이름: (데이터 루트 상대 run, 야간 여부, 구간)
CONDITIONS = {
    "rain_night": ("night-validate-data/rain_night_nopost",
                   True, "20:118:2"),
    "rain_day": ("night-validate-data/rain_day",
                 False, "20:118:2"),
    "clear_night": ("geo-night-ped-data/town10_night_nopost",
                    True, "20:118:2"),
    "highspeed_night": (
        "night-validate-data/highspeed_night_nopost",
        True, "50:148:2"),
}


def segment_speed_kmh(data_root, run, indices):
    speeds = []
    for i in indices:
        v = _load_meta(data_root, run, i)["ego_velocity"]
        speeds.append(3.6 * float(np.linalg.norm(
            [v["x"], v["y"], v["z"]])))
    return round(float(np.mean(speeds)), 1), round(
        float(np.max(speeds)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--conditions", default=None,
                    help="쉼표 구분. 생략하면 전체")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    want = (args.conditions.split(",") if args.conditions
            else list(CONDITIONS))

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    print("splat warmup", warmup_splat_kernel(), flush=True)
    da3 = Da3DepthMode(args.model, "geo", night=True)
    print("da3 warmup", da3.warmup_compile(), flush=True)

    results, frames = {}, {}
    for cond in want:
        run, night, segment = CONDITIONS[cond]
        start, end, stride = (int(v) for v in segment.split(":"))
        indices = list(range(start, end + 1, stride))
        gts = [_load_gt(args.data_root, run, i) for i in indices]
        metas = [_load_meta(args.data_root, run, i)
                 for i in indices]
        avg_kmh, max_kmh = segment_speed_kmh(
            args.data_root, run, indices)
        variants = [("default",
                     DEFAULT_NIGHT_TEMPORAL_OFFSETS if night
                     else DEFAULT_TEMPORAL_OFFSETS)]
        if night:
            variants.append(("night_short04",
                             DEFAULT_TEMPORAL_OFFSETS))
        for vname, offsets in variants:
            da3.night = night
            da3.night_tone = (DEFAULT_NIGHT_TONE if night
                              else "identity")
            t0 = time.time()
            key_points, collect_ms = collect_key_points(
                da3, args.data_root, run, indices, offsets)
            imgs, coverages, render_ms, f1s = render_sequence(
                key_points, indices, gts, metas,
                ego=0.5 if night else 1.0)
            key_ms = [c + r for c, r in zip(collect_ms,
                                            render_ms)]
            entry = sequence_metrics(imgs, gts, coverages,
                                     key_ms)
            entry.pop("rows", None)
            entry.update({
                "condition": cond, "run": run, "night": night,
                "segment": segment, "offsets": list(offsets),
                "accumulation_s": round(
                    -min(offsets) * 0.05, 2),
                "edge_f1_key_mean": round(
                    float(np.mean(f1s)), 4),
                "collect_median_ms": round(
                    statistics.median(collect_ms), 1),
                "render_median_ms": round(
                    statistics.median(render_ms), 1),
                "avg_speed_kmh": avg_kmh,
                "max_speed_kmh": max_kmh,
                "elapsed_s": round(time.time() - t0, 1)})
            key = f"{cond}:{vname}"
            results[key] = entry
            frames[key] = (imgs, gts, indices)
            print(key, entry["ssim_mean"],
                  entry["coverage_mean"],
                  entry["edge_f1_key_mean"],
                  entry["excess_flicker_mean"],
                  entry["keyframe_median_ms"], "ms",
                  avg_kmh, "km/h", flush=True)
            with open(os.path.join(args.out, "metrics.json"),
                      "w") as f:
                json.dump(results, f, ensure_ascii=False,
                          indent=2)

    rows = []
    for key, (imgs, gts, indices) in frames.items():
        mid = len(indices) // 2
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"{key} SSIM {results[key]['ssim_mean']}",
            smoothing="slerp2_ema05"))
        seg_dir = os.path.join(
            args.out, "frames_" + key.replace(":", "_"))
        os.makedirs(seg_dir, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"{key} frame {indices[n]}",
                smoothing="slerp2_ema05")).save(
                os.path.join(seg_dir, f"frame_{n:04d}.png"))
        video = os.path.join(
            args.out, key.replace(":", "_") + "_gt_vs_geo.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10",
             "-i", os.path.join(seg_dir, "frame_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18", video],
            check=True, capture_output=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    summary = {
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 2 ** 20),
        "results": {k: {kk: v[kk] for kk in (
            "ssim_mean", "ssim_min", "coverage_mean",
            "edge_f1_key_mean", "excess_flicker_mean",
            "keyframe_median_ms", "accumulation_s",
            "avg_speed_kmh", "max_speed_kmh",
            "brightness_mean", "gt_brightness_mean")}
            for k, v in results.items()},
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
