#!/usr/bin/env python3
"""다른 맵·날씨·야간 전이 검증 요약 (2026-12-21, Lee 지시).

geo_video.py가 조건별로 남긴 metrics.json들을 모아 한 표로
만든다. 조건마다 같은 길이 구간(표시 50프레임, 키프레임
25장, stride 2)을 현재 기본 경로(scale30_tol15 렌더 +
views4_down 깊이 + cross_mean 교차 평균 보정)로 렌더한
결과다. 야간만 야간 기본 톤 매핑과 ego 야간 밝기를 켠다.
"""

import argparse
import json
import statistics

# (run, 표시 이름, 맵, 날씨, 구간)
CONDITIONS = [
    ("town15_clear", "Town15 맑음(기준)", "Town15", "ClearNoon",
     "250:348:2"),
    ("town12_clear", "Town12 맑음", "Town12", "ClearNoon",
     "380:478:2"),
    ("town12_cloudy", "Town12 흐림", "Town12", "CloudyNoon",
     "140:238:2"),
    ("town10_clear", "Town10 맑음", "Town10HD_Opt", "ClearNoon",
     "20:118:2"),
    ("town10_sunset", "Town10 노을", "Town10HD_Opt",
     "CloudySunset", "560:658:2"),
    ("town10_rain", "Town10 비", "Town10HD_Opt", "MidRainyNoon",
     "380:478:2"),
    ("town10_day", "Town10 주간(야간 대조)", "Town10HD_Opt",
     "ClearNoon", "20:118:2"),
    ("town10_night_nopost", "Town10 야간", "Town10HD_Opt",
     "ClearNight", "20:118:2"),
]


def keyframe_elapsed_median_ms(seg):
    vals = [r["elapsed_s"] for r in seg["rows"] if r["keyframe"]]
    return round(statistics.median(vals) * 1000, 1) if vals else None


def summarize(metrics_by_run):
    rows = []
    for run, label, map_name, weather, window in CONDITIONS:
        seg = metrics_by_run[run]["segments"][run]
        rows.append({
            "run": run, "label": label, "map": map_name,
            "weather": weather, "window": window,
            "frames": seg["frames"],
            "keyframes": seg["keyframes_rendered"],
            "ssim_mean": seg["ssim_mean"],
            "ssim_min": seg["ssim_min"],
            "coverage_mean": seg["coverage_mean"],
            "mad_ratio": seg["mad_ratio"],
            "excess_flicker_mean": seg["excess_flicker_mean"],
            "keyframe_elapsed_median_ms":
                keyframe_elapsed_median_ms(seg),
            "elapsed_s": seg["elapsed_s"],
            "video": seg["video"],
        })
    day = [r for r in rows if "night" not in r["run"]]
    return {
        "conditions": rows,
        "day_ssim_min": min(r["ssim_mean"] for r in day),
        "day_ssim_max": max(r["ssim_mean"] for r in day),
        "night_ssim": rows[-1]["ssim_mean"],
        "night_day_control_ssim": rows[-2]["ssim_mean"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", required=True,
                    help="geo_video metrics.json 경로들")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    by_run = {}
    for path in args.metrics:
        with open(path) as f:
            data = json.load(f)
        for run in data["segments"]:
            by_run[run] = data
    summary = summarize(by_run)
    with open(args.out, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    for r in summary["conditions"]:
        print(r["label"], r["ssim_mean"], r["coverage_mean"],
              r["keyframe_elapsed_median_ms"], "ms")


if __name__ == "__main__":
    main()
