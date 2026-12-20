#!/usr/bin/env python3
"""고속·급회전 구간 시간 평활 잔상 검증 (2026-12-19, Lee 결정).

저속 구간(최대 약 30km/h)에서는 ema05(현재 50% + 이전 출력 50%)가
기본값으로 확정됐지만, 고속·급회전에서 이전 화면이 끌려오는 잔상이
생기는지는 미검증이었다. 여기서는 고속 수집 구간을 같은 파이프라인
(무시맨틱 기하 재투영 + DA3(Depth Anything 3, 깊이 추정 모델) +
soft r2 스플랫 + 추출 Model3 로컬 기본 ego)으로 한 번 렌더하고,
평활 없음(base) / ema05 / gated96(변화 큰 픽셀은 현재를 믿는 모션
게이트 평활)을 같은 구간·같은 배경에서 비교한다.

지표:
- SSIM(이미지 유사도, 높을수록 좋음) 평균/최저.
- 변화 비율 = 렌더 프레임 간 변화 / GT(정답 화면) 프레임 간 변화.
  1보다 많이 작으면 실제 장면 변화까지 눌린 것(잔상·지연 신호).
- 초과 깜빡임 |(렌더 변화)-(GT 변화)| 픽셀 평균.
- 지연 검사: 렌더와 과거 GT(t-1, t-2) SSIM이 현재 GT보다 높으면
  화면이 그만큼 뒤처진 것.
- 움직임 영역 오차: GT가 크게 변한 픽셀(|GT 변화|>30)에서
  |렌더-GT| 평균. 잔상은 이 영역에서 먼저 드러난다.
- 선명도 비율: 그래디언트 크기 평균, GT=1.
- 구간 속도(km/h)·요레이트(deg/s)는 meta.json ego 속도/자세에서.

영상은 GT|결과 2분할(ema05, gated96 각각, base도 참고용).
"""

import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_flicker import VARIANTS, sequence_metrics, ssim
from geo_flicker import label_frame

W, H = 768, 432
VARIANT_NAMES = ("base", "ema05", "gated96")


def speed_kmh(meta):
    v = meta["ego_velocity"]
    return math.sqrt(v["x"] ** 2 + v["y"] ** 2 + v["z"] ** 2) * 3.6


def yaw_rate_deg_s(prev_meta, meta, dt=0.05):
    d = (meta["ego_rotation"]["yaw"] - prev_meta["ego_rotation"]["yaw"]
         + 180.0) % 360.0 - 180.0
    return abs(d) / dt


def moving_region_mae(render, gt, prev_gt, thresh=30.0):
    """GT가 크게 변한 픽셀에서만 |렌더-GT| 평균 (잔상 민감 지표)."""
    d_gt = np.abs(gt.astype(np.float64)
                  - prev_gt.astype(np.float64)).mean(axis=-1)
    mask = d_gt > thresh
    if not mask.any():
        return float("nan"), 0.0
    err = np.abs(render.astype(np.float64)
                 - gt.astype(np.float64)).mean(axis=-1)
    return float(err[mask].mean()), float(mask.mean())


def sharpness(img):
    g = img.astype(np.float64).mean(axis=-1)
    return float(np.abs(np.diff(g, axis=1)).mean()
                 + np.abs(np.diff(g, axis=0)).mean())


def variant_metrics(renders, gts):
    m = sequence_metrics(renders, gts)
    lag1 = [ssim(renders[i], gts[i - 1]) for i in range(1, len(gts))]
    lag2 = [ssim(renders[i], gts[i - 2]) for i in range(2, len(gts))]
    cur = [ssim(r, g) for r, g in zip(renders, gts)]
    move_mae, move_frac = [], []
    for i in range(1, len(gts)):
        mae, frac = moving_region_mae(renders[i], gts[i], gts[i - 1])
        if mae == mae:  # NaN 제외
            move_mae.append(mae)
            move_frac.append(frac)
    m.update({
        "ssim_vs_gt_lag1": round(float(np.mean(lag1)), 4),
        "ssim_vs_gt_lag2": round(float(np.mean(lag2)), 4),
        "ssim_current_same_frames": round(
            float(np.mean(cur[1:])), 4),
        "moving_region_mae": round(float(np.mean(move_mae)), 3),
        "moving_pixel_frac": round(float(np.mean(move_frac)), 4),
        "sharpness_ratio": round(
            float(np.mean([sharpness(r) for r in renders])
                  / np.mean([sharpness(g) for g in gts])), 3),
    })
    return m


def load_meta(data_root, run, index):
    path = os.path.join(data_root, run, f"frame_{index:06d}",
                        "meta.json")
    with open(path) as f:
        return json.load(f)


def contact_sheet(segments_out, path):
    """구간별 대표 프레임: GT | base | ema05 | gated96 + 라벨."""
    cols = ("gt",) + VARIANT_NAMES
    tw, th, label_h = 384, 216, 22
    rows = []
    for seg in segments_out:
        picks = seg["picks"]  # [(n, gt, {variant: img}, text)]
        for n, gt, imgs, text in picks:
            rows.append((seg["run"], n, gt, imgs, text))
    canvas = Image.new("RGB", (tw * len(cols),
                               (th + label_h) * len(rows)),
                       (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for r, (run, n, gt, imgs, text) in enumerate(rows):
        y = r * (th + label_h)
        draw.text((6, y + 5), f"{run} out#{n} {text}",
                  fill=(255, 255, 0))
        panels = {"gt": gt, **imgs}
        for c, name in enumerate(cols):
            img = Image.fromarray(panels[name]).resize((tw, th))
            canvas.paste(img, (c * tw, y + label_h))
            draw.text((c * tw + 6, y + label_h + 4), name,
                      fill=(255, 255, 0))
    canvas.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--segments", required=True,
                    help="run:start:end:stride ; 구분")
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from geo_ego import ego_renderer_status
    from geo_nosem import Da3DepthMode, collect_variant, render
    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    da3 = Da3DepthMode(args.model, "geo")
    da3_by_anchor = {"geo": da3, "sem": da3}
    print("DA3 loaded", round(time.time() - t_start, 1), "s",
          flush=True)

    summary = {"segments": {}, "fps": args.fps,
               "variants": list(VARIANT_NAMES)}
    sheet_segments = []
    for part in args.segments.split(";"):
        run, start, end, stride = part.split(":")
        start, end, stride = int(start), int(end), int(stride)
        indices = list(range(start, end + 1, stride))
        gts, base_renders, speeds, yaw_rates, coverages = [], [], [], [], []
        t_seg = time.time()
        for n, index in enumerate(indices):
            points, colors, gt_img, used, extra = collect_variant(
                args.data_root, run, index, da3_by_anchor, "geo_both")
            img, cov = render(points, colors,
                              modes=("soft_r2",))["soft_r2"]
            meta = load_meta(args.data_root, run, index)
            prev_meta = load_meta(args.data_root, run,
                                  max(index - stride, 0))
            gts.append(gt_img)
            base_renders.append(img)
            speeds.append(speed_kmh(meta))
            yaw_rates.append(yaw_rate_deg_s(
                prev_meta, meta, dt=0.05 * stride))
            coverages.append(cov)
            print(run, index, f"{speeds[-1]:.0f}km/h",
                  f"yaw{yaw_rates[-1]:.0f}d/s",
                  f"{n + 1}/{len(indices)}", flush=True)

        outputs = {name: VARIANTS[name](base_renders)
                   for name in VARIANT_NAMES}
        seg = {
            "frames": len(indices),
            "indices": [indices[0], indices[-1]],
            "stride": stride,
            "sim_seconds": round((indices[-1] - indices[0]) * 0.05, 2),
            "speed_kmh_mean": round(float(np.mean(speeds)), 1),
            "speed_kmh_max": round(float(np.max(speeds)), 1),
            "speed_kmh_min": round(float(np.min(speeds)), 1),
            "yaw_rate_deg_s_mean": round(float(np.mean(yaw_rates)), 1),
            "yaw_rate_deg_s_max": round(float(np.max(yaw_rates)), 1),
            "coverage_mean": round(float(np.mean(coverages)), 4),
            "variants": {name: variant_metrics(outputs[name], gts)
                         for name in VARIANT_NAMES},
            "elapsed_s": round(time.time() - t_seg, 1),
        }
        summary["segments"][run] = seg
        print(run, json.dumps(seg["variants"], ensure_ascii=False),
              flush=True)

        # GT|결과 2분할 영상 (ema05, gated96, 참고 base)
        for name in VARIANT_NAMES:
            vdir = os.path.join(args.out, f"{run}_{name}")
            os.makedirs(vdir, exist_ok=True)
            for n in range(len(indices)):
                frame = label_frame(
                    gts[n], outputs[name][n],
                    f"{run} frame {indices[n]} "
                    f"{speeds[n]:.0f}km/h yaw{yaw_rates[n]:.0f}d/s",
                    smoothing=name)
                Image.fromarray(frame).save(
                    os.path.join(vdir, f"frame_{n:04d}.png"))
            video = os.path.join(args.out, f"{run}_gt_{name}.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", str(args.fps),
                 "-i", os.path.join(vdir, "frame_%04d.png"),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "18", video],
                check=True, capture_output=True)
            print(run, name, "video", video, flush=True)

        pick_ns = sorted({len(indices) // 4, len(indices) // 2,
                          3 * len(indices) // 4})
        sheet_segments.append({
            "run": run,
            "picks": [(n, gts[n],
                       {name: outputs[name][n]
                        for name in VARIANT_NAMES},
                       f"frame{indices[n]} {speeds[n]:.0f}km/h "
                       f"yaw{yaw_rates[n]:.0f}d/s")
                      for n in pick_ns],
        })

    contact_sheet(sheet_segments,
                  os.path.join(args.out, "contact_sheet.jpg"))
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 2 ** 20)
    summary["ego_renderer"] = ego_renderer_status()
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
