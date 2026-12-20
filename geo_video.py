#!/usr/bin/env python3
"""기하 재투영 연속 프레임 영상 (2026-12-19, Lee 결정: 영상 단계).

무시맨틱 + DA3(Depth Anything 3, 깊이 추정 모델) + soft r2 +
추출 Model3 기본 ego 파이프라인을 연속 프레임에 적용해 GT(정답
화면)와 나란히 영상으로 만들고, 시간 일관성(깜빡임)을 잰다.

구성: 어안 4대, 프레임마다 현재 + 과거 4장(0/-2/-4/-6/-8,
시뮬레이션 0.05초 간격이라 과거 0.4초까지, short 기본값
2026-12-20 Lee 결정) 시간 누적.
출력 프레임 간격 stride 2 = 시뮬레이션 0.1초.

시간 평활 기본값은 ema05(현재 50% + 이전 출력 50%,
2026-12-19 Lee 결정)다. 렌더 직후 프레임마다 적용하고 구간마다
기억을 초기화한다. --smooth base로 끄거나 gated96 등으로 바꿀 수
있고, VIDEO_SMOOTHING 환경변수도 같은 역할을 한다. 지표와 영상은
평활 적용 후 화면 기준이다.

깜빡임 지표 (연속 출력 프레임 쌍마다):
- temporal_mad: 프레임 간 평균 절대 픽셀 차이 (0~255). GT와 렌더
  각각 계산. 렌더가 GT보다 크면 장면 변화 이상으로 흔들린다는 뜻.
- excess_flicker: |(렌더 변화) - (GT 변화)|의 픽셀 평균. 장면이
  실제로 변한 만큼을 빼고 남은, 렌더만의 흔들림.
- 프레임별 SSIM(이미지 유사도, 높을수록 좋음) 평균/최저.
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_da3 import DEFAULT_PROCESS_RES, image_metrics
from geo_flicker import (DEFAULT_TEMPORAL_SMOOTHING,
                         STREAMING_SMOOTHING_CHOICES,
                         TemporalSmoother, smoothing_choice)
from geo_ego import ego_renderer_status
from geo_inpaint import DEFAULT_HOLE_FILL
from geo_night_tone import DEFAULT_NIGHT_TONE
from geo_nosem import (DEFAULT_ACCUMULATION,
                       DEFAULT_TEMPORAL_OFFSETS, Da3DepthMode,
                       collect_variant, render)

W, H = 768, 432


def temporal_metrics(prev_render, render_img, prev_gt, gt_img):
    """연속 프레임 쌍의 시간 변화 지표."""
    d_render = (render_img.astype(np.float64)
                - prev_render.astype(np.float64))
    d_gt = gt_img.astype(np.float64) - prev_gt.astype(np.float64)
    return {
        "render_mad": float(np.abs(d_render).mean()),
        "gt_mad": float(np.abs(d_gt).mean()),
        "excess_flicker": float(np.abs(d_render - d_gt).mean()),
    }


def label_frame(gt_img, render_img, text,
                smoothing=DEFAULT_TEMPORAL_SMOOTHING):
    """GT | 렌더 나란히 + 상단 라벨 띠."""
    canvas = Image.new("RGB", (W * 2, H + 28), (20, 20, 20))
    canvas.paste(Image.fromarray(gt_img), (0, 28))
    canvas.paste(Image.fromarray(render_img), (W, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), f"GT (ground truth)   {text}",
              fill=(255, 255, 255))
    draw.text((W + 8, 7),
              f"geometry reprojection (no semantic, {smoothing})",
              fill=(255, 255, 255))
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--segments", default="town15_clear:250:348:2;"
                    "town10_rain:380:438:2",
                    help="run:start:end:stride ; 구분")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--night", action="store_true",
                    help="야간 기본 톤 매핑(감마0.45+0.60배) 적용")
    ap.add_argument("--smooth", default=None,
                    choices=STREAMING_SMOOTHING_CHOICES,
                    help="시간 평활 (기본 ema05, VIDEO_SMOOTHING으로도 지정)")
    args = ap.parse_args()
    smoothing = smoothing_choice(args.smooth)
    os.makedirs(args.out, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    da3 = Da3DepthMode(args.model, "geo", night=args.night)
    da3_by_anchor = {"geo": da3, "sem": da3}
    print("DA3 loaded", round(time.time() - t_start, 1), "s",
          flush=True)

    segments = []
    for part in args.segments.split(";"):
        run, start, end, stride = part.split(":")
        segments.append((run, int(start), int(end), int(stride)))

    summary = {"segments": {}, "fps": args.fps,
               "temporal_smoothing": smoothing,
               "temporal_accumulation": DEFAULT_ACCUMULATION,
               "temporal_offsets": list(DEFAULT_TEMPORAL_OFFSETS),
               "da3_process_res": DEFAULT_PROCESS_RES,
               "hole_fill": DEFAULT_HOLE_FILL,
               "night": args.night,
               "night_tone": da3.night_tone,
               "default_night_tone": DEFAULT_NIGHT_TONE}
    for run, start, end, stride in segments:
        seg_dir = os.path.join(args.out, run)
        os.makedirs(seg_dir, exist_ok=True)
        indices = list(range(start, end + 1, stride))
        rows, prev = [], None
        smoother = TemporalSmoother(smoothing)
        t_seg = time.time()
        for n, index in enumerate(indices):
            t0 = time.time()
            points, colors, gt_img, used, extra = collect_variant(
                args.data_root, run, index, da3_by_anchor, "geo_both")
            raw_img, cov = render(points, colors,
                                  modes=("soft_r2",))["soft_r2"]
            img = smoother(raw_img)
            m = image_metrics(img, gt_img, img)
            row = {"index": index, "ssim": m["ssim_gt"],
                   "coverage": round(cov, 4),
                   "elapsed_s": round(time.time() - t0, 2)}
            if prev is not None:
                row.update({k: round(v, 3) for k, v in
                            temporal_metrics(prev[0], img,
                                             prev[1], gt_img).items()})
            prev = (img, gt_img)
            rows.append(row)
            frame = label_frame(gt_img, img,
                                f"{run} frame {index}",
                                smoothing=smoothing)
            Image.fromarray(frame).save(
                os.path.join(seg_dir, f"frame_{n:04d}.png"))
            print(run, index, "ssim", m["ssim_gt"],
                  row.get("excess_flicker", "-"),
                  f"{n + 1}/{len(indices)}", flush=True)
        video = os.path.join(args.out, f"{run}_gt_vs_geo.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(args.fps),
             "-i", os.path.join(seg_dir, "frame_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18", video],
            check=True, capture_output=True)
        temp = [r for r in rows if "excess_flicker" in r]
        seg = {
            "frames": len(rows), "indices": [indices[0], indices[-1]],
            "stride": stride,
            "sim_seconds": round((indices[-1] - indices[0]) * 0.05, 2),
            "ssim_mean": round(float(np.mean(
                [r["ssim"] for r in rows])), 4),
            "ssim_min": round(float(np.min(
                [r["ssim"] for r in rows])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in rows])), 4),
            "render_mad_mean": round(float(np.mean(
                [r["render_mad"] for r in temp])), 3),
            "gt_mad_mean": round(float(np.mean(
                [r["gt_mad"] for r in temp])), 3),
            "excess_flicker_mean": round(float(np.mean(
                [r["excess_flicker"] for r in temp])), 3),
            "excess_flicker_max": round(float(np.max(
                [r["excess_flicker"] for r in temp])), 3),
            "elapsed_s": round(time.time() - t_seg, 1),
            "temporal_smoothing": smoothing,
            "video": os.path.basename(video),
            "rows": rows,
        }
        seg["mad_ratio"] = round(
            seg["render_mad_mean"] / max(seg["gt_mad_mean"], 1e-9), 3)
        summary["segments"][run] = seg
        print(run, "done", seg["ssim_mean"], seg["mad_ratio"],
              seg["excess_flicker_mean"], flush=True)

    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 2 ** 20)
    summary["ego_renderer"] = ego_renderer_status()
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "segments"}, ensure_ascii=False))
    for run, seg in summary["segments"].items():
        print(run, {k: v for k, v in seg.items() if k != "rows"})


if __name__ == "__main__":
    main()
