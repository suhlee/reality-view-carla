#!/usr/bin/env python3
"""기하 재투영 연속 프레임 영상 (2026-12-19, Lee 결정: 영상 단계).

무시맨틱 + DA3(Depth Anything 3, 깊이 추정 모델) + soft r2 +
추출 Model3 기본 ego 파이프라인을 연속 프레임에 적용해 GT(정답
화면)와 나란히 영상으로 만들고, 시간 일관성(깜빡임)을 잰다.

구성: 어안 4대, 키프레임마다 시간 누적. 주간은 현재 +
과거 2장(0/-4/-8, 과거 0.4초까지 short), 야간은 현재 +
과거 4장(0/-4/-8/-12/-16, 과거 0.8초까지 long08)이며
누적 간격4가 기본이다(2026-12-21 Lee 결정).
출력 프레임 간격 stride 2 = 시뮬레이션 0.1초(표시 10fps).

표시 기본 경로는 slerp2+ema05다(2026-12-20 Lee 결정).
렌더는 표시 프레임의 절반(키프레임 2장 간격, 5Hz)만 하고,
중간 프레임은 키프레임 렌더를 깊이 버퍼로 3D 점으로 되돌려
다음 키프레임 쪽으로 SLERP(Spherical Linear Interpolation,
구면 선형 보간) 보간한 중간 자세 시점으로 전방 투영해
만든다. 표시 열 전체에는 ema05(현재 50% + 이전 출력 50%)
시간 평활을 얹는다. 다음 키프레임 자세가 필요하므로 표시가
키프레임 간격만큼 늦어진다: 표시 10fps 기준 0.2초 지연이
전제다. 근거는 SLERP 실험에서 렌더 절반으로 매 프레임
ema05와 동급(급회전 -0.001/-0.0004, 고속 +0.008)이었다.
--display-mode every_frame으로 매 프레임 렌더하는 기존 경로를
비교용으로 쓸 수 있고, 그때만 --smooth/VIDEO_SMOOTHING으로
평활을 바꿀 수 있다. 지표와 영상은 표시 열 기준이다.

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
from PIL import Image

from geo_da3 import DEFAULT_PROCESS_RES, image_metrics
from geo_flicker import (DEFAULT_TEMPORAL_SMOOTHING,
                         STREAMING_SMOOTHING_CHOICES,
                         TemporalSmoother, label_frame,
                         smoothing_choice)
from geo_ego import (DEFAULT_NIGHT_EGO_BRIGHTNESS,
                     ego_renderer_status)
from geo_inpaint import DEFAULT_HOLE_FILL
from geo_night_tone import DEFAULT_NIGHT_TONE
from geo_nosem import (CONSTRUCTION_MODE_CHOICES,
                       DEFAULT_ACCUMULATION,
                       DEFAULT_NIGHT_ACCUMULATION,
                       DEFAULT_NIGHT_TEMPORAL_OFFSETS,
                       DEFAULT_CONSTRUCTION_MODE, DEFAULT_DA3_BATCH,
                       DEFAULT_DA3_COLLECTION,
                       DEFAULT_DA3_COMPILE, DEFAULT_DA3_FUSED,
                       DEFAULT_DA3_FUSED_FAST, DEFAULT_DA3_OPT,
                       DEFAULT_DA3_PREPROCESS, DEFAULT_DA3_VIEW_MODE,
                       DEFAULT_DA3_VIEWS, DEFAULT_DEPTH_CORRECTION,
                       DEPTH_CORRECTION_CHOICES,
                       DEFAULT_RENDER_EXPR,
                       DEFAULT_RENDER_MODE,
                       DEFAULT_SPLAT_CAP, DEFAULT_SPLAT_FALLBACK,
                       DEFAULT_SPLAT_KERNEL, DEFAULT_SPLAT_MODE,
                       DEFAULT_SPLAT_DEPTH_TOL, DEFAULT_SPLAT_PREAGG,
                       DEFAULT_SPLAT_RADIUS_SCALE,
                       DEFAULT_TEMPORAL_OFFSETS,
                       RENDER_MODE_CHOICES, SPLAT_MODE_CHOICES,
                       Da3DepthMode, PointCacheGpu, accumulation_for,
                       collect_variant, render,
                       temporal_offsets_for, warmup_splat_kernel)
from geo_slerp import (DEFAULT_DISPLAY_MODE, DISPLAY_DELAY_S,
                       DISPLAY_MODE_CHOICES, KEYFRAME_STEP,
                       RENDER_FRACTION, display_mode_choice,
                       slerp2_ema05_sequence)

W, H = 768, 432

__all__ = ["label_frame", "temporal_metrics", "main"]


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


def _load_gt(data_root, run, index):
    path = os.path.join(data_root, run, f"frame_{index:06d}",
                        "gt.png")
    return np.asarray(Image.open(path).convert("RGB")
                      .resize((W, H), Image.LANCZOS))


def _load_meta(data_root, run, index):
    path = os.path.join(data_root, run, f"frame_{index:06d}",
                        "meta.json")
    with open(path) as f:
        return json.load(f)


def is_keyframe(n, total):
    """slerp2 기본 경로에서 실제로 렌더하는 표시 프레임인가."""
    return n % KEYFRAME_STEP == 0 or n == total - 1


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
                    help="야간 기본 조합(톤 감마0.25+0.40배, "
                         "시간 누적 0.8초)과 ego 야간 밝기 "
                         "0.5배 적용")
    ap.add_argument("--display-mode", default=None,
                    choices=DISPLAY_MODE_CHOICES,
                    help="표시 경로 (기본 slerp2_ema05: 렌더 절반+"
                         "SLERP 중간 프레임+ema05, 0.2초 지연 전제; "
                         "VIDEO_DISPLAY_MODE로도 지정)")
    ap.add_argument("--render-mode", default=DEFAULT_RENDER_MODE,
                    choices=RENDER_MODE_CHOICES,
                    help="렌더 경로 (기본 both: 스플랫 GPU+ego GPU; "
                         "base/ego_gpu/splat_gpu는 비교용)")
    ap.add_argument("--splat-mode", default=DEFAULT_SPLAT_MODE,
                    choices=SPLAT_MODE_CHOICES,
                    help="스플랫 경로 (기본 scale30_tol15: "
                         "반경 배율 3.0+깊이 허용오차 1.5m+"
                         "사전 집계+반경 상한 4+Triton 커널, "
                         "없으면 expand_group 폴백; "
                         "triton_fused/preagg_mean_cap4/"
                         "both_cap6은 기존 비교용)")
    ap.add_argument("--construction-mode",
                    default=DEFAULT_CONSTRUCTION_MODE,
                    choices=CONSTRUCTION_MODE_CHOICES,
                    help="구성 경로 (기본 gpu_cache: 점구름 GPU 캐시"
                         "+GPU 자세 변환·동적 제외, 구간 밖 폐기; "
                         "cpu는 기존 재구성 비교용)")
    ap.add_argument("--depth-correction",
                    default=DEFAULT_DEPTH_CORRECTION,
                    choices=DEPTH_CORRECTION_CHOICES,
                    help="겹침 영역 교차 깊이 보정 (기본 "
                         "cross_mean: 자기+인접 2대 깊이 log 평균; "
                         "cross_median/none은 비교용)")
    ap.add_argument("--smooth", default=None,
                    choices=STREAMING_SMOOTHING_CHOICES,
                    help="시간 평활 (every_frame에서만 변경 가능, "
                         "기본 ema05)")
    args = ap.parse_args()
    display_mode = display_mode_choice(args.display_mode)
    if display_mode == DEFAULT_DISPLAY_MODE:
        if args.smooth not in (None, DEFAULT_TEMPORAL_SMOOTHING):
            ap.error("slerp2_ema05 기본 경로는 ema05 고정이다. "
                     "평활을 바꾸려면 --display-mode every_frame")
        smoothing = DEFAULT_TEMPORAL_SMOOTHING
    else:
        smoothing = smoothing_choice(args.smooth)
    os.makedirs(args.out, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    # 첫 실행 Triton 커널 컴파일을 측정 구간 밖에서 흡수한다.
    splat_warmup = (warmup_splat_kernel()
                    if args.splat_mode == DEFAULT_SPLAT_MODE
                    else None)
    if splat_warmup is not None:
        print("splat warmup", splat_warmup, flush=True)
    t_start = time.time()
    da3 = Da3DepthMode(args.model, "geo", night=args.night,
                       depth_correction=args.depth_correction)
    da3_by_anchor = {"geo": da3, "sem": da3}
    print("DA3 loaded", round(time.time() - t_start, 1), "s",
          flush=True)
    # combo 기본 경로: torch.compile 첫 컴파일을 측정 구간
    # 밖에서 흡수한다. 실패 시 원본 모델 폴백+사유 기록.
    da3_warmup = da3.warmup_compile()
    print("da3 compile warmup", da3_warmup, flush=True)

    segments = []
    for part in args.segments.split(";"):
        run, start, end, stride = part.split(":")
        segments.append((run, int(start), int(end), int(stride)))

    summary = {"segments": {}, "fps": args.fps,
               "display_mode": display_mode,
               "render_fraction": (RENDER_FRACTION
                                   if display_mode
                                   == DEFAULT_DISPLAY_MODE else 1.0),
               "display_delay_s": (DISPLAY_DELAY_S
                                   if display_mode
                                   == DEFAULT_DISPLAY_MODE else 0.0),
               "keyframe_step": KEYFRAME_STEP,
               "temporal_smoothing": smoothing,
               "temporal_accumulation": accumulation_for(
                   args.night),
               "temporal_offsets": list(temporal_offsets_for(
                   args.night)),
               "temporal_accumulation_default":
                   DEFAULT_ACCUMULATION,
               "temporal_offsets_default": list(
                   DEFAULT_TEMPORAL_OFFSETS),
               "night_temporal_accumulation_default":
                   DEFAULT_NIGHT_ACCUMULATION,
               "night_temporal_offsets_default": list(
                   DEFAULT_NIGHT_TEMPORAL_OFFSETS),
               "da3_process_res": DEFAULT_PROCESS_RES,
               "da3_collection": DEFAULT_DA3_COLLECTION,
               "da3_batch": da3.batch,
               "da3_batch_default": DEFAULT_DA3_BATCH,
               "da3_preprocess": da3.preprocess,
               "da3_preprocess_default": DEFAULT_DA3_PREPROCESS,
               "da3_fused": da3.fused,
               "da3_fused_default": DEFAULT_DA3_FUSED,
               "da3_opt": DEFAULT_DA3_OPT,
               "da3_compile": da3.compile_model,
               "da3_compile_default": DEFAULT_DA3_COMPILE,
               "da3_compile_used": da3.da3_opt_status()[
                   "compile_used"],
               "da3_fused_fast": da3.fused_fast,
               "da3_fused_fast_default": DEFAULT_DA3_FUSED_FAST,
               "da3_warmup": da3_warmup,
               "da3_view_mode": DEFAULT_DA3_VIEW_MODE,
               "da3_views": list(da3.views),
               "da3_views_default": list(DEFAULT_DA3_VIEWS),
               "depth_correction": da3.depth_correction,
               "depth_correction_default":
                   DEFAULT_DEPTH_CORRECTION,
               "hole_fill": DEFAULT_HOLE_FILL,
               "render_mode": args.render_mode,
               "render_mode_default": DEFAULT_RENDER_MODE,
               "splat_mode": args.splat_mode,
               "splat_mode_default": DEFAULT_SPLAT_MODE,
               "splat_cap_default": DEFAULT_SPLAT_CAP,
               "splat_preagg_default": DEFAULT_SPLAT_PREAGG,
               "splat_kernel_default": DEFAULT_SPLAT_KERNEL,
               "splat_fallback_default": DEFAULT_SPLAT_FALLBACK,
               "render_expr_default": DEFAULT_RENDER_EXPR,
               "splat_radius_scale_default":
                   DEFAULT_SPLAT_RADIUS_SCALE,
               "splat_depth_tol_default": DEFAULT_SPLAT_DEPTH_TOL,
               "splat_warmup": splat_warmup,
               "construction_mode": args.construction_mode,
               "construction_mode_default":
                   DEFAULT_CONSTRUCTION_MODE,
               "night": args.night,
               "night_tone": da3.night_tone,
               "ego_brightness": (DEFAULT_NIGHT_EGO_BRIGHTNESS
                                  if args.night else 1.0),
               "default_night_tone": DEFAULT_NIGHT_TONE}
    for run, start, end, stride in segments:
        seg_dir = os.path.join(args.out, run)
        os.makedirs(seg_dir, exist_ok=True)
        indices = list(range(start, end + 1, stride))
        total = len(indices)
        t_seg = time.time()
        renders = [None] * total
        zbufs = [None] * total
        gts = [None] * total
        metas = [None] * total
        coverages = [None] * total
        elapsed = [0.0] * total
        keyframes = 0
        point_cache = (PointCacheGpu(da3)
                       if args.construction_mode
                       == DEFAULT_CONSTRUCTION_MODE else None)
        point_cache_stats = None
        for n, index in enumerate(indices):
            metas[n] = _load_meta(args.data_root, run, index)
            if (display_mode == DEFAULT_DISPLAY_MODE
                    and not is_keyframe(n, total)):
                # 중간 프레임은 렌더하지 않는다. GT는 평가용으로만
                # 읽고, 화면은 SLERP 전방 워핑으로 만든다.
                gts[n] = _load_gt(args.data_root, run, index)
                continue
            t0 = time.time()
            if point_cache is not None:
                # 구성 GPU 기본 경로: 점구름 GPU 캐시에서
                # 자세 변환·동적 제외까지 GPU로 하고, 누적
                # 구간 밖 프레임은 collect_gpu가 폐기한다.
                points, colors = point_cache.collect_gpu(
                    args.data_root, run, index,
                    offsets=temporal_offsets_for(args.night))
                gt_img = _load_gt(args.data_root, run, index)
            else:
                points, colors, gt_img, used, extra = \
                    collect_variant(
                        args.data_root, run, index, da3_by_anchor,
                        "geo_both")
            raw_img, cov, zbuf = render(
                points, colors, modes=("soft_r2",),
                return_zbuf=True,
                ego_brightness=summary["ego_brightness"],
                render_mode=args.render_mode,
                splat_mode=args.splat_mode)["soft_r2"]
            renders[n], zbufs[n], gts[n] = raw_img, zbuf, gt_img
            coverages[n] = cov
            elapsed[n] = time.time() - t0
            keyframes += 1
            print(run, index, "keyframe",
                  f"{keyframes} rendered, {n + 1}/{total} display",
                  flush=True)

        if point_cache is not None:
            point_cache_stats = point_cache.stats()
            point_cache_stats["cleared_at_segment_end"] = \
                point_cache.clear()
            point_cache_stats["entries_after_clear"] = \
                point_cache.stats()["entries"]
        if display_mode == DEFAULT_DISPLAY_MODE:
            t0 = time.time()
            imgs, holes = slerp2_ema05_sequence(renders, zbufs, metas)
            warp_s = time.time() - t0
            hole_iter = iter(holes)
            for n in range(total):
                if not is_keyframe(n, total):
                    coverages[n] = 1.0 - next(hole_iter)
                    elapsed[n] = warp_s / max(len(holes), 1)
        else:
            smoother = TemporalSmoother(smoothing)
            imgs = [smoother(r) for r in renders]

        rows, prev = [], None
        for n, index in enumerate(indices):
            img, gt_img = imgs[n], gts[n]
            m = image_metrics(img, gt_img, img)
            row = {"index": index, "ssim": m["ssim_gt"],
                   "coverage": round(coverages[n], 4),
                   "keyframe": bool(
                       display_mode != DEFAULT_DISPLAY_MODE
                       or is_keyframe(n, total)),
                   "elapsed_s": round(elapsed[n], 2)}
            if prev is not None:
                row.update({k: round(v, 3) for k, v in
                            temporal_metrics(prev[0], img,
                                             prev[1], gt_img).items()})
            prev = (img, gt_img)
            rows.append(row)
            frame = label_frame(gt_img, img,
                                f"{run} frame {index}",
                                smoothing=display_mode)
            Image.fromarray(frame).save(
                os.path.join(seg_dir, f"frame_{n:04d}.png"))
            print(run, index, "ssim", m["ssim_gt"],
                  row.get("excess_flicker", "-"),
                  f"{n + 1}/{total}", flush=True)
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
            "display_mode": display_mode,
            "keyframes_rendered": keyframes,
            "render_fraction": round(keyframes / max(total, 1), 4),
            "display_delay_s": summary["display_delay_s"],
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
            "render_mode": args.render_mode,
            "construction_mode": args.construction_mode,
            "point_cache": point_cache_stats,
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
