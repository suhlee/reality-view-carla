#!/usr/bin/env python3
"""기하 재투영 질감 깜빡임 저감 (2026-12-19, Lee 결정).

영상 단계(geo_video.py)에서 내용 점프는 없었지만 질감 반점·번짐이
프레임마다 미세하게 흔들리는 픽셀 단위 깜빡임이 남았다. 여기서는
재렌더 없이 geo-video-out의 라벨 프레임(GT|렌더)에서 렌더 절반만
꺼내 시간 평활 변형들을 같은 구간(맑음 50장/비 30장)에 적용하고
SSIM(이미지 유사도, 높을수록 좋음)과 깜빡임 지표를 재비교한다.

변형:
- base: 평활 없음 (영상 단계 재현)
- ema07/ema05/ema03: 인과 지수이동평균 out = a*cur + (1-a)*prev_out.
  a가 작을수록 강하게 평활하지만 움직이는 장면이 뒤처져(잔상)
  SSIM이 떨어질 수 있다.
- gated: 모션 게이트 EMA. 픽셀 변화가 작으면(질감 흔들림) 강하게
  평활하고, 크면(실제 장면 변화·윤곽 이동) 현재 프레임을 믿는다.
  w = a_min + (1-a_min)*clip(|cur-prev_out|/T, 0, 1)
- median3: 앞뒤 프레임 포함 3장 중앙값 (비인과, 오프라인 상한 참고).

지표는 geo_video와 동일: 프레임별 SSIM 평균/최저, 연속 프레임 간
평균 절대 픽셀 차이(렌더/GT 비율), 초과 깜빡임
|(렌더 변화)-(GT 변화)| 픽셀 평균.

기본값 (2026-12-19 Lee 결정): 영상 파이프라인 기본 시간 평활은
ema05(현재 프레임 50% + 이전 출력 50%)다. gated96은 선명도를
조금 더 지키지만 같은 구간 SSIM이 소폭 낮아 비교용으로 남긴다.
geo_video.py가 TemporalSmoother로 프레임마다 이 기본값을 적용하고,
--smooth 인자나 VIDEO_SMOOTHING 환경변수로만 바꾼다.
"""

import argparse
import glob
import json
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

W, H, LABEL_H = 768, 432, 28

# 영상 기본 시간 평활 (2026-12-19 Lee 결정: ema05)
DEFAULT_TEMPORAL_SMOOTHING = "ema05"
DEFAULT_EMA_ALPHA = 0.5
# 스트리밍(인과) 평활만 영상 파이프라인에서 쓸 수 있다.
# median3는 앞뒤 프레임을 봐야 하는 비인과 변형이라 제외한다.
STREAMING_SMOOTHING_CHOICES = ("base", "ema07", "ema05", "ema03",
                               "gated", "gated05", "gated96")
_EMA_ALPHAS = {"ema07": 0.7, "ema05": DEFAULT_EMA_ALPHA, "ema03": 0.3}
_GATED_PARAMS = {"gated": (0.3, 24.0), "gated05": (0.5, 24.0),
                 "gated96": (0.3, 96.0)}


def smoothing_choice(choice=None):
    """평활 선택 확정: 인자 > VIDEO_SMOOTHING 환경변수 > ema05 기본값."""
    mode = (choice or os.environ.get("VIDEO_SMOOTHING")
            or DEFAULT_TEMPORAL_SMOOTHING).lower()
    if mode not in STREAMING_SMOOTHING_CHOICES:
        raise ValueError(
            f"알 수 없는 시간 평활 {mode!r}: "
            f"{STREAMING_SMOOTHING_CHOICES} 중 하나여야 한다")
    return mode


class TemporalSmoother:
    """프레임을 하나씩 받는 인과 시간 평활기 (기본 ema05).

    구간이 바뀌면 reset()으로 이전 출력 기억을 지워야 한다.
    첫 프레임은 평활 없이 그대로 나간다.
    """

    def __init__(self, mode=None):
        self.mode = smoothing_choice(mode)
        self._prev = None

    def reset(self):
        self._prev = None

    def __call__(self, frame):
        cur = frame.astype(np.float64)
        if self.mode == "base" or self._prev is None:
            self._prev = cur
        elif self.mode in _EMA_ALPHAS:
            alpha = _EMA_ALPHAS[self.mode]
            self._prev = alpha * cur + (1 - alpha) * self._prev
        else:
            alpha_min, thresh = _GATED_PARAMS[self.mode]
            diff = np.abs(cur - self._prev).mean(axis=-1, keepdims=True)
            w = alpha_min + (1 - alpha_min) * np.clip(diff / thresh, 0, 1)
            self._prev = w * cur + (1 - w) * self._prev
        return np.clip(np.round(self._prev), 0, 255).astype(np.uint8)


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


def _box_blur(x, win=7):
    pad = win // 2
    xp = np.pad(x, pad, mode="reflect")
    c = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = x.shape
    return (c[win:win + h, win:win + w] - c[0:h, win:win + w]
            - c[win:win + h, 0:w] + c[0:h, 0:w]) / (win * win)


def ssim_gray(a, b):
    # geo_da3._ssim_gray와 동일 구현 (지표 비교 가능성 유지)
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = _box_blur(a), _box_blur(b)
    var_a = np.maximum(_box_blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(_box_blur(b * b) - mu_b ** 2, 0)
    cov = _box_blur(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def ssim(img, gt):
    return ssim_gray(img.mean(axis=-1), gt.mean(axis=-1))


def split_labeled(frame):
    """라벨 프레임(GT|렌더, 상단 띠)에서 GT와 렌더를 분리."""
    body = frame[LABEL_H:LABEL_H + H]
    return body[:, :W].copy(), body[:, W:2 * W].copy()


def ema_sequence(frames, alpha):
    out, prev = [], None
    for f in frames:
        cur = f.astype(np.float64)
        prev = cur if prev is None else alpha * cur + (1 - alpha) * prev
        out.append(np.clip(np.round(prev), 0, 255).astype(np.uint8))
    return out


def gated_ema_sequence(frames, alpha_min=0.3, thresh=24.0):
    out, prev = [], None
    for f in frames:
        cur = f.astype(np.float64)
        if prev is None:
            prev = cur
        else:
            diff = np.abs(cur - prev).mean(axis=-1, keepdims=True)
            w = alpha_min + (1 - alpha_min) * np.clip(diff / thresh, 0, 1)
            prev = w * cur + (1 - w) * prev
        out.append(np.clip(np.round(prev), 0, 255).astype(np.uint8))
    return out


def median3_sequence(frames):
    out = []
    for i in range(len(frames)):
        lo, hi = max(0, i - 1), min(len(frames), i + 2)
        stack = np.stack(frames[lo:hi]).astype(np.float64)
        out.append(np.median(stack, axis=0).astype(np.uint8))
    return out


VARIANTS = {
    "base": lambda fr: list(fr),
    "ema07": lambda fr: ema_sequence(fr, 0.7),
    "ema05": lambda fr: ema_sequence(fr, DEFAULT_EMA_ALPHA),
    "ema03": lambda fr: ema_sequence(fr, 0.3),
    "gated": lambda fr: gated_ema_sequence(fr, 0.3, 24.0),
    "gated05": lambda fr: gated_ema_sequence(fr, 0.5, 24.0),
    "gated96": lambda fr: gated_ema_sequence(fr, 0.3, 96.0),
    "median3": median3_sequence,
}


def sequence_metrics(renders, gts):
    ssims = [ssim(r, g) for r, g in zip(renders, gts)]
    r_mad, g_mad, excess = [], [], []
    for i in range(1, len(renders)):
        d_r = renders[i].astype(np.float64) - renders[i - 1].astype(np.float64)
        d_g = gts[i].astype(np.float64) - gts[i - 1].astype(np.float64)
        r_mad.append(np.abs(d_r).mean())
        g_mad.append(np.abs(d_g).mean())
        excess.append(np.abs(d_r - d_g).mean())
    return {
        "ssim_mean": round(float(np.mean(ssims)), 4),
        "ssim_min": round(float(np.min(ssims)), 4),
        "render_mad_mean": round(float(np.mean(r_mad)), 3),
        "gt_mad_mean": round(float(np.mean(g_mad)), 3),
        "mad_ratio": round(float(np.mean(r_mad) / np.mean(g_mad)), 3),
        "excess_flicker_mean": round(float(np.mean(excess)), 3),
        "excess_flicker_max": round(float(np.max(excess)), 3),
    }


def triptych(gt, base, variant, text):
    canvas = Image.new("RGB", (W * 3, H + LABEL_H), (20, 20, 20))
    canvas.paste(Image.fromarray(gt), (0, LABEL_H))
    canvas.paste(Image.fromarray(base), (W, LABEL_H))
    canvas.paste(Image.fromarray(variant), (2 * W, LABEL_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), f"GT (ground truth)   {text}", fill=(255, 255, 255))
    draw.text((W + 8, 7), "geometry reprojection (base)",
              fill=(255, 255, 255))
    draw.text((2 * W + 8, 7), "temporal smoothing variant",
              fill=(255, 255, 255))
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-out", required=True,
                    help="geo_video 출력 폴더 (라벨 프레임 포함)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", default="town15_clear,town10_rain")
    ap.add_argument("--video-variants",
                    default=DEFAULT_TEMPORAL_SMOOTHING)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    summary = {"segments": {}, "fps": args.fps}

    for run in args.segments.split(","):
        paths = sorted(glob.glob(os.path.join(args.video_out, run,
                                              "frame_*.png")))
        assert paths, run
        gts, renders = [], []
        for p in paths:
            gt, render = split_labeled(np.asarray(Image.open(p).convert("RGB")))
            gts.append(gt)
            renders.append(render)
        seg = {"frames": len(paths), "variants": {}}
        outputs = {}
        for name, fn in VARIANTS.items():
            outputs[name] = fn(renders)
            seg["variants"][name] = sequence_metrics(outputs[name], gts)
            print(run, name, seg["variants"][name], flush=True)
        for name in args.video_variants.split(","):
            if not name:
                continue
            vdir = os.path.join(args.out, f"{run}_{name}")
            os.makedirs(vdir, exist_ok=True)
            for n in range(len(paths)):
                frame = triptych(gts[n], renders[n], outputs[name][n],
                                 f"{run} {name} {n}")
                Image.fromarray(frame).save(
                    os.path.join(vdir, f"frame_{n:04d}.png"))
            video = os.path.join(args.out, f"{run}_gt_base_{name}.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", str(args.fps),
                 "-i", os.path.join(vdir, "frame_%04d.png"),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "20", video],
                check=True, capture_output=True)
            print(run, name, "video", video, flush=True)
        summary["segments"][run] = seg

    summary["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
