#!/usr/bin/env python3
"""DA3 추론·깊이 합성 추가 최적화 (2026-12-20, Lee 결정).

현재 기본 batch_base336(어안 4대 x 가상 핀홀 3뷰=12뷰 B 차원
배치)+gpu_area(GPU 전처리)+gpu 깊이 합성에서 남은 병목은
DA3(Depth Anything 3, 깊이 추정 모델) 추론 약 123ms와
깊이 합성 약 96ms(고유 프레임당)다.

사전 실측(같은 배치 입력 반복):
- autocast fp16/bf16(반정밀도 자동 변환)과 TF32는 효과 없음
  (123ms 그대로, 깊이 동일). 모델 내부가 float32로 돈다.
- torch.compile(모델 그래프를 미리 컴파일해 커널을 합치는
  방식)을 forward에 직접 걸면 122.9->91.5ms, 깊이 상대
  차이 평균 0.096%/p99 0.44%. 예전 compile 무효는
  inference() 경로를 가로채지 못해서였다.

합성 하위 프로파일(카메라당): 공동 정렬 9.8ms, 앵커
1.81ms/뷰, 독립 정렬 1.86ms/뷰, 나머지(누적·색상·복사)
약 4ms. 공동 정렬은 float64 설계행렬(지면 최대 6000행/뷰
+겹침 행)과 IRLS(반복 재가중 최소제곱) 4회가 본체다.

변형 (같은 7쌍, short 0.4초 누적, harmonic_fast):
- base: 현행 기본 재현
- compile: DA3 forward torch.compile
- fused_fast: 합성 float32 + 표본 축소(앵커 ::4, 독립
  정렬 상한 4000, 공동 지면 상한 1500/뷰, 겹침 상한
  4000/쌍) + IRLS 2회 + 누적 float32
- combo: compile + fused_fast
- compile_small: DA3-SMALL + compile (품질 교환 대조)

영상은 combo로 town15 맑음 키프레임 25장 GT|결과 2분할
ema05다.
"""
import argparse
import json
import logging
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

from da3_depth import CAMERAS
from geo_da3 import image_metrics
from geo_fused_gpu import PAIRS
from geo_nosem import Da3DepthMode, collect_variant, render

VARIANTS = ("base", "compile", "fused_fast", "combo",
            "compile_small")


class OptDa3(Da3DepthMode):
    """추론 compile / 합성 fast 교체 + 단계 타이머.

    본체는 2026-12-20 combo 기본 확정과 함께
    geo_nosem.Da3DepthMode로 옮겼다. 변형은 compile_model/
    fused_fast를 명시해 당시 조건을 재현한다(base는 둘 다 끔).
    """

    def __init__(self, *a, compile_model=False, fused_fast=False,
                 **kw):
        kw["compile_model"] = compile_model
        kw["fused_fast"] = fused_fast
        super().__init__(*a, **kw)
        self.timers = {"preload": [], "fused": []}

    def reset_timers(self):
        self.timers = {"preload": [], "fused": []}
        self.infer_ms.clear()

    def preload_frame(self, frame_dir):
        t0 = time.perf_counter()
        super().preload_frame(frame_dir)
        self.timers["preload"].append(time.perf_counter() - t0)

    def fused_depth(self, frame_dir, name):
        t0 = time.perf_counter()
        out = super().fused_depth(frame_dir, name)
        self.timers["fused"].append(time.perf_counter() - t0)
        return out


def make_da3(weights_root, variant):
    model = "DA3-SMALL" if variant == "compile_small" \
        else "DA3-BASE"
    return OptDa3(os.path.join(weights_root, model), "geo",
                  eval_gt=False,
                  compile_model=variant in ("compile", "combo",
                                            "compile_small"),
                  fused_fast=variant in ("fused_fast", "combo"))


def run_variant(data_root, weights_root, variant):
    import torch
    da3 = make_da3(weights_root, variant)
    by_anchor = {"geo": da3, "sem": da3}
    t_w = time.perf_counter()
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    # 렌더(Triton 커널 첫 컴파일 포함)까지 워밍업해야 첫 변형
    # elapsed에 컴파일 시간이 섞이지 않는다.
    render(_p, _c, modes=("soft_r2",))
    warmup_s = time.perf_counter() - t_w
    da3.reset_timers()
    rows, imgs = [], {}
    t0 = time.perf_counter()
    for run, idx in PAIRS:
        points, colors, gt, _used, _extra = collect_variant(
            data_root, run, idx, by_anchor, "geo_both")
        img, cov = render(points, colors,
                          modes=("soft_r2",))["soft_r2"]
        m = image_metrics(img, gt, img)
        rows.append({"id": f"{run}_{idx}",
                     "ssim": round(m["ssim_gt"], 4),
                     "coverage": round(cov, 4)})
        imgs[f"{run}_{idx}"] = (gt, img)
    elapsed = time.perf_counter() - t0
    # 고유 프레임 35장(쌍당 5장, 겹침 없음)
    result = {
        "ssim_mean": round(float(np.mean(
            [r["ssim"] for r in rows])), 4),
        "coverage_mean": round(float(np.mean(
            [r["coverage"] for r in rows])), 4),
        "elapsed_7pairs_s": round(elapsed, 1),
        "per_unique_frame_s": round(elapsed / 35, 3),
        "infer_ms_per_frame": round(
            float(np.median(da3.infer_ms)) * 12, 1),
        "preload_ms_per_frame": round(
            float(np.median(da3.timers["preload"])) * 1000, 1),
        "fused_ms_per_frame": round(
            float(np.sum(da3.timers["fused"])) / 35 * 1000, 1),
        "warmup_s": round(warmup_s, 1),
        "rows": rows}
    print(variant, json.dumps(result), flush=True)
    del da3
    torch.cuda.empty_cache()
    return result, imgs


def run_video(data_root, weights_root, out, variant="combo"):
    """town15 맑음 250~298 간격2 25장 GT|결과 ema05 영상."""
    da3 = make_da3(weights_root, variant)
    by_anchor = {"geo": da3, "sem": da3}
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(_p, _c, modes=("soft_r2",))
    da3.reset_timers()
    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt, _u, _e = collect_variant(
            data_root, "town15_clear", idx, by_anchor,
            "geo_both")
        img, _cov = render(points, colors,
                           modes=("soft_r2",))["soft_r2"]
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        ssims.append(image_metrics(img, gt, img)["ssim_gt"])
        frames.append(np.concatenate([gt, img], axis=1))
    elapsed = time.perf_counter() - t0
    import cv2
    h, w = frames[0].shape[:2]
    path = os.path.join(out, f"town15_clear_gt_vs_{variant}.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    info = {"variant": variant, "frames": len(frames),
            "ssim_mean_ema05": round(float(np.mean(ssims)), 4),
            "elapsed_s": round(elapsed, 1),
            "per_keyframe_s": round(elapsed / len(frames), 3),
            "video": os.path.basename(path)}
    print("video", json.dumps(info), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--weights-root", default=os.path.expanduser(
        "~/carla-work/da3-weights"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--video-variant", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    if args.video_variant:
        info = run_video(args.data_root, args.weights_root,
                         args.out, args.video_variant)
        with open(os.path.join(args.out, "video.json"), "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        return
    results, sheets = {}, {}
    for variant in VARIANTS:
        if args.only and variant not in args.only.split(","):
            continue
        results[variant], sheets[variant] = run_variant(
            args.data_root, args.weights_root, variant)
        prev_path = os.path.join(args.out, "metrics.json")
        merged = {}
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                merged = json.load(f)
        merged.update(results)
        merged["peak_vram_mib"] = \
            torch.cuda.max_memory_allocated() // 1048576
        with open(prev_path, "w") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
    if not {"base", "combo"} <= set(sheets):
        print(json.dumps(results, ensure_ascii=False))
        return
    sel = ["town15_clear_260", "town10_rain_320",
           "town12_clear_55"]
    cols = [("GT", None), ("base", "base"), ("combo", "combo")]
    if "compile_small" in sheets:
        cols.append(("compile_small", "compile_small"))
    W, H = 512, 288
    sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, key) in enumerate(cols):
            gt, img = sheets["base"][pid]
            arr = gt if key is None else sheets[key][pid][1]
            sheet.paste(Image.fromarray(arr).resize((W, H)),
                        (c * W, r * (H + 22) + 22))
            draw.text((c * W + 6, r * (H + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 0))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
               quality=88)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
