#!/usr/bin/env python3
"""깊이 정확도 개선 실험 (2026-12-20, Lee 결정).

속도 최적화 구간(로그 77~90)에서 벌어둔 속도 여유를 깊이
정확도에 재투자해 SSIM(정답 화면과의 유사도)을 끌어올릴 수
있는지 본다. 현재 combo 기본 SSIM 0.5095, 정답 깊이 상한
0.556이다.

변형 (같은 7쌍, short 0.4초 누적, harmonic_fast, combo 기본):
- base336: 현행 기본 재현 (process_res 336, 뷰 3/카메라)
- res420: process_res 420 (DA3 내부 처리 해상도 상향)
- res504: process_res 504 (336 확정 전 기본값)
- views5_336: 가상 핀홀 뷰 5/카메라 (center/left/right/down/up)
- views5_res420: 뷰 5 + process_res 420
- fused_full: fused_fast 끔 (합성 표본 축소·IRLS 2회 대신
  전체 표본·IRLS 4회 정렬)

영상은 --video-variant 로 지정한 변형의 town15 맑음 키프레임
25장 GT|결과 2분할 ema05다.
"""
import argparse
import json
import logging
import os
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

from geo_da3 import image_metrics
from geo_da3_fused_opt import OptDa3
from geo_fused_gpu import PAIRS
from geo_nosem import collect_variant, render

VIEWS5 = ["center", "left", "right", "down", "up"]
VARIANTS = {
    "base336": {},
    "res420": {"process_res": 420},
    "res504": {"process_res": 504},
    "views5_336": {"views": VIEWS5},
    "views5_res420": {"views": VIEWS5, "process_res": 420},
    "fused_full": {"fused_fast": False},
    "views4_down": {"views": ["center", "left", "right", "down"]},
    "views5_fused_full": {"views": VIEWS5, "fused_fast": False},
}


def make_da3(weights_root, variant):
    kw = dict(VARIANTS[variant])
    # 기본 확정 전 조건 재현: 뷰 미지정 변형은 기존 3뷰,
    # 렌더는 기존 triton_fused(반경 2.0·허용오차 0.75m).
    kw.setdefault("views", ["center", "left", "right"])
    kw.setdefault("compile_model", True)
    kw.setdefault("fused_fast", True)
    return OptDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                  eval_gt=False, **kw)


def run_variant(data_root, weights_root, variant):
    import torch
    da3 = make_da3(weights_root, variant)
    by_anchor = {"geo": da3, "sem": da3}
    n_views = 4 * len(da3.views)
    t_w = time.perf_counter()
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(_p, _c, modes=("soft_r2",),
           splat_mode="triton_fused")
    warmup_s = time.perf_counter() - t_w
    da3.reset_timers()
    rows, imgs = [], {}
    t0 = time.perf_counter()
    for run, idx in PAIRS:
        points, colors, gt, _used, _extra = collect_variant(
            data_root, run, idx, by_anchor, "geo_both")
        img, cov = render(points, colors, modes=("soft_r2",),
                          splat_mode="triton_fused")["soft_r2"]
        m = image_metrics(img, gt, img)
        rows.append({"id": f"{run}_{idx}",
                     "ssim": round(m["ssim_gt"], 4),
                     "coverage": round(cov, 4)})
        imgs[f"{run}_{idx}"] = (gt, img)
    elapsed = time.perf_counter() - t0
    result = {
        "ssim_mean": round(float(np.mean(
            [r["ssim"] for r in rows])), 4),
        "coverage_mean": round(float(np.mean(
            [r["coverage"] for r in rows])), 4),
        "elapsed_7pairs_s": round(elapsed, 1),
        "per_unique_frame_s": round(elapsed / 35, 3),
        "infer_ms_per_frame": round(
            float(np.median(da3.infer_ms)) * n_views, 1),
        "preload_ms_per_frame": round(
            float(np.median(da3.timers["preload"])) * 1000, 1),
        "fused_ms_per_frame": round(
            float(np.sum(da3.timers["fused"])) / 35 * 1000, 1),
        "n_views": n_views,
        "process_res": da3.process_res,
        "warmup_s": round(warmup_s, 1),
        "rows": rows}
    print(variant, json.dumps(result), flush=True)
    del da3
    torch.cuda.empty_cache()
    return result, imgs


def run_video(data_root, weights_root, out, variant):
    da3 = make_da3(weights_root, variant)
    by_anchor = {"geo": da3, "sem": da3}
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(_p, _c, modes=("soft_r2",),
           splat_mode="triton_fused")
    da3.reset_timers()
    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt, _u, _e = collect_variant(
            data_root, "town15_clear", idx, by_anchor, "geo_both")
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
    if "base336" not in sheets:
        print(json.dumps(results, ensure_ascii=False))
        return
    best = max(results, key=lambda v: results[v]["ssim_mean"])
    sel = ["town15_clear_260", "town10_rain_320",
           "town12_clear_55"]
    cols = [("GT", None), ("base336", "base336")]
    for v in ("res504", "views5_res420", best):
        if v in sheets and v not in [c[1] for c in cols]:
            cols.append((v, v))
    W, H = 512, 288
    sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, key) in enumerate(cols):
            gt, img = sheets["base336"][pid]
            arr = gt if key is None else sheets[key][pid][1]
            sheet.paste(Image.fromarray(arr).resize((W, H)),
                        (c * W, r * (H + 22) + 22))
            draw.text((c * W + 6, r * (H + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 0))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
               quality=88)
    print("best", best)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
