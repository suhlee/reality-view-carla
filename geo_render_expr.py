#!/usr/bin/env python3
"""렌더 표현 개선 실험 (2026-12-20, Lee 결정).

깊이 정확도 실험(로그 91)에서 views4_down(카메라당
center/left/right/down 가상 핀홀 뷰)이 SSIM 0.5119로
승자였다. 정답 깊이 상한 0.556과의 격차 약 0.044 중
렌더 표현(스플랫 경계 전경·배경 색 섞임, 구멍 채움,
반경)으로 메울 수 있는 몫을 본다.

같은 7쌍 점구름(views4_down 수집 1회, short 0.4초 누적)을
고정하고 렌더 변형만 바꿔 비교한다. 수집이 같으므로 차이는
전부 렌더 표현에서 온다.

변형 축:
- depth_tol: 중심 최근접 깊이보다 이만큼(m) 먼 점까지
  가중 평균에 넣는 허용오차. 작을수록 전경·배경 경계가
  덜 섞이지만 구멍이 늘 수 있다. 기본 0.75.
- sigma_div: 가우시안 번짐 폭 sigma=max(radius/div, 0.6).
  div가 클수록 또렷하고 작을수록 부드럽다. 기본 1.5.
- cap: 번짐 반경 상한(픽셀). 기본 4.
- radius_scale: 깊이 기반 반경 배율. 기본 2.0 (soft_r2).
- preagg: 같은 중심 픽셀·반경 점 사전 집계. 기본 mean
  (색 평균+최근접 깊이), bin은 깊이 0.75m 구간별로 나눠
  전경·배경 색 섞임을 줄이고, none은 집계 없음.
- hole_fill: 구멍 채움. 기본 harmonic_fast, 비교 nearest/
  telea3.

영상은 --video-variant 로 지정한 변형의 town15 맑음
키프레임 25장 GT|결과 2분할 ema05다.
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
from geo_inpaint import fill_holes, fill_telea
from geo_nosem import collect_variant, draw_ego_gpu_or_default
from geo_nosem import splat_gpu_offset
from geo_splat import edge_f1

BASE = {"radius_scale": 2.0, "cap": 4, "preagg": "mean",
        "depth_tol": 0.75, "sigma_div": 1.5,
        "hole_fill": "harmonic_fast"}


def _v(**kw):
    out = dict(BASE)
    out.update(kw)
    return out


VARIANTS = {
    "base": _v(),
    "tol03": _v(depth_tol=0.3),
    "tol015": _v(depth_tol=0.15),
    "tol15": _v(depth_tol=1.5),
    "sigma20": _v(sigma_div=2.0),
    "sigma25": _v(sigma_div=2.5),
    "sigma12": _v(sigma_div=1.2),
    "cap3": _v(cap=3),
    "cap5": _v(cap=5),
    "scale15": _v(radius_scale=1.5),
    "scale25": _v(radius_scale=2.5),
    "bin": _v(preagg="bin"),
    "preagg_none": _v(preagg=None),
    "hole_nearest": _v(hole_fill="nearest"),
    "hole_telea3": _v(hole_fill="telea3"),
    "tol03_sigma20": _v(depth_tol=0.3, sigma_div=2.0),
    "bin_tol03": _v(preagg="bin", depth_tol=0.3),
    # 1차 결과: 또렷하게(작은 tol·큰 sigma_div)보다 부드럽게
    # (큰 반경·큰 tol·작은 sigma_div)가 SSIM을 올렸다.
    # 그 주변 2차 스윕이다.
    "scale30": _v(radius_scale=3.0),
    "scale35": _v(radius_scale=3.5),
    "tol30": _v(depth_tol=3.0),
    "sigma10": _v(sigma_div=1.0),
    "scale25_tol15": _v(radius_scale=2.5, depth_tol=1.5),
    "scale25_sigma12": _v(radius_scale=2.5, sigma_div=1.2),
    "scale25_cap6": _v(radius_scale=2.5, cap=6),
    "scale30_tol15": _v(radius_scale=3.0, depth_tol=1.5),
    "scale25_tol30": _v(radius_scale=2.5, depth_tol=3.0),
    # 2차에서도 부드럽게 갈수록 SSIM이 올라 3차로 경계를 본다.
    # 단 엣지 F1(윤곽선 일치도)은 떨어지므로 지표 맹점인지
    # 대표 이미지로 함께 확인한다.
    "scale40": _v(radius_scale=4.0),
    "scale35_tol15": _v(radius_scale=3.5, depth_tol=1.5),
    "scale35_tol30": _v(radius_scale=3.5, depth_tol=3.0),
    "scale40_tol30": _v(radius_scale=4.0, depth_tol=3.0),
    "scale30_tol45": _v(radius_scale=3.0, depth_tol=4.5),
    "scale30_tol15_sigma12": _v(radius_scale=3.0, depth_tol=1.5,
                                sigma_div=1.2),
    "scale30_tol15_cap6": _v(radius_scale=3.0, depth_tol=1.5,
                             cap=6),
}


def render_variant(points, colors, variant):
    """스플랫 -> ego 합성 -> 구멍 채움. (img, coverage, hole)"""
    p = VARIANTS[variant]
    img, _hole, zbuf = splat_gpu_offset(
        points, colors, p["radius_scale"], cap=p["cap"],
        preagg=p["preagg"], depth_tol=p["depth_tol"],
        sigma_div=p["sigma_div"])
    img, zbuf = draw_ego_gpu_or_default(img, zbuf)
    hole = ~np.isfinite(zbuf)
    if p["hole_fill"] == "telea3":
        filled = fill_telea(img, hole, 3)
    else:
        filled = fill_holes(img, hole, p["hole_fill"])
    return filled, float((~hole).mean()), hole


def make_da3(weights_root):
    return OptDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                  eval_gt=False, compile_model=True,
                  fused_fast=True,
                  views=["center", "left", "right", "down"])


def collect_pairs(data_root, weights_root):
    da3 = make_da3(weights_root)
    by_anchor = {"geo": da3, "sem": da3}
    pts, cols, gt, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render_variant(pts, cols, "base")  # 워밍업 (커널·ego 캐시)
    da3.reset_timers()
    pairs = []
    t0 = time.perf_counter()
    for run, idx in PAIRS:
        points, colors, gt, _u, _e = collect_variant(
            data_root, run, idx, by_anchor, "geo_both")
        pairs.append((f"{run}_{idx}", points, colors, gt))
    collect_s = time.perf_counter() - t0
    info = {"collect_7pairs_s": round(collect_s, 1),
            "infer_ms_per_frame": round(
                float(np.median(da3.infer_ms)) * 16, 1),
            "fused_ms_per_frame": round(
                float(np.sum(da3.timers["fused"])) / 35 * 1000, 1)}
    print("collect", json.dumps(info), flush=True)
    return pairs, info


def run_variants(pairs):
    results, sheets = {}, {}
    for variant in VARIANTS:
        rows, render_ms = [], []
        sheets[variant] = {}
        for pid, points, colors, gt in pairs:
            img = cov = hole = None
            for rep in range(3):
                t0 = time.perf_counter()
                img, cov, hole = render_variant(points, colors,
                                                variant)
                render_ms.append((time.perf_counter() - t0) * 1000)
            m = image_metrics(img, gt, img)
            hole_mae = (float(np.abs(
                img[hole].astype(np.float64)
                - gt[hole].astype(np.float64)).mean())
                if hole.any() else 0.0)
            rows.append({"id": pid, "ssim": m["ssim_gt"],
                         "psnr": m["psnr_gt"],
                         "edge_f1": round(edge_f1(img, gt), 4),
                         "coverage": round(cov, 4),
                         "hole_mae": round(hole_mae, 2)})
            sheets[variant][pid] = (gt, img)
        result = {
            "ssim_mean": round(float(np.mean(
                [r["ssim"] for r in rows])), 4),
            "psnr_mean": round(float(np.mean(
                [r["psnr"] for r in rows])), 2),
            "edge_f1_mean": round(float(np.mean(
                [r["edge_f1"] for r in rows])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in rows])), 4),
            "hole_mae_mean": round(float(np.mean(
                [r["hole_mae"] for r in rows])), 2),
            "render_ms_median": round(
                float(np.median(render_ms)), 1),
            "params": {k: v for k, v in VARIANTS[variant].items()},
            "rows": rows}
        results[variant] = result
        print(variant, json.dumps(
            {k: v for k, v in result.items()
             if k not in ("rows", "params")}), flush=True)
    return results, sheets


def run_video(data_root, weights_root, out, variant):
    da3 = make_da3(weights_root)
    by_anchor = {"geo": da3, "sem": da3}
    pts, cols, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render_variant(pts, cols, variant)
    da3.reset_timers()
    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt, _u, _e = collect_variant(
            data_root, "town15_clear", idx, by_anchor, "geo_both")
        img, _cov, _hole = render_variant(points, colors, variant)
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
    pairs, collect_info = collect_pairs(args.data_root,
                                        args.weights_root)
    results, sheets = run_variants(pairs)
    best = max(results, key=lambda v: results[v]["ssim_mean"])
    payload = {"collect": collect_info, "best": best,
               "peak_vram_mib":
                   torch.cuda.max_memory_allocated() // 1048576,
               "variants": results}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    sel = ["town15_clear_260", "town10_rain_320",
           "town12_clear_55"]
    cols = [("GT", None), ("base", "base")]
    for v in (best, "tol03", "sigma25"):
        if v not in [c[1] for c in cols]:
            cols.append((v, v))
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
    print("best", best)
    print(json.dumps({v: results[v]["ssim_mean"]
                      for v in results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
