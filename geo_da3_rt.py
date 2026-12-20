#!/usr/bin/env python3
"""DA3 수집 실시간화 실험 (2026-12-20, Lee 결정).

실험 당시 기본: DA3-BASE(135M), process_res 336(DA3 내부 처리
해상도 상한), 어안 4대 x 가상 핀홀 3뷰 = 12뷰/키프레임,
뷰별 추론. 이후 2026-12-20 Lee 결정으로 batch_base336(B 차원
배치)이 기본 수집 경로로 확정됐다. 이 스크립트의 비배치
변형은 batch=False를 명시해 당시 기준선을 재현한다.

이번 변형 (같은 7쌍, short 0.4초 누적, soft r2, harmonic_fast):
- base336: 기준선 재현 (SSIM 0.5040 기대, 인페인팅 실험 기준)
- process280/224/168: 내부 해상도 추가 하향 품질 교환 곡선
- small504/small336/small224: DA3-SMALL(34M) 교체
- compile336: torch.compile 적용 BASE

측정: SSIM/커버리지, 7쌍 소요, 고유 프레임당 수집 시간,
뷰당 추론 ms 중앙값.
영상 모드(--video-variant): town15 맑음 키프레임 25장
GT|결과 2분할 ema05 영상.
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
from geo_nosem import Da3DepthMode, collect_variant, render


class BatchDa3(Da3DepthMode):
    """batch_base336 기본 경로의 별칭.

    B 차원 배치 구현은 2026-12-20 기본 확정과 함께
    geo_nosem.Da3DepthMode로 옮겼다. 이 클래스는 실험 스크립트
    호환용으로 batch=True를 강제한다.
    """

    def __init__(self, *a, **kw):
        kw["batch"] = True
        super().__init__(*a, **kw)


PAIRS = [("town12_clear", 55), ("town15_clear", 10),
         ("town15_clear", 260), ("town15_clear", 495),
         ("town10_rain", 10), ("town10_rain", 320),
         ("town10_rain", 495)]
# (label, model, kwargs, compile 여부)
VARIANTS = [
    ("base336", "DA3-BASE", {"process_res": 336}, False),
    ("process280", "DA3-BASE", {"process_res": 280}, False),
    ("process224", "DA3-BASE", {"process_res": 224}, False),
    ("process168", "DA3-BASE", {"process_res": 168}, False),
    ("small504", "DA3-SMALL", {"process_res": 504}, False),
    ("small336", "DA3-SMALL", {"process_res": 336}, False),
    ("small224", "DA3-SMALL", {"process_res": 224}, False),
    ("compile336", "DA3-BASE", {"process_res": 336}, True),
    ("batch_base336", "DA3-BASE", {"process_res": 336}, "batch"),
    ("batch_small336", "DA3-SMALL", {"process_res": 336}, "batch"),
]


def make_da3(weights_root, model, kw, compile_model):
    import torch
    # 기본값이 batch=True가 됐으므로 비배치 기준선 변형은
    # batch=False를 명시해 당시 조건을 재현한다.
    # combo 기본 확정 전 조건 재현: compile/fused_fast는 끄고,
    # compile336 변형만 아래에서 inference 경로에 직접 건다.
    kw = {**kw, "batch": compile_model == "batch",
          "compile_model": False, "fused_fast": False}
    cls = BatchDa3 if compile_model == "batch" else Da3DepthMode
    da3 = cls(os.path.join(weights_root, model), "geo",
              eval_gt=False, **kw)
    if compile_model is True:
        da3.model = torch.compile(da3.model)
    return da3


def run_variant(data_root, weights_root, label, model, kw, comp):
    import torch
    da3 = make_da3(weights_root, model, kw, comp)
    by_anchor = {"geo": da3, "sem": da3}
    # 워밍업 (compile 변형은 컴파일 시간 포함, 별도 기록)
    t_w = time.perf_counter()
    collect_variant(data_root, "town15_clear", 100, by_anchor,
                    "geo_both")
    warmup_s = time.perf_counter() - t_w
    da3.infer_ms.clear()
    rows, imgs = [], {}
    t0 = time.perf_counter()
    for run, idx in PAIRS:
        points, colors, gt, used, extra = collect_variant(
            data_root, run, idx, by_anchor, "geo_both")
        img, cov = render(points, colors, modes=("soft_r2",))["soft_r2"]
        m = image_metrics(img, gt, img)
        rows.append({"id": f"{run}_{idx}",
                     "ssim": round(m["ssim_gt"], 4),
                     "coverage": round(cov, 4)})
        imgs[f"{run}_{idx}"] = (gt, img)
    elapsed = time.perf_counter() - t0
    # 고유 수집 프레임: 쌍당 offsets 5장, 쌍 간 겹침 없음 = 35장
    result = {
        "ssim_mean": round(float(np.mean([r["ssim"] for r in rows])), 4),
        "coverage_mean": round(float(np.mean(
            [r["coverage"] for r in rows])), 4),
        "elapsed_7pairs_s": round(elapsed, 1),
        "per_unique_frame_s": round(elapsed / 35, 3),
        "infer_ms_median": round(float(np.median(da3.infer_ms)), 1),
        "infer_views": len(da3.infer_ms),
        "warmup_s": round(warmup_s, 1),
        "rows": rows}
    print(label, json.dumps(result), flush=True)
    del da3
    torch.cuda.empty_cache()
    return result, imgs


def run_video(data_root, weights_root, out, label):
    """town15 맑음 250~298 간격2 25장 GT|결과 ema05 영상."""
    spec = {v[0]: v for v in VARIANTS}[label]
    da3 = make_da3(weights_root, spec[1], spec[2], spec[3])
    by_anchor = {"geo": da3, "sem": da3}
    collect_variant(data_root, "town15_clear", 100, by_anchor,
                    "geo_both")  # 워밍업
    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt, used, extra = collect_variant(
            data_root, "town15_clear", idx, by_anchor, "geo_both")
        img, cov = render(points, colors, modes=("soft_r2",))["soft_r2"]
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        m = image_metrics(img, gt, img)
        ssims.append(m["ssim_gt"])
        side = np.concatenate([gt, img], axis=1)
        frames.append(side)
    elapsed = time.perf_counter() - t0
    import cv2
    h, w = frames[0].shape[:2]
    path = os.path.join(out, f"town15_clear_gt_vs_{label}.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    info = {"variant": label, "frames": len(frames),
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
        info = run_video(args.data_root, args.weights_root, args.out,
                         args.video_variant)
        with open(os.path.join(args.out, "video.json"), "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        return

    results, sheets = {}, {}
    for label, model, kw, comp in VARIANTS:
        if args.only and label not in args.only.split(","):
            continue
        results[label], sheets[label] = run_variant(
            args.data_root, args.weights_root, label, model, kw, comp)
        prev_path = os.path.join(args.out, "metrics.json")
        merged = {}
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                merged = json.load(f)
        merged.update(results)
        with open(prev_path, "w") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)

    if not {"base336", "small336", "process224"} <= set(sheets):
        # 부분 실행: 기존 metrics에 병합만 하고 시트는 생략
        prev_path = os.path.join(args.out, "metrics.json")
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                prev = json.load(f)
            prev.update(results)
            results = prev
        with open(prev_path, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(json.dumps(results, ensure_ascii=False))
        return
    # 대표 프레임 시트: GT | base336 | small336 | process224 (3쌍)
    sel = ["town15_clear_260", "town10_rain_320", "town12_clear_55"]
    cols = [("GT", None), ("base336", "base336"),
            ("small336", "small336"), ("process224", "process224")]
    W, H = 512, 288
    sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, key) in enumerate(cols):
            gt, img = sheets["base336"][pid]
            arr = gt if key is None else sheets[key][pid][1]
            x, y = c * W, r * (H + 22)
            sheet.paste(Image.fromarray(arr).resize((W, H)), (x, y + 22))
            draw.text((x + 6, y + 5), f"{pid} {lab}",
                      fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    results["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: {kk: v[kk] for kk in
                          ("ssim_mean", "coverage_mean",
                           "per_unique_frame_s", "infer_ms_median")}
                      for k, v in results.items()
                      if isinstance(v, dict)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
