#!/usr/bin/env python3
"""DA3 수집 추가 최적화 검증 (2026-12-20, Lee 결정).

같은 7쌍, 무시맨틱(geo_both)+soft r2+추출 ego, short 0.4초 누적
기본값으로 변형별 SSIM과 수집 시간을 잰다.
- base: 전개 640x480, process_res 504(당시 기본, 명시), 뷰 3개
- unfold504 / process392 / process336 / views_left_right:
  품질 교환 후보. 이후 2026-12-20 Lee 결정으로 process_res
  기본값은 336으로 확정됐고, 이 스크립트는 당시 비교 재현을
  위해 base에 504를 명시한다.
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

PAIRS = [("town12_clear", 55), ("town15_clear", 10),
         ("town15_clear", 260), ("town15_clear", 495),
         ("town10_rain", 10), ("town10_rain", 320),
         ("town10_rain", 495)]
VARIANTS = [
    ("base", {"process_res": 504}),
    ("unfold504x378", {"unfold_w": 504, "unfold_h": 378}),
    ("process392", {"process_res": 392}),
    ("process336", {"process_res": 336}),
    ("views_left_right", {"views": ["left", "right"]}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()

    results, sheets = {}, {}
    for label, kw in VARIANTS:
        if args.only and label != args.only:
            continue
        da3 = Da3DepthMode(args.model, "geo", eval_gt=False, **kw)
        by_anchor = {"geo": da3, "sem": da3}
        rows, imgs = [], {}
        t0 = time.perf_counter()
        for run, idx in PAIRS:
            points, colors, gt, used, extra = collect_variant(
                args.data_root, run, idx, by_anchor, "geo_both")
            img, cov = render(points, colors, modes=("soft_r2",))["soft_r2"]
            m = image_metrics(img, gt, img)
            rows.append({"id": f"{run}_{idx}", "ssim": round(m["ssim_gt"], 4),
                         "coverage": round(cov, 4)})
            imgs[f"{run}_{idx}"] = (gt, img)
        elapsed = time.perf_counter() - t0
        results[label] = {
            "ssim_mean": round(float(np.mean([r["ssim"] for r in rows])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in rows])), 4),
            "elapsed_7pairs_s": round(elapsed, 1),
            "rows": rows}
        sheets[label] = imgs
        print(label, json.dumps(results[label]), flush=True)
        del da3
        torch.cuda.empty_cache()

    # 대표 프레임 시트: GT | base | unfold504 (3쌍)
    sel = ["town15_clear_260", "town10_rain_320", "town12_clear_55"]
    W, H = 512, 288
    sheet = Image.new("RGB", (W * 3, (H + 22) * len(sel)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        gt, base = sheets["base"][pid]
        _, alt = sheets["unfold504x378"][pid]
        for c, (lab, arr) in enumerate(
                [("GT", gt), ("base", base), ("unfold504", alt)]):
            x, y = c * W, r * (H + 22)
            sheet.paste(Image.fromarray(arr).resize((W, H)), (x, y + 22))
            draw.text((x + 6, y + 5), f"{pid} {lab}", fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    results["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
