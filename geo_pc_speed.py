#!/usr/bin/env python3
"""점구름 구성 최적화 검증 (2026-12-20, Lee 결정).

같은 7쌍에서 (1) 기존 1.0초 누적 구간으로 SSIM이 기존
0.5008과 동일한지, (2) DA3 깊이 캐시가 데워진 상태에서
점구름 구성(collect_variant) 시간이 얼마인지 잰다.
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image

import geo_nosem as gn
from geo_da3 import image_metrics

OLD_OFFSETS = (0, -5, -10, -15, -20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    da3 = gn.Da3DepthMode(args.model, "geo", eval_gt=False)
    by_anchor = {"geo": da3, "sem": da3}
    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]

    rows = []
    sheet = []
    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        row = {"id": pid}
        for label, offsets in (("old_1s", OLD_OFFSETS),
                               ("short_04s",
                                gn.DEFAULT_TEMPORAL_OFFSETS)):
            # 1회차는 DA3 캐시를 데우는 수집, 이후 반복이 구성 시간
            points, colors, gt, used, extra = gn.collect_variant(
                args.data_root, run, index, by_anchor, "geo_both",
                temporal_offsets=offsets)
            reps = 5
            t0 = time.perf_counter()
            for _ in range(reps):
                # GT 로딩(평가용 약 0.08초)은 구성 시간에서 제외
                points, colors, _gt, used, extra = gn.collect_variant(
                    args.data_root, run, index, by_anchor, "geo_both",
                    temporal_offsets=offsets, load_gt=False)
            construct_s = (time.perf_counter() - t0) / reps
            img, cov = gn.render(points, colors,
                                 modes=("soft_r2",))["soft_r2"]
            m = image_metrics(img, gt, img)
            row[label] = {
                "ssim": round(m["ssim_gt"], 4),
                "coverage": round(cov, 4),
                "points": int(len(points)),
                "construct_s": round(construct_s, 4),
                "past_kept_frac": round(extra["past_kept_frac"], 4),
            }
            if label == "short_04s":
                Image.fromarray(img).save(
                    os.path.join(args.out, f"{pid}_short_soft_r2.png"))
                sheet.append((gt, img))
            print(pid, label, row[label], flush=True)
        rows.append(row)

    summary = {}
    for label in ("old_1s", "short_04s"):
        summary[label] = {
            "ssim_mean": round(float(np.mean(
                [r[label]["ssim"] for r in rows])), 4),
            "construct_s_mean": round(float(np.mean(
                [r[label]["construct_s"] for r in rows])), 4),
        }
    print(json.dumps(summary, ensure_ascii=False))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"pairs": rows, "summary": summary}, f,
                  ensure_ascii=False, indent=2)
    # GT|결과 대표 프레임 시트 (앞 3쌍)
    tiles = []
    for gt, img in sheet[:3]:
        tiles.append(np.concatenate([
            np.asarray(Image.fromarray(gt).resize((384, 216))),
            np.asarray(Image.fromarray(img).resize((384, 216)))],
            axis=1))
    Image.fromarray(np.concatenate(tiles, axis=0)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)


if __name__ == "__main__":
    main()
