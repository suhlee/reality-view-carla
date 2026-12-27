#!/usr/bin/env python3
"""핀홀 실험 집계: step100-400 x cap004 (+cap006), 기존 최고와 쌍비교 게이트.

기준(기존 어안 정류, bg0.5 200step, 검증4x18, 병합800만, 후방GT):
  cap004 SSIM 0.4879 PSNR 16.42 edge 0.2146 cov 0.9454
  cap006 SSIM 0.5032 PSNR 16.42 edge 0.1660 cov 0.9494
게이트: ΔSSIM>=+0.01 (같은 cap 기준) / edge 유지>=80% (cap004 edge 기준) /
커버리지>=0.85.
"""
import json
import math
import os

import numpy as np
from PIL import Image

WORK = os.environ.get("PINHOLE_WORK", "/mnt/data/suhlee/nurec-pinhole-20261226")
DATA = os.environ.get("PINHOLE_DATA", WORK)
VALS = ["val01", "val02", "val03", "val04"]
BASELINE = {
    "cap004": {"ssim": 0.4879, "psnr": 16.42, "edge": 0.2146, "coverage": 0.9454},
    "cap006": {"ssim": 0.5032, "psnr": 16.42, "edge": 0.1660, "coverage": 0.9494},
}
EDGE_BASE = BASELINE["cap004"]["edge"]


def psnr_of(r, g):
    a = np.asarray(Image.open(r).convert("RGB"), dtype=np.float64) / 255.0
    b = np.asarray(Image.open(g).convert("RGB"), dtype=np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2))
    return -10 * math.log10(mse) if mse > 0 else 99.0


def aggregate(tag):
    per = {}
    for v in VALS:
        mp = f"{WORK}/eval/render_{v}/{tag}_{v}_metrics.json"
        if not os.path.exists(mp):
            return None
        d = json.load(open(mp))
        ply = json.load(open(f"{WORK}/eval/render_{v}/{tag}_{v}_ply.json"))
        ps = [psnr_of(f"{WORK}/eval/render_{v}/{tag}_{v}_frame{i:02d}.png",
                      f"{DATA}/data-raw/{v}/clip00/frame{i:02d}/gt.png")
              for i in range(18)]
        per[v] = {**d["mean"], "psnr": float(np.mean(ps)),
                  "n_gaussians": d["n_gaussians"], "ply": ply}
    mean = {k: sum(per[v][k] for v in VALS) / 4 for k in
            ["ssim", "ssim_ego_box_filled_gt", "edge", "coverage",
             "alpha_mean", "psnr"]}
    mean["opacity_median"] = sum(per[v]["ply"]["opacity"]["median"] for v in VALS) / 4
    mean["scale_median"] = sum(per[v]["ply"]["scale"]["median"] for v in VALS) / 4
    mean["n_gaussians"] = sum(per[v]["n_gaussians"] for v in VALS) / 4
    cap = "cap006" if tag.endswith("cap006") else "cap004"
    mean["delta_ssim_vs_baseline_same_cap"] = mean["ssim"] - BASELINE[cap]["ssim"]
    mean["edge_retention_vs_baseline_cap004"] = mean["edge"] / EDGE_BASE
    mean["gate_pass"] = bool(
        mean["delta_ssim_vs_baseline_same_cap"] >= 0.01
        and mean["edge_retention_vs_baseline_cap004"] >= 0.80
        and mean["coverage"] >= 0.85)
    return {"mean": mean, "per_clip": per}


if __name__ == "__main__":
    res = {}
    for step in (100, 200, 300, 400):
        for cap in ("cap004", "cap006"):
            tag = f"pinhole_{step}_{cap}"
            r = aggregate(tag)
            if r is None:
                print(tag, "MISSING")
                continue
            res[tag] = r
            print(tag, {k: round(v, 4) if isinstance(v, float) else v
                        for k, v in r["mean"].items()})
    json.dump(res, open(f"{WORK}/eval/aggregate_pinhole.json", "w"), indent=1)
    print("AGGREGATE_PINHOLE_OK")
