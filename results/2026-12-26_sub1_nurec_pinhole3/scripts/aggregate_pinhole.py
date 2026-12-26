#!/usr/bin/env python3
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

BASE = os.path.expanduser("~/carla-work/nurec-stage2-3cam")
WORK = "/mnt/data/suhlee/nurec-pinhole3-20261226"
VALS = ["val01", "val02", "val03", "val04"]


def psnr_of(render_path, gt_path):
    a = np.asarray(Image.open(render_path).convert("RGB"), dtype=np.float64) / 255.0
    b = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2))
    return -10 * math.log10(mse) if mse > 0 else 99.0


def load(tag):
    per = {}
    for v in VALS:
        d = json.load(open(f"{WORK}/eval/render_{v}/{tag}_{v}_metrics.json"))
        try:
            ply = json.load(open(f"{WORK}/eval/render_{v}/{tag}_{v}_ply.json"))
        except Exception:
            ply = {"opacity": {"median": float("nan")},
                   "scale": {"median": float("nan")}}
        ps = [psnr_of(f"{WORK}/eval/render_{v}/{tag}_{v}_frame{i:02d}.png",
                      f"{WORK}/data-raw/{v}/clip00/frame{i:02d}/gt.png")
              for i in range(18)]
        per[v] = {**d["mean"], "psnr": float(np.mean(ps)),
                  "n_gaussians": d["n_gaussians"], "ply": ply}
    mean = {k: sum(per[v][k] for v in VALS) / 4 for k in
            ["ssim", "ssim_ego_box_filled_gt", "edge", "coverage",
             "alpha_mean", "psnr"]}
    mean["opacity_median"] = sum(per[v]["ply"]["opacity"]["median"] for v in VALS) / 4
    mean["scale_median"] = sum(per[v]["ply"]["scale"]["median"] for v in VALS) / 4
    mean["n_gaussians"] = sum(per[v]["n_gaussians"] for v in VALS) / 4
    return {"mean": mean, "per_clip": per}


# 기존 어안 정류 기준값 (공정 비교 metrics.json / 상한 스윕 실측)
BASELINES = {
    "fisheye_zeroshot_uncap": {"ssim": 0.419976247543538, "psnr": 16.281247917566613,
                               "edge": 0.2602349188592699, "coverage": 0.920242317105517},
    "fisheye_bg05_200_cap004": {"ssim": 0.4879043036037021, "psnr": 16.420459669460776,
                                "edge": 0.21464510779413912, "coverage": 0.9453940309124229},
    "fisheye_bg05_200_cap006": {"ssim": 0.5032, "edge_retention_vs_cap004": 0.774,
                                "coverage": 0.9494},
}

res = {"baselines": BASELINES, "arms": {}}
for tag in ["pin_zeroshot_uncap", "pin_zeroshot_cap004",
            "pin_phase1_uncap", "pin_phase1_cap004",
            "pin_bg05_100_cap004", "pin_bg05_200_cap004",
            "pin_bg05_300_cap004", "pin_bg05_400_cap004",
            "pin_bg05seed39_100_cap004", "pin_bg05seed39_200_cap004",
            "pin_bg05seed39_300_cap004", "pin_bg05seed39_400_cap004",
            "pin_peak_cap006", "pin_ray_phase1_cap004",
            "pin_ray_bg05_100_cap004", "pin_ray_bg05_200_cap004",
            "pin_ray_bg05_300_cap004", "pin_ray_bg05_400_cap004",
            "pin_ray_peak_cap006",
            "pin_ray_bg05seed39_100_cap004",
            "pin_ray_bg05seed39_200_cap004",
            "pin_ray_bg05seed39_300_cap004",
            "pin_ray_bg05seed39_400_cap004",
            "pin_ray_bg0_100_cap004", "pin_ray_bg0_200_cap004",
            "pin_ray_bg0_300_cap004", "pin_ray_bg0_400_cap004"]:
    try:
        res["arms"][tag] = load(tag)
        m = res["arms"][tag]["mean"]
        print(tag, {k: round(m[k], 4) for k in
                    ["ssim", "psnr", "edge", "coverage", "scale_median"]})
    except FileNotFoundError:
        print(tag, "MISSING")

trained = [t for t in res["arms"]
           if t.startswith(("pin_ray_bg0_", "pin_bg05seed39"))]
if trained:
    peak = max(trained, key=lambda t: res["arms"][t]["mean"]["ssim"])
    res["peak_cap004_tag"] = peak
    open(f"{WORK}/eval/peak_tag.txt", "w").write(peak)
    print("PEAK_CAP004", peak, res["arms"][peak]["mean"]["ssim"])

# ego 궤적 쌍비교: 핀홀 수집 ego 위치 vs 기존 어안 수집 ego 위치
traj = {}
for v in VALS:
    diffs = []
    for i in range(18):
        a = json.load(open(f"{WORK}/data-raw/{v}/clip00/frame{i:02d}/meta.json"))
        b = json.load(open(f"{BASE}/data-raw/{v}/clip00/frame{i:02d}/meta.json"))
        la, lb = a["ego_location"], b["ego_location"]
        diffs.append(math.hypot(la["x"] - lb["x"], la["y"] - lb["y"]))
    traj[v] = {"mean_m": float(np.mean(diffs)), "max_m": float(np.max(diffs))}
res["ego_trajectory_diff_vs_fisheye_collect"] = traj
print("TRAJ_DIFF", {k: round(v["mean_m"], 3) for k, v in traj.items()})

json.dump(res, open(f"{WORK}/eval/aggregate_pinhole.json", "w"), indent=1)
print("AGGREGATE_PINHOLE_OK")

# --- 미디어: contact sheet GT | 어안 최고 | 핀홀 제로샷 | 핀홀 최고 (val01 f14) ---
os.makedirs(f"{WORK}/media", exist_ok=True)
peak = res.get("peak_cap004_tag") or "pin_phase1_uncap"
panels = [
    ("GT", f"{WORK}/data-raw/val01/clip00/frame14/gt.png"),
    ("fisheye bg05 200 cap004", f"{BASE}/eval/render_val01/bg05_infercap004_val01_frame14.png"),
    ("pinhole zeroshot", f"{WORK}/eval/render_val01/pin_zeroshot_uncap_val01_frame14.png"),
    (f"pinhole {peak}", f"{WORK}/eval/render_val01/{peak}_val01_frame14.png"),
]
imgs = []
for label, path in panels:
    im = Image.open(path).convert("RGB")
    if im.size != (1280, 720):
        im = im.resize((1280, 720))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 520, 44], fill=(0, 0, 0))
    d.text((10, 12), label, fill=(255, 255, 255))
    imgs.append(im)
sheet = Image.new("RGB", (2560, 1440))
for i, im in enumerate(imgs):
    sheet.paste(im, ((i % 2) * 1280, (i // 2) * 720))
sheet.save(f"{WORK}/media/contact_sheet_pinhole.jpg", quality=88)
print("MEDIA_SHEET_OK", peak)
