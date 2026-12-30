#!/usr/bin/env python3
"""O2 FLUX refine offline phase2: fine alpha sweep + blend/feather combos.
Phase1: blend_a15 eval15 0.6772 > input 0.6746, disp36 0.6655 < input 0.6675.
Phase2 arms: blend a05/a10/a20, blend15/30 with feather16 ramp (alpha scaled
by distance), hole-only blend a15/a30. Saves disp36 frames for selected arms
for video. CPU only."""
import json, os, sys
import numpy as np
from PIL import Image
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = "/mnt/hdd/suhlee/o2-flux-refine-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT07 = "/mnt/hdd/suhlee/c-flux-sd3-20261229/out_o2_flux"
OUT = os.path.join(ROOT, "out_offline2")
os.makedirs(OUT, exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
import cv2
from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics

def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

ARMS = ["input", "blend_a05", "blend_a10", "blend_a15", "blend_a20",
        "blend15_feather16", "blend30_feather16",
        "hole_blend15", "hole_blend30", "feather16"]
SAVE_DISP = {"input", "blend_a10", "blend_a15", "blend15_feather16", "feather16"}

def make_arms(inp, fin, hole, mask):
    arms = {"input": inp}
    f_in, f_fin = inp.astype(np.float32), fin.astype(np.float32)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    ramp = np.clip(dist / 16, 0, 1)[..., None].astype(np.float32)
    for a in (0.05, 0.10, 0.15, 0.20):
        out = f_in.copy(); out[mask] = (1 - a) * f_in[mask] + a * f_fin[mask]
        arms[f"blend_a{int(a*100):02d}"] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    for a in (0.15, 0.30):
        alpha = a * ramp
        out = (1 - alpha) * f_in + alpha * f_fin
        arms[f"blend{int(a*100)}_feather16"] = np.clip(np.round(out), 0, 255).astype(np.uint8)
        out2 = f_in.copy(); out2[hole] = (1 - a) * f_in[hole] + a * f_fin[hole]
        arms[f"hole_blend{int(a*100)}"] = np.clip(np.round(out2), 0, 255).astype(np.uint8)
    out = (1 - ramp) * f_in + ramp * f_fin
    arms["feather16"] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return arms

def main():
    groups = {"eval15": EVAL15, "disp36": DISP[:36]}
    result = {"arms": {}, "motion_disp36": {}}
    disp_seq = {a: [] for a in ARMS}; gt_seq = []
    for gname, jobs in groups.items():
        rows = {a: [] for a in ARMS}
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            hole, gt, base_pre = d["hole"], d["gt"], d["base_pre"]
            mask = repair_mask(hole)
            fin = np.asarray(Image.open(os.path.join(
                OUT07, f"{pid}_o2flux_s0.7.png")).convert("RGB"))
            inp = apply_ego(base_pre)
            arms = make_arms(inp, fin, hole, mask)
            for a in ARMS:
                m = metrics(arms[a], gt, hole)
                rows[a].append({"id": pid, "ssim": m.get("ssim_gt"),
                                "psnr": m.get("psnr_gt"), "edge": m.get("edge_f1_gt"),
                                "hole_psnr": m.get("hole_psnr")})
                if gname == "disp36":
                    disp_seq[a].append(arms[a].astype(np.float32))
                    if a in SAVE_DISP:
                        Image.fromarray(arms[a]).save(os.path.join(OUT, f"{pid}_{a}.png"))
                if gname == "eval15":
                    Image.fromarray(arms[a]).save(os.path.join(OUT, f"{pid}_{a}.png"))
            if gname == "disp36":
                gt_seq.append(gt.astype(np.float32))
                Image.fromarray(gt).save(os.path.join(OUT, f"{pid}_gt.png"))
            else:
                Image.fromarray(gt).save(os.path.join(OUT, f"{pid}_gt.png"))
            print(gname, pid, "input", rows["input"][-1]["ssim"],
                  "a15", rows["blend_a15"][-1]["ssim"], flush=True)
        for a in ARMS:
            agg = {"n": len(rows[a])}
            for k in ("ssim", "psnr", "edge", "hole_psnr"):
                agg[k] = round(float(np.mean([r[k] for r in rows[a]])), 4)
            result["arms"].setdefault(a, {})[gname] = agg
            result["arms"][a].setdefault("rows", {})[gname] = rows[a]
    gt_diffs = [np.abs(gt_seq[i+1] - gt_seq[i]) for i in range(len(gt_seq)-1)]
    gt_mag = float(np.mean([d.mean() for d in gt_diffs]))
    for a in ARMS:
        seq = disp_seq[a]
        diffs = [np.abs(seq[i+1] - seq[i]) for i in range(len(seq)-1)]
        mag = float(np.mean([d.mean() for d in diffs]))
        err = float(np.mean([np.abs(d - g).mean() for d, g in zip(diffs, gt_diffs)]))
        result["motion_disp36"][a] = {"diff_mag": round(mag, 4),
                                      "ratio_vs_gt": round(mag / gt_mag, 4),
                                      "diff_err_vs_gt": round(err, 4)}
    result["motion_disp36"]["gt_diff_mag"] = round(gt_mag, 4)
    json.dump(result, open(os.path.join(OUT, "summary_offline2.json"), "w"),
              ensure_ascii=False, indent=1)
    for a in ARMS:
        print(a, "eval15", result["arms"][a]["eval15"],
              "disp36", result["arms"][a]["disp36"],
              "motion", result["motion_disp36"][a])
    print("OFFLINE2_DONE")

if __name__ == "__main__":
    main()
