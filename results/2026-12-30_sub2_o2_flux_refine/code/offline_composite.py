#!/usr/bin/env python3
"""O2 FLUX refine, offline composite arms (CPU only, no GPU).
Reuses existing strength0.7 finals (eval15 15 + disp 36) + o-sdxl-repair cache.
Arms (single variable vs s0.7 final):
  input        apply_ego(base_pre) baseline (expect eval15 SSIM 0.6746)
  s07          existing final (expect 0.6177)
  blend_aXX    alpha blend input*(1-a)+s07*a inside repair mask, a=.15/.3/.5/.7
  hole_only    s07 only inside hole (dilate9 ring restored to input)
  erode5/erode9 composite region = repair mask eroded 5/9px
  feather8/16  alpha ramp by distance inside mask (0 at edge ->1 at 8/16px)
  dilate note  dilation beyond repair mask impossible offline: raw FLUX cand
               was not saved, final outside mask == input by construction.
Observed-preservation recheck: final vs input outside mask diff stats.
Background motion: disp36 consecutive frames, frame-diff magnitude ratio vs GT
and diff-error vs GT diff.
"""
import json, os, sys
import numpy as np
from PIL import Image
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = "/mnt/hdd/suhlee/o2-flux-refine-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT07 = "/mnt/hdd/suhlee/c-flux-sd3-20261229/out_o2_flux"
OUT = os.path.join(ROOT, "out_offline")
os.makedirs(OUT, exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
import cv2
from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics

def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

ARMS = ["input", "s07", "blend_a15", "blend_a30", "blend_a50", "blend_a70",
        "hole_only", "erode5", "erode9", "feather8", "feather16"]

def make_arms(inp, fin, hole, mask):
    arms = {"input": inp, "s07": fin}
    f_in, f_fin = inp.astype(np.float32), fin.astype(np.float32)
    for a in (0.15, 0.3, 0.5, 0.7):
        out = f_in.copy()
        out[mask] = (1 - a) * f_in[mask] + a * f_fin[mask]
        arms[f"blend_a{int(a*100):02d}"] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    for name, region in [("hole_only", hole),
                         ("erode5", cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0),
                         ("erode9", cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)]:
        out = inp.copy(); out[region] = fin[region]; arms[name] = out
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    for w in (8, 16):
        alpha = np.clip(dist / w, 0, 1)[..., None].astype(np.float32)
        out = (1 - alpha) * f_in + alpha * f_fin
        arms[f"feather{w}"] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return arms

def main():
    groups = {"eval15": EVAL15, "disp36": DISP[:36]}
    result = {"arms": {}, "preservation": {}, "motion_disp36": {}}
    disp_seq = {a: [] for a in ARMS}; gt_seq = []
    for gname, jobs in groups.items():
        rows = {a: [] for a in ARMS}; pres = []
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            hole, gt, base_pre = d["hole"], d["gt"], d["base_pre"]
            mask = repair_mask(hole)
            fin = np.asarray(Image.open(os.path.join(
                OUT07, f"{pid}_o2flux_s0.7.png")).convert("RGB"))
            inp = apply_ego(base_pre)
            # preservation: outside repair mask, final should equal input
            diff = np.abs(fin.astype(int) - inp.astype(int))
            outside = ~mask
            pres.append({"id": pid,
                         "outside_maxdiff": int(diff[outside].max()),
                         "outside_frac_diff": round(float((diff[outside].max(axis=1) > 0).mean()), 6),
                         "hole_frac": round(float(hole.mean()), 4),
                         "mask_frac": round(float(mask.mean()), 4)})
            arms = make_arms(inp, fin, hole, mask)
            for a in ARMS:
                m = metrics(arms[a], gt, hole)
                rows[a].append({"id": pid, "ssim": m.get("ssim_gt"),
                                "psnr": m.get("psnr_gt"), "edge": m.get("edge_f1_gt"),
                                "hole_psnr": m.get("hole_psnr")})
                if gname == "disp36":
                    disp_seq[a].append(arms[a].astype(np.float32))
                if a in ("input",) or (gname == "eval15"):
                    pass
            if gname == "disp36":
                gt_seq.append(gt.astype(np.float32))
            # save eval15 arm images for media / inspection
            if gname == "eval15":
                for a in ARMS:
                    Image.fromarray(arms[a]).save(os.path.join(OUT, f"{pid}_{a}.png"))
                Image.fromarray(gt).save(os.path.join(OUT, f"{pid}_gt.png"))
            print(gname, pid, "input", rows["input"][-1]["ssim"],
                  "s07", rows["s07"][-1]["ssim"], flush=True)
        result["preservation"][gname] = {
            "outside_maxdiff_max": max(p["outside_maxdiff"] for p in pres),
            "outside_frac_diff_mean": round(float(np.mean([p["outside_frac_diff"] for p in pres])), 6),
            "hole_frac_mean": round(float(np.mean([p["hole_frac"] for p in pres])), 4),
            "mask_frac_mean": round(float(np.mean([p["mask_frac"] for p in pres])), 4),
            "rows": pres}
        for a in ARMS:
            agg = {"n": len(rows[a])}
            for k in ("ssim", "psnr", "edge", "hole_psnr"):
                agg[k] = round(float(np.mean([r[k] for r in rows[a]])), 4)
            result["arms"].setdefault(a, {})[gname] = agg
            result["arms"][a].setdefault("rows", {})[gname] = rows[a]
    # background motion on disp36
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
    json.dump(result, open(os.path.join(OUT, "summary_offline.json"), "w"),
              ensure_ascii=False, indent=1)
    for a in ARMS:
        e, d36 = result["arms"][a]["eval15"], result["arms"][a]["disp36"]
        print(a, "eval15", e, "disp36", d36, "motion", result["motion_disp36"][a])
    print("preservation", {g: {k: v for k, v in p.items() if k != "rows"}
                           for g, p in result["preservation"].items()})
    print("OFFLINE_DONE")

if __name__ == "__main__":
    main()
