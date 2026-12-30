#!/usr/bin/env python3
"""O2 FLUX ratio grid (Lee 2026-12-30 02:00 "다른 비율로 여러 조합").
Offline CPU composite sweep reusing strength0.7 outputs:
- mask blend alpha fine grid
- mask feather width x alpha
- hole-only blend alpha
- hole feather width x alpha
- two-zone hole alpha / ring alpha
- distance-ramp power variants
Eval15 + disp36, metrics SSIM/PSNR/edge/hole_psnr + disp motion.
Saves frames for top arms (eval15 best, balanced best) for media."""
import json, os, sys, time
import numpy as np
from PIL import Image
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = "/mnt/hdd/suhlee/o2-flux-refine-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT07 = "/mnt/hdd/suhlee/c-flux-sd3-20261229/out_o2_flux"
OUT = os.path.join(ROOT, "out_ratio_grid")
os.makedirs(OUT, exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
import cv2
cv2.setNumThreads(4)
from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics

def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

# arm spec: name -> (kind, params)
SPECS = {"input": ("input", {}), "s07_orig": ("mask", {"a": 1.0})}
for a in (0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15,0.16,0.18,0.20,0.22,0.25):
    SPECS[f"mask_a{int(round(a*100)):02d}"] = ("mask", {"a": a})
for w in (4,8,12,16,24,32,48):
    for a in (0.05,0.10,0.15,0.20,0.30):
        SPECS[f"feather{w}_a{int(a*100):02d}"] = ("feather", {"w": w, "a": a})
for a in (0.05,0.08,0.10,0.12,0.15,0.18,0.20,0.25,0.30,0.40):
    SPECS[f"hole_a{int(round(a*100)):02d}"] = ("hole", {"a": a})
for w in (4,8,16,24,32):
    for a in (0.10,0.15,0.20,0.30):
        SPECS[f"holefeather{w}_a{int(a*100):02d}"] = ("holefeather", {"w": w, "a": a})
for ah in (0.05,0.10,0.15,0.20,0.30):
    for ar in (0.02,0.05):
        SPECS[f"twozone_h{int(ah*100):02d}_r{int(ar*100):02d}"] = ("twozone", {"ah": ah, "ar": ar})
for pw in (0.5,2.0):
    for a in (0.15,0.30):
        SPECS[f"feather16pow{pw}_a{int(a*100):02d}"] = ("featherpow", {"w":16,"a":a,"p":pw})

def alpha_map(spec, hole, mask, dist_mask, dist_hole):
    kind, prm = spec
    if kind == "input":
        return None
    if kind == "mask":
        return (mask * prm["a"]).astype(np.float32)
    if kind == "hole":
        return (hole * prm["a"]).astype(np.float32)
    if kind == "feather":
        return (np.clip(dist_mask / prm["w"], 0, 1) * prm["a"]).astype(np.float32)
    if kind == "holefeather":
        return (np.clip(dist_hole / prm["w"], 0, 1) * prm["a"]).astype(np.float32)
    if kind == "twozone":
        ring = mask & ~hole
        return (hole * prm["ah"] + ring * prm["ar"]).astype(np.float32)
    if kind == "featherpow":
        return ((np.clip(dist_mask / prm["w"], 0, 1) ** prm["p"]) * prm["a"]).astype(np.float32)
    raise ValueError(kind)

def render(inp, fin, amap):
    if amap is None:
        return inp
    out = inp.astype(np.float32) + amap[..., None] * (fin.astype(np.float32) - inp.astype(np.float32))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def load(pid):
    d = np.load(os.path.join(CACHE, pid + ".npz"))
    hole, gt, base_pre = d["hole"].astype(bool), d["gt"], d["base_pre"]
    mask = repair_mask(hole)
    fin = np.asarray(Image.open(os.path.join(OUT07, f"{pid}_o2flux_s0.7.png")).convert("RGB"))
    inp = apply_ego(base_pre)
    dist_mask = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist_hole = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 5)
    return hole, gt, mask, fin, inp, dist_mask, dist_hole

def main():
    t0 = time.time()
    groups = {"eval15": EVAL15, "disp36": DISP[:36]}
    rows = {a: {g: [] for g in groups} for a in SPECS}
    motion = {a: {"mag": [], "err": []} for a in SPECS}
    prev = {}; prev_gt = None; gt_mags = []
    for gname, jobs in groups.items():
        prev = {}; prev_gt = None
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            hole, gt, mask, fin, inp, dm, dh = load(pid)
            gt_f = gt.astype(np.float32)
            gt_diff = None
            if gname == "disp36" and prev_gt is not None:
                gt_diff = np.abs(gt_f - prev_gt)
                gt_mags.append(float(gt_diff.mean()))
            for name, spec in SPECS.items():
                img = render(inp, fin, alpha_map(spec, hole, mask, dm, dh))
                m = metrics(img, gt, hole)
                rows[name][gname].append({"id": pid, "ssim": m.get("ssim_gt"),
                    "psnr": m.get("psnr_gt"), "edge": m.get("edge_f1_gt"),
                    "hole_psnr": m.get("hole_psnr")})
                if gname == "disp36":
                    f = img.astype(np.float32)
                    if name in prev and gt_diff is not None:
                        diff = np.abs(f - prev[name])
                        motion[name]["mag"].append(float(diff.mean()))
                        motion[name]["err"].append(float(np.abs(diff - gt_diff).mean()))
                    prev[name] = f
            if gname == "disp36":
                prev_gt = gt_f
            print(gname, pid, "elapsed", round(time.time()-t0,1), flush=True)
    gt_mag = float(np.mean(gt_mags))
    result = {"arms": {}, "gt_diff_mag": round(gt_mag,4), "n_arms": len(SPECS)}
    for name in SPECS:
        entry = {}
        for gname in groups:
            agg = {"n": len(rows[name][gname])}
            for k in ("ssim","psnr","edge","hole_psnr"):
                agg[k] = round(float(np.mean([r[k] for r in rows[name][gname]])), 4)
            entry[gname] = agg
        entry["motion_disp36"] = {
            "ratio_vs_gt": round(float(np.mean(motion[name]["mag"]))/gt_mag,4),
            "diff_err_vs_gt": round(float(np.mean(motion[name]["err"])),4)}
        entry["balanced"] = round((entry["eval15"]["ssim"] + entry["disp36"]["ssim"])/2, 4)
        result["arms"][name] = entry
    ranked_eval = sorted(result["arms"], key=lambda a: -result["arms"][a]["eval15"]["ssim"])
    ranked_bal = sorted(result["arms"], key=lambda a: -result["arms"][a]["balanced"])
    result["ranked_eval15"] = ranked_eval
    result["ranked_balanced"] = ranked_bal
    json.dump(result, open(os.path.join(OUT,"summary_ratio_grid.json"),"w"), ensure_ascii=False, indent=1)
    # save frames for top arms for media
    keep = []
    for a in ranked_eval[:3] + ranked_bal[:3] + ["input"]:
        if a not in keep: keep.append(a)
    result["media_arms"] = keep
    json.dump(result, open(os.path.join(OUT,"summary_ratio_grid.json"),"w"), ensure_ascii=False, indent=1)
    for gname, jobs in groups.items():
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            hole, gt, mask, fin, inp, dm, dh = load(pid)
            Image.fromarray(gt).save(os.path.join(OUT, f"{pid}_gt.png"))
            for name in keep:
                img = render(inp, fin, alpha_map(SPECS[name], hole, mask, dm, dh))
                Image.fromarray(img).save(os.path.join(OUT, f"{pid}_{name}.png"))
    for name in ranked_eval[:15]:
        e = result["arms"][name]
        print(name, "eval15", e["eval15"], "disp36", e["disp36"], "bal", e["balanced"], "motion", e["motion_disp36"])
    print("input", result["arms"]["input"])
    print("RATIO_GRID_DONE", round(time.time()-t0,1))

if __name__ == "__main__":
    main()
