#!/usr/bin/env python3
"""O2 FLUX refine GPU arms (sub2). Same input/mask/composite/ego as o2_flux.py.
Single-variable arms on eval15:
  s03, s05          strength 0.3 / 0.5 (prompt/steps4/guidance0 unchanged)
  s015              only if both s03/s05 below input baseline (trend check)
  prompt_best       continuity prompt at best of s03/s05 (else unchanged)
  steps8_best       num_inference_steps 8 at best of s03/s05 (else unchanged)
For every generated cand, also evaluate pre-ego composite variants on the
same cand (no extra inference): raw mask composite (original), blend50
(alpha .5 inside mask), feather16 (distance ramp), dilate5 (composite region
dilated 5px beyond repair mask; possible now because raw cand is saved).
Raw cand PNGs saved for all arms. Best arm overall (eval15 SSIM) then run on
disp50 with its exact settings/composite; disp50 input baseline also computed.
"""
import json, os, sys
import numpy as np
from PIL import Image
ROOT = "/mnt/hdd/suhlee/o2-flux-refine-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT = os.path.join(ROOT, "out_gpu")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("SSL_CERT_FILE", "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("HF_HOME", "/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache")
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
import cv2

def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

def prompt_for(name, variant="base"):
    if "rain" in name: w = "rainy day, wet road"
    elif "cloudy" in name: w = "cloudy day"
    elif "sunset" in name: w = "sunset"
    else: w = "clear sunny day"
    if variant == "continuity":
        return ("seamless continuation of the exact same street scene, same road "
                "surface and lane markings, same buildings, trees and lighting, "
                "third person view of a car driving on a city street, seen from "
                f"behind and above, photorealistic, {w}")
    return ("third person view of a car driving on a city street, seen from behind "
            f"and above, photorealistic, {w}")

def composites(base_pre, cand, mask):
    out = {}
    pre = base_pre.copy(); pre[mask] = cand[mask]; out["raw"] = pre
    b, c = base_pre.astype(np.float32), cand.astype(np.float32)
    blend = b.copy(); blend[mask] = 0.5 * b[mask] + 0.5 * c[mask]
    out["blend50"] = np.clip(np.round(blend), 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(dist / 16, 0, 1)[..., None].astype(np.float32)
    out["feather16"] = np.clip(np.round((1 - alpha) * b + alpha * c), 0, 255).astype(np.uint8)
    dil = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    pre2 = base_pre.copy(); pre2[dil] = cand[dil]; out["dilate5"] = pre2
    return out

def aggregate(rows):
    agg = {"n": len(rows)}
    for k in ("ssim", "psnr", "edge", "hole_psnr", "input_ssim"):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        agg[k] = round(float(np.mean(vals)), 4) if vals else None
    return agg

def run_arm(pipe, jobs, arm, strength, prompt_variant, steps, apply_ego, metrics,
            save_finals=True):
    import torch
    comp_rows = {}
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        hole, gt, base_pre = d["hole"], d["gt"], d["base_pre"]
        mask = repair_mask(hole)
        gen = pipe(prompt=prompt_for(pid, prompt_variant),
                   image=Image.fromarray(base_pre),
                   mask_image=Image.fromarray((mask * 255).astype(np.uint8)),
                   num_inference_steps=steps, guidance_scale=0.0,
                   max_sequence_length=256, strength=strength,
                   generator=torch.Generator("cuda").manual_seed(0)).images[0]
        cand = np.asarray(gen.resize((768, 432)))
        Image.fromarray(cand).save(os.path.join(OUT, f"{pid}_{arm}_cand.png"))
        base_final = apply_ego(base_pre)
        mb = metrics(base_final, gt, hole)
        for cname, pre in composites(base_pre, cand, mask).items():
            final = apply_ego(pre)
            m = metrics(final, gt, hole)
            comp_rows.setdefault(cname, []).append(
                {"id": pid, "ssim": m.get("ssim_gt"), "psnr": m.get("psnr_gt"),
                 "edge": m.get("edge_f1_gt"), "hole_psnr": m.get("hole_psnr"),
                 "input_ssim": mb.get("ssim_gt")})
            if save_finals:
                Image.fromarray(final).save(
                    os.path.join(OUT, f"{pid}_{arm}_{cname}.png"))
        print(arm, pid, "input", mb.get("ssim_gt"), "raw",
              comp_rows["raw"][-1]["ssim"], flush=True)
    return {c: {"agg": aggregate(r), "rows": r} for c, r in comp_rows.items()}

def main():
    import torch
    from diffusers import FluxInpaintPipeline
    from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics
    pipe = FluxInpaintPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    summary = {"arms": {}}
    def do(arm, strength, variant="base", steps=4, jobs=EVAL15, key=None):
        res = run_arm(pipe, jobs, arm, strength, variant, steps, apply_ego, metrics)
        summary["arms"][key or arm] = {
            "strength": strength, "prompt": variant, "steps": steps,
            "composites": {c: v["agg"] for c, v in res.items()},
            "rows": {c: v["rows"] for c, v in res.items()}}
        print("ARM", key or arm, {c: v["agg"] for c, v in res.items()}, flush=True)
        json.dump(summary, open(os.path.join(OUT, "summary_gpu.json"), "w"),
                  ensure_ascii=False, indent=1)
        return res
    r03 = do("s03", 0.3)
    r05 = do("s05", 0.5)
    input_ssim = r03["raw"]["agg"]["input_ssim"]
    best_strength = 0.3 if r03["raw"]["agg"]["ssim"] >= r05["raw"]["agg"]["ssim"] else 0.5
    best_raw = max(r03["raw"]["agg"]["ssim"], r05["raw"]["agg"]["ssim"])
    summary["input_eval15_ssim"] = input_ssim
    summary["best_strength_s03_s05"] = best_strength
    if best_raw < input_ssim:
        do("s015", 0.15)
    do(f"prompt_s{best_strength}", best_strength, variant="continuity")
    do(f"steps8_s{best_strength}", best_strength, steps=8)
    # best overall arm+composite on eval15 -> disp50 with exact settings
    best = None
    for arm, info in summary["arms"].items():
        for cname, agg in info["composites"].items():
            if best is None or agg["ssim"] > best[2]:
                best = (arm, cname, agg["ssim"], info)
    summary["best_eval15"] = {"arm": best[0], "composite": best[1], "ssim": best[2]}
    print("BEST_EVAL15", summary["best_eval15"], flush=True)
    info = best[3]
    # rerun generation on disp50 (cand not cached for disp), keep only chosen
    # composite in summary but save all finals for inspection
    res = run_arm(pipe, DISP, f"disp50_{best[0]}", info["strength"],
                  info["prompt"], info["steps"], apply_ego, metrics)
    summary["disp50"] = {"arm": best[0], "composite": best[1],
                         "composites": {c: v["agg"] for c, v in res.items()},
                         "rows": {c: v["rows"] for c, v in res.items()}}
    print("DISP50", summary["disp50"]["composites"], flush=True)
    json.dump(summary, open(os.path.join(OUT, "summary_gpu.json"), "w"),
              ensure_ascii=False, indent=1)
    print("GPU_REFINE_DONE best", summary["best_eval15"])

if __name__ == "__main__":
    main()
