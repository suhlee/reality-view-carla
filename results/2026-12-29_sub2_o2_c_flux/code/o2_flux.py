#!/usr/bin/env python3
"""O2 FLUX: O hybrid screen (base_pre) + FluxInpaintPipeline(schnell).
Same input/mask/composite/ego as O2 SDXL (geo_depth_o_sdxl_repair.py),
generation body only changed to FLUX.1-schnell.
Model: unsloth/FLUX.1-schnell mirror, LFS hashes verified identical to
black-forest-labs/FLUX.1-schnell (Apache-2.0) on 2026-12-29.
"""
import json, os, sys
import numpy as np
from PIL import Image

ROOT = "/mnt/hdd/suhlee/c-flux-sd3-20261229"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT = os.path.join(ROOT, "out_o2_flux")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("SSL_CERT_FILE", os.path.join(ROOT, "ca-bundle-lge.pem"))
os.environ.setdefault("REQUESTS_CA_BUNDLE", os.path.join(ROOT, "ca-bundle-lge.pem"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "hf-cache"))
for p in ["/mnt/hdd/suhlee/o-mesh-fill-20261228/code",
          "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          "/mnt/hdd/suhlee/o-hole-reduce-20261228/code",
          "/mnt/hdd/suhlee/o-pixel-texture-20261228/code",
          "/mnt/hdd/suhlee/o-neural-texture-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)

def repair_mask(hole, lod, far=False):
    import cv2
    m = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if far:
        m = m | ((~hole) & (lod >= 1.5))
    return m

def prompt_for(name):
    if "rain" in name: w = "rainy day, wet road"
    elif "cloudy" in name: w = "cloudy day"
    elif "sunset" in name: w = "sunset"
    else: w = "clear sunny day"
    return ("third person view of a car driving on a city street, seen from behind "
            f"and above, photorealistic, {w}")

def main():
    import torch
    from diffusers import FluxInpaintPipeline
    from geo_depth_o_boundary_color import EVAL15, DISP, VAL29, apply_ego, metrics
    pipe = FluxInpaintPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    groups = {"eval15": EVAL15, "disp50": DISP, "val29": VAL29}
    summary = {"model": "unsloth/FLUX.1-schnell (mirror, hash-verified)",
               "input": "o-sdxl-repair cache base_pre + repair_mask(hole)",
               "strengths": {}}
    # strength sweep on eval15, then best on disp50+val29
    best = None
    for strength in (0.7, 0.85, 1.0):
        rows = run_group(pipe, EVAL15, strength, apply_ego, metrics, save=True)
        agg = aggregate(rows)
        summary["strengths"][str(strength)] = {"eval15": agg, "rows": rows}
        print("strength", strength, agg, flush=True)
        if best is None or agg["ssim"] > best[1]:
            best = (strength, agg["ssim"])
    summary["best_strength"] = best[0]
    for gname in ("disp50", "val29"):
        rows = run_group(pipe, groups[gname], best[0], apply_ego, metrics,
                         save=(gname == "disp50"))
        summary[gname] = {"agg": aggregate(rows), "rows": rows}
        print(gname, summary[gname]["agg"], flush=True)
    json.dump(summary, open(os.path.join(OUT, "summary_o2_flux.json"), "w"),
              ensure_ascii=False, indent=1)
    print("O2_FLUX_DONE best", best)

def aggregate(rows):
    def mean(k):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        return round(float(np.mean(vals)), 4) if vals else None
    return {"n": len(rows), "ssim": mean("ssim"), "input_ssim": mean("input_ssim"),
            "psnr": mean("psnr"), "edge": mean("edge")}

def run_group(pipe, jobs, strength, apply_ego, metrics, save=False):
    import torch
    rows = []
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        tri, hole, lod, gt, base_pre = d["tri"], d["hole"], d["lod"], d["gt"], d["base_pre"]
        mask = repair_mask(hole, lod, far=False)
        gen = pipe(prompt=prompt_for(pid), image=Image.fromarray(base_pre),
                   mask_image=Image.fromarray((mask * 255).astype(np.uint8)),
                   num_inference_steps=4, guidance_scale=0.0,
                   max_sequence_length=256, strength=strength,
                   generator=torch.Generator("cuda").manual_seed(0)).images[0]
        cand = np.asarray(gen.resize((768, 432)))
        pre = base_pre.copy(); pre[mask] = cand[mask]
        final = apply_ego(pre)
        base_final = apply_ego(base_pre)
        m = metrics(final, gt, hole)
        mb = metrics(base_final, gt, hole)
        row = {"id": pid, "run": run, "index": idx,
               "hole_frac": round(float(hole.mean()), 4),
               "mask_frac": round(float(mask.mean()), 4),
               "input_ssim": mb.get("ssim_gt") if isinstance(mb, dict) else None,
               "ssim": m.get("ssim_gt") if isinstance(m, dict) else None,
               "psnr": m.get("psnr_gt") if isinstance(m, dict) else None,
               "edge": m.get("edge_f1_gt") if isinstance(m, dict) else None,
               "metrics": m, "input_metrics": mb}
        rows.append(row)
        if save:
            Image.fromarray(final).save(os.path.join(OUT, f"{pid}_o2flux_s{strength}.png"))
            pair = Image.new("RGB", (1024, 288))
            pair.paste(Image.fromarray(gt).resize((512, 288)), (0, 0))
            pair.paste(Image.fromarray(final).resize((512, 288)), (512, 0))
            pair.save(os.path.join(OUT, f"pair_{pid}_s{strength}.png"))
        print(pid, row["input_ssim"], "->", row["ssim"], flush=True)
    return rows

if __name__ == "__main__":
    main()
