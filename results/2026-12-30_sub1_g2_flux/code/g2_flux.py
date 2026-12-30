#!/usr/bin/env python3
"""G2 FLUX: G default render (base_s1, depth1920+alpha0+scale08+cap300k)
+ FluxImg2ImgPipeline(schnell) low-strength correction, mirror of O2 FLUX.
Lee 지시 2026-12-30 02:36 KST. Model unsloth/FLUX.1-schnell mirror
(hash-verified vs black-forest-labs Apache-2.0 on sub2 2026-12-29)."""
import json, os, sys, time
import numpy as np
from PIL import Image

ROOT = "/mnt/data/suhlee/g2-flux-20261230"
OUT = os.path.join(ROOT, "out_g2_flux")
IMG = "/mnt/data/suhlee/g-plan-20261227/out_g_headfeat_data/img_eval_feat_view"
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "hf-cache"))
for p in ["/mnt/data/suhlee/g-plan-20261227/code", os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)

def prompt_for(name):
    if "rain" in name: w = "rainy day, wet road"
    elif "cloudy" in name: w = "cloudy day"
    elif "sunset" in name: w = "sunset"
    else: w = "clear sunny day"
    return ("third person view of a car driving on a city street, seen from behind "
            f"and above, photorealistic, {w}")

def agg(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return round(float(np.mean(vals)), 4) if vals else None

def main():
    import torch
    from diffusers import FluxImg2ImgPipeline
    from geo_depth_common import EVAL15, DISP, load_gt
    from geo_ego_separated import composite_ego_opaque
    from sdxl_lora_train import image_metrics
    def met(img, gt):
        m = image_metrics(img, gt, gt); m.pop("ssim_bev", None); return m
    t0 = time.time()
    pipe = FluxImg2ImgPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print("pipe loaded", round(time.time()-t0,1), "s", flush=True)
    summary = {"model": "unsloth/FLUX.1-schnell (mirror, hash-verified)",
               "input": "G default base_s1 render img_eval_feat_view",
               "arms": {}}
    def run_group(jobs, strength, save=False):
        rows = []
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            base = np.asarray(Image.open(os.path.join(IMG, pid+"_base_s1.png")).convert("RGB").resize((768,432)))
            gt = load_gt(run, idx)
            ts = time.time()
            gen = pipe(prompt=prompt_for(pid), image=Image.fromarray(base),
                       num_inference_steps=4, guidance_scale=0.0,
                       max_sequence_length=256, strength=strength,
                       generator=torch.Generator("cuda").manual_seed(0)).images[0]
            cand = np.asarray(gen.resize((768,432))).astype(np.float32)
            row = {"id": pid, "sec": round(time.time()-ts,2)}
            mb = met(base, gt); row["input_ssim"] = mb.get("ssim_gt")
            for name, a in (("raw",1.0),("blend25",0.25),("blend50",0.5)):
                comp = composite_ego_opaque(((1-a)*base.astype(np.float32)+a*cand).clip(0,255).astype(np.uint8))
                m = met(comp, gt)
                row[name+"_ssim"] = m.get("ssim_gt"); row[name+"_psnr"] = m.get("psnr_gt")
                row[name+"_edge"] = m.get("edge_f1_gt")
                if save:
                    Image.fromarray(comp).save(os.path.join(OUT, f"{pid}_g2flux_s{strength}_{name}.png"))
            rows.append(row)
            print(pid, row["input_ssim"], "->", row["raw_ssim"], row["blend50_ssim"], flush=True)
        return rows
    best = None
    for strength in (0.15, 0.3):
        rows = run_group(EVAL15, strength, save=True)
        a = {k: agg(rows, k) for k in ("input_ssim","raw_ssim","blend25_ssim","blend50_ssim","blend50_psnr","blend50_edge","sec")}
        summary["arms"][str(strength)] = {"eval15": a, "rows": rows}
        print("strength", strength, a, flush=True)
        cand_best = max(a["raw_ssim"], a["blend25_ssim"], a["blend50_ssim"])
        if best is None or cand_best > best[1]: best = (strength, cand_best)
    summary["best_strength"] = best[0]
    rows = run_group(DISP, best[0], save=True)
    summary["disp50"] = {"agg": {k: agg(rows,k) for k in ("input_ssim","raw_ssim","blend25_ssim","blend50_ssim","sec")}, "rows": rows}
    print("disp50", summary["disp50"]["agg"], flush=True)
    json.dump(summary, open(os.path.join(OUT,"summary_g2_flux.json"),"w"), ensure_ascii=False, indent=1)
    print("G2_FLUX_DONE best", best, flush=True)

if __name__ == "__main__":
    main()
