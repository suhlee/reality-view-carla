#!/usr/bin/env python3
"""Media for mask (core) + hires arms: disp50 generation (reuse eval15
candidates) + contact/video via gpu_o2_flux_next.make_media."""
import json, os, sys
sys.path.insert(0, "/mnt/hdd/suhlee/o2-flux-next-20261230/code")
os.chdir("/mnt/hdd/suhlee/o2-flux-next-20261230")
import torch
from diffusers import FluxInpaintPipeline
import gpu_o2_flux_next as G
from geo_depth_o_boundary_color import DISP, apply_ego, metrics

ARMS = [("core_s015", "hole_a30"), ("core_s03", "feather48_a30"),
        ("hires_s07", "feather48_a30")]
pipe = FluxInpaintPipeline.from_pretrained(
    "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)
out = {}
for arm, comp in ARMS:
    res, _, secs = G.run_arm(pipe, DISP, arm, apply_ego, metrics,
                             only_composite=comp)
    agg = res[comp]["agg"]
    media = G.make_media(arm, comp, apply_ego)
    out[arm] = {"composite": comp, "disp50": agg, "seconds": secs,
                "media": media}
    print("DONE", arm, comp, agg, media, flush=True)
json.dump(out, open("/mnt/hdd/suhlee/o2-flux-next-20261230/"
                    "mask_hires_media_summary.json", "w"),
          ensure_ascii=False, indent=1)
print("ALL_DONE", flush=True)
