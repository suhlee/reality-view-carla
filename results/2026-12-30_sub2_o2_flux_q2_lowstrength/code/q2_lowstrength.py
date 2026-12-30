#!/usr/bin/env python3
"""Q2 low-strength direct generation + best composites (O2 FLUX queue).
Strengths 0.05..0.25 on eval15, raw cand saved, composites:
mask / blend25 / blend50 / feather48_a30 / holefeather32_a30 / Q1 winner
(freq lv5 li90 hg100 feather48_a30). Best arm+composite -> disp50.
Also rechecks strength 0.3 vs 0.5 cand identity on eval15 (4-step discretisation).
Gate: eval15 dSSIM>=+0.01 vs input 0.6746, edge>=80%, disp50 no drop.
"""
import json, os, sys, time
import numpy as np
from PIL import Image, ImageDraw
ROOT = "/mnt/hdd/suhlee/o2-flux-queue-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT = os.path.join(ROOT, "q2_lowstrength")
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
os.environ.setdefault("SSL_CERT_FILE", "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("HF_HOME", "/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache")
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work"), os.path.join(ROOT, "code")]:
    sys.path.insert(0, p)
import cv2
from q1_freq_blend import freq_mix, SCENES
# q1_freq_blend is an offline CPU module and hides CUDA at import time.
# Q2 is the GPU stage, so restore GPU 0 before torch is first imported.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

def prompt_for(name):
    if "rain" in name: w = "rainy day, wet road"
    elif "cloudy" in name: w = "cloudy day"
    elif "sunset" in name: w = "sunset"
    else: w = "clear sunny day"
    return ("third person view of a car driving on a city street, seen from behind "
            f"and above, photorealistic, {w}")

def composites(inp, raw_final, hole, mask):
    dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dh = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 5)
    b, c = inp.astype(np.float32), raw_final.astype(np.float32)
    def alpha(a):
        return np.clip(np.round(b + a[..., None] * (c - b)), 0, 255).astype(np.uint8)
    out = {"mask": alpha(mask.astype(np.float32)),
           "blend25": alpha(mask.astype(np.float32) * 0.25),
           "blend50": alpha(mask.astype(np.float32) * 0.50),
           "feather48_a30": alpha(np.clip(dm / 48.0, 0, 1) * 0.30),
           "holefeather32_a30": alpha(np.clip(dh / 32.0, 0, 1) * 0.30)}
    f = freq_mix(b, c, 5, 0.90, 1.00)
    a = np.clip(dm / 48.0, 0, 1) * 0.30
    out["q1winner"] = np.clip(np.round(b + a[..., None] * (f - b)), 0, 255).astype(np.uint8)
    return out

def label(im, text):
    im = im.copy(); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    dr.text((4, 3), text, fill=(255, 255, 0))
    return im

def main():
    import torch
    from diffusers import FluxInpaintPipeline
    from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics
    # The metrics module also hides CUDA at import time; restore GPU 0
    # before moving the FLUX pipeline to CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.time()
    pipe = FluxInpaintPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    summary = {"arms": {}}

    def run(jobs, arm, strength, save_media=False):
        rows = {}
        for run_name, idx in jobs:
            pid = f"{run_name}_frame_{idx:06d}"
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            hole, gt, base_pre = d["hole"].astype(bool), d["gt"], d["base_pre"]
            mask = repair_mask(hole)
            ts = time.time()
            gen = pipe(prompt=prompt_for(pid), image=Image.fromarray(base_pre),
                       mask_image=Image.fromarray((mask * 255).astype(np.uint8)),
                       num_inference_steps=4, guidance_scale=0.0,
                       max_sequence_length=256, strength=strength,
                       generator=torch.Generator("cuda").manual_seed(0)).images[0]
            cand = np.asarray(gen.resize((768, 432)))
            Image.fromarray(cand).save(os.path.join(OUT, "frames", f"{pid}_{arm}_cand.png"))
            pre = base_pre.copy(); pre[mask] = cand[mask]
            raw_final = apply_ego(pre); inp = apply_ego(base_pre)
            mb = metrics(inp, gt, hole)
            for cname, img in composites(inp, raw_final, hole, mask).items():
                m = metrics(img, gt, hole)
                rows.setdefault(cname, []).append(
                    {"id": pid, "ssim": m.get("ssim_gt"), "psnr": m.get("psnr_gt"),
                     "edge": m.get("edge_f1_gt"), "input_ssim": mb.get("ssim_gt"),
                     "gen_s": round(time.time() - ts, 2)})
                if save_media:
                    Image.fromarray(img).save(os.path.join(
                        OUT, "frames", f"{pid}_{arm}_{cname}.png"))
            print(arm, pid, "input", mb.get("ssim_gt"), flush=True)
        agg = {}
        for cname, r in rows.items():
            agg[cname] = {"n": len(r), **{
                k: round(float(np.mean([x[k] for x in r])), 4)
                for k in ("ssim", "psnr", "edge", "input_ssim", "gen_s")}}
        return agg

    for s in (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.25, 0.30, 0.50):
        arm = f"s{int(round(s*100)):03d}"
        agg = run(EVAL15, arm, s)
        summary["arms"][arm] = {"strength": s, "composites": agg}
        print("ARM", arm, agg, flush=True)
        json.dump(summary, open(os.path.join(OUT, "summary_q2.json"), "w"),
                  ensure_ascii=False, indent=1)
    # 0.3 vs 0.5 cand identity
    same = 0
    for run_name, idx in EVAL15:
        pid = f"{run_name}_frame_{idx:06d}"
        a = np.asarray(Image.open(os.path.join(OUT, "frames", f"{pid}_s030_cand.png")))
        b = np.asarray(Image.open(os.path.join(OUT, "frames", f"{pid}_s050_cand.png")))
        same += int(np.array_equal(a, b))
    summary["s030_s050_identical"] = f"{same}/{len(EVAL15)}"
    best = None
    for arm, info in summary["arms"].items():
        if arm in ("s030", "s050"):
            continue
        for cname, agg in info["composites"].items():
            if best is None or agg["ssim"] > best[2]:
                best = (arm, cname, agg["ssim"], info["strength"])
    summary["best_eval15"] = {"arm": best[0], "composite": best[1],
                              "ssim": best[2], "strength": best[3]}
    print("BEST", summary["best_eval15"], "identical", summary["s030_s050_identical"],
          flush=True)
    agg = run(DISP, f"disp50_{best[0]}", best[3], save_media=True)
    summary["disp50"] = {"arm": best[0], "composite": best[1], "composites": agg}
    # media: contact GT|input|best on SCENES (eval15 best frames regenerated
    # from saved cand), video GT|best disp50
    rows_img = []
    for pid in SCENES:
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        hole, gt, base_pre = d["hole"].astype(bool), d["gt"], d["base_pre"]
        mask = repair_mask(hole)
        cand = np.asarray(Image.open(os.path.join(
            OUT, "frames", f"{pid}_{best[0]}_cand.png")).convert("RGB"))
        pre = base_pre.copy(); pre[mask] = cand[mask]
        img = composites(apply_ego(base_pre), apply_ego(pre), hole, mask)[best[1]]
        panels = [label(Image.fromarray(gt), "GT"),
                  label(Image.fromarray(apply_ego(base_pre)), "input O"),
                  label(Image.fromarray(img), f"{best[0]} {best[1]}")]
        row = Image.new("RGB", (sum(p.width for p in panels), panels[0].height))
        x = 0
        for p in panels:
            row.paste(p, (x, 0)); x += p.width
        rows_img.append(row)
    contact = Image.new("RGB", (rows_img[0].width, sum(r.height for r in rows_img)))
    y = 0
    for r in rows_img:
        contact.paste(r, (0, y)); y += r.height
    contact.resize((contact.width // 2, contact.height // 2)).save(
        os.path.join(OUT, "media_q2_best_contact.jpg"), quality=88)
    import subprocess
    for run_name, idx in DISP:
        pid = f"{run_name}_frame_{idx:06d}"
        gt = np.load(os.path.join(CACHE, pid + ".npz"))["gt"]
        img = np.asarray(Image.open(os.path.join(
            OUT, "frames", f"{pid}_disp50_{best[0]}_{best[1]}.png")).convert("RGB"))
        pair = Image.new("RGB", (gt.shape[1] * 2, gt.shape[0]))
        pair.paste(label(Image.fromarray(gt), "GT"), (0, 0))
        pair.paste(label(Image.fromarray(img), f"{best[0]} {best[1]}"), (gt.shape[1], 0))
        pair.resize((1024, 288)).save(os.path.join(OUT, "frames", f"pair_q2_{idx:06d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-pattern_type", "glob",
                    "-i", os.path.join(OUT, "frames", "pair_q2_*.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "10",
                    "-movflags", "+faststart",
                    os.path.join(OUT, "media_q2_best_video.mp4")],
                   check=False, capture_output=True)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(OUT, "summary_q2.json"), "w"),
              ensure_ascii=False, indent=1)
    print("Q2_DONE best", summary["best_eval15"], "disp50", agg[best[1]])

if __name__ == "__main__":
    main()
