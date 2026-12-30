#!/usr/bin/env python3
"""O2 FLUX best arm 30s videos for 2 clear zones (sub2).

Best measured arm: ens_s07 feather48_a30 (representative15 0.6816):
repair mask (hole dilated 9px), FLUX.1 schnell inpaint strength0.7,
steps4 guidance0, seeds0..3 candidates averaged, composite
alpha=clip(dist(repair_mask)/48,0,1)*0.30 on base_pre, then Model3 ego.
Identical to gpu_o2_flux_next ens_s07/feather48_a30.

Seed batching (4 seeds in one pipeline call) is used only if a first-frame
check shows candidate-mean MAE <= 2.0 vs sequential generation; otherwise
sequential. The check result is recorded in summary.json.
Output per run: GT|result 1024x288 H.264 yuv420p 10fps 300 frames 30.0s
faststart, plus contact sheet and per-frame SSIM vs GT.
"""
import hashlib, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from o2best_common import ROOT, RUNS, target_indices

CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("SSL_CERT_FILE",
                      "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("REQUESTS_CA_BUNDLE",
                      "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("HF_HOME",
                      "/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROMPT = ("third person view of a car driving on a city street, seen from "
          "behind and above, photorealistic, clear sunny day")
STRENGTH = 0.7
SEEDS = [0, 1, 2, 3]


def label(im, text):
    im = im.copy()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, len(text) * 7 + 10, 18], fill=(0, 0, 0))
    d.text((5, 4), text, fill=(255, 255, 0))
    return im


def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def gen_seq(pipe, torch, base_pre, mask):
    cands = []
    for seed in SEEDS:
        gen = pipe(prompt=PROMPT, image=Image.fromarray(base_pre),
                   mask_image=Image.fromarray((mask * 255).astype(np.uint8)),
                   num_inference_steps=4, guidance_scale=0.0,
                   max_sequence_length=256, strength=STRENGTH,
                   generator=torch.Generator("cuda").manual_seed(seed)
                   ).images[0]
        cands.append(np.asarray(gen.resize((768, 432), Image.LANCZOS))
                     .astype(np.float32))
    return np.clip(np.round(np.mean(cands, axis=0)), 0, 255).astype(np.uint8)


def gen_batch(pipe, torch, base_pre, mask):
    img = Image.fromarray(base_pre)
    msk = Image.fromarray((mask * 255).astype(np.uint8))
    gens = pipe(prompt=[PROMPT] * len(SEEDS), image=[img] * len(SEEDS),
                mask_image=[msk] * len(SEEDS), num_inference_steps=4,
                guidance_scale=0.0, max_sequence_length=256,
                strength=STRENGTH,
                generator=[torch.Generator("cuda").manual_seed(s)
                           for s in SEEDS]).images
    cands = [np.asarray(g.resize((768, 432), Image.LANCZOS))
             .astype(np.float32) for g in gens]
    return np.clip(np.round(np.mean(cands, axis=0)), 0, 255).astype(np.uint8)


def main():
    import torch
    from diffusers import FluxInpaintPipeline
    from geo_depth_o_boundary_color import apply_ego, metrics
    t_start = time.time()
    pipe = FluxInpaintPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print("pipe loaded", round(time.time() - t_start), "s", flush=True)

    # First-frame batch-vs-sequential equivalence check.
    run0 = RUNS[0]["run"]
    idx0 = target_indices(run0)[0]
    pid0 = f"{run0}_frame_{idx0:06d}"
    d0 = np.load(os.path.join(CACHE, pid0 + ".npz"))
    hole0, base0 = d0["hole"].astype(bool), d0["base_pre"]
    mask0 = repair_mask(hole0)
    t0 = time.time()
    cand_seq = gen_seq(pipe, torch, base0, mask0)
    t_seq = time.time() - t0
    batch_ok, mae, t_batch = False, None, None
    import os as _os
    if _os.environ.get('O2BEST_SEQ') == '1':
        print('BATCH_CHECK skipped O2BEST_SEQ=1', flush=True)
    try:
        if _os.environ.get('O2BEST_SEQ') == '1':
            raise RuntimeError('skip batch')
        t0 = time.time()
        cand_batch = gen_batch(pipe, torch, base0, mask0)
        t_batch = time.time() - t0
        mae = float(np.abs(cand_seq.astype(np.float32)
                           - cand_batch.astype(np.float32)).mean())
        batch_ok = mae <= 2.0
    except Exception as e:
        print("batch failed", repr(e), flush=True)
        torch.cuda.empty_cache()
    print(f"BATCH_CHECK mae={mae} t_seq={t_seq:.1f} t_batch={t_batch} "
          f"use_batch={batch_ok}", flush=True)
    gen_fn = gen_batch if batch_ok else gen_seq
    # Reuse sequential candidate for first frame (exact best-arm form).
    first_cand = {pid0: cand_seq}

    summary = {"arm": "ens_s07 feather48_a30", "strength": STRENGTH,
               "seeds": SEEDS, "batch_check": {
                   "mae": mae, "t_seq_s": round(t_seq, 1),
                   "t_batch_s": round(t_batch, 1) if t_batch else None,
                   "use_batch": batch_ok},
               "runs": {}}
    for ri, spec in enumerate(RUNS, 1):
        run = spec["run"]
        targets = target_indices(run)
        pair_dir = os.path.join(OUT, f"pair_{run}")
        os.makedirs(pair_dir, exist_ok=True)
        rows, gt_first, gt_last, res_first, res_last = [], None, None, None, None
        contact_rows = []
        for n, idx in enumerate(targets):
            pid = f"{run}_frame_{idx:06d}"
            cand_path = os.path.join(OUT, f"{pid}_ens_s07_cand.png")
            final_path = os.path.join(OUT, f"{pid}_ens_s07_feather48_a30.png")
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            hole, gt, base_pre = d["hole"].astype(bool), d["gt"], d["base_pre"]
            if os.path.exists(final_path):
                final = np.asarray(Image.open(final_path).convert("RGB"))
            else:
                if pid in first_cand:
                    cand = first_cand[pid]
                elif os.path.exists(cand_path):
                    cand = np.asarray(Image.open(cand_path).convert("RGB"))
                else:
                    cand = gen_fn(pipe, torch, base_pre, repair_mask(hole))
                    Image.fromarray(cand).save(cand_path)
                mask = repair_mask(hole)
                dm = cv2.distanceTransform(mask.astype(np.uint8),
                                           cv2.DIST_L2, 5)
                a = (np.clip(dm / 48, 0, 1).astype(np.float32)
                     * 0.30)[..., None]
                pre = np.clip(np.round(
                    (1 - a) * base_pre.astype(np.float32)
                    + a * cand.astype(np.float32)), 0, 255).astype(np.uint8)
                final = apply_ego(pre)
                Image.fromarray(final).save(final_path)
            m = metrics(final, gt, hole)
            row = {"id": pid, "ssim": m.get("ssim_gt"),
                   "psnr": m.get("psnr_gt"), "edge": m.get("edge_f1_gt"),
                   "hole_frac": round(float(hole.mean()), 4)}
            if n % 10 == 0:
                mi = metrics(apply_ego(base_pre), gt, hole)
                row["input_ssim"] = mi.get("ssim_gt")
            rows.append(row)
            pair = Image.new("RGB", (1024, 288))
            pair.paste(label(Image.fromarray(gt).resize((512, 288)), "GT"),
                       (0, 0))
            pair.paste(label(Image.fromarray(final).resize((512, 288)),
                             "O2 FLUX ens_s07"), (512, 0))
            pair.save(os.path.join(pair_dir, f"{n:03d}.png"))
            if n == 0:
                gt_first, res_first = gt.astype(np.float32), final.astype(np.float32)
            gt_last, res_last = gt.astype(np.float32), final.astype(np.float32)
            if n in (0, 75, 150, 225, 299):
                contact_rows.append(np.hstack([
                    np.asarray(label(Image.fromarray(gt).resize((512, 288)),
                                     f"GT {pid}")),
                    np.asarray(label(Image.fromarray(final).resize((512, 288)),
                                     "O2 FLUX ens_s07 feather48_a30"))]))
            if (n + 1) % 25 == 0:
                print(run, n + 1, "/", len(targets),
                      round(time.time() - t_start), "s", flush=True)
        video = os.path.join(
            OUT, f"{ri:02d}_o2best_{run}_gt_ens_s07_30s.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(pair_dir, "%03d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18", "-r", "10",
             "-movflags", "+faststart", video],
            check=True, capture_output=True)
        contact = os.path.join(OUT, f"{ri:02d}_o2best_{run}_contact.jpg")
        Image.fromarray(np.vstack(contact_rows)).save(contact, quality=88)
        data = open(video, "rb").read()
        ssims = [r["ssim"] for r in rows]
        inputs = [r["input_ssim"] for r in rows if "input_ssim" in r]
        summary["runs"][run] = {
            "label": spec["label"], "n": len(rows),
            "ssim_mean": round(float(np.mean(ssims)), 4),
            "input_ssim_mean_sampled": round(float(np.mean(inputs)), 4),
            "edge_mean": round(float(np.mean([r["edge"] for r in rows])), 4),
            "psnr_mean": round(float(np.mean([r["psnr"] for r in rows])), 3),
            "motion_mae_gt": round(float(np.abs(gt_last - gt_first).mean()), 2),
            "motion_mae_result": round(
                float(np.abs(res_last - res_first).mean()), 2),
            "video": os.path.basename(video), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "contact": os.path.basename(contact), "rows": rows}
        print("RUN_DONE", run, summary["runs"][run]["ssim_mean"],
              summary["runs"][run]["input_ssim_mean_sampled"],
              video, len(data), flush=True)
        with open(os.path.join(ROOT, "summary_flux.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1048576)
    with open(os.path.join(ROOT, "summary_flux.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("FLUX_VIDEOS_DONE", summary["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
