#!/usr/bin/env python3
"""Cosmos-Transfer2.5-2B edge-control run on sub2 with local weights.

Weights are downloaded on Mac (HF gate + license accepted by Lee) and
copied to sub2; this script loads only local paths, offline.
Native I/O: source video + edge control video + prompt -> video.
Input: BEV RGB source, BEV canny edge control, town10 29 frames 768x432.
Eval vs GT: SSIM/PSNR/edge-F1 per frame.
"""
import json, os, time
import numpy as np
from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
DATASET = f"{HOME}/carla-work/lora-dataset"
OUT = f"{HOME}/carla-work/cosmos-out"
WEIGHTS = f"{HOME}/carla-work/cosmos-weights"
PROMPT = ("third person view of a car driving on a city street, seen "
          "from behind and above, photorealistic, clear sunny day")

def metrics(gt, out):
    g = np.asarray(gt, dtype=np.float64); o = np.asarray(out, dtype=np.float64)
    mse = np.mean((g - o) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else 99.0
    # global SSIM approx per channel
    ssims = []
    for c in range(3):
        x, y = g[..., c], o[..., c]
        mx, my = x.mean(), y.mean()
        vx, vy = x.var(), y.var(); cxy = ((x - mx) * (y - my)).mean()
        ssims.append(((2*mx*my+6.5025)*(2*cxy+58.5225)) /
                     ((mx**2+my**2+6.5025)*(vx+vy+58.5225)))
    def edges(a):
        gray = a.mean(axis=2)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        return (gx + gy) > 30
    eg, eo = edges(g), edges(o)
    tp = (eg & eo).sum(); prec = tp / max(eo.sum(), 1); rec = tp / max(eg.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return float(np.mean(ssims)), float(psnr), float(f1)

def main():
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from diffusers import AutoModel, Cosmos2_5_TransferPipeline
    from diffusers.utils import export_to_video
    meta = json.load(open(f"{OUT}/input_meta.json"))
    def load(key):
        return [Image.open(os.path.join(DATASET, p)).convert("RGB").resize((768, 432))
                for p in meta[key]]
    bev, canny, gt = load("bev"), load("canny"), load("gt")
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    controlnet = AutoModel.from_pretrained(f"{WEIGHTS}/edge", torch_dtype=torch.bfloat16)
    # Guardrail weights were downloaded on Mac (license accepted) and
    # copied to sub2 HF cache; point the checker at the local copies.
    import cosmos_guardrail.cosmos_guardrail as cg
    guard_dir = os.path.expanduser(
        "~/.cache/huggingface/hub/models--nvidia--Cosmos-1.0-Guardrail/snapshots/localrev")
    cg.snapshot_download = lambda *a, **k: guard_dir
    _orig_qwen = cg.Qwen3Guard
    qwen_dir = os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3Guard-Gen-0.6B/snapshots/localrev")
    cg.Qwen3Guard = lambda: _orig_qwen(model_id=qwen_dir)
    checker = cg.CosmosSafetyChecker()
    pipe = Cosmos2_5_TransferPipeline.from_pretrained(
        f"{WEIGHTS}/general", controlnet=controlnet, safety_checker=checker,
        torch_dtype=torch.bfloat16).to("cuda")
    print("loaded", round(time.time()-t0,1), "s", flush=True)
    result = pipe(prompt=PROMPT, controls=canny, height=432, width=768,
                  num_frames=len(meta["ids"]), num_inference_steps=35,
                  generator=torch.Generator("cuda").manual_seed(0))
    frames = [f.resize((768, 432)) if f.size != (768, 432) else f for f in result.frames[0]]
    gen_s = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    export_to_video(frames, f"{OUT}/cosmos_out.mp4", fps=8)
    for i, f in enumerate(frames):
        f.save(f"{OUT}/out_{i:03d}.png")
    rows = [metrics(gt[i], frames[i]) for i in range(len(frames))]
    arr = np.array(rows)
    summary = {"model": "nvidia/Cosmos-Transfer2.5-2B edge",
               "n_frames": len(frames), "seconds": gen_s,
               "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
               "ssim_mean": float(arr[:,0].mean()), "psnr_mean": float(arr[:,1].mean()),
               "edge_f1_mean": float(arr[:,2].mean()),
               "per_frame": [[round(float(x),4) for x in r] for r in rows]}
    json.dump(summary, open(f"{OUT}/summary_run.json","w"), indent=1)
    # contact sheet: GT | Cosmos | BEV for frames 0,14,28
    idx = [0, len(frames)//2, len(frames)-1]
    W,H = 384,216
    sheet = Image.new("RGB",(W*3,H*len(idx)+24),"white")
    d = ImageDraw.Draw(sheet)
    for j,label in enumerate(["GT","Cosmos","BEV input"]):
        d.text((j*W+8,4),label,fill="black")
    for r,i in enumerate(idx):
        for j,img in enumerate([gt[i],frames[i],bev[i]]):
            sheet.paste(img.resize((W,H)),(j*W,24+r*H))
    sheet.save(f"{OUT}/contact_run.jpg",quality=90)
    # GT|result video via frames
    combo = []
    for i in range(len(frames)):
        c = Image.new("RGB",(768,216))
        c.paste(gt[i].resize((384,216)),(0,0)); c.paste(frames[i].resize((384,216)),(384,0))
        combo.append(c)
    export_to_video(combo, f"{OUT}/gt_vs_cosmos.mp4", fps=8)
    print(json.dumps(summary,indent=1))

if __name__ == "__main__":
    main()
