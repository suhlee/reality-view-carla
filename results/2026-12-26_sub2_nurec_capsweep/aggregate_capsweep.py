#!/usr/bin/env python3
"""cap sweep aggregate: SSIM/PSNR/edge/coverage + media (sub2)."""
import json, os, subprocess
import numpy as np
from PIL import Image, ImageDraw

BASE = "/mnt/hdd/suhlee/nurec-match5"
OUT = "/mnt/hdd/suhlee/nurec-capsweep"
caps = {"cap004": f"{BASE}/eval/render", "cap005": f"{OUT}/render",
        "cap006": f"{OUT}/render", "cap008": f"{OUT}/render"}
result = {}
for cap, root in caps.items():
    per = {}
    for v in ("val01", "val02", "val03", "val04"):
        m = json.load(open(f"{root}/{v}/bg05sky_{cap}_400_{v}_metrics.json"))
        frames = m["per_frame"]
        psnrs = []
        for i in range(len(frames)):
            gt = np.asarray(Image.open(
                f"/mnt/hdd/suhlee/nurec-pilot-data/{v}/clip00/frame{i:02d}/gt.png"
            ).convert("RGB").resize((640, 360)), dtype=np.float64)
            rd = np.asarray(Image.open(
                f"{root}/{v}/bg05sky_{cap}_400_{v}_frame{i:02d}.png"
            ).convert("RGB").resize((640, 360)), dtype=np.float64)
            mse = np.mean((gt - rd) ** 2)
            psnrs.append(10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0)
        per[v] = {k: round(float(np.mean([f[k] for f in frames])), 4)
                  for k in ("ssim", "edge", "coverage", "ssim_ego_box_filled_gt")}
        per[v]["psnr"] = round(float(np.mean(psnrs)), 2)
    mean = {k: round(float(np.mean([per[v][k] for v in per])), 4) for k in per["val01"]}
    result[cap] = {"mean": mean, "per_clip": per}
    print(cap, mean)
json.dump(result, open(f"{OUT}/summary.json", "w"), indent=2)

def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 300, 22], fill=(0, 0, 0)); d.text((4, 4), text, fill=(255, 255, 0))
    return img

gt = labeled(Image.open("/mnt/hdd/suhlee/nurec-pilot-data/val01/clip00/frame14/gt.png")
             .convert("RGB").resize((640, 360)), "GT val01 f14")
panels = [gt]
for cap in ("cap004", "cap005", "cap006", "cap008"):
    root = caps[cap]
    panels.append(labeled(Image.open(
        f"{root}/val01/bg05sky_{cap}_400_val01_frame14.png").convert("RGB").resize((640, 360)),
        f"{cap} SSIM {result[cap]['mean']['ssim']:.4f} cov {result[cap]['mean']['coverage']:.3f}"))
comp = Image.new("RGB", (640 * 3, 360 * 2))
for i, p in enumerate(panels + [Image.new("RGB", (640, 360))]):
    comp.paste(p, ((i % 3) * 640, (i // 3) * 360))
os.makedirs(f"{OUT}/media", exist_ok=True)
comp.save(f"{OUT}/media/compare_val01_frame14_capsweep.jpg", quality=88)
best = max(result, key=lambda c: result[c]["mean"]["ssim"]
           if result[c]["mean"]["coverage"] >= 0.85 else -1)
print("BEST_GATE_COV", best)
vdir = f"{OUT}/media/vframes"; os.makedirs(vdir, exist_ok=True)
for i in range(18):
    g = labeled(Image.open(f"/mnt/hdd/suhlee/nurec-pilot-data/val01/clip00/frame{i:02d}/gt.png")
                .convert("RGB").resize((640, 360)), "GT val01")
    r = labeled(Image.open(f"{caps[best]}/val01/bg05sky_{best}_400_val01_frame{i:02d}.png")
                .convert("RGB").resize((640, 360)), f"{best} val01")
    fr = Image.new("RGB", (1280, 360)); fr.paste(g, (0, 0)); fr.paste(r, (640, 0))
    fr.save(f"{vdir}/f{i:02d}.png")
subprocess.run(["ffmpeg", "-y", "-framerate", "2", "-i", f"{vdir}/f%02d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                f"{OUT}/media/gt_vs_capsweep_best_val01.mp4"], check=True,
               capture_output=True)
print("MEDIA_OK best", best)
