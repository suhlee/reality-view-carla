#!/usr/bin/env python3
"""expand200 aggregate: SSIM/PSNR/edge/coverage + media (sub2)."""
import json, os, subprocess
import numpy as np
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/nurec-expand200/eval/render"
OUT = "/mnt/hdd/suhlee/nurec-expand200"
result = {}
for cap in ("cap006", "cap008"):
    for step in (200, 400, 600, 800):
        per = {}
        for v in ("val01", "val02", "val03", "val04"):
            m = json.load(open(f"{ROOT}/{v}/expand200_{cap}_{step}_{v}_metrics.json"))
            frames = m["per_frame"]
            psnrs = []
            for i in range(len(frames)):
                gt = np.asarray(Image.open(
                    f"/mnt/hdd/suhlee/nurec-pilot-data/{v}/clip00/frame{i:02d}/gt.png"
                ).convert("RGB").resize((640, 360)), dtype=np.float64)
                rd = np.asarray(Image.open(
                    f"{ROOT}/{v}/expand200_{cap}_{step}_{v}_frame{i:02d}.png"
                ).convert("RGB").resize((640, 360)), dtype=np.float64)
                mse = np.mean((gt - rd) ** 2)
                psnrs.append(10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0)
            per[v] = {k: round(float(np.mean([f[k] for f in frames])), 4)
                      for k in ("ssim", "edge", "coverage", "ssim_ego_box_filled_gt")}
            per[v]["psnr"] = round(float(np.mean(psnrs)), 2)
        mean = {k: round(float(np.mean([per[v][k] for v in per])), 4) for k in per["val01"]}
        result[f"{cap}_{step}"] = {"mean": mean, "per_clip": per}
        print(cap, step, mean)
json.dump(result, open(f"{OUT}/summary.json", "w"), indent=2)

def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 340, 22], fill=(0, 0, 0)); d.text((4, 4), text, fill=(255, 255, 0))
    return img

gt = labeled(Image.open("/mnt/hdd/suhlee/nurec-pilot-data/val01/clip00/frame14/gt.png")
             .convert("RGB").resize((640, 360)), "GT val01 f14")
panels = [gt]
for key in ("cap006_200", "cap008_200", "cap008_400", "cap006_800", "cap008_800"):
    cap, step = key.split("_")
    panels.append(labeled(Image.open(
        f"{ROOT}/val01/expand200_{cap}_{step}_val01_frame14.png").convert("RGB").resize((640, 360)),
        f"{key} SSIM {result[key]['mean']['ssim']:.4f} edge {result[key]['mean']['edge']:.4f} cov {result[key]['mean']['coverage']:.3f}"))
comp = Image.new("RGB", (640 * 3, 360 * 2))
for i, p in enumerate(panels):
    comp.paste(p, ((i % 3) * 640, (i // 3) * 360))
os.makedirs(f"{OUT}/media", exist_ok=True)
comp.save(f"{OUT}/media/compare_val01_frame14_expand200.jpg", quality=88)
# gate: edge retention vs zero-shot 0.2255 >=80%, coverage>=0.85
best = max((k for k in result if result[k]["mean"]["edge"] >= 0.8 * 0.2255
            and result[k]["mean"]["coverage"] >= 0.85),
           key=lambda k: result[k]["mean"]["ssim"])
print("BEST_GATE", best, result[best]["mean"])
cap, step = best.split("_")
vdir = f"{OUT}/media/vframes"; os.makedirs(vdir, exist_ok=True)
for i in range(18):
    g = labeled(Image.open(f"/mnt/hdd/suhlee/nurec-pilot-data/val01/clip00/frame{i:02d}/gt.png")
                .convert("RGB").resize((640, 360)), "GT val01")
    r = labeled(Image.open(f"{ROOT}/val01/expand200_{cap}_{step}_val01_frame{i:02d}.png")
                .convert("RGB").resize((640, 360)), f"expand200 {best} val01")
    fr = Image.new("RGB", (1280, 360)); fr.paste(g, (0, 0)); fr.paste(r, (640, 0))
    fr.save(f"{vdir}/f{i:02d}.png")
subprocess.run(["ffmpeg", "-y", "-framerate", "2", "-i", f"{vdir}/f%02d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                f"{OUT}/media/gt_vs_expand200_best_val01.mp4"], check=True,
               capture_output=True)
print("MEDIA_OK best", best)
