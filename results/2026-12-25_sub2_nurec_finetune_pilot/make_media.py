#!/usr/bin/env python3
"""GT|zero-shot|ft800 compare image + GT|ft800 video (val01), labels burned in."""
import os, subprocess
from PIL import Image, ImageDraw
EVAL = "/mnt/hdd/suhlee/nurec-20261225/finetune-pilot/eval"
GT = "/mnt/hdd/suhlee/nurec-pilot-data/val01/clip00"
OUT = os.path.join(EVAL, "media"); os.makedirs(OUT, exist_ok=True)
def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 300, 44], fill=(0, 0, 0))
    d.text((12, 10), text, fill=(255, 255, 0))
    return img
# compare frame14: GT | zero-shot | ft800 (each 1280x720 -> stack scaled 853x480)
panels = []
for path, label in [(f"{GT}/frame14/gt.png", "GT (val01 f14)"),
                    (f"{EVAL}/render_val01/zeroshot_val01_frame14.png", "zero-shot 5cam"),
                    (f"{EVAL}/render_val01/ft800_val01_frame14.png", "fine-tune 800step")]:
    panels.append(labeled(Image.open(path).convert("RGB").resize((853, 480)), label))
comp = Image.new("RGB", (853*3, 480))
for i, p in enumerate(panels): comp.paste(p, (853*i, 0))
comp.save(os.path.join(OUT, "compare_val01_frame14.jpg"), quality=88)
# video frames GT|ft800 1280x720 total (640x360 each, upscaled canvas 1280x360)
vdir = os.path.join(OUT, "vframes"); os.makedirs(vdir, exist_ok=True)
for i in range(18):
    gt = labeled(Image.open(f"{GT}/frame{i:02d}/gt.png").convert("RGB").resize((640, 360)), "GT val01")
    ft = labeled(Image.open(f"{EVAL}/render_val01/ft800_val01_frame{i:02d}.png").convert("RGB").resize((640, 360)), "fine-tune 800step")
    fr = Image.new("RGB", (1280, 360)); fr.paste(gt, (0, 0)); fr.paste(ft, (640, 0))
    fr.save(os.path.join(vdir, f"f{i:02d}.png"))
subprocess.run(["ffmpeg", "-y", "-framerate", "2", "-i", os.path.join(vdir, "f%02d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30",
                os.path.join(OUT, "gt_vs_ft800_val01.mp4")], check=True,
               capture_output=True)
print("MEDIA_OK", os.listdir(OUT))
