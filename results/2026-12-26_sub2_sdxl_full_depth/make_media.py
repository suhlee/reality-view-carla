#!/usr/bin/env python3
import os, subprocess
from PIL import Image, ImageDraw
B = "/mnt/hdd/suhlee/sdxl-full-depth"
OUT = f"{B}/media"; os.makedirs(OUT, exist_ok=True)
def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 380, 22], fill=(0, 0, 0)); d.text((4, 4), text, fill=(255, 255, 0))
    return img
def load(p): return Image.open(p).convert("RGB").resize((640, 360))
pair = "town10_clear_frame_000010"
panels = [
    labeled(load(f"{B}/eval-cfull-ck1200/{pair}_gt.png"), "GT"),
    labeled(load(f"{B}/eval-cfull-ck1200/{pair}_bev.png"), "BEV cond input"),
    labeled(load(f"{B}/eval-cfull-ck1200/{pair}_after.png"), "C-full ck1200 cond0.6 SSIM0.4307"),
    labeled(load(f"{B}/eval-cfull-best-cond0/{pair}_after.png"), "C-full cond0 (control) 0.4273"),
    labeled(load(f"{B}/eval-bfull-ck800/{pair}_after.png"), "B-full ck800 cond0.6 0.4133"),
    labeled(load(f"{B}/eval-bfull-best-cond0.3/{pair}_after.png"), "B-full cond0.3 0.4207"),
]
comp = Image.new("RGB", (640 * 3, 360 * 2))
for i, p in enumerate(panels):
    comp.paste(p, ((i % 3) * 640, (i // 3) * 360))
comp.save(f"{OUT}/compare_sdxl_full_depth.jpg", quality=88)
vdir = f"{OUT}/vframes"; os.makedirs(vdir, exist_ok=True)
for i in range(30, 80):
    pid = f"town10_disp_frame_{i:06d}"
    g = labeled(load(f"{B}/eval-cfull-disp50/{pid}_gt.png"), "GT disp")
    r = labeled(load(f"{B}/eval-cfull-disp50/{pid}_after.png"), "C-full ck1200 disp50")
    fr = Image.new("RGB", (1280, 360)); fr.paste(g, (0, 0)); fr.paste(r, (640, 0))
    fr.save(f"{vdir}/f{i-30:02d}.png")
subprocess.run(["ffmpeg", "-y", "-framerate", "5", "-i", f"{vdir}/f%02d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                f"{OUT}/gt_vs_sdxl_cfull_disp50.mp4"], check=True, capture_output=True)
print("MEDIA_OK")
