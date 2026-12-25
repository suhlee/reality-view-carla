#!/usr/bin/env python3
import os, subprocess
from PIL import Image, ImageDraw
R = os.path.expanduser("~/carla-work/nurec-ceiling-render")
def label(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 320, 34], fill=(0, 0, 0))
    d.text((8, 8), text, fill=(255, 255, 0))
    return img
# compare frame14: GT | input | offset
panels = []
for name, lab in [("gt_front_frame14.png", "GT front input view"),
                  ("input_frame14.png", "NuRec pa-front input view"),
                  ("offset_left1_up05_frame14.png", "offset left1m up0.5m")]:
    panels.append(label(Image.open(os.path.join(R, name)).convert("RGB"), lab))
W = sum(p.width for p in panels); H = panels[0].height
out = Image.new("RGB", (W, H)); x = 0
for p in panels:
    out.paste(p, (x, 0)); x += p.width
out.save(os.path.join(R, "compare_ceiling_frame14.jpg"), quality=88)
# GT|input video frames
os.makedirs(os.path.join(R, "vid"), exist_ok=True)
for i in range(18):
    gt = label(Image.open(os.path.join(R, f"gt_front_frame{i:02d}.png")).convert("RGB"), "GT")
    rs = label(Image.open(os.path.join(R, f"input_frame{i:02d}.png")).convert("RGB"), "NuRec pa-front")
    v = Image.new("RGB", (gt.width + rs.width, gt.height))
    v.paste(gt, (0, 0)); v.paste(rs, (gt.width, 0))
    v.save(os.path.join(R, "vid", f"f{i:02d}.png"))
subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i", os.path.join(R, "vid", "f%02d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                os.path.join(R, "gt_vs_pafront_input.mp4")], check=True,
               capture_output=True)
print("MEDIA_OK")
