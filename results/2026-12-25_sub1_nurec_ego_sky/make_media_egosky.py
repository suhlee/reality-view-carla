#!/usr/bin/env python3
import os, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")
OUT = os.path.expanduser("~/carla-work/nurec-ego-sky")
frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
def font(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, s)
    return ImageFont.load_default()
for arm, label in [("nurec-out3", "3cam"), ("nurec-out5", "5cam")]:
    # compare jpg frame14: GT | base | ego+sky
    gt = Image.open(os.path.join(CLIP, frames[14], "gt.png")).convert("RGB")
    base = Image.open(os.path.join(OUT, f"{arm}_base_frame14.png")).convert("RGB")
    both = Image.open(os.path.join(OUT, f"{arm}_ego_sky2_frame14.png")).convert("RGB")
    w, h = 640, 360
    canvas = Image.new("RGB", (w*3, h+40), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for j, (im, t) in enumerate([(gt, "GT"), (base, f"NuRec {label} base"),
                                 (both, f"NuRec {label} ego+sky")]):
        canvas.paste(im.resize((w, h)), (j*w, 40))
        d.text((j*w+12, 8), t, font=font(24), fill=(255, 255, 255))
    canvas.save(os.path.join(OUT, f"compare_{label}_ego_sky_frame14.jpg"), quality=88)
    # GT|ego+sky video frames
    vdir = os.path.join(OUT, f"vid_{label}")
    os.makedirs(vdir, exist_ok=True)
    for i, f in enumerate(frames):
        gt = Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB").resize((640, 360))
        both = Image.open(os.path.join(OUT, f"{arm}_ego_sky2_frame{i:02d}.png")).convert("RGB").resize((640, 360))
        c = Image.new("RGB", (1280, 400), (20, 20, 20))
        d = ImageDraw.Draw(c)
        c.paste(gt, (0, 40)); c.paste(both, (640, 40))
        d.text((12, 8), "GT", font=font(24), fill=(255, 255, 255))
        d.text((652, 8), f"NuRec {label} ego+sky", font=font(24), fill=(255, 255, 255))
        c.save(os.path.join(vdir, f"{i:02d}.png"))
    try:
        subprocess.run(["ffmpeg", "-y", "-framerate", "2", "-i",
                    os.path.join(vdir, "%02d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", os.path.join(OUT, f"gt_vs_{label}_ego_sky.mp4")],
                   check=False, capture_output=True)
    except FileNotFoundError:
        pass
    print(label, "media ok", flush=True)
print("MEDIA_OK")
