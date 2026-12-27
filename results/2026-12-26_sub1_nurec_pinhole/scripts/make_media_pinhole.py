#!/usr/bin/env python3
"""핀홀 실험 미디어: contact sheet + GT|결과 영상 프레임.

usage: make_media_pinhole.py <best_step>
- contact_sheet_pinhole.jpg: val01 frame14, GT | 핀홀 cap004 | 핀홀 cap006
  (같은 step) | 입력 전면 핀홀 원본(504x280 확대)
- video_frames/: val01 18프레임 GT|cap004 2분할 PNG (메인에서 h264 인코딩)
"""
import os
import sys

from PIL import Image, ImageDraw

WORK = "/mnt/data/suhlee/nurec-pinhole-20261226"
step = sys.argv[1] if len(sys.argv) > 1 else "200"
os.makedirs(f"{WORK}/media/video_frames", exist_ok=True)


def labeled(img, text, w=640):
    h = round(img.height * w / img.width)
    img = img.resize((w, h))
    canvas = Image.new("RGB", (w, h + 28), (20, 20, 20))
    canvas.paste(img, (0, 28))
    ImageDraw.Draw(canvas).text((8, 7), text, fill=(255, 255, 255))
    return canvas


gt = Image.open(f"{WORK}/data-raw/val01/clip00/frame14/gt.png").convert("RGB")
cap4 = Image.open(
    f"{WORK}/eval/render_val01/pinhole_{step}_cap004_val01_frame14.png").convert("RGB")
cap6 = Image.open(
    f"{WORK}/eval/render_val01/pinhole_{step}_cap006_val01_frame14.png").convert("RGB")
front = Image.open(
    f"{WORK}/data-raw/val01/clip00/frame14/camera_front_wide_120fov.png").convert("RGB")
panels = [labeled(gt, "GT rear (8m behind, 5m up) val01 f14"),
          labeled(cap4, f"pinhole direct step{step} cap0.04"),
          labeled(cap6, f"pinhole direct step{step} cap0.06"),
          labeled(front, "input front pinhole 504x280 fov120 native")]
sheet = Image.new("RGB", (640 * 2, panels[0].height * 2), (0, 0, 0))
for i, p in enumerate(panels):
    sheet.paste(p, ((i % 2) * 640, (i // 2) * panels[0].height))
sheet.save(f"{WORK}/media/contact_sheet_pinhole.jpg", quality=88)
print("wrote contact_sheet_pinhole.jpg", sheet.size)

for i in range(18):
    g = Image.open(f"{WORK}/data-raw/val01/clip00/frame{i:02d}/gt.png").convert("RGB")
    r = Image.open(
        f"{WORK}/eval/render_val01/pinhole_{step}_cap004_val01_frame{i:02d}.png"
    ).convert("RGB")
    pair = Image.new("RGB", (1280, 360 + 28), (20, 20, 20))
    pair.paste(g.resize((640, 360)), (0, 28))
    pair.paste(r.resize((640, 360)), (640, 28))
    d = ImageDraw.Draw(pair)
    d.text((8, 7), f"GT val01 frame{i:02d}", fill=(255, 255, 255))
    d.text((648, 7), f"pinhole step{step} cap0.04", fill=(255, 255, 255))
    pair.save(f"{WORK}/media/video_frames/frame{i:02d}.png")
print("wrote video_frames 18")
