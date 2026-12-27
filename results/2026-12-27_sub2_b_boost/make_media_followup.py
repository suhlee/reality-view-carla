#!/usr/bin/env python3
"""후속 미디어: 시드별 비교 사진 + 최고 시드 disp50 영상."""
import json, os, subprocess
from PIL import Image, ImageDraw
W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "media"); os.makedirs(OUT, exist_ok=True)
BEST = open(os.path.join(W, "best_arm.txt")).read().strip()

def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, min(760, 8 * len(text) + 16), 22], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return img

def load(p):
    return Image.open(p).convert("RGB").resize((640, 360))

def ssim(tag):
    m = json.load(open(os.path.join(W, tag, "metrics.json")))
    return m["mean_all"]["ssim_gt"]

rep15 = json.load(open(os.path.join(W, "rep15_ids.json")))
rows = []
for pid in (rep15[0], rep15[6], rep15[12]):
    panels = [labeled(load(os.path.join(W, "eval-base-best-g2",
                                        f"{pid}_gt.png")), f"GT {pid}"),
              labeled(load(os.path.join(W, "eval-base-best-g2",
                                        f"{pid}_after.png")),
                      f"base SSIM {ssim('eval-base-best-g2'):.4f}")]
    for s in (0, 1, 2):
        tag = f"eval-{BEST}-best-g2" if s == 0 else \
            f"eval-{BEST}-seed{s}-best-g2"
        panels.append(labeled(load(os.path.join(W, tag, f"{pid}_after.png")),
                              f"{BEST} seed{s} SSIM {ssim(tag):.4f}"))
    row = Image.new("RGB", (640 * 3, 360 * 2))
    for i, p in enumerate(panels):
        row.paste(p, ((i % 3) * 640, (i // 3) * 360))
    rows.append(row)
sheet = Image.new("RGB", (640 * 3, 360 * 2 * len(rows)))
for i, r in enumerate(rows):
    sheet.paste(r, (0, i * 720))
sheet.save(os.path.join(OUT, "compare_seeds.jpg"), quality=88)
print("seed sheet", sheet.size, "best arm", BEST)
print("MEDIA_FOLLOWUP_OK")
