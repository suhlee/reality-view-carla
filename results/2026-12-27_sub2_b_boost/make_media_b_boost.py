#!/usr/bin/env python3
"""B안 보강 미디어: 조건 비교 사진 + 팔별 결과 contact sheet + disp50 영상."""
import json, os, subprocess
from PIL import Image, ImageDraw
W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "media"); os.makedirs(OUT, exist_ok=True)
ARMS = ["base", "color", "depth", "semantic", "expand"]
LABELS = {"base": "base canny (기준 재학습)", "color": "color outline (색 윤곽)",
          "depth": "depth outline (깊이 윤곽)",
          "semantic": "semantic outline (의미 윤곽, DINO 의사라벨)",
          "expand": "data expand (데이터 확장 501쌍)"}

def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, min(760, 8 * len(text) + 16), 22], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return img

def load(p, size=(640, 360)):
    return Image.open(p).convert("RGB").resize(size)

def ssim(arm, tag="best-g2"):
    m = json.load(open(os.path.join(W, f"eval-{arm}-{tag}", "metrics.json")))
    return m["mean_all"]["ssim_gt"]

rep15 = json.load(open(os.path.join(W, "rep15_ids.json")))
# 1) 조건 비교: 대표쌍 3개 x (GT|BEV|canny|색|깊이|의미)
rows = []
for pid in (rep15[0], rep15[6], rep15[12]):
    panels = [labeled(load(os.path.join(W, "eval-base-best-g2",
                                        f"{pid}_gt.png")), f"GT {pid}"),
              labeled(load(os.path.join(W, "eval-base-best-g2",
                                        f"{pid}_bev.png")), "depth BEV")]
    for arm in ("base", "color", "depth", "semantic"):
        panels.append(labeled(load(os.path.join(
            W, f"eval-{arm}-best-g2", f"{pid}_cond.png")), LABELS[arm]))
    row = Image.new("RGB", (640 * 3, 360 * 2))
    for i, p in enumerate(panels):
        row.paste(p, ((i % 3) * 640, (i // 3) * 360))
    rows.append(row)
sheet = Image.new("RGB", (640 * 3, 360 * 2 * len(rows)))
for i, r in enumerate(rows):
    sheet.paste(r, (0, i * 720))
sheet.save(os.path.join(OUT, "compare_conditions.jpg"), quality=88)
print("conditions sheet", sheet.size)

# 2) 결과 contact sheet: 대표쌍 4개 x (GT|기준|색|깊이|의미|확장)
rows = []
for pid in (rep15[0], rep15[3], rep15[6], rep15[12]):
    panels = [labeled(load(os.path.join(W, "eval-base-best-g2",
                                        f"{pid}_gt.png")), f"GT {pid}")]
    for arm in ARMS:
        panels.append(labeled(load(os.path.join(
            W, f"eval-{arm}-best-g2", f"{pid}_after.png")),
            f"{LABELS[arm]} SSIM {ssim(arm):.4f}"))
    row = Image.new("RGB", (640 * 3, 360 * 2))
    for i, p in enumerate(panels):
        row.paste(p, ((i % 3) * 640, (i // 3) * 360))
    rows.append(row)
sheet = Image.new("RGB", (640 * 3, 360 * 2 * len(rows)))
for i, r in enumerate(rows):
    sheet.paste(r, (0, i * 720))
sheet.save(os.path.join(OUT, "compare_b_boost.jpg"), quality=88)
print("result sheet", sheet.size)

# 3) 팔별 disp50 GT|결과 영상 + 최고 팔 영상
best_arm = max(ARMS, key=lambda a: ssim(a))
for arm in ARMS:
    disp = os.path.join(W, f"eval-{arm}-disp50-g2")
    vdir = os.path.join(OUT, f"vframes-{arm}"); os.makedirs(vdir,
                                                           exist_ok=True)
    for i in range(30, 80):
        pid = f"town10_disp_frame_{i:06d}"
        g = labeled(load(os.path.join(disp, f"{pid}_gt.png")), "GT")
        r = labeled(load(os.path.join(disp, f"{pid}_after.png")),
                    f"{LABELS[arm]} rep15 SSIM {ssim(arm):.4f} "
                    f"disp50 {ssim(arm, 'disp50-g2'):.4f}")
        fr = Image.new("RGB", (1280, 360))
        fr.paste(g, (0, 0)); fr.paste(r, (640, 0))
        fr.save(os.path.join(vdir, f"f{i - 30:02d}.png"))
    out_mp4 = os.path.join(OUT, f"gt_vs_b_boost_{arm}_disp50.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "5", "-i",
                    os.path.join(vdir, "f%02d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    out_mp4], check=True, capture_output=True)
    print("VIDEO_OK", arm, out_mp4)
print("BEST_ARM", best_arm, ssim(best_arm))
print("MEDIA_OK")
