#!/usr/bin/env python3
"""B안 궁합 맞추기 미디어: GT|BEV|기존B-full|각 팔 최고 비교 사진 + 최고 팔 disp50 영상."""
import glob, json, os, subprocess
from PIL import Image, ImageDraw
B = "/mnt/hdd/suhlee/sdxl-full-depth"
W = f"{B}/b-tune-20261227"
OUT = f"{W}/media"; os.makedirs(OUT, exist_ok=True)
ARMS = ["fresh-lowunet", "fresh-condonly", "cont-low", "cont-condrand", "cont-freezeunet"]

def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 470, 22], fill=(0, 0, 0)); d.text((4, 4), text, fill=(255, 255, 0))
    return img
def load(p): return Image.open(p).convert("RGB").resize((640, 360))

def best_eval(name):
    rows = []
    for p in glob.glob(f"{W}/eval-{name}-ck*-cond*/metrics.json"):
        m = json.load(open(p))
        rows.append((m["mean_all"]["ssim_gt"], os.path.dirname(p)))
    return max(rows) if rows else None

pair = "town10_clear_frame_000010"
panels = [
    labeled(load(f"{B}/eval-bfull-best-cond0.3/{pair}_gt.png"), "GT (정답 화면)"),
    labeled(load(f"{B}/eval-bfull-best-cond0.3/{pair}_bev.png"), "BEV input (위에서 본 합성)"),
    labeled(load(f"{B}/eval-bfull-best-cond0.3/{pair}_after.png"),
            "prev B-full ck800 cond0.3 SSIM 0.4207"),
]
best_overall = None
for a in ARMS:
    be = best_eval(a)
    if be:
        ss, d = be
        panels.append(labeled(load(f"{d}/{pair}_after.png"),
                              f"{a} {os.path.basename(d)} SSIM {ss:.4f}"))
        if best_overall is None or ss > best_overall[0]:
            best_overall = (ss, a, d)
    else:
        panels.append(labeled(Image.new("RGB", (640, 360), (40, 40, 40)), f"{a} failed"))
cols = 4
rows_n = (len(panels) + cols - 1) // cols
comp = Image.new("RGB", (640 * cols, 360 * rows_n))
for i, p in enumerate(panels):
    comp.paste(p, ((i % cols) * 640, (i // cols) * 360))
comp.save(f"{OUT}/compare_b_tune.jpg", quality=88)
print("compare panels", len(panels), "best", best_overall)

if best_overall:
    ss, a, d = best_overall
    disp = f"{W}/eval-{a}-disp50"
    if os.path.isdir(disp):
        vdir = f"{OUT}/vframes"; os.makedirs(vdir, exist_ok=True)
        for i in range(30, 80):
            pid = f"town10_disp_frame_{i:06d}"
            g = labeled(load(f"{disp}/{pid}_gt.png"), "GT")
            r = labeled(load(f"{disp}/{pid}_after.png"), f"B tune best {a} SSIM {ss:.4f}")
            fr = Image.new("RGB", (1280, 360)); fr.paste(g, (0, 0)); fr.paste(r, (640, 0))
            fr.save(f"{vdir}/f{i-30:02d}.png")
        subprocess.run(["ffmpeg", "-y", "-framerate", "5", "-i", f"{vdir}/f%02d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        f"{OUT}/gt_vs_b_tune_best_disp50.mp4"],
                       check=True, capture_output=True)
        print("VIDEO_OK", a)
print("MEDIA_OK")
