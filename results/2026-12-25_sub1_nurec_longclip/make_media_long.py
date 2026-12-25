#!/usr/bin/env python3
"""긴 클립 결과 미디어: 비교 사진 2장 + GT|결과 영상 2개 + 수치 통합."""
import json
import os
import subprocess

from PIL import Image, ImageDraw

L = os.path.expanduser("~/carla-work/nurec-longclip")
OUT = os.path.join(L, "media")
os.makedirs(OUT, exist_ok=True)


def label(img, text):
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, min(img.width, 430), 34], fill=(0, 0, 0))
    d.text((8, 8), text, fill=(255, 255, 0))
    return img


def hstack(panels, path, quality=88):
    w = sum(p.width for p in panels)
    h = max(p.height for p in panels)
    out = Image.new("RGB", (w, h))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width
    out.save(path, quality=quality)
    print("wrote", path, out.size)


# 전방 입력 시점 frame14: GT | 18f(8M) | 36f(8M) | 72f(8M)
panels = [label(Image.open(os.path.join(L, "render-front36-8m",
                                        "gt_front_frame14.png")),
                "GT front input view")]
for arm, lab in [("render-front18-8m", "NuRec front 18f cap8M SSIM .546"),
                 ("render-front36-8m", "NuRec front 36f cap8M SSIM .505"),
                 ("render-front72-8m", "NuRec front 72f cap8M SSIM .487")]:
    panels.append(label(Image.open(os.path.join(L, arm, "input_frame14.png")), lab))
hstack(panels, os.path.join(OUT, "compare_front_longclip_frame14.jpg"))

# 후방 GT 시점 frame14 (1280x720 -> 640x360 축소): GT | 18f | 36f | 72f (전부 8M)
gt = Image.open(os.path.expanduser(
    "~/carla-work/nurec-data/town10_long/clip00/frame14/gt.png")).resize((640, 360))
panels = [label(gt, "GT rear view")]
for arm, f, lab in [("render-multi18-8m", "multi18-8m_frame14.png",
                     "NuRec 5cam 18f cap8M SSIM .446"),
                    ("render-multi36-8m", "multi36-8m_frame14.png",
                     "NuRec 5cam 36f cap8M SSIM .457"),
                    ("render-multi72-8m", "multi72-8m_frame14.png",
                     "NuRec 5cam 72f cap8M SSIM .450")]:
    panels.append(label(Image.open(os.path.join(L, arm, f)).resize((640, 360)), lab))
hstack(panels, os.path.join(OUT, "compare_rear_longclip_frame14.jpg"))


def video(gt_fn, res_dir, res_fn, out_name, lab):
    vdir = os.path.join(OUT, "vid_" + out_name)
    os.makedirs(vdir, exist_ok=True)
    for i in range(18):
        gt = label(Image.open(gt_fn(i)), "GT")
        rs = label(Image.open(os.path.join(L, res_dir, res_fn(i))), lab)
        if rs.size != gt.size:
            rs = rs.resize(gt.size)
        v = Image.new("RGB", (gt.width + rs.width, gt.height))
        v.paste(gt, (0, 0))
        v.paste(rs, (gt.width, 0))
        v.save(os.path.join(vdir, f"f{i:02d}.png"))
    import shutil
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i",
                        os.path.join(vdir, "f%02d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        os.path.join(OUT, out_name + ".mp4")],
                       check=True, capture_output=True)
        print("wrote", out_name + ".mp4")
    else:
        print("ffmpeg 없음: 프레임만 저장", vdir)


video(lambda i: os.path.join(L, "render-front36-8m", f"gt_front_frame{i:02d}.png"),
      "render-front36-8m", lambda i: f"input_frame{i:02d}.png",
      "gt_vs_front36_8m", "NuRec front 36f cap8M")
video(lambda i: os.path.expanduser(
          f"~/carla-work/nurec-data/town10_long/clip00/frame{i:02d}/gt.png"),
      "render-multi36-8m", lambda i: f"multi36-8m_frame{i:02d}.png",
      "gt_vs_multi36_8m", "NuRec 5cam 36f cap8M")

# 수치 통합
arms = {}
for name in ["front18base", "front36", "front72", "front18-8m", "front36-8m",
             "front72-8m", "front18-20m", "front36-20m"]:
    p = os.path.join(L, f"render-{name}", "metrics.json")
    if os.path.exists(p):
        d = json.load(open(p))
        arms[name] = {"n_gaussians": d["n_gaussians"],
                      "mean": d["arms"]["input"]["mean"]}
for name in ["multi18base", "multi36", "multi72", "multi18-8m", "multi36-8m",
             "multi72-8m", "multi18-20m", "multi36-20m"]:
    p = os.path.join(L, f"render-{name}", "metrics.json")
    if os.path.exists(p):
        d = json.load(open(p))
        v = list(d.values())[0]
        arms[name] = {"n_gaussians": v["n_gaussians"], "mean": v["mean"]}
json.dump(arms, open(os.path.join(OUT, "metrics_all.json"), "w"), indent=1)
for k, v in arms.items():
    m = v["mean"]
    print(k, v["n_gaussians"], round(m["ssim"], 4), round(m["edge"], 4),
          round(m["coverage"], 4))
print("MEDIA_OK")
