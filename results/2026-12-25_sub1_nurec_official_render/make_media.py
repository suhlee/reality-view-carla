#!/usr/bin/env python3
import os, subprocess
from PIL import Image, ImageDraw
R = os.path.expanduser("~/carla-work/nurec-official-render")
CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")
CEIL = os.path.expanduser("~/carla-work/nurec-ceiling-render")
def label(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 420, 34], fill=(0, 0, 0))
    d.text((8, 8), text, fill=(255, 255, 0))
    return img
def hstack(panels, path):
    W = sum(p.width for p in panels); H = max(p.height for p in panels)
    out = Image.new("RGB", (W, H)); x = 0
    for p in panels:
        out.paste(p, (x, 0)); x += p.width
    out.save(path, quality=88)
# front compare frame14 GT | gsplat
hstack([label(Image.open(os.path.join(CEIL, "gt_front_frame14.png")).convert("RGB"), "GT front input view"),
        label(Image.open(os.path.join(R, "front_input_gsplat_frame14.png")).convert("RGB"), "NuRec gsplat official front")],
       os.path.join(R, "compare_front_gsplat_frame14.jpg"))
# rear compare frame14 GT | gsplat (downscale GT panel pair to 960 wide each)
gt = Image.open(os.path.join(CLIP, "frame14", "gt.png")).convert("RGB").resize((960, 540))
rs = Image.open(os.path.join(R, "rear5_gsplat_frame14.png")).convert("RGB").resize((960, 540))
hstack([label(gt, "GT rear-above"), label(rs, "NuRec 5cam gsplat official rear")],
       os.path.join(R, "compare_rear5_gsplat_frame14.jpg"))
for arm, gt_fn, lab in [
    ("front", lambda i: os.path.join(CEIL, f"gt_front_frame{i:02d}.png"), "NuRec gsplat front"),
    ("rear5", lambda i: os.path.join(CLIP, f"frame{i:02d}", "gt.png"), "NuRec gsplat rear5")]:
    vid = os.path.join(R, f"vid_{arm}"); os.makedirs(vid, exist_ok=True)
    for i in range(18):
        g = Image.open(gt_fn(i)).convert("RGB")
        r = Image.open(os.path.join(R, f"{'front_input' if arm=='front' else 'rear5'}_gsplat_frame{i:02d}.png")).convert("RGB")
        if arm == "rear5":
            g = g.resize((960, 540)); r = r.resize((960, 540))
        v = Image.new("RGB", (g.width + r.width, g.height))
        v.paste(label(g, "GT"), (0, 0)); v.paste(label(r, lab), (g.width, 0))
        v.save(os.path.join(vid, f"f{i:02d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i", os.path.join(vid, "f%02d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    os.path.join(R, f"gt_vs_{arm}_gsplat.mp4")], check=True, capture_output=True)
print("MEDIA_OK")
