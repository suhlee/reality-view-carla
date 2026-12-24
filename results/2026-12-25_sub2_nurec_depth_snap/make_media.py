import os, subprocess
from PIL import Image, ImageDraw
BASE = os.path.expanduser("~/carla-work")
OUT = os.path.join(BASE, "nurec-snap-media")
os.makedirs(OUT, exist_ok=True)
def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 420, 34], fill=(0, 0, 0))
    d.text((12, 12), text, fill=(255, 255, 0))
    return img
f = 14
gt = Image.open(f"{BASE}/nurec-data/town10_clear/clip00/frame{f:02d}/gt.png").convert("RGB").resize((640, 360))
base = Image.open(f"{BASE}/nurec-render/nurec-out5_frame{f:02d}.png").convert("RGB").resize((640, 360))
snap = Image.open(f"{BASE}/nurec-snap/nurec-out5-snap025g10_frame{f:02d}.png").convert("RGB").resize((640, 360))
photo = Image.new("RGB", (1920, 360))
photo.paste(labeled(gt, "GT (sub2)"), (0, 0))
photo.paste(labeled(base, "NuRec 5cam base SSIM 0.4430"), (640, 0))
photo.paste(labeled(snap, "depth snap a0.25 g0.1 SSIM 0.4302"), (1280, 0))
photo.save(os.path.join(OUT, "compare_snap_frame14.jpg"), quality=88)
for arm, tag, label in [("snap3", "nurec-out3-snap025g10", "NuRec 3cam depth snap"),
                        ("snap5", "nurec-out5-snap025g10", "NuRec 5cam depth snap")]:
    d = os.path.join(OUT, arm); os.makedirs(d, exist_ok=True)
    for i in range(18):
        g = Image.open(f"{BASE}/nurec-data/town10_clear/clip00/frame{i:02d}/gt.png").convert("RGB").resize((640, 360))
        r = Image.open(f"{BASE}/nurec-snap/{tag}_frame{i:02d}.png").convert("RGB").resize((640, 360))
        fr = Image.new("RGB", (1280, 360))
        fr.paste(labeled(g, "GT"), (0, 0)); fr.paste(labeled(r, label), (640, 0))
        fr.save(os.path.join(d, f"{i:02d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i", os.path.join(d, "%02d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    os.path.join(OUT, f"gt_vs_{arm}.mp4")], check=True,
                   capture_output=True)
print("MEDIA_OK", os.listdir(OUT))
