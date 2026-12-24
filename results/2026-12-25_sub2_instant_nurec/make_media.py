import os, subprocess
from PIL import Image, ImageDraw
BASE = os.path.expanduser("~/carla-work")
OUT = os.path.join(BASE, "nurec-media")
os.makedirs(OUT, exist_ok=True)
def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 300, 34], fill=(0, 0, 0))
    d.text((12, 12), text, fill=(255, 255, 0))
    return img
f = 14
gt = Image.open(f"{BASE}/nurec-data/town10_clear/clip00/frame{f:02d}/gt.png").convert("RGB").resize((640, 360))
r3 = Image.open(f"{BASE}/nurec-render/nurec-out3_frame{f:02d}.png").convert("RGB").resize((640, 360))
r5 = Image.open(f"{BASE}/nurec-render/nurec-out5_frame{f:02d}.png").convert("RGB").resize((640, 360))
photo = Image.new("RGB", (1920, 360))
photo.paste(labeled(gt, "GT (sub2)"), (0, 0))
photo.paste(labeled(r3, "NuRec 3cam SSIM 0.4191"), (640, 0))
photo.paste(labeled(r5, "NuRec 5cam SSIM 0.4430"), (1280, 0))
photo.save(os.path.join(OUT, "compare_frame14.jpg"), quality=88)
for arm, label in [("nurec-out3", "NuRec 3cam"), ("nurec-out5", "NuRec 5cam")]:
    d = os.path.join(OUT, arm); os.makedirs(d, exist_ok=True)
    for i in range(18):
        g = Image.open(f"{BASE}/nurec-data/town10_clear/clip00/frame{i:02d}/gt.png").convert("RGB").resize((640, 360))
        r = Image.open(f"{BASE}/nurec-render/{arm}_frame{i:02d}.png").convert("RGB").resize((640, 360))
        fr = Image.new("RGB", (1280, 360))
        fr.paste(labeled(g, "GT"), (0, 0)); fr.paste(labeled(r, label), (640, 0))
        fr.save(os.path.join(d, f"{i:02d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i", os.path.join(d, "%02d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    os.path.join(OUT, f"gt_vs_{arm}.mp4")], check=True,
                   capture_output=True)
print("MEDIA_OK", os.listdir(OUT))
