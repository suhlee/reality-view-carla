#!/usr/bin/env python3
"""cap8m 미디어 마무리: 5cam 비교사진 + 양쪽 영상 패널 jpg (ffmpeg 없음)."""
import json, os
from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "carla-work/nurec-cap8m")
CLIP = os.path.join(HOME, "carla-work/nurec-data/town10_clear/clip00")
res = json.load(open(os.path.join(OUT, "metrics.json")))

def font(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, s)
    return ImageFont.load_default()

frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
for cam in ["3cam", "5cam"]:
    m2 = res["arms"][f"{cam}_2m"]["mean"]
    m8 = res["arms"][f"{cam}_8m"]["mean"]
    panels = [
        (os.path.join(CLIP, "frame14/gt.png"), "GT rear view"),
        (os.path.join(OUT, f"{cam}_2m_frame14.png"),
         f"NuRec {cam} cap2M SSIM {m2['ssim']:.4f}"),
        (os.path.join(OUT, f"{cam}_8m_frame14.png"),
         f"NuRec {cam} cap8M SSIM {m8['ssim']:.4f}"),
        (os.path.join(OUT, f"{cam}_8m_ego_frame14.png"),
         f"NuRec {cam} cap8M+ego SSIM {m8['ego_ssim']:.4f}"),
    ]
    w, h = 640, 360
    canvas = Image.new("RGB", (w * 4, h + 40), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for j, (path, t) in enumerate(panels):
        canvas.paste(Image.open(path).convert("RGB").resize((w, h)), (j * w, 40))
        d.text((j * w + 12, 8), t, font=font(22), fill=(255, 255, 255))
    canvas.save(os.path.join(OUT, f"compare_{cam}_cap8m_frame14.jpg"), quality=88)
    vdir = os.path.join(OUT, f"vid_{cam}")
    os.makedirs(vdir, exist_ok=True)
    for i, f in enumerate(frames):
        gt = Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB").resize((640, 360))
        rs = Image.open(os.path.join(
            OUT, f"{cam}_8m_ego_frame{i:02d}.png")).convert("RGB").resize((640, 360))
        c = Image.new("RGB", (1280, 400), (20, 20, 20))
        d = ImageDraw.Draw(c)
        c.paste(gt, (0, 40)); c.paste(rs, (640, 40))
        d.text((12, 8), "GT", font=font(24), fill=(255, 255, 255))
        d.text((652, 8), f"NuRec {cam} cap8M+ego", font=font(24),
               fill=(255, 255, 255))
        c.save(os.path.join(vdir, f"{i:02d}.jpg"), quality=88)
    print(cam, "media ok")
print("MEDIA_FINISH_OK")
