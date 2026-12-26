#!/usr/bin/env python3
"""비교 사진(GT|3대|5대) + GT|5대 2분할 프레임 + 자차 합성 보조 지표.
자차 합성: 양 팔 동일하게 추출 Model3(renderer='extracted' 명시, 폴백 금지).
주 지표는 기존과 같은 자차 미합성 SSIM이며, 합성 SSIM은 보조로만 기록한다.
실행: 서브1 instant-nurec/.venv 파이썬 (torch 필요)."""
import os, json, sys
import numpy as np
from PIL import Image, ImageDraw
BASE = os.path.expanduser("~/carla-work/nurec-stage2-3cam")
WORK = "/mnt/data/suhlee/nurec-3v5-fair-20261226"
OUT = f"{WORK}/media"; os.makedirs(OUT, exist_ok=True)
agg = json.load(open(f"{WORK}/eval/aggregate_3v5.json"))
peak = open(f"{WORK}/eval/bg00five_peak_step.txt").read().strip()
five_tag = f"bg00five_{peak}_cap004"
s3 = agg["bg00three_100_cap004"]["mean"]["ssim"]
s5 = agg[five_tag]["mean"]["ssim"]

def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 760, 44], fill=(0, 0, 0)); d.text((12, 10), text, fill=(255, 255, 0))
    return img

panels = []
for path, lab in [
    (f"{BASE}/data-raw/val01/clip00/frame14/gt.png", "GT val01 f14"),
    (f"{WORK}/eval/render_val01/bg00three_100_cap004_val01_frame14.png",
     f"3cam bg0 100step+cap0.04 SSIM {s3:.4f}"),
    (f"{WORK}/eval/render_val01/{five_tag}_val01_frame14.png",
     f"5cam bg0 {peak}step+cap0.04 SSIM {s5:.4f}")]:
    panels.append(labeled(Image.open(path).convert("RGB").resize((853, 480)), lab))
comp = Image.new("RGB", (853 * 3, 480))
for i, p in enumerate(panels): comp.paste(p, (853 * i, 0))
comp.save(os.path.join(OUT, "compare_val01_frame14.jpg"), quality=85)

vdir = os.path.join(OUT, "vframes"); os.makedirs(vdir, exist_ok=True)
for i in range(18):
    gt = labeled(Image.open(f"{BASE}/data-raw/val01/clip00/frame{i:02d}/gt.png")
                 .convert("RGB").resize((640, 360)), "GT val01")
    ft = labeled(Image.open(f"{WORK}/eval/render_val01/{five_tag}_val01_frame{i:02d}.png")
                 .convert("RGB").resize((640, 360)), f"5cam bg0 {peak}step+cap0.04")
    fr = Image.new("RGB", (1280, 360)); fr.paste(gt, (0, 0)); fr.paste(ft, (640, 0))
    fr.save(os.path.join(vdir, f"f{i:02d}.png"))
print("MEDIA_FRAMES_OK", five_tag, s3, s5)

# --- 자차 합성 보조 지표 (양 팔 동일 추출 Model3) ---
sys.path.insert(0, os.path.expanduser("~/carla-work"))
sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
import render_gt as R
from geo_ego import draw_ego_default, ego_renderer_status
res = {}
for name, root, tag in [("bg00three_100_cap004", f"{WORK}/eval", "bg00three_100_cap004"),
                        ("three_bg05_200_cap004", f"{BASE}/eval", "bg05_infercap004"),
                        (five_tag, f"{WORK}/eval", five_tag)]:
    per_clip = {}
    for v in ["val01", "val02", "val03", "val04"]:
        ss = []
        for i in range(18):
            img = np.asarray(Image.open(f"{root}/render_{v}/{tag}_{v}_frame{i:02d}.png")
                             .convert("RGB"))
            gt = np.asarray(Image.open(f"{BASE}/data-raw/{v}/clip00/frame{i:02d}/gt.png")
                            .convert("RGB"), dtype=np.float32) / 255.0
            zbuf = np.full(img.shape[:2], np.inf, dtype=np.float32)
            out, _ = draw_ego_default(img, zbuf, renderer="extracted")
            ss.append(R.ssim(out.astype(np.float32) / 255.0, gt))
        per_clip[v] = float(np.mean(ss))
    res[name] = {"ssim_ego_extracted_model3": float(np.mean(list(per_clip.values()))),
                 "per_clip": per_clip}
    print(name, res[name]["ssim_ego_extracted_model3"], ego_renderer_status())
json.dump(res, open(f"{WORK}/eval/ego_extracted_3v5.json", "w"), indent=1)
print("EGO_EXTRACTED_OK", json.dumps(res))
