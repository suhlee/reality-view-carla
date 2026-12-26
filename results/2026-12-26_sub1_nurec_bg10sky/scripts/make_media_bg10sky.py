#!/usr/bin/env python3
import os, json, subprocess
from PIL import Image, ImageDraw
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
EVAL=f"{BASE}/eval"; GT=f"{BASE}/data-raw/val01/clip00"
OUT=f"{EVAL}/media_bg10sky"; os.makedirs(OUT,exist_ok=True)
agg=json.load(open(f"{EVAL}/aggregate_bg10sky.json"))
peak=open(f"{EVAL}/bg10sky_peak_step.txt").read().strip()
tag=f"bg10sky_{peak}_cap004"
ssim=agg[tag]["mean"]["ssim"]
def labeled(img,text):
    img=img.copy(); d=ImageDraw.Draw(img)
    d.rectangle([0,0,760,44],fill=(0,0,0)); d.text((12,10),text,fill=(255,255,0)); return img
panels=[]
for path,lab in [(f"{GT}/frame14/gt.png","GT val01 f14"),
 (f"{EVAL}/render_val01/bg05_infercap004_val01_frame14.png","baseline bg0.5+cap0.04 SSIM 0.4879"),
 (f"{EVAL}/render_val01/{tag}_val01_frame14.png",f"bg1.0+sky {peak}step+cap0.04 SSIM {ssim:.4f}")]:
    panels.append(labeled(Image.open(path).convert("RGB").resize((853,480)),lab))
comp=Image.new("RGB",(853*3,480))
for i,p in enumerate(panels): comp.paste(p,(853*i,0))
comp.save(os.path.join(OUT,"compare_val01_frame14.jpg"),quality=85)
vdir=os.path.join(OUT,"vframes"); os.makedirs(vdir,exist_ok=True)
for i in range(18):
    gt=labeled(Image.open(f"{GT}/frame{i:02d}/gt.png").convert("RGB").resize((640,360)),"GT val01")
    ft=labeled(Image.open(f"{EVAL}/render_val01/{tag}_val01_frame{i:02d}.png").convert("RGB").resize((640,360)),f"bg1.0+sky {peak}+cap0.04")
    fr=Image.new("RGB",(1280,360)); fr.paste(gt,(0,0)); fr.paste(ft,(640,0))
    fr.save(os.path.join(vdir,f"f{i:02d}.png"))
out_mp4=os.path.join(OUT,f"gt_vs_bg10sky{peak}_val01.mp4")
code=("import cv2,glob,os;fr=sorted(glob.glob(os.path.join('%s','f*.png')));"
      "im=cv2.imread(fr[0]);h,w=im.shape[:2];"
      "o=cv2.VideoWriter('%s',cv2.VideoWriter_fourcc(*'mp4v'),4,(w,h));"
      "[o.write(cv2.imread(f)) for f in fr];o.release();print('VIDEO_OK',os.path.getsize('%s'))"
      % (vdir, out_mp4, out_mp4))
subprocess.run([os.path.expanduser("~/carla-work/venv-sub/bin/python"),"-c",code],check=True)
print("MEDIA_BG10SKY_OK",tag,ssim,os.listdir(OUT))
