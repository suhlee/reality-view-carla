#!/usr/bin/env python3
"""GT|zero-shot|stage2 compare + GT|stage2 video (val01)."""
import os, subprocess
from PIL import Image, ImageDraw
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
EVAL=f"{BASE}/eval"; GT=f"{BASE}/data-raw/val01/clip00"
OUT=f"{EVAL}/media"; os.makedirs(OUT,exist_ok=True)
def labeled(img,text):
    img=img.copy(); d=ImageDraw.Draw(img)
    d.rectangle([0,0,340,44],fill=(0,0,0)); d.text((12,10),text,fill=(255,255,0)); return img
panels=[]
for path,label in [(f"{GT}/frame14/gt.png","GT val01 f14"),
 (f"{EVAL}/render_val01/zeroshot_val01_frame14.png","zero-shot 3cam cap8m"),
 (f"{EVAL}/render_val01/stage2_400_val01_frame14.png","stage2 render 400step")]:
    panels.append(labeled(Image.open(path).convert("RGB").resize((853,480)),label))
comp=Image.new("RGB",(853*3,480))
for i,p in enumerate(panels): comp.paste(p,(853*i,0))
comp.save(os.path.join(OUT,"compare_val01_frame14.jpg"),quality=88)
vdir=os.path.join(OUT,"vframes"); os.makedirs(vdir,exist_ok=True)
for i in range(18):
    gt=labeled(Image.open(f"{GT}/frame{i:02d}/gt.png").convert("RGB").resize((640,360)),"GT val01")
    ft=labeled(Image.open(f"{EVAL}/render_val01/stage2_400_val01_frame{i:02d}.png").convert("RGB").resize((640,360)),"stage2 400step")
    fr=Image.new("RGB",(1280,360)); fr.paste(gt,(0,0)); fr.paste(ft,(640,0))
    fr.save(os.path.join(vdir,f"f{i:02d}.png"))
subprocess.run(["ffmpeg","-y","-framerate","4","-i",os.path.join(vdir,"f%02d.png"),
 "-c:v","libx264","-pix_fmt","yuv420p","-r","30",os.path.join(OUT,"gt_vs_stage2_val01.mp4")],
 check=True,capture_output=True)
print("MEDIA_OK",os.listdir(OUT))
