#!/usr/bin/env python3
"""GT|zero-shot|expand-peak compare + GT|expand-peak video (val01). Usage: make_media_expand.py <peak_arm> <label>"""
import os, subprocess, sys
from PIL import Image, ImageDraw
peak=sys.argv[1]; label=sys.argv[2] if len(sys.argv)>2 else peak
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
EVAL=f"{BASE}/eval"; GT=f"{BASE}/data-raw/val01/clip00"
OUT=f"{EVAL}/media_expand"; os.makedirs(OUT,exist_ok=True)
def labeled(img,text):
    img=img.copy(); d=ImageDraw.Draw(img)
    d.rectangle([0,0,420,44],fill=(0,0,0)); d.text((12,10),text,fill=(255,255,0)); return img
panels=[]
for path,lab in [(f"{GT}/frame14/gt.png","GT val01 f14"),
 (f"{EVAL}/render_val01/zeroshot_val01_frame14.png","zero-shot 3cam cap8m"),
 (f"{EVAL}/render_val01/{peak}_val01_frame14.png",label)]:
    panels.append(labeled(Image.open(path).convert("RGB").resize((853,480)),lab))
comp=Image.new("RGB",(853*3,480))
for i,p in enumerate(panels): comp.paste(p,(853*i,0))
comp.save(os.path.join(OUT,"compare_val01_frame14.jpg"),quality=88)
vdir=os.path.join(OUT,"vframes"); os.makedirs(vdir,exist_ok=True)
for i in range(18):
    gt=labeled(Image.open(f"{GT}/frame{i:02d}/gt.png").convert("RGB").resize((640,360)),"GT val01")
    ft=labeled(Image.open(f"{EVAL}/render_val01/{peak}_val01_frame{i:02d}.png").convert("RGB").resize((640,360)),label)
    fr=Image.new("RGB",(1280,360)); fr.paste(gt,(0,0)); fr.paste(ft,(640,0))
    fr.save(os.path.join(vdir,f"f{i:02d}.png"))
try:
    subprocess.run(["ffmpeg","-y","-framerate","4","-i",os.path.join(vdir,"f%02d.png"),
     "-c:v","libx264","-pix_fmt","yuv420p","-r","30",os.path.join(OUT,"gt_vs_expand_peak_val01.mp4")],
     check=True,capture_output=True)
except (FileNotFoundError, subprocess.CalledProcessError):
    import glob
    try:
        import cv2
    except ModuleNotFoundError:
        # sub1: cv2 lives in ~/carla-work/venv-sub (instant-nurec venv has no ffmpeg/cv2)
        code=("import cv2,glob,os;fr=sorted(glob.glob(os.path.join('%s','f*.png')));"
              "im=cv2.imread(fr[0]);h,w=im.shape[:2];"
              "o=cv2.VideoWriter('%s',cv2.VideoWriter_fourcc(*'mp4v'),4,(w,h));"
              "[o.write(cv2.imread(f)) for f in fr];o.release();print('VIDEO_CV2_OK',os.path.getsize('%s'))"
              % (vdir, os.path.join(OUT,"gt_vs_expand_peak_val01.mp4"), os.path.join(OUT,"gt_vs_expand_peak_val01.mp4")))
        subprocess.run([os.path.expanduser("~/carla-work/venv-sub/bin/python"),"-c",code],check=True)
        print("MEDIA_EXPAND_OK",os.listdir(OUT)); raise SystemExit
    frames=sorted(glob.glob(os.path.join(vdir,"f*.png")))
    img=cv2.imread(frames[0]); h,w=img.shape[:2]
    out=cv2.VideoWriter(os.path.join(OUT,"gt_vs_expand_peak_val01.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),4,(w,h))
    for f in frames: out.write(cv2.imread(f))
    out.release(); print("VIDEO_CV2_OK",os.path.getsize(os.path.join(OUT,"gt_vs_expand_peak_val01.mp4")))
print("MEDIA_EXPAND_OK",os.listdir(OUT))
