import os, subprocess
import numpy as np
from PIL import Image, ImageDraw
ROOT="/mnt/hdd/suhlee/n-lichtfeld-20261228"
DATA="/mnt/hdd/suhlee/o-mesh-fill-20261228/b-depth-data-1080"
ARM=os.environ.get("ARM","base"); IMG=os.path.join(ROOT,"out2",ARM,"eval/img")
frames=[]
for idx in range(30,80):
    pid=f"town10_disp_frame_{idx:06d}"
    gt=np.asarray(Image.open(os.path.join(DATA,"town10_disp",f"frame_{idx:06d}","gt.png")).convert("RGB").resize((512,288),Image.LANCZOS))
    n=np.asarray(Image.open(os.path.join(IMG,f"{pid}_n.png")).convert("RGB").resize((512,288),Image.LANCZOS))
    row=np.concatenate([gt,n],axis=1)
    pil=Image.fromarray(row); d=ImageDraw.Draw(pil)
    d.rectangle([0,0,300,16],fill=(0,0,0)); d.text((4,3),f"GT | N  {pid}",fill=(255,255,0))
    frames.append(np.asarray(pil))
out=os.path.join(ROOT,"out2",ARM,"eval/n_gt_vs_result.mp4")
p=subprocess.Popen(["ffmpeg","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1024x288","-r","10","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",out],stdin=subprocess.PIPE)
for f in frames: p.stdin.write(f.tobytes())
p.stdin.close(); p.wait()
print(out,p.returncode)
