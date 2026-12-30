#!/usr/bin/env python3
"""Q3 mask redesign + uncertainty + dynamic blending (O2 FLUX queue), offline.
Reuses Q2 s005 cand (eval15+disp50) and s030 cand (eval15). No GPU.
Arms: distance-alpha into hole, core-only, uncertainty (lod + boundary dist),
importance (center/near) dynamic alpha, sky weak. Gate +0.01 vs input 0.6746.
"""
import json, os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw
ROOT="/mnt/hdd/suhlee/o2-flux-queue-20261230"
CACHE="/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
Q2=os.path.join(ROOT,"q2_lowstrength","frames")
OUT=os.path.join(ROOT,"q3_mask"); os.makedirs(os.path.join(OUT,"frames"),exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",os.path.expanduser("~/carla-work"),os.path.join(ROOT,"code")]:
    sys.path.insert(0,p)
os.environ["CUDA_VISIBLE_DEVICES"]=""
import cv2
from q1_freq_blend import SCENES
from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics

def label(im,text):
    im=im.copy(); dr=ImageDraw.Draw(im)
    dr.rectangle([0,0,8+7*len(text),18],fill=(0,0,0)); dr.text((4,3),text,fill=(255,255,0)); return im

def alphas(hole,lod):
    h=hole.astype(np.uint8)
    dh=cv2.distanceTransform(h,cv2.DIST_L2,5)          # dist into hole
    mask=cv2.dilate(h,np.ones((9,9),np.uint8))>0
    dm=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    H,W=hole.shape
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    center=1-np.abs(xx-W/2)/(W/2)                       # 1 center
    near=yy/H                                           # 1 bottom(near)
    lodn=np.clip(lod/ (np.percentile(lod[lod>0],95) if (lod>0).any() else 1),0,1)
    out={}
    for w in (16,32,64):
        for a in (0.25,0.4,0.6):
            out[f"dist_w{w}_a{int(a*100)}"]=np.clip(dh/w,0,1)*a
    for a in (0.15,0.25,0.4):
        out[f"core_a{int(a*100)}"]=hole.astype(np.float32)*a
    # uncertainty: deeper into hole + higher lod -> more generation; observed closed
    for a in (0.3,0.5):
        u=np.clip(dh/32,0,1)*(0.5+0.5*lodn)
        out[f"unc_a{int(a*100)}"]=u*a
        out[f"uncinv_a{int(a*100)}"]=np.clip(dh/32,0,1)*(1-0.5*lodn)*a
    # dynamic importance: center+near stronger, periphery weak, sky(top) weakest
    imp=(0.3+0.7*center)*(0.4+0.6*near)
    for a in (0.3,0.5):
        out[f"dyn_a{int(a*100)}"]=np.clip(dm/48,0,1)*imp*a
        out[f"dynhole_a{int(a*100)}"]=np.clip(dh/32,0,1)*imp*a
    out["blend25_ref"]=mask.astype(np.float32)*0.25
    out["feather48_a30_ref"]=np.clip(dm/48,0,1)*0.30
    return out

def run(jobs,arm,cand_suffix,save=False):
    rows={}
    for run_name,idx in jobs:
        pid=f"{run_name}_frame_{idx:06d}"
        d=np.load(os.path.join(CACHE,pid+".npz"))
        hole,gt,base_pre,lod=d["hole"].astype(bool),d["gt"],d["base_pre"],d["lod"].astype(np.float32)
        mask=cv2.dilate(hole.astype(np.uint8),np.ones((9,9),np.uint8))>0
        cand=np.asarray(Image.open(os.path.join(Q2,f"{pid}_{cand_suffix}_cand.png")).convert("RGB"))
        pre=base_pre.copy(); pre[mask]=cand[mask]
        inp,raw=apply_ego(base_pre),apply_ego(pre)
        mb=metrics(inp,gt,hole)
        for name,a in alphas(hole,lod).items():
            img=np.clip(np.round(inp.astype(np.float32)+a[...,None]*(raw.astype(np.float32)-inp.astype(np.float32))),0,255).astype(np.uint8)
            m=metrics(img,gt,hole)
            rows.setdefault(name,[]).append({"id":pid,"ssim":m.get("ssim_gt"),"psnr":m.get("psnr_gt"),"edge":m.get("edge_f1_gt"),"input_ssim":mb.get("ssim_gt")})
            if save:
                Image.fromarray(img).save(os.path.join(OUT,"frames",f"{pid}_{arm}_{name}.png"))
    agg={}
    for name,r in rows.items():
        agg[name]={"n":len(r),**{k:round(float(np.mean([x[k] for x in r])),4) for k in ("ssim","psnr","edge","input_ssim")}}
    return agg

summary={"arms":{}}
for arm,suffix in (("s005","s005"),("s030","s030")):
    agg=run(EVAL15,arm,suffix)
    summary["arms"][arm]=agg
    print("ARM",arm,sorted(agg.items(),key=lambda kv:-kv[1]["ssim"])[:5],flush=True)
best=max(((arm,name,v["ssim"]) for arm,agg in summary["arms"].items() for name,v in agg.items() if not name.endswith("_ref")),key=lambda t:t[2])
summary["best_eval15"]={"arm":best[0],"composite":best[1],"ssim":best[2]}
print("BEST",summary["best_eval15"],flush=True)
# disp50 only s005 cand exists; if best arm s030, disp uses same composite on s005 (note)
agg=run(DISP,"disp50","disp50_s005",save=True)
summary["disp50_s005"]=agg
print("DISP50 best-comp",agg[best[1]],"blend25",agg["blend25_ref"],flush=True)
# media
rows_img=[]
for pid in SCENES:
    d=np.load(os.path.join(CACHE,pid+".npz")); hole,gt,base_pre,lod=d["hole"].astype(bool),d["gt"],d["base_pre"],d["lod"].astype(np.float32)
    mask=cv2.dilate(hole.astype(np.uint8),np.ones((9,9),np.uint8))>0
    cand=np.asarray(Image.open(os.path.join(Q2,f"{pid}_{best[0]}_cand.png")).convert("RGB"))
    pre=base_pre.copy(); pre[mask]=cand[mask]; inp,raw=apply_ego(base_pre),apply_ego(pre)
    a=alphas(hole,lod)[best[1]]
    img=np.clip(np.round(inp.astype(np.float32)+a[...,None]*(raw.astype(np.float32)-inp.astype(np.float32))),0,255).astype(np.uint8)
    panels=[label(Image.fromarray(gt),"GT"),label(Image.fromarray(inp),"input O"),label(Image.fromarray(img),f"Q3 {best[0]} {best[1]}")]
    row=Image.new("RGB",(sum(p.width for p in panels),panels[0].height)); x=0
    for p in panels: row.paste(p,(x,0)); x+=p.width
    rows_img.append(row)
contact=Image.new("RGB",(rows_img[0].width,sum(r.height for r in rows_img))); y=0
for r in rows_img: contact.paste(r,(0,y)); y+=r.height
contact.resize((contact.width//2,contact.height//2)).save(os.path.join(OUT,"media_q3_best_contact.jpg"),quality=88)
for run_name,idx in DISP:
    pid=f"{run_name}_frame_{idx:06d}"; gt=np.load(os.path.join(CACHE,pid+".npz"))["gt"]
    img=np.asarray(Image.open(os.path.join(OUT,"frames",f"{pid}_disp50_{best[1]}.png")).convert("RGB"))
    pair=Image.new("RGB",(gt.shape[1]*2,gt.shape[0]))
    pair.paste(label(Image.fromarray(gt),"GT"),(0,0)); pair.paste(label(Image.fromarray(img),f"Q3 {best[1]}"),(gt.shape[1],0))
    pair.resize((1024,288)).save(os.path.join(OUT,"frames",f"pair_q3_{idx:06d}.png"))
subprocess.run(["ffmpeg","-y","-framerate","10","-pattern_type","glob","-i",os.path.join(OUT,"frames","pair_q3_*.png"),"-c:v","libx264","-pix_fmt","yuv420p","-r","10","-movflags","+faststart",os.path.join(OUT,"media_q3_best_video.mp4")],check=False,capture_output=True)
json.dump(summary,open(os.path.join(OUT,"summary_q3.json"),"w"),ensure_ascii=False,indent=1)
print("Q3_DONE",summary["best_eval15"])
