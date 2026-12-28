#!/usr/bin/env python3
"""N안 깊이1920 팔 데이터셋: images/masks/sparse는 기존 data/와 동일(심링크),
depth TIFF만 재수집 네이티브 1920x1080으로 교체. 단일 변수 = 깊이 센서 해상도.
자차 마스크는 1920 격자에서 같은 기하 규칙으로 재계산해 깊이 0 처리.
궤적 일치(ego 위치)도 기존 meta와 대조해 보고. 시맨틱 GT 미사용."""
import json, math, os, sys
import numpy as np
from PIL import Image
import cv2
ROOT="/mnt/hdd/suhlee/n-lichtfeld-20261228"
SRC=os.path.join(ROOT,"data_d1920_src")
OLD="/mnt/hdd/suhlee/o-mesh-fill-20261228/b-depth-data-1080"
CAMS=["front","rear","left","right"]
RIG={"front":((2.40,0.0,0.75),-10.0,0.0),"rear":((-2.40,0.0,0.85),-10.0,180.0),
     "left":((0.0,-1.0,1.5),-15.0,-90.0),"right":((0.0,1.0,1.5),-15.0,90.0)}

def axes(pitch,yaw):
    p,y=math.radians(pitch),math.radians(yaw)
    f=np.array([math.cos(p)*math.cos(y),math.cos(p)*math.sin(y),math.sin(p)])
    r=np.array([-math.sin(y),math.cos(y),0.0]); u=np.cross(f,r)
    return f,r,u
def decode_depth(rgb):
    a=rgb.astype(np.float64)
    return (a[...,0]+a[...,1]*256+a[...,2]*256**2)/(256**3-1)*1000.0

W,H=1920,1080; f_px=(H/2)/math.radians(95)
us,vs=np.meshgrid(np.arange(W),np.arange(H))
du,dv=us-W/2.0,H/2.0-vs; rho=np.hypot(du,dv); theta=rho/f_px
with np.errstate(divide="ignore",invalid="ignore"):
    a=np.where(rho>1e-9,np.sin(theta)*du/np.maximum(rho,1e-9),0)
    b=np.where(rho>1e-9,np.sin(theta)*dv/np.maximum(rho,1e-9),0)
local=np.stack([np.cos(theta),a,b],-1)

def build(run):
    src=os.path.join(ROOT,"data",run)
    out=os.path.join(ROOT,"data_d1920",run)
    frames=sorted(int(d.split("_")[1]) for d in os.listdir(os.path.join(SRC,run)) if d.startswith("frame_"))
    old_frames=sorted(int(d.split("_")[1]) for d in os.listdir(os.path.join(OLD,run)) if d.startswith("frame_"))
    assert frames==old_frames, (run,"frame mismatch",len(frames),len(old_frames))
    # 궤적 대조
    maxdiff=0.0
    for idx in frames:
        m_new=json.load(open(os.path.join(SRC,run,f"frame_{idx:06d}","meta.json")))
        m_old=json.load(open(os.path.join(OLD,run,f"frame_{idx:06d}","meta.json")))
        for k in ("x","y","z"):
            maxdiff=max(maxdiff,abs(m_new["ego_location"][k]-m_old["ego_location"][k]))
    for sub in ("images","depth","masks","sparse/0"):
        os.makedirs(os.path.join(out,sub),exist_ok=True)
    for idx in frames:
        fd=os.path.join(SRC,run,f"frame_{idx:06d}")
        for cam in CAMS:
            for sub,ext in (("images","png"),("masks","png")):
                link=os.path.join(out,sub,f"{idx:06d}_{cam}.{ext}")
                if not os.path.lexists(link):
                    os.symlink(os.path.join(src,sub,f"{idx:06d}_{cam}.{ext}"),link)
            dep=decode_depth(np.asarray(Image.open(os.path.join(fd,cam+"_depth.png")).convert("RGB")))
            assert dep.shape==(H,W), (run,idx,cam,dep.shape)
            valid=np.isfinite(dep)&(dep>0.3)&(dep<80.0)&(theta<=math.radians(95))
            (rp,rpitch,ryaw)=RIG[cam]; rf,rr,ru=axes(rpitch,ryaw)
            pl=local*np.where(valid,dep,0)[...,None]
            pe=np.array(rp)+pl[...,0:1]*rf+pl[...,1:2]*rr+pl[...,2:3]*ru
            ego=valid&(np.abs(pe[...,0])<=2.75)&(np.abs(pe[...,1])<=1.20)&(pe[...,2]>=-0.2)&(pe[...,2]<=1.70)
            ego=cv2.dilate(ego.astype(np.uint8),np.ones((17,17),np.uint8))>0
            valid=valid&~ego
            dep_out=np.where(valid,dep,0).astype(np.float32)
            cv2.imwrite(os.path.join(out,"depth",f"{idx:06d}_{cam}.tif"),dep_out)
    for f in ("cameras.txt","images.txt","points3D.txt"):
        link=os.path.join(out,"sparse/0",f)
        if not os.path.lexists(link):
            os.symlink(os.path.join(src,"sparse/0",f),link)
    meta=json.load(open(os.path.join(src,"dataset.json")))
    meta.update({"depth_res":"1920x1080 native recollect","traj_maxdiff_m":maxdiff})
    json.dump(meta,open(os.path.join(out,"dataset.json"),"w"),indent=1)
    print(run,"frames",len(frames),"traj_maxdiff_m",round(maxdiff,4),flush=True)

if __name__=="__main__":
    for run in sys.argv[1:]: build(run)
