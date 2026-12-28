#!/usr/bin/env python3
"""N안 2차: B 시간창 / C 동적마스킹 데이터셋 변형 생성. 시맨틱 GT 미사용."""
import json, math, os, shutil, sys
import numpy as np
from PIL import Image
import cv2
ROOT="/mnt/hdd/suhlee/n-lichtfeld-20261228"
DATA="/mnt/hdd/suhlee/o-mesh-fill-20261228/b-depth-data-1080"
CAMS=["front","rear","left","right"]
EVAL={"town15_clear":[10,82,124,163,205,247],"town10_rain":[10,37,64,94,121,154],
"town10_clear":[10],"town12_clear":[34],"town12_cloudy":[199],"town10_disp":list(range(30,80)),
"town10_sunset":[10,88,148,208,268],"town12_sunset":[31,91,151,298],
"town10_rain_tr":[67,127],"town10_cloudy":[19,79,139,199],"town12_rain_tr":[25,85,145,205]}
# val29 추가 프레임
EVAL["town12_clear"]+=[55,115,175,235,295]; EVAL["town12_cloudy"]+=[64,124,184]; EVAL["town10_clear"]+=[70,130]

def frame_indices(run):
    src=os.path.join(DATA,run)
    return sorted(int(d.split("_")[1]) for d in os.listdir(src) if d.startswith("frame_"))

def copy_dataset(run,out,keep_frames,mask_override=None):
    src=os.path.join(ROOT,"data",run)
    if os.path.exists(out): print("exists",out); return
    for sub in ("images","depth","masks","sparse/0"):
        os.makedirs(os.path.join(out,sub))
    keep=set(keep_frames)
    for idx in keep_frames:
        for cam in CAMS:
            for sub,ext in (("images","png"),("depth","tif")):
                os.symlink(os.path.join(src,sub,f"{idx:06d}_{cam}.{ext}"),os.path.join(out,sub,f"{idx:06d}_{cam}.{ext}"))
            mp=os.path.join(out,"masks",f"{idx:06d}_{cam}.png")
            if mask_override and (idx,cam) in mask_override:
                Image.fromarray(mask_override[(idx,cam)]).save(mp)
            else:
                os.symlink(os.path.join(src,"masks",f"{idx:06d}_{cam}.png"),mp)
    shutil.copy(os.path.join(src,"sparse/0/cameras.txt"),os.path.join(out,"sparse/0/cameras.txt"))
    lines=open(os.path.join(src,"sparse/0/images.txt")).read().strip().split("\n\n")
    kept=[]; centers=[]
    for ln in lines:
        name=ln.split()[-1]; idx=int(name.split("_")[0])
        if idx in keep:
            kept.append(ln)
            q=np.array([float(x) for x in ln.split()[1:5]]); t=np.array([float(x) for x in ln.split()[5:8]])
            w,x,y,z=q
            R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
            centers.append(-R.T@t)
    open(os.path.join(out,"sparse/0/images.txt"),"w").write("\n\n".join(kept)+"\n")
    centers=np.array(centers)
    pts=[]
    for ln in open(os.path.join(src,"sparse/0/points3D.txt")):
        p=ln.split(); xyz=np.array([float(p[1]),float(p[2]),float(p[3])])
        if np.min(np.linalg.norm(centers-xyz,axis=1))<70.0: pts.append(ln)
    open(os.path.join(out,"sparse/0/points3D.txt"),"w").writelines(pts)
    meta=json.load(open(os.path.join(src,"dataset.json")))
    meta.update({"frames":len(keep_frames),"images":len(kept),"points":len(pts)})
    json.dump(meta,open(os.path.join(out,"dataset.json"),"w"),indent=1)
    print(out,"frames",len(keep_frames),"points",len(pts),flush=True)

def window(run):
    idxs=frame_indices(run); ev=EVAL[run]
    keep=[i for i in idxs if any(abs(i-e)<=45 for e in ev)]
    copy_dataset(run,os.path.join(ROOT,"data_win",run),keep)

def axes(pitch,yaw):
    p,y=math.radians(pitch),math.radians(yaw)
    f=np.array([math.cos(p)*math.cos(y),math.cos(p)*math.sin(y),math.sin(p)])
    r=np.array([-math.sin(y),math.cos(y),0.0]); u=np.cross(f,r)
    return f,r,u
def decode_depth(rgb):
    a=rgb.astype(np.float64)
    return (a[...,0]+a[...,1]*256+a[...,2]*256**2)/(256**3-1)*1000.0

def dynmask(run):
    """복셀 점유 프레임 수<=2 & 비지면 픽셀을 동적으로 마스킹."""
    idxs=frame_indices(run)
    W,H=960,540; f_px=(H/2)/math.radians(95)
    us,vs=np.meshgrid(np.arange(W),np.arange(H))
    du,dv=us-W/2.0,H/2.0-vs; rho=np.hypot(du,dv); theta=rho/f_px
    with np.errstate(divide="ignore",invalid="ignore"):
        a=np.where(rho>1e-9,np.sin(theta)*du/np.maximum(rho,1e-9),0)
        b=np.where(rho>1e-9,np.sin(theta)*dv/np.maximum(rho,1e-9),0)
    local=np.stack([np.cos(theta),a,b],-1)
    RIG={"front":((2.40,0.0,0.75),-10.0,0.0),"rear":((-2.40,0.0,0.85),-10.0,180.0),
         "left":((0.0,-1.0,1.5),-15.0,-90.0),"right":((0.0,1.0,1.5),-15.0,90.0)}
    # 1패스: 복셀별 점유 프레임 집합 (stride4)
    from collections import defaultdict
    vox=defaultdict(set); cache={}
    for idx in idxs:
        fd=os.path.join(DATA,run,f"frame_{idx:06d}")
        meta=json.load(open(os.path.join(fd,"meta.json")))
        ego=meta["ego_location"]; eyaw=math.radians(meta["ego_rotation"]["yaw"])
        for cam in CAMS:
            dep=decode_depth(np.asarray(Image.open(os.path.join(fd,cam+"_depth.png")).convert("RGB")))
            valid=np.isfinite(dep)&(dep>0.3)&(dep<40.0)&(theta<=math.radians(95))
            (rp,rpitch,ryaw)=RIG[cam]; rf,rr,ru=axes(rpitch,ryaw)
            pl=local*np.where(valid,dep,0)[...,None]
            pe=np.array(rp)+pl[...,0:1]*rf+pl[...,1:2]*rr+pl[...,2:3]*ru  # ego frame x전 y우 z상
            # world (x전,y우) 회전
            wx=ego["x"]+pe[...,0]*math.cos(eyaw)-pe[...,1]*math.sin(eyaw)
            wy=ego["y"]+pe[...,0]*math.sin(eyaw)+pe[...,1]*math.cos(eyaw)
            wz=ego["z"]+pe[...,2]
            cache[(idx,cam)]=(valid,pe[...,2],wx,wy,wz)
            sel=np.zeros_like(valid); sel[::4,::4]=True; sel&=valid&(pe[...,2]>0.4)
            keys=np.stack([np.floor(wx[sel]/0.5),np.floor(wy[sel]/0.5),np.floor(wz[sel]/0.5)],1).astype(np.int64)
            for k in map(tuple,np.unique(keys,axis=0)): vox[k].add(idx)
    dyn_vox={k for k,s in vox.items() if len(s)<=1}
    dyn_codes=np.array([((k[0]+10000)*20000+(k[1]+10000))*2000+(k[2]+1000) for k in dyn_vox],dtype=np.int64)
    print(run,"voxels",len(vox),"dynamic",len(dyn_vox),flush=True)
    overrides={}
    for idx in idxs:
        for cam in CAMS:
            valid,z,wx,wy,wz=cache[(idx,cam)]
            kx=np.floor(wx/0.5).astype(np.int64)+10000; ky=np.floor(wy/0.5).astype(np.int64)+10000; kz=np.floor(wz/0.5).astype(np.int64)+1000
            code=(kx*20000+ky)*2000+kz
            dyn=np.isin(code,dyn_codes)
            dyn=valid&(z>0.4)&dyn
            dyn=cv2.dilate(dyn.astype(np.uint8),np.ones((5,5),np.uint8))>0
            base=np.asarray(Image.open(os.path.join(ROOT,"data",run,"masks",f"{idx:06d}_{cam}.png")))
            dyn_up=cv2.resize(dyn.astype(np.uint8),(base.shape[1],base.shape[0]),interpolation=cv2.INTER_NEAREST)>0
            mask=np.where(dyn_up,0,base).astype(np.uint8)
            overrides[(idx,cam)]=mask
    copy_dataset(run,os.path.join(ROOT,"data_dyn",run),idxs,mask_override=overrides)

if __name__=="__main__":
    mode=sys.argv[1]
    for run in sys.argv[2:]:
        (window if mode=="win" else dynmask)(run)
