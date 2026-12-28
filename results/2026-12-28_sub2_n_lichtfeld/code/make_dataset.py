#!/usr/bin/env python3
"""서브2 N안: 런별 COLMAP known-pose 데이터셋 구성.
어안4 RGB 1920x1080 equidistant(rho=f*theta, f=540/rad95) -> OPENCV_FISHEYE k=0.
깊이 960x540 CARLA 24bit -> float32 TIFF 미터(0.3~80m 밖 0).
월드: CARLA(x전,y우,z상 LH) -> (x,-y,z) RH. 카메라 COLMAP x=우,y=하,z=전.
points3D: 센서 깊이 역투영 서브샘플(초기점). 시맨틱 GT 미사용.
"""
import json, math, os, sys
import numpy as np
from PIL import Image
import cv2

DATA="/mnt/hdd/suhlee/o-mesh-fill-20261228/b-depth-data-1080"
ROOT="/mnt/hdd/suhlee/n-lichtfeld-20261228"
CAMS=["front","rear","left","right"]
F=540.0/math.radians(95.0)

def axes(pitch,yaw):
    p,y=math.radians(pitch),math.radians(yaw)
    f=np.array([math.cos(p)*math.cos(y),math.cos(p)*math.sin(y),math.sin(p)])
    r=np.array([-math.sin(y),math.cos(y),0.0])
    u=np.cross(f,r)
    return f,r,u
def to_world(v): return np.array([v[0],-v[1],v[2]],dtype=np.float64)
def quat(R):
    t=np.trace(R)
    if t>0:
        s=math.sqrt(t+1)*2; w=0.25*s; x=(R[2,1]-R[1,2])/s; y=(R[0,2]-R[2,0])/s; z=(R[1,0]-R[0,1])/s
    elif R[0,0]>R[1,1] and R[0,0]>R[2,2]:
        s=math.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; w=(R[2,1]-R[1,2])/s; x=0.25*s; y=(R[0,1]+R[1,0])/s; z=(R[0,2]+R[2,0])/s
    elif R[1,1]>R[2,2]:
        s=math.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; w=(R[0,2]-R[2,0])/s; x=(R[0,1]+R[1,0])/s; y=0.25*s; z=(R[1,2]+R[2,1])/s
    else:
        s=math.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; w=(R[1,0]-R[0,1])/s; x=(R[0,2]+R[2,0])/s; y=(R[1,2]+R[2,1])/s; z=0.25*s
    q=np.array([w,x,y,z]); return q/np.linalg.norm(q)
def decode_depth(rgb):
    a=rgb.astype(np.float64)
    return (a[...,0]+a[...,1]*256+a[...,2]*256**2)/(256**3-1)*1000.0

def build(run):
    src=os.path.join(DATA,run)
    frames=sorted(d for d in os.listdir(src) if d.startswith("frame_"))
    out=os.path.join(ROOT,"data",run)
    for sub in ("images","depth","masks","sparse/0"):
        os.makedirs(os.path.join(out,sub),exist_ok=True)
    # origin: first ego location (world)
    meta0=json.load(open(os.path.join(src,frames[0],"meta.json")))
    e=meta0["ego_location"]; origin=to_world([e["x"],e["y"],e["z"]])
    images=[]; points=[]; rng=np.random.default_rng(0)
    # fisheye rays for depth 960x540
    W,H=960,540; f_px=(H/2)/math.radians(95)
    us,vs=np.meshgrid(np.arange(W),np.arange(H))
    du,dv=us-W/2.0,H/2.0-vs; rho=np.hypot(du,dv); theta=rho/f_px
    with np.errstate(divide="ignore",invalid="ignore"):
        a=np.where(rho>1e-9,np.sin(theta)*du/np.maximum(rho,1e-9),0)
        b=np.where(rho>1e-9,np.sin(theta)*dv/np.maximum(rho,1e-9),0)
    local=np.stack([np.cos(theta),a,b],-1)  # f,r,u
    img_id=0
    for fr in frames:
        idx=int(fr.split("_")[1]); fd=os.path.join(src,fr)
        meta=json.load(open(os.path.join(fd,"meta.json")))
        for cam in CAMS:
            img_id+=1; name=f"{idx:06d}_{cam}.png"
            link=os.path.join(out,"images",name)
            if not os.path.lexists(link): os.symlink(os.path.join(fd,cam+".png"),link)
            c=meta["cameras"][cam]; loc=c["location"]; rot=c["rotation"]
            C=to_world([loc["x"],loc["y"],loc["z"]])-origin
            f,r,u=axes(rot["pitch"],rot["yaw"])
            Rwc=np.stack([to_world(r),to_world(-u),to_world(f)],axis=1)  # cols x,y,z cam in world
            Rcw=Rwc.T; t=-Rcw@C; q=quat(Rcw)
            images.append((img_id,q,t,name))
            dep=decode_depth(np.asarray(Image.open(os.path.join(fd,cam+"_depth.png")).convert("RGB")))
            valid=np.isfinite(dep)&(dep>0.3)&(dep<80.0)&(theta<=math.radians(95))
            # ego body mask: point in ego frame inside ego box
            RIG={"front":((2.40,0.0,0.75),-10.0,0.0),"rear":((-2.40,0.0,0.85),-10.0,180.0),
                 "left":((0.0,-1.0,1.5),-15.0,-90.0),"right":((0.0,1.0,1.5),-15.0,90.0)}
            (rp,rpitch,ryaw)=RIG[cam]; rf,rr,ru=axes(rpitch,ryaw)
            pl=local*np.where(valid,dep,0)[...,None]
            pe=np.array(rp)+pl[...,0:1]*rf+pl[...,1:2]*rr+pl[...,2:3]*ru
            ego=valid&(np.abs(pe[...,0])<=2.75)&(np.abs(pe[...,1])<=1.20)&(pe[...,2]>=-0.2)&(pe[...,2]<=1.70)
            ego=cv2.dilate(ego.astype(np.uint8),np.ones((9,9),np.uint8))>0
            valid=valid&~ego
            mask=np.where(ego,0,255).astype(np.uint8)
            Image.fromarray(mask).save(os.path.join(out,"masks",f"{idx:06d}_{cam}.png"))
            dep_out=np.where(valid,dep,0).astype(np.float32)
            cv2.imwrite(os.path.join(out,"depth",f"{idx:06d}_{cam}.tif"),dep_out)
            # seed points: stride 8, cap per image
            sel=np.zeros_like(valid); sel[::8,::8]=True; sel&=valid
            pts_local=local[sel]*dep[sel][:,None]  # f,r,u comps
            pts_carla=pts_local[:,0:1]*f+pts_local[:,1:2]*r+pts_local[:,2:3]*u
            C_carla=np.array([loc["x"],loc["y"],loc["z"]])
            pts_world=np.stack([pts_carla[:,0]+C_carla[0],-(pts_carla[:,1]+C_carla[1]),pts_carla[:,2]+C_carla[2]],1)-origin
            rgb=np.asarray(Image.open(os.path.join(fd,cam+".png")).convert("RGB").resize((W,H)))
            cols=rgb[sel]
            if len(pts_world)>400:
                pick=rng.choice(len(pts_world),400,replace=False)
                pts_world,cols=pts_world[pick],cols[pick]
            points.append(np.concatenate([pts_world,cols.astype(np.float64)],1))
    pts=np.concatenate(points)
    # voxel downsample 0.15m
    keys=np.floor(pts[:,:3]/0.15).astype(np.int64)
    _,uniq=np.unique(keys,axis=0,return_index=True); pts=pts[uniq]
    with open(os.path.join(out,"sparse/0/cameras.txt"),"w") as fh:
        fh.write(f"1 OPENCV_FISHEYE 1920 1080 {F:.6f} {F:.6f} 960 540 0 0 0 0\n")
    with open(os.path.join(out,"sparse/0/images.txt"),"w") as fh:
        for i,q,t,name in images:
            fh.write(f"{i} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} 1 {name}\n\n")
    with open(os.path.join(out,"sparse/0/points3D.txt"),"w") as fh:
        for i,p in enumerate(pts,1):
            fh.write(f"{i} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(p[3])} {int(p[4])} {int(p[5])} 0.1\n")
    json.dump({"run":run,"frames":len(frames),"images":len(images),"points":len(pts),
               "origin_world":origin.tolist(),"f_px":F},open(os.path.join(out,"dataset.json"),"w"),indent=1)
    print(run,"frames",len(frames),"images",len(images),"points",len(pts),flush=True)

if __name__=="__main__":
    for run in sys.argv[1:]: build(run)
