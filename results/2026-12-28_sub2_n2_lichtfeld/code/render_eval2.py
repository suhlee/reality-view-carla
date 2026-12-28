#!/usr/bin/env python3
"""N안 렌더·평가: LichtFeld 학습 PLY를 gsplat으로 GT 시점(뒤8m·위5m, fov90)
768x432 렌더, Model3 에고 합성, 대표15/맑음9/비6/표시50/검증29 지표.
기준선 O안 trilinear 이미지(o-tsdf out/img *_base.png)와 같은 지표 함수 사용."""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
import torch
from gsplat import rasterization
sys.path.insert(0, os.path.expanduser("~/carla-work"))
sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
os.environ["G_ROOT"]="/mnt/hdd/suhlee/o-mesh-fill-20261228"
from geo_depth_o_boundary_color import EVAL15, DISP, VAL29, apply_ego
os.environ["CUDA_VISIBLE_DEVICES"]="0"
from sdxl_lora_train import ssim_gray, edge_f1, image_metrics

ROOT="/mnt/hdd/suhlee/n-lichtfeld-20261228"
DATA="/mnt/hdd/suhlee/o-mesh-fill-20261228/b-depth-data-1080"
BASE_IMG="/mnt/hdd/suhlee/o-tsdf-20261228/out/img"
ARM=os.environ.get("ARM","base"); OUT=os.path.join(ROOT,"out2",ARM,"eval"); IMG=os.path.join(OUT,"img")
os.makedirs(IMG,exist_ok=True)

def load_ply(path):
    with open(path,"rb") as f:
        header=b""
        while not header.endswith(b"end_header\n"):
            header+=f.readline()
        props=[]; n=0
        for line in header.decode().splitlines():
            if line.startswith("element vertex"): n=int(line.split()[-1])
            if line.startswith("property float"): props.append(line.split()[-1])
        data=np.frombuffer(f.read(),dtype=np.float32).reshape(n,len(props))
    d={p:data[:,i] for i,p in enumerate(props)}
    means=np.stack([d["x"],d["y"],d["z"]],1)
    scales=np.exp(np.stack([d["scale_0"],d["scale_1"],d["scale_2"]],1))
    quats=np.stack([d["rot_0"],d["rot_1"],d["rot_2"],d["rot_3"]],1)
    quats/=np.maximum(np.linalg.norm(quats,axis=1,keepdims=True),1e-9)
    opac=1/(1+np.exp(-d["opacity"]))
    dc=np.stack([d["f_dc_0"],d["f_dc_1"],d["f_dc_2"]],1)
    nr=sum(1 for k in d if k.startswith("f_rest_"))
    rest=np.zeros((len(dc),3,15),dtype=np.float32)
    if nr:
        per=nr//3
        rest[:,:,:per]=np.stack([d[f"f_rest_{i}"] for i in range(nr)],1).reshape(-1,3,per)
    rest=rest.transpose(0,2,1)
    colors=np.concatenate([dc[:,None,:],rest],1)
    dev="cuda"
    return [torch.tensor(x,dtype=torch.float32,device=dev) for x in (means,quats,scales,opac,colors)]

def axes(pitch,yaw):
    p,y=math.radians(pitch),math.radians(yaw)
    f=np.array([math.cos(p)*math.cos(y),math.cos(p)*math.sin(y),math.sin(p)])
    r=np.array([-math.sin(y),math.cos(y),0.0]); u=np.cross(f,r)
    return f,r,u
def to_world(v): return np.array([v[0],-v[1],v[2]],dtype=np.float64)

def render(model,run,idx):
    means,quats,scales,opac,colors=model
    meta=json.load(open(os.path.join(DATA,run,f"frame_{idx:06d}","meta.json")))
    origin=np.array(json.load(open(os.path.join(ROOT,"data",run,"dataset.json")))["origin_world"])
    c=meta["cameras"]["gt"]; loc=c["location"]; rot=c["rotation"]
    C=to_world([loc["x"],loc["y"],loc["z"]])-origin
    f,r,u=axes(rot["pitch"],rot["yaw"])
    Rwc=np.stack([to_world(r),to_world(-u),to_world(f)],axis=1)
    view=np.eye(4); view[:3,:3]=Rwc.T; view[:3,3]=-Rwc.T@C
    K=np.array([[384,0,384],[0,384,216],[0,0,1]],dtype=np.float64)
    with torch.no_grad():
        img,alpha,_=rasterization(means,quats,scales,opac,colors,
            torch.tensor(view[None],dtype=torch.float32,device="cuda"),
            torch.tensor(K[None],dtype=torch.float32,device="cuda"),
            768,432,sh_degree=3)
    rgb=(img[0].clamp(0,1).cpu().numpy()*255).astype(np.uint8)
    cov=float((alpha[0,...,0].cpu().numpy()>0.5).mean())
    return rgb,cov

def main():
    iters=sys.argv[1] if len(sys.argv)>1 else "30000"
    frames=EVAL15+DISP+VAL29
    by_run={}
    for run,idx in frames: by_run.setdefault(run,[]).append(idx)
    rows=[]
    for run,idxs in by_run.items():
        ply=os.path.join(ROOT,"out2",ARM,f"train_{run}",f"splat_{iters}.ply")
        if not os.path.exists(ply):
            print("MISSING",ply,flush=True); continue
        model=load_ply(ply)
        sky=os.path.join(ROOT,"out2",ARM,f"train_{run}",f"skysphere_{iters}.ply")
        if os.path.exists(sky):
            sm=load_ply(sky)
            model=[torch.cat([a,b],0) for a,b in zip(model,sm)]
        print(run,"gaussians",len(model[0]),flush=True)
        for idx in idxs:
            pid=f"{run}_frame_{idx:06d}"
            raw,cov=render(model,run,idx)
            final=apply_ego(raw)
            gt=np.asarray(Image.open(os.path.join(DATA,run,f"frame_{idx:06d}","gt.png")).convert("RGB").resize((768,432),Image.LANCZOS))
            bp=os.path.join(BASE_IMG,f"{pid}_base.png")
            base=np.asarray(Image.open(bp).convert("RGB")) if os.path.exists(bp) else gt
            Image.fromarray(final).save(os.path.join(IMG,f"{pid}_n.png"))
            Image.fromarray(raw).save(os.path.join(IMG,f"{pid}_n_raw.png"))
            m=image_metrics(final,gt,gt); mb=image_metrics(base,gt,gt)
            row={"pid":pid,"run":run,"index":idx,"ssim":m["ssim_gt"],
                 "edge":m["edge_f1_gt"],"cov":round(cov,4),
                 "base_ssim":mb["ssim_gt"],
                 "base_edge":mb["edge_f1_gt"],
                 "psnr":m.get("psnr_gt"),"base_psnr":mb.get("psnr_gt")}
            rows.append(row); print(pid,row,flush=True)
        del model; torch.cuda.empty_cache()
    def agg(sel):
        r=[x for x in rows if sel(x)]
        if not r: return None
        return {"n":len(r),"ssim":round(float(np.mean([x["ssim"] for x in r])),4),
                "base_ssim":round(float(np.mean([x["base_ssim"] for x in r])),4),
                "edge":round(float(np.mean([x["edge"] for x in r])),4),
                "base_edge":round(float(np.mean([x["base_edge"] for x in r])),4),
                "cov":round(float(np.mean([x["cov"] for x in r])),4)}
    summary={"eval15":agg(lambda x:(x["run"],x["index"]) in set(EVAL15)),
             "clear9":agg(lambda x:(x["run"],x["index"]) in set(EVAL15) and "rain" not in x["run"]),
             "rain6":agg(lambda x:(x["run"],x["index"]) in set(EVAL15) and "rain" in x["run"]),
             "disp50":agg(lambda x:(x["run"],x["index"]) in set(DISP)),
             "val29":agg(lambda x:(x["run"],x["index"]) in set(VAL29))}
    print(json.dumps(summary,indent=1))
    json.dump({"summary":summary,"rows":rows},open(os.path.join(OUT,"summary.json"),"w"),indent=1)
    # contact GT|base|N for REP frames
    reps=[("town15_clear",10),("town15_clear",124),("town10_rain",64),("town10_rain",121),("town12_clear",34),("town12_cloudy",199),("town10_disp",40)]
    tiles=[]
    for run,idx in reps:
        pid=f"{run}_frame_{idx:06d}"
        gt=np.asarray(Image.open(os.path.join(DATA,run,f"frame_{idx:06d}","gt.png")).convert("RGB").resize((768,432),Image.LANCZOS))
        bp=os.path.join(BASE_IMG,f"{pid}_base.png")
        base=np.asarray(Image.open(bp).convert("RGB")) if os.path.exists(bp) else gt
        n=np.asarray(Image.open(os.path.join(IMG,f"{pid}_n.png")).convert("RGB"))
        row=np.concatenate([gt,base,n],axis=1)
        pil=Image.fromarray(row); dr=ImageDraw.Draw(pil)
        dr.rectangle([0,0,520,18],fill=(0,0,0)); dr.text((4,4),f"{pid}  GT | O-base | N",fill=(255,255,0))
        tiles.append(np.asarray(pil))
    Image.fromarray(np.concatenate(tiles,axis=0)).save(os.path.join(OUT,"contact_gt_base_n.jpg"),quality=88)
    print("contact saved")

if __name__=="__main__": main()
