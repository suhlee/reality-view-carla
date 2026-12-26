import json,os,math
import numpy as np
from PIL import Image
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
WORK="/mnt/data/suhlee/nurec-3v5-fair-20261226"
vals=["val01","val02","val03","val04"]
def psnr_of(rp,gp):
    a=np.asarray(Image.open(rp).convert("RGB"),dtype=np.float64)/255.0
    b=np.asarray(Image.open(gp).convert("RGB"),dtype=np.float64)/255.0
    mse=float(np.mean((a-b)**2)); return -10*math.log10(mse) if mse>0 else 99.0
def load(tag,root):
    per={}
    for v in vals:
        d=json.load(open(f"{root}/render_{v}/{tag}_{v}_metrics.json"))
        ply=json.load(open(f"{root}/render_{v}/{tag}_{v}_ply.json"))
        ps=[psnr_of(f"{root}/render_{v}/{tag}_{v}_frame{i:02d}.png",
                    f"{BASE}/data-raw/{v}/clip00/frame{i:02d}/gt.png") for i in range(18)]
        per[v]={**d["mean"],"psnr":float(np.mean(ps)),"n_gaussians":d["n_gaussians"],"ply":ply}
    mean={k:sum(per[v][k] for v in vals)/4 for k in
          ["ssim","ssim_ego_box_filled_gt","edge","coverage","alpha_mean","psnr"]}
    mean["opacity_median"]=sum(per[v]["ply"]["opacity"]["median"] for v in vals)/4
    mean["scale_median"]=sum(per[v]["ply"]["scale"]["median"] for v in vals)/4
    mean["n_gaussians"]=sum(per[v]["n_gaussians"] for v in vals)/4
    return {"mean":mean,"per_clip":per}
res={}
res["three_bg05_200_cap004"]=load("bg05_infercap004",f"{BASE}/eval")
res["zeroshot3"]=load("zeroshot",f"{BASE}/eval")
for arm in ["ctx5sup3","seed39","p1three","p1ctx5sup3","bg00five","bg00three"]:
    for step in [100,200,300,400]:
        for suffix in ["cap004","uncap"]:
            try:
                res[f"{arm}_{step}_{suffix}"]=load(f"{arm}_{step}_{suffix}",f"{WORK}/eval")
            except FileNotFoundError:
                print(arm,step,suffix,"MISSING")
for tag in ["ctx5sup3_peak_cap005","ctx5sup3_peak_cap006","ctx5sup3_peak_cap007",
            "ctx5sup3_peak_uncap","ctx5sup3_peak_cap004_infer3",
            "three_bg05_200_cap004_infer5","zeroshot5_pp240_uncap","zeroshot5_pp240_cap004","p1three_peak_cap005","p1three_peak_cap006","p1three_peak_cap007","p1three_peak_uncap","p1three_peak_cap004_infer3","p1ctx5sup3_peak_cap005","p1ctx5sup3_peak_cap006","p1ctx5sup3_peak_cap007","p1ctx5sup3_peak_uncap","p1ctx5sup3_peak_cap004_infer3"]:
    try: res[tag]=load(tag,f"{WORK}/eval")
    except FileNotFoundError: print(tag,"MISSING")
for k,v in res.items():
    v["mean"]["edge_retention_vs_zeroshot3"]=v["mean"]["edge"]/res["zeroshot3"]["mean"]["edge"]
    print(k,{x:round(y,4) for x,y in v["mean"].items()})
json.dump(res,open(f"{WORK}/eval/aggregate_3v5.json","w"),indent=1)
for arm in ["ctx5sup3","seed39","p1three","p1ctx5sup3","bg00five","bg00three"]:
    cand=[s for s in [100,200,300,400] if f"{arm}_{s}_cap004" in res]
    if cand:
        peak=max(cand,key=lambda s:res[f"{arm}_{s}_cap004"]["mean"]["ssim"])
        open(f"{WORK}/eval/{arm}_peak_step.txt","w").write(str(peak))
        print("PEAK",arm,peak,res[f"{arm}_{peak}_cap004"]["mean"]["ssim"])
print("AGGREGATE_3V5B_OK")
