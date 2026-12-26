#!/usr/bin/env python3
import json, math, os
import numpy as np
from PIL import Image
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
arms=["zeroshot","egomaskdepth_zeroshot","egomaskbox_zeroshot","egomaskband_zeroshot","bg05_infercap004"]
vals=["val01","val02","val03","val04"]
res={}
for arm in arms:
    per={}
    for v in vals:
        d=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_metrics.json"))
        ply=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_ply.json"))
        ps=[]
        for i in range(18):
            gt=np.asarray(Image.open(f"{BASE}/data-raw/{v}/clip00/frame{i:02d}/gt.png").convert("RGB"),dtype=np.float64)
            pr=np.asarray(Image.open(f"{BASE}/eval/render_{v}/{arm}_{v}_frame{i:02d}.png").convert("RGB"),dtype=np.float64)
            if pr.shape!=gt.shape:
                pr=np.asarray(Image.fromarray(pr.astype(np.uint8)).resize((gt.shape[1],gt.shape[0])),dtype=np.float64)
            mse=np.mean((gt-pr)**2)
            ps.append(10*math.log10(255*255/mse))
        per[v]={**d["mean"],"psnr_db":float(np.mean(ps)),"n_gaussians":d["n_gaussians"],"ply":ply}
    mean={k:sum(per[v][k] for v in vals)/4 for k in ["ssim","ssim_ego_box_filled_gt","edge","coverage","alpha_mean","psnr_db"]}
    mean["opacity_median"]=sum(per[v]["ply"]["opacity"]["median"] for v in vals)/4
    mean["scale_median"]=sum(per[v]["ply"]["scale"]["median"] for v in vals)/4
    mean["edge_retention_vs_zeroshot"]=mean["edge"]/0.2602349188592699
    res[arm]={"mean":mean,"per_clip":per}
    print(arm,{k:round(x,4) for k,x in mean.items()})
json.dump(res,open(f"{BASE}/eval/aggregate_egomask.json","w"),indent=1)
print("AGGREGATE_EGOMASK_OK")
