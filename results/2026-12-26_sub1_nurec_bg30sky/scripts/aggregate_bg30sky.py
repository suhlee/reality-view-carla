import json,os,sys
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
arms=["zeroshot","bg05_infercap004","bg20sky_300_cap004","bg20sky_300_uncap","bg05sky_400_cap004","bg05sky_400_uncap","bg10sky_300_cap004","bg10sky_300_uncap"]+[f"bg30sky_{s}_cap004" for s in [100,200,300,400]]
# 정점 상한 스윕 팔이 있으면 포함
for cap in ["cap005","cap006","cap007","uncap"]:
    for s in [100,200,300,400]:
        t=f"bg30sky_{s}_{cap}"
        if all(os.path.exists(f"{BASE}/eval/render_{v}/{t}_{v}_metrics.json") for v in ["val01","val02","val03","val04"]):
            arms.append(t)
vals=["val01","val02","val03","val04"]; res={}
for arm in arms:
 per={}; ok=True
 for v in vals:
  try:
   d=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_metrics.json")); ply=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_ply.json"))
  except FileNotFoundError: ok=False; break
  per[v]={**d["mean"],"n_gaussians":d["n_gaussians"],"ply":ply}
 if not ok: print(arm,"MISSING"); continue
 mean={k:sum(per[v][k] for v in vals)/4 for k in ["ssim","ssim_ego_box_filled_gt","edge","coverage","alpha_mean"]}
 mean["opacity_median"]=sum(per[v]["ply"]["opacity"]["median"] for v in vals)/4
 mean["scale_median"]=sum(per[v]["ply"]["scale"]["median"] for v in vals)/4
 mean["edge_retention_vs_zeroshot"]=mean["edge"]/0.2602349188592699
 res[arm]={"mean":mean,"per_clip":per}; print(arm,{k:round(x,4) for k,x in mean.items()})
json.dump(res,open(f"{BASE}/eval/aggregate_bg30sky.json","w"),indent=1)
peak=max([100,200,300,400],key=lambda s:res[f"bg30sky_{s}_cap004"]["mean"]["ssim"])
open(f"{BASE}/eval/bg30sky_peak_step.txt","w").write(str(peak))
print("PEAK_STEP_CAP004",peak,res[f"bg30sky_{peak}_cap004"]["mean"]["ssim"])
print("AGGREGATE_BG30SKY_OK")
