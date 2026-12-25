import json,os
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
arms=["zeroshot","bg05_infercap004"]+[f"{a}_{s}_cap004" for a in ["bg035","bg04","bg045"] for s in [100,200,300,400]]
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
json.dump(res,open(f"{BASE}/eval/aggregate_bgfine.json","w"),indent=1)
print("AGGREGATE_BGFINE_OK")
