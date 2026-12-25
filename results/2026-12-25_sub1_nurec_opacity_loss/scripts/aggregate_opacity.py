import json, os
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
arms=["zeroshot","expand_stage2_100","expand_stage2_200","expand_stage2_300","expand_stage2_400",
 "expand_bg05_100","expand_bg05_200","expand_bg05_300","expand_bg05_400",
 "expand_bg025_100","expand_bg025_200","expand_bg025_300","expand_bg025_400"]
vals=["val01","val02","val03","val04"]
res={}
for arm in arms:
    per={}
    for v in vals:
        d=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_metrics.json"))
        ply=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_ply.json"))
        per[v]={**d["mean"],"n_gaussians":d["n_gaussians"],"ply":ply}
    mean={k:sum(per[v][k] for v in vals)/4 for k in ["ssim","ssim_ego_box_filled_gt","edge","coverage","alpha_mean"]}
    mean["opacity_median"]=sum(per[v]["ply"]["opacity"]["median"] for v in vals)/4
    mean["scale_median"]=sum(per[v]["ply"]["scale"]["median"] for v in vals)/4
    res[arm]={"mean":mean,"per_clip":per}
    print(arm, {k:round(x,4) for k,x in mean.items()})
json.dump(res,open(f"{BASE}/eval/aggregate_opacity.json","w"),indent=1)
print("AGGREGATE_OPACITY_OK")
