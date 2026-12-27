import json, itertools, numpy as np
src=open("geo_depth_g_rain_detector_v4.py").read()
exec(src.split("results = {}")[0])
RULES=[
 ("sat_and_lum50",[("sat_p50",-1),("lum_p50",1)]),
 ("sat_lum50_grad",[("sat_p50",-1),("lum_p50",1),("grad_mean",1)]),
 ("sat_and_lummean",[("sat_p50",-1),("lum_mean",1)]),
 ("dark_and_lum50",[("dark_frac",-1),("lum_p50",1)]),
 ("sat_and_bright",[("sat_p50",-1),("bright_frac",1)]),
 ("sat_lum90_grad",[("sat_p50",-1),("lum_p90",1),("grad_mean",1)]),
]
out={}
for name,spec in RULES:
  for mode in ("balanced","cost","recall90"):
    _,thrs,c=grid_best(dev,spec,mode)
    def pf(r,spec=spec,thrs=thrs): return all(s*r["feat"][k]>=t for (k,s),t in zip(spec,thrs))
    ds=downstream(pf)
    cv={}
    for te_town in ("town10","town12"):
        tr=[r for r in dev if not r["run"].startswith(te_town)]; te=[r for r in dev if r["run"].startswith(te_town)]
        _,t2,_=grid_best(tr,spec,mode)
        cv[te_town]=conf([r["rain"] for r in te],[all(s*r["feat"][k]>=t for (k,s),t in zip(spec,t2)) for r in te])
    print(name,mode,"thr",[round(float(t),4) for t in thrs],"dev",c,"cv",cv,
          "eval15",round(ds["eval15"]["delta"],4),ds["eval15"]["conf"],
          "val",round(ds["val29"]["delta"],4),ds["val29"]["conf"],
          "disp",round(ds["disp50"]["delta"],4),ds["disp50"]["conf"],flush=True)
    out.setdefault(name,{})[mode]={"thresholds_signed":[float(t) for t in thrs],"dev_conf":c,"town_cv":cv,"downstream":ds}
json.dump(out,open("/mnt/data/suhlee/g-plan-20261227/out_g_rain_detector/metrics_v5.json","w"),indent=1)
