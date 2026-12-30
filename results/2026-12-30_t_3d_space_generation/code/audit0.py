#!/usr/bin/env python3
"""T안 0단계 데이터 감사: 대표15/표시50 전 프레임 필요 데이터 실측.
사용: python audit0.py --data <b-depth-data[-1080]> --code <code_dir> [--label sub1]
출력: stdout JSON 한 덩어리. 읽기 전용."""
import argparse, json, os, sys
ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True)
ap.add_argument("--code",default=""); ap.add_argument("--label",default="")
ap.add_argument("--extra",nargs="*",default=[])
a=ap.parse_args()
EVAL15=[("town15_clear",10),("town15_clear",82),("town15_clear",124),("town15_clear",163),("town15_clear",205),("town15_clear",247),("town10_rain",10),("town10_rain",37),("town10_rain",64),("town10_rain",94),("town10_rain",121),("town10_rain",154),("town10_clear",10),("town12_clear",34),("town12_cloudy",199)]
DISP=[("town10_disp",i) for i in range(30,80)]
CAMS=["front","rear","left","right"]
NEED=[f"{c}.png" for c in CAMS]+[f"{c}_depth.png" for c in CAMS]+["gt.png","meta.json"]
def png_size(p):
    with open(p,"rb") as f:
        h=f.read(24)
    if h[:8]!=b"\x89PNG\r\n\x1a\n": return None
    return [int.from_bytes(h[16:20],"big"),int.from_bytes(h[20:24],"big")]
out={"label":a.label,"data":a.data,"data_exists":os.path.isdir(a.data)}
for name,frames in [("eval15",EVAL15),("disp50",DISP)]:
    miss=[]; sizes={}; meta_ok=0; pose_ok=0; past_counts=[]
    run_index={}
    for run,idx in frames:
        if run not in run_index:
            d=os.path.join(a.data,run)
            run_index[run]=sorted(int(x.split("_")[1]) for x in os.listdir(d) if x.startswith("frame_")) if os.path.isdir(d) else []
        past_counts.append(sum(1 for i in run_index[run] if i<idx))
        fd=os.path.join(a.data,run,f"frame_{idx:06d}")
        if not os.path.isdir(fd): miss.append([run,idx,"no_dir"]); continue
        for f in NEED:
            p=os.path.join(fd,f)
            if not os.path.isfile(p) or os.path.getsize(p)==0:
                miss.append([run,idx,f]); continue
            if f.endswith(".png"):
                s=str(png_size(p)); sizes.setdefault(f,set()).add(s)
        mp=os.path.join(fd,"meta.json")
        if os.path.isfile(mp):
            try:
                m=json.load(open(mp)); meta_ok+=1
                if "ego_location" in m and "ego_rotation" in m and "cameras" in m: pose_ok+=1
            except Exception as e: miss.append([run,idx,f"meta_parse:{e}"])
    out[name]={"n":len(frames),"missing":miss,"sizes":{k:sorted(v) for k,v in sizes.items()},
               "meta_ok":meta_ok,"pose_ok":pose_ok,
               "past_frames_min":min(past_counts),"past_frames_median":sorted(past_counts)[len(past_counts)//2],
               "frames_with_no_past":sum(1 for c in past_counts if c==0)}
out["runs"]={r:len(v) for r,v in sorted({r:sorted(int(x.split("_")[1]) for x in os.listdir(os.path.join(a.data,r)) if x.startswith("frame_")) if os.path.isdir(os.path.join(a.data,r)) else [] for r in sorted(set(x for x,_ in EVAL15+DISP))}.items())}
if a.code:
    deps=["da3_depth.py","da3_multiview.py","geo_depth_o_mesh.py","geo_depth_common.py","geo_depth_ground_accum.py","geo_ego_extracted.py","geo_reproject.py","sdxl_lora_train.py","geo_inpaint.py"]
    out["code"]={d:os.path.isfile(os.path.join(a.code,d)) for d in deps}
    # ego asset candidates referenced by geo_ego_extracted
    p=os.path.join(a.code,"geo_ego_extracted.py")
    if os.path.isfile(p):
        txt=open(p,errors="ignore").read()
        out["ego_asset_refs"]=[ln.strip()[:160] for ln in txt.splitlines() if "npz" in ln or "ASSET" in ln or "asset" in ln.lower()][:8]
for e in a.extra:
    if os.path.isdir(e):
        files=os.listdir(e)
        out.setdefault("extra",{})[e]={"n_files":len(files),"sample":sorted(files)[:6]}
    else:
        out.setdefault("extra",{})[e]={"exists":os.path.exists(e)}
try:
    import numpy, PIL, cv2
    out["pkgs"]={"numpy":numpy.__version__,"cv2":cv2.__version__}
    try:
        import torch; out["pkgs"]["torch"]=torch.__version__; out["pkgs"]["cuda_avail"]=torch.cuda.is_available()
    except Exception as e: out["pkgs"]["torch_err"]=str(e)[:120]
    try:
        import scipy; out["pkgs"]["scipy"]=scipy.__version__
    except Exception: out["pkgs"]["scipy"]=None
except Exception as e:
    out["pkgs_err"]=str(e)
print(json.dumps(out,ensure_ascii=False,indent=1))
