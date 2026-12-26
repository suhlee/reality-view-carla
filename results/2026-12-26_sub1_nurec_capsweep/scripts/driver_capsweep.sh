#!/usr/bin/env bash
# 서브1 NuRec 커버리지: 최고 체크포인트(bg0.5 200step) 추론 크기 상한 스윕
# cap 0.04/0.05/0.06/0.08, 같은 검증4x18, 병합상한 800만, 후방GT, 학습 없음
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-capsweep-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
mkdir -p $WORK/eval $WORK/media
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
PTH=/mnt/data/suhlee/nurec-archive-eval-pth-20261226/expand_bg05_200.pth
echo "=== CAPSWEEP START ==="; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
CAMS3="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
cd ~/carla-work/instant-nurec
run_eval () { # tag scale_max shift
  local tag=$1; export SIZECAP_SCALE_MAX=$2 SIZECAP_SHIFT=$3
  export INSTANT_NUREC_FULL_PT=$PTH
  for v in val01 val02 val03 val04; do
    if [ ! -f "$WORK/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag scale_max=$2 shift=$3 ==="; date
      $PY $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
        --ncore-path $BASE/ncore-3cam/carla_sub1_${v}_3cam.json \
        --output-dir $WORK/eval/out_${tag}_${v} \
        --merge --n-gaussians 8000000 $CAMS3 || { echo "INFER_FAIL $v $tag"; continue; }
      $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --clip $BASE/data-raw/${v}/clip00 --out $WORK/eval/render_${v} \
        --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      $PY $BASE/scripts/ply_stats.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --tag ${tag}_${v} > $WORK/eval/render_${v}/${tag}_${v}_ply.json
      rm -rf "$WORK/eval/out_${tag}_${v}"
    else echo "skip $v $tag"; fi
  done
}
# cap(m) -> scale_max=cap*0.15, shift=ln(0.01653/cap) (기존 cap004~007과 동일식)
run_eval cap004 0.006  -0.88509
run_eval cap005 0.0075 -1.1077
run_eval cap006 0.009  -1.2901
run_eval cap008 0.012  -1.5779
cat > $WORK/scripts_aggregate.py <<'PY'
import json, os, math
import numpy as np
from PIL import Image
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
WORK="/mnt/data/suhlee/nurec-capsweep-20261226"
vals=["val01","val02","val03","val04"]
def psnr_of(r,g):
    a=np.asarray(Image.open(r).convert("RGB"),dtype=np.float64)/255.0
    b=np.asarray(Image.open(g).convert("RGB"),dtype=np.float64)/255.0
    mse=float(np.mean((a-b)**2))
    return -10*math.log10(mse) if mse>0 else 99.0
res={}
for tag in ["cap004","cap005","cap006","cap008"]:
    per={}
    for v in vals:
        d=json.load(open(f"{WORK}/eval/render_{v}/{tag}_{v}_metrics.json"))
        ply=json.load(open(f"{WORK}/eval/render_{v}/{tag}_{v}_ply.json"))
        ps=[psnr_of(f"{WORK}/eval/render_{v}/{tag}_{v}_frame{i:02d}.png",
                    f"{BASE}/data-raw/{v}/clip00/frame{i:02d}/gt.png") for i in range(18)]
        per[v]={**d["mean"],"psnr":float(np.mean(ps)),"n_gaussians":d["n_gaussians"],"ply":ply}
    mean={k:sum(per[v][k] for v in vals)/4 for k in
          ["ssim","ssim_ego_box_filled_gt","edge","coverage","alpha_mean","psnr"]}
    mean["opacity_median"]=sum(per[v]["ply"]["opacity"]["median"] for v in vals)/4
    mean["scale_median"]=sum(per[v]["ply"]["scale"]["median"] for v in vals)/4
    mean["n_gaussians"]=sum(per[v]["n_gaussians"] for v in vals)/4
    res[tag]={"mean":mean,"per_clip":per}
base=res["cap004"]["mean"]
for tag in res:
    m=res[tag]["mean"]
    m["delta_ssim_vs_cap004"]=m["ssim"]-base["ssim"]
    m["edge_retention_vs_cap004"]=m["edge"]/base["edge"]
    m["gate_pass_vs_cap004"]=bool(m["delta_ssim_vs_cap004"]>=0.01
        and m["edge_retention_vs_cap004"]>=0.80 and m["coverage"]>=0.85)
    print(tag,{k:round(v,4) if isinstance(v,float) else v for k,v in m.items()})
json.dump(res,open(f"{WORK}/eval/aggregate_capsweep.json","w"),indent=1)
print("AGGREGATE_CAPSWEEP_OK")
PY
$PY $WORK/scripts_aggregate.py
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
du -sh $WORK
echo DRIVER_CAPSWEEP_ALL_DONE; date
