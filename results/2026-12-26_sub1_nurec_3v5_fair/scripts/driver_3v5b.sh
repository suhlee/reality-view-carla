#!/usr/bin/env bash
# 서브1 NuRec 3대 vs 5대 공정 쌍비교 후속 (2026-12-26)
# 1차 5대 팔(context5+supervision5, bg0.5)은 phase2 step30~39 사이
# 불투명도 붕괴(가우시안 0개). 원인 분리용 두 팔을 같은 조건으로 추가:
#  B1 ctx5sup3: 입력만 5대, 감독은 3대와 동일(전방·좌·우), bg0.5
#  B2 ctx5sup5 seed39: 감독까지 5대, seed만 변경(불안정성 재현 여부)
# 둘 다 phase1-5cam last 초기화, 2단계 400step, 상한0.04 평가.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-3v5-fair-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
echo "=== 3V5B START ==="; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

python3 - <<'PY'
work="/mnt/data/suhlee/nurec-3v5-fair-20261226"
s=open(f"{work}/scripts/carla_5cam504_render_expand100_bg05_fair3v5.yaml").read()
# B1: supervision 목록에서만 후방 2대 제거 (context는 5대 유지)
sup="""    supervision_camera_ids:
      - camera_front_wide_120fov
      - camera_cross_left_120fov
      - camera_cross_right_120fov
      - camera_rear_left_70fov
      - camera_rear_right_70fov
"""
sup3="""    supervision_camera_ids:
      - camera_front_wide_120fov
      - camera_cross_left_120fov
      - camera_cross_right_120fov
"""
assert sup in s
b1=s.replace(sup,sup3).replace(
 "run_name: carla-5cam504-render-expand100-bg05-fair3v5",
 "run_name: carla-5cam504-render-expand100-bg05-ctx5sup3")
assert b1.count("camera_rear_left_70fov")==1
open(f"{work}/scripts/carla_5cam504_render_expand100_bg05_ctx5sup3.yaml","w").write(b1)
# B2: seed만 38->39
assert "\nseed: 38\n" in s
b2=s.replace("\nseed: 38\n","\nseed: 39\n").replace(
 "run_name: carla-5cam504-render-expand100-bg05-fair3v5",
 "run_name: carla-5cam504-render-expand100-bg05-seed39")
open(f"{work}/scripts/carla_5cam504_render_expand100_bg05_seed39.yaml","w").write(b2)
print("CONFIG_B_OK")
PY

train_arm () { # cfg runid
  if [ ! -f $WORK/runs/$2/checkpoints/last.ckpt ]; then
    echo "=== TRAIN $2 ==="; date
    bash $BASE/scripts/run_train.sh $1 $2 $BASE/logs/train_$2.log \
      > $WORK/train_$2_stdout.log 2>&1
    echo "TRAIN_DONE $2 rc=$?"; date
  else echo "skip $2"; fi
}
train_arm $WORK/scripts/carla_5cam504_render_expand100_bg05_ctx5sup3.yaml phase2-ctx5sup3-bg05-20261226
train_arm $WORK/scripts/carla_5cam504_render_expand100_bg05_seed39.yaml phase2-ctx5sup5-seed39-bg05-20261226

cd ~/carla-work/instant-nurec
export_arm () { # runid prefix
  for step in 100 200 300 400; do
    ep=$((step/100-1)); printf -v ep2 "%02d" $ep
    ck="$WORK/runs/$1/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
    [ "$step" = 400 ] && ck="$WORK/runs/$1/checkpoints/last.ckpt"
    out="$WORK/eval/$2_${step}.pth"
    [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
      --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
  done
  echo "EXPORT_OK $2"
}
export_arm phase2-ctx5sup3-bg05-20261226 ctx5sup3
export_arm phase2-ctx5sup5-seed39-bg05-20261226 seed39

CAMS3="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
CAMS5ARGS="$CAMS3 --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
run_eval () { # tag pth scale_max shift ncams
  local tag=$1 pth=$2; export SIZECAP_SCALE_MAX=$3 SIZECAP_SHIFT=$4
  export INSTANT_NUREC_FULL_PT=$pth
  local cams ncore
  if [ "$5" = 5 ]; then cams=$CAMS5ARGS; else cams=$CAMS3; fi
  for v in val01 val02 val03 val04; do
    if [ "$5" = 5 ]; then ncore=$WORK/ncore-5cam/carla_sub1_${v}_5cam.json
    else ncore=$BASE/ncore-3cam/carla_sub1_${v}_3cam.json; fi
    if [ ! -f "$WORK/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag infer${5}cam ==="; date
      $PY $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
        --ncore-path $ncore --output-dir $WORK/eval/out_${tag}_${v} \
        --merge --n-gaussians 8000000 $cams 2>&1 | grep -E "Exporting|Error" | head -3
      $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --clip $BASE/data-raw/${v}/clip00 --out $WORK/eval/render_${v} \
        --tag ${tag}_${v} 2>&1 | tail -2
      $PY $BASE/scripts/ply_stats.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --tag ${tag}_${v} > $WORK/eval/render_${v}/${tag}_${v}_ply.json 2>/dev/null \
        || echo "{\"opacity\":{\"median\":0},\"scale\":{\"median\":0}}" > $WORK/eval/render_${v}/${tag}_${v}_ply.json
      rm -rf "$WORK/eval/out_${tag}_${v}"
    else echo "skip $v $tag"; fi
  done
}
for step in 100 200 300 400; do
  run_eval ctx5sup3_${step}_cap004 $WORK/eval/ctx5sup3_${step}.pth 0.006 -0.88509 5
  run_eval seed39_${step}_cap004 $WORK/eval/seed39_${step}.pth 0.006 -0.88509 5
done
run_eval three_bg05_200_cap004_infer5 /mnt/data/suhlee/nurec-archive-eval-pth-20261226/expand_bg05_200.pth 0.006 -0.88509 5
run_eval zeroshot5_pp240_uncap $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth 0.045 -2.9 5
run_eval zeroshot5_pp240_cap004 $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth 0.006 -0.88509 5

cat > $WORK/scripts/aggregate_3v5b.py <<'PY'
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
for arm in ["ctx5sup3","seed39"]:
    for step in [100,200,300,400]:
        try: res[f"{arm}_{step}_cap004"]=load(f"{arm}_{step}_cap004",f"{WORK}/eval")
        except FileNotFoundError: print(arm,step,"MISSING")
for tag in ["ctx5sup3_peak_cap005","ctx5sup3_peak_cap006","ctx5sup3_peak_cap007",
            "ctx5sup3_peak_uncap","ctx5sup3_peak_cap004_infer3",
            "three_bg05_200_cap004_infer5","zeroshot5_pp240_uncap","zeroshot5_pp240_cap004"]:
    try: res[tag]=load(tag,f"{WORK}/eval")
    except FileNotFoundError: print(tag,"MISSING")
for k,v in res.items():
    v["mean"]["edge_retention_vs_zeroshot3"]=v["mean"]["edge"]/res["zeroshot3"]["mean"]["edge"]
    print(k,{x:round(y,4) for x,y in v["mean"].items()})
json.dump(res,open(f"{WORK}/eval/aggregate_3v5.json","w"),indent=1)
for arm in ["ctx5sup3","seed39"]:
    cand=[s for s in [100,200,300,400] if f"{arm}_{s}_cap004" in res]
    if cand:
        peak=max(cand,key=lambda s:res[f"{arm}_{s}_cap004"]["mean"]["ssim"])
        open(f"{WORK}/eval/{arm}_peak_step.txt","w").write(str(peak))
        print("PEAK",arm,peak,res[f"{arm}_{peak}_cap004"]["mean"]["ssim"])
print("AGGREGATE_3V5B_OK")
PY
$PY $WORK/scripts/aggregate_3v5b.py
PEAK=$(cat $WORK/eval/ctx5sup3_peak_step.txt)
echo "=== ctx5sup3 CAP SWEEP peak=$PEAK ==="; date
run_eval ctx5sup3_peak_cap005 $WORK/eval/ctx5sup3_${PEAK}.pth 0.0075 -1.1077 5
run_eval ctx5sup3_peak_cap006 $WORK/eval/ctx5sup3_${PEAK}.pth 0.009 -1.2901 5
run_eval ctx5sup3_peak_cap007 $WORK/eval/ctx5sup3_${PEAK}.pth 0.0105 -1.4443 5
run_eval ctx5sup3_peak_uncap  $WORK/eval/ctx5sup3_${PEAK}.pth 0.045 -2.9 5
run_eval ctx5sup3_peak_cap004_infer3 $WORK/eval/ctx5sup3_${PEAK}.pth 0.006 -0.88509 3
$PY $WORK/scripts/aggregate_3v5b.py
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2; du -sh $WORK
echo DRIVER_3V5B_ALL_DONE; date
