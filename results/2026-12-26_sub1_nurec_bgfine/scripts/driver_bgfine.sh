#!/usr/bin/env bash
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
mkdir -p $BASE/logs $BASE/eval
for arm in bg035 bg04 bg045; do
  if [ ! -f $BASE/runs/phase2-expand100-${arm}-20261226/checkpoints/last.ckpt ]; then
    echo "=== TRAIN $arm ==="; date
    bash $BASE/scripts/run_train.sh $BASE/scripts/carla_3cam504_render_expand100_${arm}.yaml phase2-expand100-${arm}-20261226 $BASE/logs/train_${arm}.log
    echo "TRAIN_${arm}_DONE rc=$?"; date
  else echo "skip train $arm"; fi
done
cd ~/carla-work/instant-nurec
for arm in bg035 bg04 bg045; do
 for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$BASE/runs/phase2-expand100-${arm}-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$BASE/runs/phase2-expand100-${arm}-20261226/checkpoints/last.ckpt"
  out="$BASE/eval/expand_${arm}_${step}.pth"
  [ -f "$out" ] || .venv/bin/python $BASE/scripts/export_ckpt.py --ckpt "$ck" --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
 done
done
echo EXPORT_BGFINE_OK; date
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
export SIZECAP_SCALE_MAX=0.006 SIZECAP_SHIFT=-0.88509
for v in val01 val02 val03 val04; do
 for arm in bg035 bg04 bg045; do
  for step in 100 200 300 400; do
    tag=${arm}_${step}_cap004
    export INSTANT_NUREC_FULL_PT=$BASE/eval/expand_${arm}_${step}.pth
    if [ ! -f "$BASE/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag infercap004 ==="; date
      .venv/bin/python $BASE/scripts/run_inference_sizecap.py --model pa-multiview --ncore-path $BASE/ncore-3cam/carla_sub1_${v}_3cam.json --output-dir $BASE/eval/out_${tag}_${v} --merge --n-gaussians 8000000 $CAMS || { echo "INFER_FAIL $v $tag"; continue; }
      .venv/bin/python $BASE/scripts/eval_render.py --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" --clip $BASE/data-raw/${v}/clip00 --out $BASE/eval/render_${v} --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      .venv/bin/python $BASE/scripts/ply_stats.py --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" --tag ${tag}_${v} > $BASE/eval/render_${v}/${tag}_${v}_ply.json
    else echo "skip $v $tag"; fi
  done
 done
done
cat > $BASE/scripts/aggregate_bgfine.py <<'PY'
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
PY
.venv/bin/python $BASE/scripts/aggregate_bgfine.py
echo DRIVER_BGFINE_ALL_DONE; date
