#!/usr/bin/env bash
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
mkdir -p $BASE/logs $BASE/eval
CAMS_CSV="camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov"
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
for arm in depth box band; do
  mkdir -p $BASE/ncore-egomask-${arm}
  for v in val01 val02 val03 val04; do
    seq=carla_sub1_${v}_3cam_egomask${arm}
    if [ ! -f $BASE/ncore-egomask-${arm}/${seq}.json ]; then
      echo "=== CONVERT $arm $v ==="; date
      $PY $BASE/scripts/carla_to_ncore_egomask.py --clip $BASE/data-raw/${v}/clip00 \
        --out $BASE/ncore-egomask-${arm} --sequence-id $seq --cameras $CAMS_CSV \
        --ego-mask $arm --no-aux-depth || { echo "CONVERT_FAIL $arm $v"; exit 1; }
    else echo "skip convert $arm $v"; fi
  done
done
echo CONVERT_EGOMASK_OK; date
cd ~/carla-work/instant-nurec
export INSTANT_NUREC_FULL_PT=$HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth
for arm in depth box band; do
 for v in val01 val02 val03 val04; do
  tag=egomask${arm}_zeroshot
  seq=carla_sub1_${v}_3cam_egomask${arm}
  if [ ! -f "$BASE/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
    echo "=== $v $tag infer cap8m ==="; date
    .venv/bin/python run_inference.py --model pa-multiview \
      --ncore-path $BASE/ncore-egomask-${arm}/${seq}.json \
      --output-dir $BASE/eval/out_${tag}_${v} --merge --n-gaussians 8000000 $CAMS \
      || { echo "INFER_FAIL $v $tag"; continue; }
    .venv/bin/python $BASE/scripts/eval_render.py \
      --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" \
      --clip $BASE/data-raw/${v}/clip00 --out $BASE/eval/render_${v} --tag ${tag}_${v} \
      || echo "RENDER_FAIL $v $tag"
    .venv/bin/python $BASE/scripts/ply_stats.py --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" \
      --tag ${tag}_${v} > $BASE/eval/render_${v}/${tag}_${v}_ply.json
  else echo "skip $v $tag"; fi
 done
done
$PY $BASE/scripts/aggregate_egomask.py
echo DRIVER_EGOMASK_ALL_DONE; date
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h / | tail -1
