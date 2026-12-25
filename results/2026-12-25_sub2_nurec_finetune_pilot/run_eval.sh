#!/bin/bash
set -euo pipefail
EVAL=/mnt/hdd/suhlee/nurec-20261225/finetune-pilot/eval
cd ~/carla-work/instant-nurec
read -r UTIL USED TOTAL <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
echo "pre-check util=${UTIL}% vram=${USED}/${TOTAL}MiB"
awk -v u="$UTIL" -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !(u<=50 && m/t<=0.5)}' || { echo "GPU rule exceeded, abort"; exit 2; }
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
for v in val01 val02 val03 val04; do
  for arm in zeroshot ft800; do
    if [ "$arm" = zeroshot ]; then
      export INSTANT_NUREC_FULL_PT=$HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth
    else
      export INSTANT_NUREC_FULL_PT=$EVAL/pilot800_step800.pth
    fi
    echo "=== $v $arm infer ==="
    .venv/bin/python run_inference.py --model pa-multiview \
      --ncore-path /mnt/hdd/suhlee/nurec-20261225/finetune-pilot/ncore-pilot/carla_pilot_${v}.json \
      --output-dir $EVAL/out_${arm}_${v} --merge $CAMS
    echo "=== $v $arm render ==="
    .venv/bin/python $EVAL/eval_render.py \
      --ply "$EVAL/out_${arm}_${v}/*/*/*/*.ply" \
      --clip /mnt/hdd/suhlee/nurec-pilot-data/${v}/clip00 \
      --out $EVAL/render_${v} --tag ${arm}_${v}
  done
done
echo EVAL_ALL_OK
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
