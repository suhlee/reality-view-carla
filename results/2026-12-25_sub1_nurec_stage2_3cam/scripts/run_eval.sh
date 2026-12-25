#!/usr/bin/env bash
# arms: zeroshot phase1 stage2_200 stage2_400 (weights in eval/*.pth, zeroshot=pa)
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
EVAL=$BASE/eval; mkdir -p $EVAL
cd ~/carla-work/instant-nurec
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
for v in val01 val02 val03 val04; do
  for arm in zeroshot phase1 stage2_200 stage2_400; do
    if [ "$arm" = zeroshot ]; then export INSTANT_NUREC_FULL_PT=$HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth
    else export INSTANT_NUREC_FULL_PT=$EVAL/${arm}.pth; fi
    if [ ! -f "$EVAL/render_${v}/${arm}_${v}_metrics.json" ]; then
      echo "=== $v $arm infer cap8m ==="; date
      .venv/bin/python run_inference.py --model pa-multiview \
        --ncore-path $BASE/ncore-3cam/carla_sub1_${v}_3cam.json \
        --output-dir $EVAL/out_${arm}_${v} --merge --n-gaussians 8000000 $CAMS || { echo "INFER_FAIL $v $arm"; continue; }
      .venv/bin/python $BASE/scripts/eval_render.py \
        --ply "$EVAL/out_${arm}_${v}/*/*/*/*.ply" \
        --clip $BASE/data-raw/${v}/clip00 --out $EVAL/render_${v} --tag ${arm}_${v} || echo "RENDER_FAIL $v $arm"
      .venv/bin/python $BASE/scripts/ply_stats.py --ply "$EVAL/out_${arm}_${v}/*/*/*/*.ply" --tag ${arm}_${v} > $EVAL/render_${v}/${arm}_${v}_ply.json
    else echo "skip $v $arm"; fi
  done
done
echo EVAL_ALL_OK; date
