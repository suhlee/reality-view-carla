#!/usr/bin/env bash
# arms: expand_phase1 expand_stage2_100/200/300/400 (zeroshot existing reused, no re-infer)
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
EVAL=$BASE/eval; mkdir -p $EVAL
cd ~/carla-work/instant-nurec
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
for v in val01 val02 val03 val04; do
  for arm in expand_phase1 expand_stage2_100 expand_stage2_200 expand_stage2_300 expand_stage2_400; do
    export INSTANT_NUREC_FULL_PT=$EVAL/${arm}.pth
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
echo EVAL_EXPAND_ALL_OK; date
