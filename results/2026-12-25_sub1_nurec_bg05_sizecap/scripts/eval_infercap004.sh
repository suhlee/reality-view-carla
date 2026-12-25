#!/usr/bin/env bash
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
cd ~/carla-work/instant-nurec
export INSTANT_NUREC_FULL_PT=$BASE/eval/expand_bg05_200.pth
export SIZECAP_SCALE_MAX=0.006 SIZECAP_SHIFT=-0.88509
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
for v in val01 val02 val03 val04; do
  tag=bg05_infercap004
  if [ ! -f "$BASE/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
    echo "=== $v infercap004 ==="; date
    .venv/bin/python $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
      --ncore-path $BASE/ncore-3cam/carla_sub1_${v}_3cam.json \
      --output-dir $BASE/eval/out_${tag}_${v} --merge --n-gaussians 8000000 $CAMS || { echo "INFER_FAIL $v"; continue; }
    .venv/bin/python $BASE/scripts/eval_render.py --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" \
      --clip $BASE/data-raw/${v}/clip00 --out $BASE/eval/render_${v} --tag ${tag}_${v} || echo "RENDER_FAIL $v"
    .venv/bin/python $BASE/scripts/ply_stats.py --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" --tag ${tag}_${v} > $BASE/eval/render_${v}/${tag}_${v}_ply.json
  else echo "skip $v"; fi
done
echo EVAL_INFERCAP_OK; date
