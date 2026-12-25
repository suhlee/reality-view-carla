#!/usr/bin/env bash
# Export + infer (matching sizecap activations) + render-eval cap arms.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
EVAL=$BASE/eval; mkdir -p $EVAL
cd ~/carla-work/instant-nurec
declare -A SM=( [cap020]=0.03 [cap015]=0.0225 [cap010]=0.015 )
declare -A SH=( [cap020]=-2.49455 [cap015]=-2.20685 [cap010]=-1.80139 )
for arm in cap015 cap010 cap020; do
 for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$BASE/runs/phase2-expand100-bg05-${arm}-20261225/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$BASE/runs/phase2-expand100-bg05-${arm}-20261225/checkpoints/last.ckpt"
  out="$EVAL/expand_bg05_${arm}_${step}.pth"
  if [ ! -f "$out" ]; then
    .venv/bin/python $BASE/scripts/export_ckpt.py --ckpt "$ck" \
      --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out" || echo "EXPORT_FAIL $arm $step"
  fi
 done
done
echo EXPORT_SIZECAP_OK; date
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
for v in val01 val02 val03 val04; do
  for arm in cap015 cap010 cap020; do
   for step in 100 200 300 400; do
    tag=expand_bg05_${arm}_${step}
    if [ ! -f "$EVAL/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag infer cap8m ==="; date
      export INSTANT_NUREC_FULL_PT=$EVAL/${tag}.pth
      export SIZECAP_SCALE_MAX=${SM[$arm]} SIZECAP_SHIFT=${SH[$arm]}
      .venv/bin/python $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
        --ncore-path $BASE/ncore-3cam/carla_sub1_${v}_3cam.json \
        --output-dir $EVAL/out_${tag}_${v} --merge --n-gaussians 8000000 $CAMS || { echo "INFER_FAIL $v $tag"; continue; }
      .venv/bin/python $BASE/scripts/eval_render.py \
        --ply "$EVAL/out_${tag}_${v}/*/*/*/*.ply" \
        --clip $BASE/data-raw/${v}/clip00 --out $EVAL/render_${v} --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      .venv/bin/python $BASE/scripts/ply_stats.py --ply "$EVAL/out_${tag}_${v}/*/*/*/*.ply" --tag ${tag}_${v} > $EVAL/render_${v}/${tag}_${v}_ply.json
    else echo "skip $v $tag"; fi
   done
  done
done
echo EVAL_SIZECAP_ALL_OK; date
