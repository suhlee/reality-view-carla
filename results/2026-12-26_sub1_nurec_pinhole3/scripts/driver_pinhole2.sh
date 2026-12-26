#!/usr/bin/env bash
# 핀홀 phase2 bg0.5 붕괴 분리: phase1 평가 + seed39 재학습
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-pinhole3-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
CAMS3ARGS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
echo "=== PINHOLE2 START ==="; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

run_eval() {
  cd ~/carla-work/instant-nurec
  local tag=$1 pth=$2
  export INSTANT_NUREC_FULL_PT=$pth
  if [ "$3" = "uncap" ]; then
    unset SIZECAP_SCALE_MAX SIZECAP_SHIFT
    INFER=$HOME/carla-work/instant-nurec/run_inference.py
  else
    export SIZECAP_SCALE_MAX=$3 SIZECAP_SHIFT=$4
    INFER=$BASE/scripts/run_inference_sizecap.py
  fi
  for v in val01 val02 val03 val04; do
    if [ ! -f "$WORK/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag infer ==="; date
      $PY $INFER --model pa-multiview \
        --ncore-path $WORK/ncore-3cam/carla_sub1_${v}_pin3cam.json \
        --output-dir $WORK/eval/out_${tag}_${v} \
        --merge --n-gaussians 8000000 $CAMS3ARGS \
        || { echo "INFER_FAIL $v $tag"; continue; }
      $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --clip $WORK/data-raw/${v}/clip00 --out $WORK/eval/render_${v} \
        --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      $PY $BASE/scripts/ply_stats.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --tag ${tag}_${v} > $WORK/eval/render_${v}/${tag}_${v}_ply.json 2>/dev/null || true
      rm -rf "$WORK/eval/out_${tag}_${v}"
    else echo "skip $v $tag"; fi
  done
}

cd ~/carla-work/instant-nurec
[ -f $WORK/eval/pin_phase1.pth ] || $PY $BASE/scripts/export_ckpt.py \
  --ckpt $WORK/runs/phase1-pin3cam-20261226/checkpoints/last.ckpt \
  --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth \
  --out $WORK/eval/pin_phase1.pth
run_eval pin_phase1_uncap $WORK/eval/pin_phase1.pth uncap ""
run_eval pin_phase1_cap004 $WORK/eval/pin_phase1.pth 0.006 -0.88509

python3 - <<'PY'
work = "/mnt/data/suhlee/nurec-pinhole3-20261226"
s = open(f"{work}/scripts/carla_pin3cam504_render_expand100_bg05.yaml").read()
assert "seed: 38" in s
s = s.replace("seed: 38", "seed: 39")
s = s.replace("run_name: carla-pin3cam504-render-expand100-bg05",
              "run_name: carla-pin3cam504-render-expand100-bg05-seed39")
open(f"{work}/scripts/carla_pin3cam504_render_expand100_bg05_seed39.yaml", "w").write(s)
print("CONFIG_SEED39_OK")
PY
if [ ! -f $WORK/runs/phase2-pin3cam-bg05-seed39-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN phase2 pin3cam bg05 seed39 ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_pin3cam504_render_expand100_bg05_seed39.yaml \
    phase2-pin3cam-bg05-seed39-20261226 $WORK/logs/train_phase2_seed39.log \
    > $WORK/logs/train_phase2_seed39_stdout.log 2>&1
  echo "TRAIN_PHASE2_SEED39_DONE rc=$?"; date
fi
cd ~/carla-work/instant-nurec
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$WORK/runs/phase2-pin3cam-bg05-seed39-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$WORK/runs/phase2-pin3cam-bg05-seed39-20261226/checkpoints/last.ckpt"
  out="$WORK/eval/pin_bg05seed39_${step}.pth"
  [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
  run_eval pin_bg05seed39_${step}_cap004 $out 0.006 -0.88509
done
echo "PINHOLE2_ALL_DONE"; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
