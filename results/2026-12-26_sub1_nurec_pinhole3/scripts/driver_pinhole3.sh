#!/usr/bin/env bash
# 핀홀 깊이 z->ray 수정 후 재변환/재학습 (seed38 최고 조건) + cap0.06
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-pinhole3-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
CAMS3="camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov"
CAMS3ARGS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
echo "=== PINHOLE3 START ==="; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

run_eval() {
  cd ~/carla-work/instant-nurec
  local tag=$1 pth=$2
  export INSTANT_NUREC_FULL_PT=$pth
  export SIZECAP_SCALE_MAX=$3 SIZECAP_SHIFT=$4
  for v in val01 val02 val03 val04; do
    if [ ! -f "$WORK/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag infer ==="; date
      $PY $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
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

# cap0.06 on seed39 peak100 (기존 깊이 버그 학습본, 대조용으로만)
run_eval pin_peak_cap006 $WORK/eval/pin_bg05seed39_100.pth 0.009 -0.88509

# 변환기 재생성 + 재변환 (기존 z-depth 변환본 보관)
$PY $WORK/scripts/make_converter.py || exit 1
if [ ! -d $WORK/ncore-3cam-zdepth ]; then
  mv $WORK/ncore-3cam $WORK/ncore-3cam-zdepth
  mkdir -p $WORK/ncore-3cam
fi
for clip in val01 val02 val03 val04 $(for i in $(seq 1 100); do printf "train%02d " $i; done); do
  seqid="carla_sub1_${clip}_pin3cam"
  [ -f "$WORK/ncore-3cam/${seqid}.json" ] && continue
  $PY $WORK/scripts/carla_to_ncore_pinhole.py \
    --clip $WORK/data-raw/$clip/clip00 --out $WORK/ncore-3cam \
    --sequence-id $seqid --cameras $CAMS3 \
    > $WORK/logs/convert_ray_${clip}.log 2>&1 \
    || { echo "CONVERT_FAIL $clip"; tail -5 $WORK/logs/convert_ray_${clip}.log; exit 1; }
  echo "converted-ray $clip"
done
echo "RECONVERT_DONE"; date

# 학습 설정: phase2 init을 ray phase1로
python3 - <<'PY'
work = "/mnt/data/suhlee/nurec-pinhole3-20261226"
s = open(f"{work}/scripts/carla_pin3cam504_render_expand100_bg05.yaml").read()
s = s.replace("phase1-pin3cam-20261226", "phase1-pin3cam-ray-20261226")
s = s.replace("run_name: carla-pin3cam504-render-expand100-bg05",
              "run_name: carla-pin3cam504-render-expand100-bg05-ray")
open(f"{work}/scripts/carla_pin3cam504_render_expand100_bg05_ray.yaml", "w").write(s)
print("CONFIG_RAY_OK")
PY
if [ ! -f $WORK/runs/phase1-pin3cam-ray-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN phase1 pin3cam ray ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_pin3cam504_context_expand100.yaml \
    phase1-pin3cam-ray-20261226 $WORK/logs/train_phase1_ray.log \
    > $WORK/logs/train_phase1_ray_stdout.log 2>&1
  echo "TRAIN_PHASE1_RAY_DONE rc=$?"; date
fi
[ -f $WORK/runs/phase1-pin3cam-ray-20261226/checkpoints/last.ckpt ] || { echo PHASE1_RAY_MISSING; exit 1; }
if [ ! -f $WORK/runs/phase2-pin3cam-bg05-ray-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN phase2 pin3cam bg05 ray seed38 ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_pin3cam504_render_expand100_bg05_ray.yaml \
    phase2-pin3cam-bg05-ray-20261226 $WORK/logs/train_phase2_ray.log \
    > $WORK/logs/train_phase2_ray_stdout.log 2>&1
  echo "TRAIN_PHASE2_RAY_DONE rc=$?"; date
fi
[ -f $WORK/runs/phase2-pin3cam-bg05-ray-20261226/checkpoints/last.ckpt ] || { echo PHASE2_RAY_MISSING; exit 1; }

cd ~/carla-work/instant-nurec
[ -f $WORK/eval/pin_ray_phase1.pth ] || $PY $BASE/scripts/export_ckpt.py \
  --ckpt $WORK/runs/phase1-pin3cam-ray-20261226/checkpoints/last.ckpt \
  --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth \
  --out $WORK/eval/pin_ray_phase1.pth
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$WORK/runs/phase2-pin3cam-bg05-ray-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$WORK/runs/phase2-pin3cam-bg05-ray-20261226/checkpoints/last.ckpt"
  out="$WORK/eval/pin_ray_bg05_${step}.pth"
  [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
done
run_eval pin_ray_phase1_cap004 $WORK/eval/pin_ray_phase1.pth 0.006 -0.88509
for step in 100 200 300 400; do
  run_eval pin_ray_bg05_${step}_cap004 $WORK/eval/pin_ray_bg05_${step}.pth 0.006 -0.88509
done
echo "PINHOLE3_ALL_DONE"; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2
