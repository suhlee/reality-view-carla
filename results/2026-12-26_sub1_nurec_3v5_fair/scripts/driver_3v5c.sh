#!/usr/bin/env bash
# 서브1 NuRec 3대 vs 5대 후속2 (2026-12-26)
# phase1-5cam 초기화 phase2는 감독 3대/5대·seed 무관하게 전부 붕괴.
# 가설 분리: phase1을 3대와 동일하게 고정(기존 phase1-3cam last)하고
# phase2만 5대(context+supervision, bg0.5)로 바꾼 팔.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-3v5-fair-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
echo "=== 3V5C START ==="; date
# 다른 작업 우선: GPU가 빌 때까지 대기 (최대 약 2시간)
for i in $(seq 1 240); do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader || true)
  if [ "$util" -le 5 ] && [ -z "$apps" ]; then echo "GPU_FREE util=$util"; break; fi
  [ $i -eq 240 ] && { echo GPU_BUSY_TIMEOUT; exit 3; }
  sleep 30
done
python3 - <<'PY'
work="/mnt/data/suhlee/nurec-3v5-fair-20261226"
s=open(f"{work}/scripts/carla_5cam504_render_expand100_bg05_fair3v5.yaml").read()
old=f"{work}/runs/phase1-5cam-fair-20261226/checkpoints/last.ckpt"
new="/home/suhlee/carla-work/nurec-stage2-3cam/runs/phase1-expand100-20261225/checkpoints/last.ckpt"
assert old in s
s=s.replace(old,new).replace(
 "run_name: carla-5cam504-render-expand100-bg05-fair3v5",
 "run_name: carla-5cam504-render-expand100-bg05-p1three")
open(f"{work}/scripts/carla_5cam504_render_expand100_bg05_p1three.yaml","w").write(s)
print("CONFIG_C_OK")
PY
if [ ! -f $WORK/runs/phase2-p1three-ctx5sup5-bg05-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN p1three ctx5sup5 ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_5cam504_render_expand100_bg05_p1three.yaml \
    phase2-p1three-ctx5sup5-bg05-20261226 $BASE/logs/train_p1three.log \
    > $WORK/train_p1three_stdout.log 2>&1
  echo "TRAIN_DONE rc=$?"; date
fi
cd ~/carla-work/instant-nurec
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$WORK/runs/phase2-p1three-ctx5sup5-bg05-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$WORK/runs/phase2-p1three-ctx5sup5-bg05-20261226/checkpoints/last.ckpt"
  out="$WORK/eval/p1three_${step}.pth"
  [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
done
echo EXPORT_P1THREE_OK
CAMS3="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
CAMS5ARGS="$CAMS3 --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
run_eval () {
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
  run_eval p1three_${step}_cap004 $WORK/eval/p1three_${step}.pth 0.006 -0.88509 5
done
# aggregate 확장: 기존 스크립트에 p1three 팔 추가해 재실행
python3 - <<'PY'
work="/mnt/data/suhlee/nurec-3v5-fair-20261226"
s=open(f"{work}/scripts/aggregate_3v5b.py").read()
s=s.replace('for arm in ["ctx5sup3","seed39"]:','for arm in ["ctx5sup3","seed39","p1three"]:')
s=s.replace('"three_bg05_200_cap004_infer5","zeroshot5_pp240_uncap","zeroshot5_pp240_cap004"]',
 '"three_bg05_200_cap004_infer5","zeroshot5_pp240_uncap","zeroshot5_pp240_cap004",'
 '"p1three_peak_cap005","p1three_peak_cap006","p1three_peak_cap007","p1three_peak_uncap",'
 '"p1three_peak_cap004_infer3"]')
open(f"{work}/scripts/aggregate_3v5c.py","w").write(s)
print("AGG_C_OK")
PY
$PY $WORK/scripts/aggregate_3v5c.py
if [ -f $WORK/eval/p1three_peak_step.txt ]; then
  PEAK=$(cat $WORK/eval/p1three_peak_step.txt)
  echo "=== p1three CAP SWEEP peak=$PEAK ==="; date
  run_eval p1three_peak_cap005 $WORK/eval/p1three_${PEAK}.pth 0.0075 -1.1077 5
  run_eval p1three_peak_cap006 $WORK/eval/p1three_${PEAK}.pth 0.009 -1.2901 5
  run_eval p1three_peak_cap007 $WORK/eval/p1three_${PEAK}.pth 0.0105 -1.4443 5
  run_eval p1three_peak_uncap  $WORK/eval/p1three_${PEAK}.pth 0.045 -2.9 5
  run_eval p1three_peak_cap004_infer3 $WORK/eval/p1three_${PEAK}.pth 0.006 -0.88509 3
  $PY $WORK/scripts/aggregate_3v5c.py
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2; du -sh $WORK
echo DRIVER_3V5C_ALL_DONE; date
