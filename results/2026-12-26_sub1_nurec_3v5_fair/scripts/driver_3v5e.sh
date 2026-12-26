#!/usr/bin/env bash
# 서브1 NuRec 3대 vs 5대 후속4 (2026-12-26)
# bg0.5에서는 입력 5대 phase2가 전부 붕괴했으므로, 배경 손실만 0으로
# 바꾼 보완 쌍비교: 5대(ctx5sup5, phase1-3cam 초기화) 신규 학습 +
# 기존 3대 bg0 체크포인트를 같은 상한0.04 규칙으로 재평가.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-3v5-fair-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
echo "=== 3V5E START ==="; date
for i in $(seq 1 240); do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader || true)
  if [ "$util" -le 5 ] && [ -z "$apps" ]; then echo "GPU_FREE util=$util"; break; fi
  [ $i -eq 240 ] && { echo GPU_BUSY_TIMEOUT; exit 3; }
  sleep 30
done
python3 - <<'PY'
work="/mnt/data/suhlee/nurec-3v5-fair-20261226"
s=open(f"{work}/scripts/carla_5cam504_render_expand100_bg05_p1three.yaml").read()
assert "background: 0.5" in s
s=s.replace("background: 0.5","background: 0.0").replace("bg05-p1three","bg00-p1three")
open(f"{work}/scripts/carla_5cam504_render_expand100_bg00_p1three.yaml","w").write(s)
print("CONFIG_E_OK")
PY
if [ ! -f $WORK/runs/phase2-p1three-ctx5sup5-bg00-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN p1three ctx5sup5 bg00 ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_5cam504_render_expand100_bg00_p1three.yaml \
    phase2-p1three-ctx5sup5-bg00-20261226 $BASE/logs/train_p1three_bg00.log \
    > $WORK/train_p1three_bg00_stdout.log 2>&1
  echo "TRAIN_DONE rc=$?"; date
fi
cd ~/carla-work/instant-nurec
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$WORK/runs/phase2-p1three-ctx5sup5-bg00-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$WORK/runs/phase2-p1three-ctx5sup5-bg00-20261226/checkpoints/last.ckpt"
  out="$WORK/eval/bg00five_${step}.pth"
  [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
done
echo EXPORT_OK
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
  run_eval bg00five_${step}_cap004 $WORK/eval/bg00five_${step}.pth 0.006 -0.88509 5
  run_eval bg00five_${step}_uncap $WORK/eval/bg00five_${step}.pth 0.045 -2.9 5
  run_eval bg00three_${step}_cap004 /mnt/data/suhlee/nurec-archive-eval-pth-20261226/expand_stage2_${step}.pth 0.006 -0.88509 3
  run_eval bg00three_${step}_uncap /mnt/data/suhlee/nurec-archive-eval-pth-20261226/expand_stage2_${step}.pth 0.045 -2.9 3
done
python3 - <<'PY'
work="/mnt/data/suhlee/nurec-3v5-fair-20261226"
s=open(f"{work}/scripts/aggregate_3v5d.py").read()
s=s.replace('"p1ctx5sup3"]','"p1ctx5sup3","bg00five","bg00three"]')
# uncap 팔도 집계에 추가
s=s.replace('res[f"{arm}_{step}_cap004"]=load(f"{arm}_{step}_cap004",f"{WORK}/eval")',
 'res[f"{arm}_{step}_cap004"]=load(f"{arm}_{step}_cap004",f"{WORK}/eval")\n        try: res[f"{arm}_{step}_uncap"]=load(f"{arm}_{step}_uncap",f"{WORK}/eval")\n        except FileNotFoundError: pass')
open(f"{work}/scripts/aggregate_3v5e.py","w").write(s)
print("AGG_E_OK")
PY
$PY $WORK/scripts/aggregate_3v5e.py
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2; du -sh $WORK
echo DRIVER_3V5E_ALL_DONE; date
