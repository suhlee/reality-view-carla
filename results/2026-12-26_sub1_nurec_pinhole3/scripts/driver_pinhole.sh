#!/usr/bin/env bash
# 서브1 NuRec 핀홀 직접 수집 3대 쌍비교 (2026-12-26, Lee 지시)
# 단일 변수 = 소스 센서(어안 정류 vs 핀홀 직접 렌더). 클립 조건표·리그 마운트/요·
# 선언 내재값(FTheta 504x280)·학습(1단계 깊이만 800 + 2단계 bg0.5 400)·
# 정점 선택(cap0.04 SSIM 최대)·평가(val4x18, 병합 800만, 후방 GT) 전부 동일.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-pinhole3-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
mkdir -p $WORK/{scripts,manifests,ncore-3cam,runs,eval,media,logs}
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
CAMS3="camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov"
CAMS3ARGS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
echo "=== PINHOLE START ==="; date; hostname
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h / /mnt/data | tail -2

gpu_idle_check() {
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
  echo "gpu_idle_check util=${util}% apps: ${apps}"
  if [ "$util" -gt 5 ] || [ -n "$apps" ]; then echo "GPU_BUSY jk 우선, 중단"; exit 3; fi
}

collect_stage() { # only_arg log_name
  gpu_idle_check
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
    -carla-rpc-port=2000 -nosound \
    '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
    > $WORK/logs/carla_server_$2.log 2>&1 &
  CARLA_PID=$!
  sleep 45
  ~/carla-work/venv10/bin/python $WORK/scripts/collect_pinhole3.py \
    --out $WORK/data-raw $1 > $WORK/logs/collect_$2.log 2>&1
  rc=$?
  tail -5 $WORK/logs/collect_$2.log
  kill "$CARLA_PID" 2>/dev/null || true
  sleep 5
  pkill -9 -f "carla-rpc-port=2000" 2>/dev/null || true
  sleep 5
  pgrep -af CarlaUnreal || echo CARLA_STOPPED
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  echo "COLLECT_$2 rc=$rc"; date
  [ $rc -eq 0 ] || exit $rc
}

convert_clips() { # clip ids...
  for clip in "$@"; do
    seqid="carla_sub1_${clip}_pin3cam"
    [ -f "$WORK/ncore-3cam/${seqid}.json" ] && continue
    $PY $WORK/scripts/carla_to_ncore_pinhole.py \
      --clip $WORK/data-raw/$clip/clip00 --out $WORK/ncore-3cam \
      --sequence-id $seqid --cameras $CAMS3 \
      > $WORK/logs/convert_${clip}.log 2>&1 \
      || { echo "CONVERT_FAIL $clip"; tail -5 $WORK/logs/convert_${clip}.log; exit 1; }
    echo "converted $clip"
  done
}

run_eval() { # tag pth scale_max|uncap shift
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
      if [ -n "$INFER" ]; then
        $PY $INFER --model pa-multiview \
          --ncore-path $WORK/ncore-3cam/carla_sub1_${v}_pin3cam.json \
          --output-dir $WORK/eval/out_${tag}_${v} \
          --merge --n-gaussians 8000000 $CAMS3ARGS \
          || { echo "INFER_FAIL $v $tag"; continue; }
      else
        echo "UNCAP_INFER_SCRIPT_MISSING"; exit 4
      fi
      $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --clip $WORK/data-raw/${v}/clip00 --out $WORK/eval/render_${v} \
        --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      $PY $BASE/scripts/ply_stats.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --tag ${tag}_${v} > $WORK/eval/render_${v}/${tag}_${v}_ply.json
      rm -rf "$WORK/eval/out_${tag}_${v}"
    else echo "skip $v $tag"; fi
  done
}

# --- 0. 변환기/설정 생성 ---
[ -f $WORK/scripts/carla_to_ncore_pinhole.py ] || $PY $WORK/scripts/make_converter.py || exit 1
python3 - <<'PY'
import os
base = os.path.expanduser("~/carla-work/nurec-stage2-3cam")
work = "/mnt/data/suhlee/nurec-pinhole3-20261226"
def make(src, dst, repls):
    s = open(src).read()
    for a, b in repls:
        assert a in s, (dst, a[:80])
        s = s.replace(a, b)
    open(dst, "w").write(s)
    print("CONFIG_OK", dst)
common = [("out_dir: /home/suhlee/carla-work/nurec-stage2-3cam/runs", f"out_dir: {work}/runs"),
          ("manifests-expand/train100.lst", "manifests/train100.lst"),
          ("manifests-expand/val.lst", "manifests/val.lst"),
          ("/home/suhlee/carla-work/nurec-stage2-3cam/manifests/", f"{work}/manifests/")]
make(f"{base}/scripts/carla_3cam504_context_expand100_samesteps.yaml",
     f"{work}/scripts/carla_pin3cam504_context_expand100.yaml",
     common + [("run_name: carla-3cam504-context-expand100-samesteps800",
                "run_name: carla-pin3cam504-context-expand100"),
               ("reference_profile: carla-3cam504-depthonly-pilot-v1",
                "reference_profile: carla-pin3cam504-depthonly-v1")])
make(f"{base}/scripts/carla_3cam504_render_expand100_bg05.yaml",
     f"{work}/scripts/carla_pin3cam504_render_expand100_bg05.yaml",
     common + [("run_name: carla-3cam504-render-expand100-bg05",
                "run_name: carla-pin3cam504-render-expand100-bg05"),
               ("reference_profile: carla-3cam504-render-stage2-v1",
                "reference_profile: carla-pin3cam504-render-stage2-v1"),
               ("/home/suhlee/carla-work/nurec-stage2-3cam/runs/phase1-expand100-20261225/checkpoints/last.ckpt",
                f"{work}/runs/phase1-pin3cam-20261226/checkpoints/last.ckpt")])
PY

# --- 1. 검증 클립 먼저 수집 -> 제로샷 쌍비교 ---
if [ ! -f $WORK/data-raw/val04/clip00/frame17/meta.json ]; then
  collect_stage "--only val01,val02,val03,val04" val
fi
convert_clips val01 val02 val03 val04
: > $WORK/manifests/val.lst
for i in 1 2 3 4; do echo "$WORK/ncore-3cam/carla_sub1_val0${i}_pin3cam.json" >> $WORK/manifests/val.lst; done
gpu_idle_check
run_eval pin_zeroshot_uncap $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth uncap ""
run_eval pin_zeroshot_cap004 $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth 0.006 -0.88509
$PY $WORK/scripts/aggregate_pinhole.py || true
echo "ZEROSHOT_STAGE_DONE"; date

# --- 2. 학습 클립 수집/변환 ---
if [ ! -f $WORK/data-raw/train100/clip00/frame17/meta.json ]; then
  collect_stage "" train
fi
for i in $(seq 1 100); do printf -v clip "train%02d" $i; convert_clips $clip; done
: > $WORK/manifests/train100.lst
for i in $(seq 1 100); do printf -v c "train%02d" $i; echo "$WORK/ncore-3cam/carla_sub1_${c}_pin3cam.json" >> $WORK/manifests/train100.lst; done
wc -l $WORK/manifests/*.lst; du -sh $WORK/data-raw $WORK/ncore-3cam
echo "COLLECT_CONVERT_DONE"; date

# --- 3. 학습 1단계(깊이만 800) -> 2단계(bg0.5 400) ---
if [ ! -f $WORK/runs/phase1-pin3cam-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN phase1 pin3cam ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_pin3cam504_context_expand100.yaml \
    phase1-pin3cam-20261226 $WORK/logs/train_phase1.log \
    > $WORK/logs/train_phase1_stdout.log 2>&1
  echo "TRAIN_PHASE1_DONE rc=$?"; date; tail -3 $WORK/logs/train_phase1_stdout.log
fi
[ -f $WORK/runs/phase1-pin3cam-20261226/checkpoints/last.ckpt ] || { echo PHASE1_MISSING; exit 1; }
if [ ! -f $WORK/runs/phase2-pin3cam-bg05-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN phase2 pin3cam bg05 ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_pin3cam504_render_expand100_bg05.yaml \
    phase2-pin3cam-bg05-20261226 $WORK/logs/train_phase2.log \
    > $WORK/logs/train_phase2_stdout.log 2>&1
  echo "TRAIN_PHASE2_DONE rc=$?"; date; tail -3 $WORK/logs/train_phase2_stdout.log
fi
[ -f $WORK/runs/phase2-pin3cam-bg05-20261226/checkpoints/last.ckpt ] || { echo PHASE2_MISSING; exit 1; }

# --- 4. 수출/평가 cap0.04 정점 선택 + 정점 cap0.06 ---
cd ~/carla-work/instant-nurec
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$WORK/runs/phase2-pin3cam-bg05-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$WORK/runs/phase2-pin3cam-bg05-20261226/checkpoints/last.ckpt"
  out="$WORK/eval/pin_bg05_${step}.pth"
  [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
done
for step in 100 200 300 400; do
  run_eval pin_bg05_${step}_cap004 $WORK/eval/pin_bg05_${step}.pth 0.006 -0.88509
done
$PY $WORK/scripts/aggregate_pinhole.py
PEAK_TAG=$(cat $WORK/eval/peak_tag.txt)
PEAK_STEP=$(echo "$PEAK_TAG" | sed -E 's/pin_bg05_([0-9]+)_cap004/\1/')
echo "PEAK_TAG=$PEAK_TAG PEAK_STEP=$PEAK_STEP"
# cap0.06: scale_max = 0.06/exp(shift)? 기존 스윕 값 재사용 (아래 aggregate 대조)
run_eval pin_peak_cap006 $WORK/eval/pin_bg05_${PEAK_STEP}.pth 0.009 -0.88509
$PY $WORK/scripts/aggregate_pinhole.py
echo "PINHOLE_ALL_DONE"; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2
