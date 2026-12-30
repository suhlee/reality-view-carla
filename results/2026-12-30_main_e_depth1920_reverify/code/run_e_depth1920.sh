#!/bin/bash
# 메인 E안(B+C) 카메라1920·깊이1920 재검증
set -euo pipefail
cd ~/carla-work
exec 9>e-depth1920.lock
flock -n 9 || { echo "already running"; exit 1; }

PY=~/carla-work/venv-sdxl/bin/python
MODEL=~/carla-work/sdxl-base-1.0
CN=~/carla-work/controlnet-canny-sdxl-1.0
DS=~/carla-work/b-depth1920-dataset
PREP=/mnt/data/c-cam1920-depth1920-prep
CACHE=/mnt/data/e-depth1920-cn-cache
B_TRAIN=~/carla-work/e-depth1920-b-train
E_TRAIN=~/carla-work/e-depth1920-train
IDS="town15_clear_frame_000010,town15_clear_frame_000082,town15_clear_frame_000124,town15_clear_frame_000163,town15_clear_frame_000205,town15_clear_frame_000247,town10_rain_frame_000010,town10_rain_frame_000037,town10_rain_frame_000064,town10_rain_frame_000094,town10_rain_frame_000121,town10_rain_frame_000154,town10_clear_frame_000010,town12_clear_frame_000034,town12_cloudy_frame_000199"
DISP_IDS=$($PY -c "import json; m=json.load(open('/home/suhyung/carla-work/b-depth1920-dataset/manifest.json')); print(','.join(p['id'] for p in m['pairs'] if p['split']=='disp'[0:0] or p['split']=='disp'))" | cut -d, -f31-80)

stage() { echo "=== $1 $(date '+%F %T %Z') ==="; }
stage "E-DEPTH1920 START"
hostname
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
df -h / /mnt/data | tail -2
if pgrep -af "CarlaUnreal|collect.py" >/dev/null; then
  echo "CARLA/collect running; abort"
  pgrep -af "CarlaUnreal|collect.py"
  exit 1
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "$USED" -ge 1500 ]; then
  echo "GPU busy ${USED}MiB; abort"
  exit 1
fi
$PY -m py_compile e_depth1920_cond.py e_depth1920_media.py
sha256sum e_depth1920_cond.py e_depth1920_media.py

if [ -f "$CACHE/meta.json" ] && [ "$(find "$CACHE" -maxdepth 1 -name 'ex_*.pt' | wc -l)" -eq 1212 ]; then
  stage "CN CACHE skip complete"
else
  stage "CN CACHE latest B dataset combos4"
  $PY sdxl_lora_train.py cache --dataset "$DS" --model "$MODEL" \
    --controlnet "$CN" --out "$CACHE" --combos 4 --seed 0
fi
du -sh "$CACHE"

if [ -f "$B_TRAIN/train_summary.json" ]; then
  stage "B LORA skip complete"
else
  stage "B LORA train latest 2424"
  $PY sdxl_lora_train.py train --cache "$CACHE" --model "$MODEL" \
    --out "$B_TRAIN" --lr 2e-4 --epochs 2 --batch 1 \
    --warmup 100 --max-steps 2424 --seed 0
fi
cat "$B_TRAIN/train_summary.json"

if [ -f "$E_TRAIN/train_summary.json" ]; then
  stage "E ENCODER skip complete"
else
  stage "E ENCODER train frozen B 2424"
  $PY e_depth1920_cond.py train --prep "$PREP" \
    --cn-cache "$CACHE" --model "$MODEL" \
    --lora "$B_TRAIN/lora-final" --out "$E_TRAIN" \
    --steps 2424 --lr-enc 5e-4 --warmup 100 --seed 0
fi
cat "$E_TRAIN/train_summary.json"

eval_arm() {
  local out="$1" ids="$2" scales="$3" seed="$4" guidance="$5" res="$6"
  local done=1 pair
  IFS=',' read -ra pairs <<< "$scales"
  for pair in "${pairs[@]}"; do
    local cn="${pair%%:*}" enc="${pair##*:}"
    [ -f "$out/cn${cn}-enc${enc}/metrics.json" ] || done=0
  done
  if [ "$done" -eq 1 ]; then
    stage "EVAL skip $out"
    return
  fi
  stage "EVAL $out scales=$scales seed=$seed guidance=$guidance res=$res"
  $PY e_depth1920_cond.py eval --dataset "$DS" --prep "$PREP" \
    --cache ~/carla-work/c-cam1920-cache --model "$MODEL" \
    --controlnet "$CN" --lora "$B_TRAIN/lora-final" \
    --train-out "$E_TRAIN" --out "$out" \
    --pair-ids "$ids" --scale-pairs "$scales" \
    --seed "$seed" --guidance "$guidance" --res "$res"
}

eval_arm ~/carla-work/e-depth1920-eval15-r512-g7-s0 "$IDS" "0.6:0.0,0.6:0.3,0.6:0.6" 0 7 512x288
eval_arm ~/carla-work/e-depth1920-eval15-r512-g7-s1 "$IDS" "0.6:0.0,0.6:0.3" 1 7 512x288
eval_arm ~/carla-work/e-depth1920-eval15-r512-g3-s0 "$IDS" "0.6:0.0,0.6:0.3" 0 3 512x288
eval_arm ~/carla-work/e-depth1920-eval15-r768-g7-s0 "$IDS" "0.6:0.0,0.6:0.3" 0 7 768x432
eval_arm ~/carla-work/e-depth1920-eval-disp50-r512-g7-s0 "$DISP_IDS" "0.6:0.0,0.6:0.3" 0 7 512x288

stage "MEDIA"
$PY e_depth1920_media.py
ffmpeg -y -framerate 10 -i ~/carla-work/e-depth1920-media/frames/f%03d.png \
  -c:v libx264 -pix_fmt yuv420p -r 10 -movflags +faststart \
  ~/carla-work/e-depth1920-media/gt_vs_e_depth1920.mp4
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration \
  -of default=noprint_wrappers=1 \
  ~/carla-work/e-depth1920-media/gt_vs_e_depth1920.mp4
ls -lh ~/carla-work/e-depth1920-media/
stage "E-DEPTH1920 DONE"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
df -h / /mnt/data | tail -2
