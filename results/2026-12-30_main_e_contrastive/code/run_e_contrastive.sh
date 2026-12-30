#!/bin/bash
set -euo pipefail
cd ~/carla-work
exec 9>e-contrastive.lock
flock -n 9 || { echo "already running"; exit 1; }
PY=~/carla-work/venv-sdxl/bin/python
MODEL=~/carla-work/sdxl-base-1.0
CN=~/carla-work/controlnet-canny-sdxl-1.0
DS=~/carla-work/b-depth1920-dataset
PREP=/mnt/data/c-cam1920-depth1920-prep
CACHE=/mnt/data/e-depth1920-cn-cache
B_TRAIN=~/carla-work/e-depth1920-b-train
TRAIN=~/carla-work/e-contrastive-train
IDS="town15_clear_frame_000010,town15_clear_frame_000082,town15_clear_frame_000124,town15_clear_frame_000163,town15_clear_frame_000205,town15_clear_frame_000247,town10_rain_frame_000010,town10_rain_frame_000037,town10_rain_frame_000064,town10_rain_frame_000094,town10_rain_frame_000121,town10_rain_frame_000154,town10_clear_frame_000010,town12_clear_frame_000034,town12_cloudy_frame_000199"
DISP_IDS=$($PY -c "import json; m=json.load(open('/home/suhyung/carla-work/b-depth1920-dataset/manifest.json')); print(','.join(p['id'] for p in m['pairs'] if p['split']=='disp'))" | cut -d, -f31-80)
stage() { echo "=== $1 $(date '+%F %T %Z') ==="; }
stage "E CONTRASTIVE START"
hostname
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
if pgrep -af "CarlaUnreal|collect.py" >/dev/null; then echo "CARLA/collect running; abort"; exit 1; fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "$USED" -ge 1500 ]; then echo "GPU busy ${USED}MiB; abort"; exit 1; fi
$PY -m py_compile e_depth1920_contrastive_cond.py
sha256sum e_depth1920_contrastive_cond.py
if [ -f "$TRAIN/train_summary.json" ]; then
  stage "TRAIN skip complete"
else
  stage "TRAIN contrastive mask-gated encoder 2424"
  $PY e_depth1920_contrastive_cond.py train --prep "$PREP" --cn-cache "$CACHE" --model "$MODEL" --lora "$B_TRAIN/lora-final" --out "$TRAIN" --steps 2424 --lr-enc 5e-4 --warmup 100 --seed 0 --contrastive-weight 0.5 --contrastive-margin 0.005
fi
cat "$TRAIN/train_summary.json"
eval_arm() {
  local out="$1" ids="$2" scales="$3" seed="$4" extra="${5:-}"
  stage "EVAL $out scales=$scales seed=$seed $extra"
  $PY e_depth1920_contrastive_cond.py eval --dataset "$DS" --prep "$PREP" --cache ~/carla-work/c-cam1920-cache --model "$MODEL" --controlnet "$CN" --lora "$B_TRAIN/lora-final" --train-out "$TRAIN" --out "$out" --pair-ids "$ids" --scale-pairs "$scales" --seed "$seed" --guidance 7 --res 512x288 $extra
}
eval_arm ~/carla-work/e-contrastive-eval15-s0 "$IDS" "0.6:0.3,0.6:0.6,0.6:1.0" 0
eval_arm ~/carla-work/e-contrastive-eval15-s1 "$IDS" "0.6:0.6" 1
eval_arm ~/carla-work/e-contrastive-eval15-shuffle-s0 "$IDS" "0.6:0.6" 0 "--shuffle-cond"
eval_arm ~/carla-work/e-contrastive-eval-disp50-s0 "$DISP_IDS" "0.6:0.6" 0
stage "MEDIA"
$PY e_contrastive_media.py
ffmpeg -y -framerate 10 -i ~/carla-work/e-contrastive-media/frames/f%03d.png -c:v libx264 -pix_fmt yuv420p -r 10 -movflags +faststart ~/carla-work/e-contrastive-media/gt_vs_e_contrastive.mp4
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames -show_entries format=duration -of default=noprint_wrappers=1 ~/carla-work/e-contrastive-media/gt_vs_e_contrastive.mp4
$PY e_contrastive_summary.py
sha256sum e_depth1920_contrastive_cond.py run_e_contrastive.sh e_contrastive_media.py e_contrastive_summary.py ~/carla-work/e-contrastive-media/contact_sheet.jpg ~/carla-work/e-contrastive-media/gt_vs_e_contrastive.mp4 ~/carla-work/e-contrastive-media/summary.json
stage "E CONTRASTIVE DONE"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
