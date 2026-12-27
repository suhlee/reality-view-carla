#!/bin/bash
# (깊이센서) 메인 C안 데이터 확장 + 인코더 사전학습 파이프라인.
# B안 Union(및 그 뒤에 먼저 잡힌 GPU 작업)이 끝날 때까지 기다린 뒤
# P팔(사전학습만 303쌍) -> E+P팔(확장 682쌍+사전학습) 순으로 실행.
# 각 팔 본학습 2,424스텝 동일 예산, 대표15 cond0/0.6 + 표시50.
set -u
cd ~/carla-work
PY=~/carla-work/venv-sdxl/bin/python
MODEL=~/carla-work/sdxl-base-1.0
DS=~/carla-work/b-depth-dataset-depth
EDS=~/carla-work/c-expand-dataset
echo "=== C-EXPAND-PRETRAIN QUEUE $(date '+%F %T %Z') pid=$$ ==="
# GPU 작업이 빌 때까지 대기 (최대 4시간). 자기 자신은 제외.
WAITED=0
while [ $WAITED -lt 14400 ]; do
  BUSY=$(pgrep -af 'b_pin_components.py|c_direct_cond.py|c_rich.py|c_depth_cond.py|c_antimem.py|b_pin|CarlaUnreal|collect.py' | grep -v $$ | wc -l)
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$BUSY" -eq 0 ] && [ "$MEM" -lt 2000 ]; then break; fi
  echo "wait busy=$BUSY gpu_mem=${MEM}MiB $(date '+%T')"
  sleep 60; WAITED=$((WAITED+60))
done
echo "=== GPU FREE $(date '+%F %T %Z') waited=${WAITED}s ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

IDS15=$($PY -c "
import json
m=json.load(open('/home/suhyung/carla-work/c-direct-eval15-cond0.6/metrics.json'))
print(','.join(p['id'] for p in m['pairs']))")
DISPIDS=$($PY -c "
import json
m=json.load(open('/home/suhyung/carla-work/b-depth-dataset-depth/manifest.json'))
print(','.join([p['id'] for p in m['pairs'] if p['split']=='disp'][30:80]))")
echo "eval15 ids: $IDS15"

run_eval() { # dataset prep cache trainout prefix
  for CS in 0 0.6; do
    echo "=== EVAL15 $5 cond=$CS $(date '+%T') ==="
    $PY c_direct_cond.py eval --dataset "$1" --prep "$2" --cache "$3" \
      --model $MODEL --train-out "$4" --out ~/carla-work/$5-eval15-cond$CS \
      --pair-ids "$IDS15" --cond-scale $CS --seed 0
    echo "eval15 $5 cond$CS exit=$?"
  done
  echo "=== DISP50 $5 $(date '+%T') ==="
  $PY c_direct_cond.py eval --dataset "$1" --prep "$2" --cache "$3" \
    --model $MODEL --train-out "$4" --out ~/carla-work/$5-eval-disp50 \
    --pair-ids "$DISPIDS" --cond-scale 0.6 --seed 0
  echo "disp50 $5 exit=$?"
}

echo "=== P PRETRAIN (303) $(date '+%T') ==="
$PY c_expand_pretrain.py pretrain --prep /mnt/data/c-direct-prep \
  --cache ~/carla-work/c-depth-cache --out ~/carla-work/c-pretrain-init \
  --steps 2300 --batch 8 --lr 1e-3 --seed 0
echo "p pretrain exit=$?"; cat ~/carla-work/c-pretrain-init/pretrain_summary.json

echo "=== P TRAIN 2424 $(date '+%T') ==="
$PY c_expand_pretrain.py train --prep /mnt/data/c-direct-prep \
  --cache ~/carla-work/c-depth-cache --model $MODEL \
  --out ~/carla-work/c-pretrain-train \
  --init-encoder ~/carla-work/c-pretrain-init/cond_encoder_pretrained.pt \
  --steps 2424 --lr-lora 2e-4 --lr-enc 5e-4 --warmup 100 --seed 0
echo "p train exit=$?"; cat ~/carla-work/c-pretrain-train/train_summary.json
run_eval $DS /mnt/data/c-direct-prep ~/carla-work/c-depth-cache \
  ~/carla-work/c-pretrain-train c-pretrain

echo "=== E PREP (909쌍) $(date '+%T') ==="
$PY c_expand_pretrain.py prep --dataset $EDS \
  --data-root ~/carla-work/b-depth-data --out /mnt/data/c-expand-prep
echo "e prep exit=$?"; du -sh /mnt/data/c-expand-prep
echo "=== E CACHE $(date '+%T') ==="
$PY c_depth_cond.py cache --dataset $EDS --model $MODEL \
  --out ~/carla-work/c-expand-cache
echo "e cache exit=$?"

echo "=== E+P PRETRAIN (682) $(date '+%T') ==="
$PY c_expand_pretrain.py pretrain --prep /mnt/data/c-expand-prep \
  --cache ~/carla-work/c-expand-cache --out ~/carla-work/c-expand-pretrain-init \
  --steps 2300 --batch 8 --lr 1e-3 --seed 0
echo "ep pretrain exit=$?"; cat ~/carla-work/c-expand-pretrain-init/pretrain_summary.json

echo "=== E+P TRAIN 2424 $(date '+%T') ==="
$PY c_expand_pretrain.py train --prep /mnt/data/c-expand-prep \
  --cache ~/carla-work/c-expand-cache --model $MODEL \
  --out ~/carla-work/c-expand-pretrain-train \
  --init-encoder ~/carla-work/c-expand-pretrain-init/cond_encoder_pretrained.pt \
  --steps 2424 --lr-lora 2e-4 --lr-enc 5e-4 --warmup 100 --seed 0
echo "ep train exit=$?"; cat ~/carla-work/c-expand-pretrain-train/train_summary.json
run_eval $EDS /mnt/data/c-expand-prep ~/carla-work/c-expand-cache \
  ~/carla-work/c-expand-pretrain-train c-expand-pretrain

echo "=== MEDIA $(date '+%T') ==="
$PY c_expand_pretrain.py media; echo "media exit=$?"
cd ~/carla-work/c-expand-pretrain-media
ffmpeg -y -v error -framerate 5 -i frames_p/f%03d.png -c:v libx264 \
  -pix_fmt yuv420p -movflags +faststart gt_vs_c_pretrain.mp4
ffmpeg -y -v error -framerate 5 -i frames_ep/f%03d.png -c:v libx264 \
  -pix_fmt yuv420p -movflags +faststart gt_vs_c_expand_pretrain.mp4
ls -lh contact_sheet.jpg gt_vs_c_pretrain.mp4 gt_vs_c_expand_pretrain.mp4 agg.json
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of csv gt_vs_c_expand_pretrain.mp4
echo "=== C-EXPAND-PRETRAIN DONE $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2
