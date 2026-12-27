#!/bin/bash
# (깊이센서) 메인 B안 깊이 윤곽/의미 윤곽 조건 실험. 사용: b-outline-pipeline.sh depth|semantic
# Lee 지시 2026-12-27 메인 큐: B 색 평가 -> 유니온 평가 -> 깊이 윤곽 -> 의미 윤곽 -> C 핀홀.
# 단일 변수: 조건만 깊이 BEV canny 윤곽 -> 깊이/의미 윤곽으로 교체.
# 나머지 깊이 B안 레시피 동일: train 303쌍, combos4x2epoch=2,424스텝,
# LoRA rank16 lr2e-4 warmup100 seed0, 동결 ControlNet canny,
# 시맨틱 GT 없음(의미 윤곽은 DINO kmeans8 의사라벨 경계), 에고 Model3 기존 데이터.
# 평가 대표15 cond0.6(주 판정, 게이트 윤곽 B안 0.4283+0.01=0.4383, 엣지 유지>=80%)
# + cond0.3(보조) + 표시50 cond0.6, seed0.
set -u
ARM=$1
cd ~/carla-work
PY=~/carla-work/venv-sdxl/bin/python
MODEL=~/carla-work/sdxl-base-1.0
CN=~/carla-work/controlnet-canny-sdxl-1.0
DS=~/carla-work/b-depth-dataset-depth
CDS=~/carla-work/b-depth-dataset-cond$ARM
CACHE=/mnt/data/b-$ARM-outline-cache
echo "=== B-$ARM-OUTLINE QUEUE $(date '+%F %T %Z') pid=$$ ==="
WAITED=0
while [ $WAITED -lt 28800 ]; do
  BUSY=$(pgrep -af 'b_pin_components.py|b-color-pipeline.sh|sdxl_lora_train.py (train|eval|cache)' | grep -v $$ | wc -l)
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$BUSY" -eq 0 ] && [ "$MEM" -lt 2000 ]; then break; fi
  echo "wait busy=$BUSY gpu_mem=${MEM}MiB $(date '+%T')"
  sleep 60; WAITED=$((WAITED+60))
done
if [ $WAITED -ge 28800 ]; then echo "WAIT TIMEOUT, abort"; exit 1; fi
echo "=== GPU FREE $(date '+%F %T %Z') waited=${WAITED}s ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2

IDS15=$($PY -c "
import json
m=json.load(open('/home/suhyung/carla-work/b-depth-eval-depth/metrics.json'))
print(','.join(p['id'] for p in m['pairs']))")
DISPIDS=$($PY -c "
import json
m=json.load(open('/home/suhyung/carla-work/b-depth-eval-depth-disp50/metrics.json'))
print(','.join(p['id'] for p in m['pairs']))")
echo "eval15 ids: $IDS15"
echo "disp50 n: $(echo $DISPIDS | tr ',' '\n' | wc -l)"

echo "=== COND DATASET $ARM $(date '+%T') ==="
$PY b_outline_cond.py --arm $ARM --dataset $DS --out $CDS
echo "cond exit=$?"; du -sh $CDS

echo "=== CACHE combos4 $(date '+%T') ==="
$PY sdxl_lora_train.py cache --dataset $CDS --model $MODEL \
  --controlnet $CN --out $CACHE --combos 4 --seed 0
echo "cache exit=$?"; du -sh $CACHE

echo "=== TRAIN 2424 (combos4 x 2epoch) $(date '+%T') ==="
$PY sdxl_lora_train.py train --cache $CACHE --model $MODEL \
  --out ~/carla-work/b-$ARM-outline-train --rank 16 --alpha 16 \
  --lr 2e-4 --epochs 2 --warmup 100 --seed 0
echo "train exit=$?"; cat ~/carla-work/b-$ARM-outline-train/train_summary.json

for CS in 0.6 0.3; do
  echo "=== EVAL15 cond=$CS $(date '+%T') ==="
  $PY sdxl_lora_train.py eval --dataset $CDS --model $MODEL \
    --controlnet $CN --lora ~/carla-work/b-$ARM-outline-train/lora-final \
    --out ~/carla-work/b-$ARM-outline-eval15-cond$CS \
    --pair-ids "$IDS15" --cond-scale $CS --seed 0 --after-only
  echo "eval15 cond$CS exit=$?"
done

echo "=== DISP50 cond=0.6 $(date '+%T') ==="
$PY sdxl_lora_train.py eval --dataset $CDS --model $MODEL \
  --controlnet $CN --lora ~/carla-work/b-$ARM-outline-train/lora-final \
  --out ~/carla-work/b-$ARM-outline-eval-disp50 \
  --pair-ids "$DISPIDS" --cond-scale 0.6 --seed 0 --after-only
echo "disp50 exit=$?"

echo "=== MEDIA $(date '+%T') ==="
$PY b_outline_media.py $ARM; echo "media exit=$?"
cd ~/carla-work/b-$ARM-outline-media
ffmpeg -y -v error -framerate 5 -i frames/f%03d.png -c:v libx264 \
  -pix_fmt yuv420p -movflags +faststart gt_vs_b_${ARM}_outline.mp4
ls -lh contact_sheet.jpg gt_vs_b_${ARM}_outline.mp4 agg.json
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,nb_frames -of csv \
  gt_vs_b_${ARM}_outline.mp4
echo "=== B-$ARM-OUTLINE DONE $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2
