#!/bin/bash
# (깊이센서) 메인 B안 윤곽+색 조건 실험.
# Lee 지시 2026-12-27: "윤곽에 색 넣어보자".
# 큐 순서: B안 Union 재실행 -> C안 보강(확장+사전학습) -> 이 실험.
# 앞 작업 프로세스가 사라지고 GPU가 빌 때까지 대기한다(최대 8시간).
# 단일 변수: 조건만 깊이 BEV 윤곽(canny) -> 깊이 BEV 색(median5+4단계
# 양자화)+흰 윤곽 오버레이로 교체. 나머지 깊이 B안 레시피 동일:
# train 303쌍, combos4 x 2epoch = 2,424스텝, LoRA rank16 lr2e-4
# warmup100 seed0, 평가 대표15 cond0.6(주 판정) + cond0.3(보조,
# 조건x강도 상호작용 확인) + 표시50 cond0.6, seed0 20스텝.
# 원래(어안만) 색 조건은 0.377 vs 윤곽 0.416으로 실패했으나
# (results/2026-12-17_b_content_cond), 깊이 조건 재실험 원칙대로
# 깊이 투영 BEV 색으로 다시 판정한다. 시맨틱 GT 입력 없음,
# 에고 Model3는 기존 데이터셋 그대로.
set -u
cd ~/carla-work
PY=~/carla-work/venv-sdxl/bin/python
MODEL=~/carla-work/sdxl-base-1.0
CN=~/carla-work/controlnet-canny-sdxl-1.0
DS=~/carla-work/b-depth-dataset-depth
CDS=~/carla-work/b-depth-dataset-condcolor
CACHE=/mnt/data/b-color-cache
echo "=== B-COLOR QUEUE $(date '+%F %T %Z') pid=$$ ==="
echo "order: after B Union + C expand/pretrain; then B color+outline"
WAITED=0
while [ $WAITED -lt 28800 ]; do
  BUSY=$(pgrep -af 'b_pin_components.py|c-expand-pretrain-pipeline.sh|c_expand_pretrain.py|c_direct_cond.py|c_rich.py|CarlaUnreal|collect.py' | grep -v $$ | wc -l)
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

echo "=== CONDCOLOR DATASET $(date '+%T') ==="
$PY sdxl_lora_train.py condcolor --dataset $DS --out $CDS \
  --median-ksize 5 --levels 4
echo "condcolor exit=$?"; du -sh $CDS

echo "=== CACHE combos4 $(date '+%T') ==="
$PY sdxl_lora_train.py cache --dataset $CDS --model $MODEL \
  --controlnet $CN --out $CACHE --combos 4 --seed 0
echo "cache exit=$?"; du -sh $CACHE

echo "=== TRAIN 2424 (combos4 x 2epoch) $(date '+%T') ==="
$PY sdxl_lora_train.py train --cache $CACHE --model $MODEL \
  --out ~/carla-work/b-color-train --rank 16 --alpha 16 \
  --lr 2e-4 --epochs 2 --warmup 100 --seed 0
echo "train exit=$?"; cat ~/carla-work/b-color-train/train_summary.json

for CS in 0.6 0.3; do
  echo "=== EVAL15 cond=$CS $(date '+%T') ==="
  $PY sdxl_lora_train.py eval --dataset $CDS --model $MODEL \
    --controlnet $CN --lora ~/carla-work/b-color-train/lora-final \
    --out ~/carla-work/b-color-eval15-cond$CS \
    --pair-ids "$IDS15" --cond-scale $CS --seed 0 --after-only
  echo "eval15 cond$CS exit=$?"
done

echo "=== DISP50 cond=0.6 $(date '+%T') ==="
$PY sdxl_lora_train.py eval --dataset $CDS --model $MODEL \
  --controlnet $CN --lora ~/carla-work/b-color-train/lora-final \
  --out ~/carla-work/b-color-eval-disp50 \
  --pair-ids "$DISPIDS" --cond-scale 0.6 --seed 0 --after-only
echo "disp50 exit=$?"

echo "=== MEDIA $(date '+%T') ==="
$PY b_color_media.py; echo "media exit=$?"
cd ~/carla-work/b-color-media
ffmpeg -y -v error -framerate 5 -i frames/f%03d.png -c:v libx264 \
  -pix_fmt yuv420p -movflags +faststart gt_vs_b_color.mp4
ls -lh contact_sheet.jpg gt_vs_b_color.mp4 agg.json
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,nb_frames -of csv \
  gt_vs_b_color.mp4
echo "=== B-COLOR DONE $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2
