#!/bin/bash
# B안 rank/학습률 스윕 (2026-12-18, Lee 결정 순서 3번)
# 기준선: rank16 alpha16 lr2e-4, 451쌍 combos8=3608스텝, SSIM 7쌍 0.416 / 15쌍 0.423
# 스윕(변수 하나씩): r32/lr2e-4, r16/lr1e-4, r16/lr4e-4
# canny 캐시는 삭제돼 있어 combos8 seed0으로 재생성 후 3조합 공유
set -u
cd ~/carla-work
PAIRS7="town15_clear_frame_000010,town15_clear_frame_000260,town15_clear_frame_000495,town10_rain_frame_000010,town10_rain_frame_000320,town10_rain_frame_000495,town12_clear_frame_000055"
echo "=== PIPELINE START $(date '+%F %T %Z') ==="
uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h / | tail -1

echo "--- cache canny combos8 $(date '+%T') ---"
timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py cache \
  --dataset ~/carla-work/lora-dataset \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --out ~/carla-work/lora-cache-ranklr-20261218 \
  --combos 8 --batch 4 --seed 0
echo "cache exit=$?"
df -h / | tail -1

run_combo() {
  name=$1; rank=$2; lr=$3
  echo "--- train $name rank$rank lr$lr $(date '+%T') ---"
  timeout 10800 ./venv-sdxl/bin/python sdxl_lora_train.py train \
    --cache ~/carla-work/lora-cache-ranklr-20261218 \
    --model ~/carla-work/sdxl-base-1.0 \
    --out ~/carla-work/lora-train-ranklr-$name \
    --rank $rank --alpha $rank --lr $lr --warmup 100 --batch 1 --seed 0
  echo "train $name exit=$?"
  echo "--- eval7 $name $(date '+%T') ---"
  timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py eval \
    --dataset ~/carla-work/lora-dataset-expand \
    --model ~/carla-work/sdxl-base-1.0 \
    --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
    --lora ~/carla-work/lora-train-ranklr-$name/lora-final \
    --out ~/carla-work/ranklr-eval-$name-7-cond0.6 \
    --pair-ids "$PAIRS7" --steps 20 --seed 0 --cond-scale 0.6 --after-only --rank $rank --alpha $rank
  echo "eval7 $name exit=$?"
  echo "--- eval15 $name $(date '+%T') ---"
  timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py eval \
    --dataset ~/carla-work/lora-dataset-expand \
    --model ~/carla-work/sdxl-base-1.0 \
    --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
    --lora ~/carla-work/lora-train-ranklr-$name/lora-final \
    --out ~/carla-work/ranklr-eval-$name-15-cond0.6 \
    --n-town15 6 --n-rain 6 --n-train 3 --steps 20 --seed 0 --cond-scale 0.6 --after-only --rank $rank --alpha $rank
  echo "eval15 $name exit=$?"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
}

run_combo r32lr2e4 32 2e-4
run_combo r16lr1e4 16 1e-4
run_combo r16lr4e4 16 4e-4

nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / | tail -1
echo "=== PIPELINE DONE $(date '+%F %T %Z') ==="
