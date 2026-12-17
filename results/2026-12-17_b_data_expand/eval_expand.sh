#!/bin/bash
# B안 확대 평가: 대표 7쌍(cond 0.45/0.6/0.8) + 확대 15쌍(구/신 cond0.6)
set -u
cd ~/carla-work
PAIRS7="town15_clear_frame_000010,town15_clear_frame_000260,town15_clear_frame_000495,town10_rain_frame_000010,town10_rain_frame_000320,town10_rain_frame_000495,town12_clear_frame_000055"
NEW=~/carla-work/lora-train-expand-20261217/lora-final
OLD=~/carla-work/lora-train-20261216/lora-final
echo "=== EVAL START $(date '+%F %T %Z') ==="
uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
for cond in 0.6 0.45 0.8; do
  echo "--- new 7pairs cond $cond $(date '+%T') ---"
  timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py eval \
    --dataset ~/carla-work/lora-dataset-expand \
    --model ~/carla-work/sdxl-base-1.0 \
    --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
    --lora $NEW --out ~/carla-work/b-expand-eval-new7-cond$cond \
    --pair-ids "$PAIRS7" --steps 20 --seed 0 --cond-scale $cond --after-only
  echo "exit=$?"
done
echo "--- old expanded15 cond0.6 $(date '+%T') ---"
timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py eval \
  --dataset ~/carla-work/lora-dataset-expand \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --lora $OLD --out ~/carla-work/b-expand-eval-old15-cond0.6 \
  --n-town15 6 --n-rain 6 --n-train 3 --steps 20 --seed 0 --cond-scale 0.6 --after-only
echo "exit=$?"
echo "--- new expanded15 cond0.6 $(date '+%T') ---"
timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py eval \
  --dataset ~/carla-work/lora-dataset-expand \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --lora $NEW --out ~/carla-work/b-expand-eval-new15-cond0.6 \
  --n-town15 6 --n-rain 6 --n-train 3 --steps 20 --seed 0 --cond-scale 0.6 --after-only
echo "exit=$?"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h ~ | tail -1
echo "=== EVAL DONE $(date '+%F %T %Z') ==="
