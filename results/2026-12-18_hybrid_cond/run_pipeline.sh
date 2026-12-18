#!/bin/bash
# 하이브리드 실험 (2026-12-18, Lee 결정)
# train(3608스텝, ControlNet 잔차 캐시 재사용 + 인코더 잔차 합산)
# -> eval 7쌍 cn0.6 x enc0.2/0.6/1.0 스윕
set -u
cd ~/carla-work
PAIRS7="town15_clear_frame_000010,town15_clear_frame_000260,town15_clear_frame_000495,town10_rain_frame_000010,town10_rain_frame_000320,town10_rain_frame_000495,town12_clear_frame_000055"
echo "=== PIPELINE START $(date '+%F %T %Z') ==="
uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h / | tail -1

echo "--- train $(date '+%T') ---"
timeout 10800 ./venv-sdxl/bin/python hybrid_cond.py train \
  --prep ~/carla-work/c-cond-prep-20261218 \
  --cn-cache ~/carla-work/lora-cache-ranklr-20261218 \
  --model ~/carla-work/sdxl-base-1.0 \
  --out ~/carla-work/hybrid-train-20261218 \
  --steps 3608 --lr-lora 2e-4 --lr-enc 5e-4 \
  --cn-scale 1.0 --enc-scale 1.0 --warmup 100 --seed 0
echo "train exit=$?"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

echo "--- eval7 sweep $(date '+%T') ---"
timeout 7200 ./venv-sdxl/bin/python hybrid_cond.py eval \
  --dataset ~/carla-work/lora-dataset \
  --prep ~/carla-work/c-cond-prep-20261218 \
  --cache ~/carla-work/c-cond-cache-20261218 \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --train-out ~/carla-work/hybrid-train-20261218 \
  --out ~/carla-work/hybrid-eval-7 \
  --pair-ids "$PAIRS7" --steps 20 --seed 0 \
  --scale-pairs "0.6:0.2,0.6:0.6,0.6:1.0"
echo "eval7 exit=$?"

nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / | tail -1
echo "=== PIPELINE DONE $(date '+%F %T %Z') ==="
