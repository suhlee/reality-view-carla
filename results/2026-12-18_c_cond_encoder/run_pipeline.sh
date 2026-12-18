#!/bin/bash
# C안 조건 인코더 실험 (2026-12-18, Lee 결정)
# prep(특징 BEV memmap) -> cache(텍스트+latent) -> train(3608스텝)
# -> eval 7쌍 cond0.6/1.0 -> eval 공통13쌍 cond1.0
set -u
cd ~/carla-work
PAIRS7="town15_clear_frame_000010,town15_clear_frame_000260,town15_clear_frame_000495,town10_rain_frame_000010,town10_rain_frame_000320,town10_rain_frame_000495,town12_clear_frame_000055"
PAIRS13="town15_clear_frame_000010,town15_clear_frame_000125,town15_clear_frame_000215,town15_clear_frame_000310,town15_clear_frame_000400,town15_clear_frame_000495,town10_rain_frame_000010,town10_rain_frame_000080,town10_rain_frame_000150,town10_rain_frame_000355,town10_rain_frame_000425,town10_rain_frame_000495,town10_clear_frame_000010"
echo "=== PIPELINE START $(date '+%F %T %Z') ==="
uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h / | tail -1

echo "--- prep $(date '+%T') ---"
timeout 1800 ./venv-da3/bin/python c_cond_encoder.py prep \
  --dataset ~/carla-work/lora-dataset \
  --feat-cache ~/carla-work/a-feat-cache-20261218 \
  --out ~/carla-work/c-cond-prep-20261218
echo "prep exit=$?"
du -sh ~/carla-work/c-cond-prep-20261218

echo "--- cache $(date '+%T') ---"
timeout 1800 ./venv-sdxl/bin/python c_cond_encoder.py cache \
  --dataset ~/carla-work/lora-dataset \
  --model ~/carla-work/sdxl-base-1.0 \
  --out ~/carla-work/c-cond-cache-20261218
echo "cache exit=$?"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

echo "--- train $(date '+%T') ---"
timeout 10800 ./venv-sdxl/bin/python c_cond_encoder.py train \
  --prep ~/carla-work/c-cond-prep-20261218 \
  --cache ~/carla-work/c-cond-cache-20261218 \
  --model ~/carla-work/sdxl-base-1.0 \
  --out ~/carla-work/c-cond-train-20261218 \
  --steps 3608 --lr-lora 2e-4 --lr-enc 5e-4 --warmup 100 --seed 0
echo "train exit=$?"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

for cs in 0.6 1.0; do
  echo "--- eval7 cond$cs $(date '+%T') ---"
  timeout 3600 ./venv-sdxl/bin/python c_cond_encoder.py eval \
    --dataset ~/carla-work/lora-dataset \
    --prep ~/carla-work/c-cond-prep-20261218 \
    --cache ~/carla-work/c-cond-cache-20261218 \
    --model ~/carla-work/sdxl-base-1.0 \
    --train-out ~/carla-work/c-cond-train-20261218 \
    --out ~/carla-work/c-cond-eval-7-cond$cs \
    --pair-ids "$PAIRS7" --steps 20 --seed 0 --cond-scale $cs
  echo "eval7 cond$cs exit=$?"
done

echo "--- eval13 cond1.0 $(date '+%T') ---"
timeout 3600 ./venv-sdxl/bin/python c_cond_encoder.py eval \
  --dataset ~/carla-work/lora-dataset \
  --prep ~/carla-work/c-cond-prep-20261218 \
  --cache ~/carla-work/c-cond-cache-20261218 \
  --model ~/carla-work/sdxl-base-1.0 \
  --train-out ~/carla-work/c-cond-train-20261218 \
  --out ~/carla-work/c-cond-eval-13-cond1.0 \
  --pair-ids "$PAIRS13" --steps 20 --seed 0 --cond-scale 1.0
echo "eval13 exit=$?"

nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / | tail -1
echo "=== PIPELINE DONE $(date '+%F %T %Z') ==="
