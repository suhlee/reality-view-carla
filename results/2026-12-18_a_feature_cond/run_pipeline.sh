#!/bin/bash
# A 특징 지도 조건 실험 전체 파이프라인 (2026-12-18)
# extract(615쌍) -> render -> cache(combos8) -> train(3608스텝, 옛 레시피)
# -> eval 7쌍 + 13쌍 cond0.6
set -u
cd ~/carla-work
PAIRS7="town15_clear_frame_000010,town15_clear_frame_000260,town15_clear_frame_000495,town10_rain_frame_000010,town10_rain_frame_000320,town10_rain_frame_000495,town12_clear_frame_000055"
PAIRS13="town15_clear_frame_000010,town15_clear_frame_000125,town15_clear_frame_000215,town15_clear_frame_000310,town15_clear_frame_000400,town15_clear_frame_000495,town10_rain_frame_000010,town10_rain_frame_000080,town10_rain_frame_000150,town10_rain_frame_000355,town10_rain_frame_000425,town10_rain_frame_000495,town10_clear_frame_000010"
echo "=== PIPELINE START $(date '+%F %T %Z') ==="
uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h / | tail -1

echo "--- extract $(date '+%T') ---"
timeout 7200 ./venv-da3/bin/python a_feature_cond.py extract \
  --dataset ~/carla-work/lora-dataset \
  --data-root ~/carla-work/lora-data \
  --cache ~/carla-work/a-feat-cache-20261218 2>&1 | grep -v "INFO\|WARN\|UserWarning\|OmegaConf\|xformers\|Install mslk\|using MLP\|Loading weights"
echo "extract exit=${PIPESTATUS[0]}"

echo "--- render $(date '+%T') ---"
timeout 1800 ./venv-da3/bin/python a_feature_cond.py render \
  --dataset ~/carla-work/lora-dataset \
  --cache ~/carla-work/a-feat-cache-20261218 \
  --out ~/carla-work/lora-dataset-condfeat
echo "render exit=$?"
ls ~/carla-work/lora-dataset-condfeat/train/condfeat | wc -l
ls ~/carla-work/lora-dataset-condfeat/eval/condfeat | wc -l

echo "--- cache combos8 $(date '+%T') ---"
timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py cache \
  --dataset ~/carla-work/lora-dataset-condfeat \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --out ~/carla-work/lora-cache-condfeat-20261218 \
  --combos 8 --batch 4 --seed 0
echo "cache exit=$?"

echo "--- train $(date '+%T') ---"
timeout 10800 ./venv-sdxl/bin/python sdxl_lora_train.py train \
  --cache ~/carla-work/lora-cache-condfeat-20261218 \
  --model ~/carla-work/sdxl-base-1.0 \
  --out ~/carla-work/lora-train-condfeat-20261218 \
  --rank 16 --alpha 16 --lr 2e-4 --warmup 100 --batch 1 --seed 0
echo "train exit=$?"

echo "--- eval 7pairs cond0.6 $(date '+%T') ---"
timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py eval \
  --dataset ~/carla-work/lora-dataset-condfeat \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --lora ~/carla-work/lora-train-condfeat-20261218/lora-final \
  --out ~/carla-work/condfeat-eval-7-cond0.6 \
  --pair-ids "$PAIRS7" --steps 20 --seed 0 --cond-scale 0.6 --after-only
echo "eval7 exit=$?"

echo "--- eval 13pairs cond0.6 $(date '+%T') ---"
timeout 3600 ./venv-sdxl/bin/python sdxl_lora_train.py eval \
  --dataset ~/carla-work/lora-dataset-condfeat \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --lora ~/carla-work/lora-train-condfeat-20261218/lora-final \
  --out ~/carla-work/condfeat-eval-13-cond0.6 \
  --pair-ids "$PAIRS13" --steps 20 --seed 0 --cond-scale 0.6 --after-only
echo "eval13 exit=$?"

nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / | tail -1
echo "=== PIPELINE DONE $(date '+%F %T %Z') ==="
