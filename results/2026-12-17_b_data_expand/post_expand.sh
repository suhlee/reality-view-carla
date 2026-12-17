#!/bin/bash
# B안 데이터 확대 후처리: 데이터셋 빌드 -> 캐시(combos=3) -> 학습 -> 평가.
set -u
cd ~/carla-work
echo "=== POST START $(date '+%F %T %Z') ==="
uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h ~ | tail -1
echo "--- dataset build ---"
timeout 3600 ./venv-sdxl/bin/python lora_dataset.py --runs b-expand-runs.json \
  --out ~/carla-work/lora-dataset-expand --rig rig.yaml \
  --stride 5 --min-dist 1.0 --min-yaw-deg 10 --workers 8
echo "dataset exit=$?"
cat ~/carla-work/lora-dataset-expand/summary.json
du -sh ~/carla-work/lora-dataset-expand
echo "dataset png: $(find ~/carla-work/lora-dataset-expand -name '*.png' | wc -l)"
df -h ~ | tail -1
# 쌍 생성 검증 후 신규 원본 삭제(공간 계획). 기존 lora-data는 보존.
python3 - <<'PY'
import json, os, sys
s=json.load(open(os.path.expanduser("~/carla-work/lora-dataset-expand/summary.json")))
print("pairs", s["pairs_total"], "train", s["pairs_train"], "eval", s["pairs_eval"])
sys.exit(0 if s["pairs_train"]>=1800 and s["pairs_eval"]==164 else 2)
PY
if [ $? -eq 0 ]; then
  echo "--- delete new raw b-expand-data (pairs verified) ---"
  rm -rf ~/carla-work/b-expand-data
  df -h ~ | tail -1
else
  echo "PAIR COUNT CHECK FAILED - raw preserved, abort before cache"
  exit 2
fi
echo "--- cache combos=3 ---"
timeout 7200 ./venv-sdxl/bin/python sdxl_lora_train.py cache \
  --dataset ~/carla-work/lora-dataset-expand \
  --model ~/carla-work/sdxl-base-1.0 \
  --controlnet ~/carla-work/controlnet-canny-sdxl-1.0 \
  --out ~/carla-work/lora-cache-expand-20261217 --combos 3 --batch 4 --seed 0
echo "cache exit=$?"
du -sh ~/carla-work/lora-cache-expand-20261217; df -h ~ | tail -1
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "--- train ---"
timeout 21600 ./venv-sdxl/bin/python sdxl_lora_train.py train \
  --cache ~/carla-work/lora-cache-expand-20261217 \
  --model ~/carla-work/sdxl-base-1.0 \
  --out ~/carla-work/lora-train-expand-20261217 \
  --rank 16 --alpha 16 --lr 2e-4 --warmup 100 --batch 1 --seed 0 \
  --save-every 1800
echo "train exit=$?"
cat ~/carla-work/lora-train-expand-20261217/train_summary.json 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h ~ | tail -1
echo "=== POST TRAIN DONE $(date '+%F %T %Z') ==="
