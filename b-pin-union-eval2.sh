#!/bin/bash
set -u
cd ~/carla-work
PY=~/carla-work/venv-sdxl/bin/python
MODEL=~/carla-work/sdxl-base-1.0
COMP=/mnt/data/models/controlnet-union-sdxl-1.0
DS=~/carla-work/b-pin-dataset
echo "=== UNION EVAL2 QUEUE $(date '+%F %T %Z') pid=$$ ==="
# Wait for current main GPU work (B color pipeline etc.) to finish.
# Do not kill or preempt anything.
for i in $(seq 1 180); do
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  BUSY=$(pgrep -af "sdxl_lora_train.py (train|eval)|b_pin_components.py (cache|train|eval)|b-color-pipeline.sh|c-expand-pretrain-pipeline.sh" | grep -v "b-pin-union-eval2" | wc -l)
  echo "wait $i $(date +%T) mem=${MEM}MiB busy=${BUSY}"
  if [ "$MEM" -lt 1500 ] && [ "$BUSY" -eq 0 ]; then break; fi
  sleep 60
done
echo "=== UNION EVAL15 $(date +%T) ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
$PY b_pin_components.py eval --kind union --dataset $DS --model $MODEL --component $COMP --lora ~/carla-work/b-pin-train-union/lora-final --out ~/carla-work/b-pin-eval-union --cond-scale 0.6 --seed 0
echo "eval_exit=$?"
IDS=$($PY -c "
import json
m=json.load(open('/home/suhyung/carla-work/b-pin-dataset/manifest.json'))
ids=[p['id'] for p in m['pairs'] if p['split']=='disp'][30:80]
print(','.join(ids))")
echo "disp ids: $(echo $IDS | tr ',' '\n' | wc -l)"
echo "=== UNION DISP50 $(date +%T) ==="
$PY b_pin_components.py eval --kind union --dataset $DS --model $MODEL --component $COMP --lora ~/carla-work/b-pin-train-union/lora-final --out ~/carla-work/b-pin-eval-union-disp50 --pair-ids "$IDS" --cond-scale 0.6 --seed 0
echo "disp_exit=$?"
echo "=== UNION MEDIA $(date +%T) ==="
$PY b_pin_union_media.py
echo "media_exit=$?"
ls -lh ~/carla-work/b-pin-media/contact_sheet_union.jpg ~/carla-work/b-pin-media/gt_vs_bpin_union.mp4 ~/carla-work/b-pin-media/union_summary.json
cat ~/carla-work/b-pin-media/union_summary.json
echo "=== UNION EVAL2 DONE $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
