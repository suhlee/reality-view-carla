#!/bin/bash
set -u
cd ~/carla-work
PY=~/carla-work/venv-sdxl/bin/python
MODEL=~/carla-work/sdxl-base-1.0
DS=~/carla-work/b-depth-dataset-depth
echo "=== C-RICH PREP $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
$PY c_rich_prep.py
echo "prep exit=$?"
head -c 800 /mnt/data/c-rich-prep/prep_meta.json; echo
echo "=== C-RICH TRAIN 2424 $(date '+%T') ==="
$PY c_rich.py train --prep /mnt/data/c-rich-prep --cache ~/carla-work/c-depth-cache --model $MODEL --out ~/carla-work/c-rich-train --steps 2424 --lr-lora 2e-4 --lr-enc 5e-4 --warmup 100 --seed 0
echo "train exit=$?"
cat ~/carla-work/c-rich-train/train_summary.json
for CS in 0 0.3 0.6 1.0; do
  echo "=== C-RICH EVAL15 cond=$CS $(date '+%T') ==="
  $PY c_rich.py eval --dataset $DS --prep /mnt/data/c-rich-prep --cache ~/carla-work/c-depth-cache --model $MODEL --train-out ~/carla-work/c-rich-train --out ~/carla-work/c-rich-eval15-cond$CS --n-town15 6 --n-rain 6 --n-train 3 --cond-scale $CS --seed 0
  echo "eval$CS exit=$?"
done
echo "=== C-RICH DISP50 cond=0.6 $(date '+%T') ==="
IDS=$($PY -c "
import json
m=json.load(open('/home/suhyung/carla-work/b-depth-dataset-depth/manifest.json'))
ids=[p['id'] for p in m['pairs'] if p['split']=='disp'][30:80]
print(','.join(ids))")
$PY c_rich.py eval --dataset $DS --prep /mnt/data/c-rich-prep --cache ~/carla-work/c-depth-cache --model $MODEL --train-out ~/carla-work/c-rich-train --out ~/carla-work/c-rich-eval-disp50 --pair-ids "$IDS" --cond-scale 0.6 --seed 0
echo "disp exit=$?"
echo "=== C-RICH MEDIA $(date '+%T') ==="
$PY c_rich_media.py
echo "media exit=$?"
cd ~/carla-work/c-rich-media && ffmpeg -y -v error -framerate 5 -i frames/f%03d.png -c:v libx264 -pix_fmt yuv420p -movflags +faststart gt_vs_c_rich.mp4 && ls -lh contact_sheet.jpg gt_vs_c_rich.mp4 agg.json
echo "=== C-RICH DONE $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2
