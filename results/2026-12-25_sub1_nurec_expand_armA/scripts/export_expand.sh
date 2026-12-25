#!/usr/bin/env bash
set -euo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
mkdir -p $BASE/eval
cd ~/carla-work/instant-nurec
for spec in "expand_phase1 $BASE/runs/phase1-expand100-20261225/checkpoints/last.ckpt" \
            "expand_stage2_100 $BASE/runs/phase2-expand100-20261225/checkpoints/epoch=epoch=00-step=step=100.ckpt" \
            "expand_stage2_200 $BASE/runs/phase2-expand100-20261225/checkpoints/epoch=epoch=01-step=step=200.ckpt" \
            "expand_stage2_300 $BASE/runs/phase2-expand100-20261225/checkpoints/epoch=epoch=02-step=step=300.ckpt" \
            "expand_stage2_400 $BASE/runs/phase2-expand100-20261225/checkpoints/last.ckpt"; do
  set -- $spec
  if [ -f "$BASE/eval/$1.pth" ]; then echo "skip $1"; continue; fi
  .venv/bin/python $BASE/scripts/export_ckpt.py --ckpt "$2" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth \
    --out $BASE/eval/$1.pth
done
echo EXPORT_EXPAND_OK
