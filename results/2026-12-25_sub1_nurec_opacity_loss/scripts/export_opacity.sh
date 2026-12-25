#!/usr/bin/env bash
set -euo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
mkdir -p $BASE/eval
cd ~/carla-work/instant-nurec
for arm in bg05 bg025; do
 for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$BASE/runs/phase2-expand100-${arm}-20261225/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$BASE/runs/phase2-expand100-${arm}-20261225/checkpoints/last.ckpt"
  out="$BASE/eval/expand_${arm}_${step}.pth"
  if [ -f "$out" ]; then echo "skip $out"; continue; fi
  .venv/bin/python $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
 done
done
echo EXPORT_OPACITY_OK
# bg20 collapsed at step~25 (train/background=1.0, alpha=0); export 100step only as collapse evidence
if [ ! -f "$BASE/eval/expand_bg20_100.pth" ]; then
  .venv/bin/python $BASE/scripts/export_ckpt.py --ckpt "$BASE/runs/phase2-expand100-bg20-20261225/checkpoints/epoch=epoch=00-step=step=100.ckpt" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$BASE/eval/expand_bg20_100.pth"
fi
