#!/bin/bash
ROOT=/mnt/hdd/suhlee/n-lichtfeld-20261228
export LD_LIBRARY_PATH=$ROOT/tools/env/lib
BIN=$ROOT/src/build-linux-release/LichtFeld-Studio
for run in town15_clear town10_rain town10_disp; do
  echo "=== TRAIN G_dw50 $run $(date '+%F %T') ==="
  timeout 7200 $BIN --headless -d $ROOT/data/$run -o $ROOT/out2/G_dw50/train_$run --gut --strategy mrnf --use-depth-loss --depth-loss-mode metric --no-depth-auto-generate --no-normal-auto-generate --no-exposure-correction --no-calibration-correction --mask-mode ignore --bg-mode skysphere --export ply --iter 12000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 50 --max-cap 800000 > $ROOT/logs/n2_G_dw50_$run.log 2>&1
  echo "EXIT $? G_dw50 $run $(date '+%F %T')"
done
ARM=G_dw50 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/render_eval2.py 12000 > $ROOT/logs/n2_eval_G_dw50.log 2>&1
echo "EVALEXIT $? G_dw50"
ARM=G_dw50 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/make_video2.py
echo N2_G_DONE
