#!/bin/bash
ROOT=/mnt/hdd/suhlee/n-lichtfeld-20261228
export LD_LIBRARY_PATH=$ROOT/tools/env/lib
BIN=$ROOT/src/build-linux-release/LichtFeld-Studio
for run in town15_clear town10_rain town10_disp; do
  echo "=== TRAIN H_dw100 $run $(date '+%F %T') ==="
  timeout 7200 $BIN --headless -d $ROOT/data/$run -o $ROOT/out2/H_dw100/train_$run --gut --strategy mrnf --use-depth-loss --depth-loss-mode metric --no-depth-auto-generate --no-normal-auto-generate --no-exposure-correction --no-calibration-correction --mask-mode ignore --bg-mode skysphere --export ply --iter 12000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 100 --max-cap 800000 > $ROOT/logs/n2_H_dw100_$run.log 2>&1
  echo "EXIT $? H_dw100 $run $(date '+%F %T')"
done
ARM=H_dw100 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/render_eval2.py 12000 > $ROOT/logs/n2_eval_H_dw100.log 2>&1
echo "EVALEXIT $? H_dw100"
ARM=H_dw100 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/make_video2.py
echo N2_H_DONE
