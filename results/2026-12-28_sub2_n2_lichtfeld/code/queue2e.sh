#!/bin/bash
ROOT=/mnt/hdd/suhlee/n-lichtfeld-20261228
export LD_LIBRARY_PATH=$ROOT/tools/env/lib
BIN=$ROOT/src/build-linux-release/LichtFeld-Studio
for run in town10_clear town12_clear town12_cloudy town10_cloudy town10_rain_tr town10_sunset town12_rain_tr town12_sunset; do
  echo "=== TRAIN H_dw100 $run $(date '+%F %T') ==="
  timeout 7200 $BIN --headless -d $ROOT/data/$run -o $ROOT/out2/H_dw100/train_$run --gut --strategy mrnf --use-depth-loss --depth-loss-mode metric --no-depth-auto-generate --no-normal-auto-generate --no-exposure-correction --no-calibration-correction --mask-mode ignore --bg-mode skysphere --export ply --iter 12000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 100 --max-cap 800000 > $ROOT/logs/n2_H_dw100_$run.log 2>&1
  echo "EXIT $? H_dw100 $run $(date '+%F %T')"
done
ARM=H_dw100 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/render_eval2.py 12000 > $ROOT/logs/n2_eval_H_dw100_full.log 2>&1
echo "EVALEXIT $? H_dw100 full"; tail -45 $ROOT/logs/n2_eval_H_dw100_full.log
ARM=H_dw100 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/make_video2.py
echo N2_H_FULL_DONE
