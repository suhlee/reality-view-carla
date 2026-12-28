#!/bin/bash
# N안 깊이1920 팔 I_d1920: H_dw100과 동일 설정, 데이터셋만 data_d1920.
ROOT=/mnt/hdd/suhlee/n-lichtfeld-20261228
export LD_LIBRARY_PATH=$ROOT/tools/env/lib
BIN=$ROOT/src/build-linux-release/LichtFeld-Studio
echo "=== I_d1920 START $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
for run in town15_clear town10_rain town10_disp town10_clear town12_clear town12_cloudy town10_cloudy town10_rain_tr town10_sunset town12_rain_tr town12_sunset; do
  if [ -f $ROOT/out2/I_d1920/train_$run/splat_12000.ply ]; then echo "SKIP $run"; continue; fi
  echo "=== TRAIN I_d1920 $run $(date '+%F %T') ==="
  timeout 7200 $BIN --headless -d $ROOT/data_d1920/$run -o $ROOT/out2/I_d1920/train_$run --gut --strategy mrnf --use-depth-loss --depth-loss-mode metric --no-depth-auto-generate --no-normal-auto-generate --no-exposure-correction --no-calibration-correction --mask-mode ignore --bg-mode skysphere --export ply --iter 12000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 100 --max-cap 800000 > $ROOT/logs/n2_I_d1920_$run.log 2>&1
  echo "EXIT $? I_d1920 $run $(date '+%F %T')"
done
ARM=I_d1920 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/render_eval2.py 12000 > $ROOT/logs/n2_eval_I_d1920_full.log 2>&1
echo "EVALEXIT $? I_d1920 full"; tail -45 $ROOT/logs/n2_eval_I_d1920_full.log
ARM=I_d1920 ~/carla-work/venv-sdxl/bin/python $ROOT/code2/make_video2.py
echo N_I_D1920_DONE
