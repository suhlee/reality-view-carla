#!/bin/bash
ROOT=/mnt/hdd/suhlee/n-lichtfeld-20261228
export LD_LIBRARY_PATH=$ROOT/tools/env/lib
BIN=$ROOT/src/build-linux-release/LichtFeld-Studio
RUNS="town15_clear town10_rain town10_clear town12_clear town12_cloudy town10_disp"
train(){ # arm datadir extra...
  arm=$1; datadir=$2; shift 2
  for run in $RUNS; do
    if ls $ROOT/out2/$arm/train_$run/splat_*.ply >/dev/null 2>&1; then echo "SKIP $arm $run"; continue; fi
    echo "=== TRAIN $arm $run $(date '+%F %T') ==="
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
    timeout 7200 $BIN --headless -d $ROOT/$datadir/$run -o $ROOT/out2/$arm/train_$run --gut --strategy mrnf --use-depth-loss --depth-loss-mode metric --no-depth-auto-generate --no-normal-auto-generate --no-exposure-correction --no-calibration-correction --mask-mode ignore --bg-mode skysphere --export ply "$@" > $ROOT/logs/n2_${arm}_$run.log 2>&1
    echo "EXIT $? $arm $run $(date '+%F %T')"
    tail -n 3 $ROOT/logs/n2_${arm}_$run.log
  done
}
evalarm(){ arm=$1; iters=$2; echo "=== EVAL $arm $(date '+%F %T') ==="; ARM=$arm ~/carla-work/venv-sdxl/bin/python $ROOT/code2/render_eval2.py $iters > $ROOT/logs/n2_eval_$arm.log 2>&1; echo "EVALEXIT $? $arm"; tail -n 30 $ROOT/logs/n2_eval_$arm.log; ARM=$arm ~/carla-work/venv-sdxl/bin/python $ROOT/code2/make_video2.py; }
# 데이터 변형 생성 (CPU)
~/carla-work/venv-sdxl/bin/python $ROOT/code2/make_variants.py win $RUNS
~/carla-work/venv-sdxl/bin/python $ROOT/code2/make_variants.py dyn $RUNS
train A_cap data --iter 30000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 5 --max-cap 2000000
evalarm A_cap 30000
train B_win data_win --iter 12000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 5 --max-cap 800000
evalarm B_win 12000
train C_dyn data_dyn --iter 12000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 5 --max-cap 800000
evalarm C_dyn 12000
train D_res1 data --iter 12000 --resize_factor 1 --sh-degree 1 --depth-loss-weight 5 --max-cap 800000
evalarm D_res1 12000
train E_dw20 data --iter 12000 --resize_factor 2 --sh-degree 1 --depth-loss-weight 20 --max-cap 800000
evalarm E_dw20 12000
train F_sh3 data --iter 12000 --resize_factor 2 --sh-degree 3 --depth-loss-weight 5 --max-cap 800000
evalarm F_sh3 12000
echo N2_SCREEN_DONE
