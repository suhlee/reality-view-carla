#!/usr/bin/env bash
set -u
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$CUDA_HOME/bin:$PATH
export CC=gcc-14 CXX=g++-14
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
PY=$HOME/carla-work/venv-sub/bin/python
ROOT=/mnt/data/suhlee/t-3d-space-20261230
DATA=/mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920
EVAL_DATA=/mnt/data/suhlee/g-plan-20261227/b-depth-data-1080
cd "$ROOT" || exit 1
mkdir -p logs out_stage3_median
exec "$PY" -u code/t_stage3_median.py \
  --data "$DATA" \
  --eval-data "$EVAL_DATA" \
  --code /mnt/data/suhlee/g-plan-20261227/code \
  --out "$ROOT/out_stage3_median" \
  --stage2-out "$ROOT/out_stage2" \
  --ffmpeg ffmpeg \
  --steps "${1:-3000}" \
  --workers "${2:-8}" ${SKIP_TRAIN:+--skip-train}
