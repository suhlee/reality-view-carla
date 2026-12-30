#!/usr/bin/env bash
set -u
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$CUDA_HOME/bin:$PATH
export CC=gcc-14 CXX=g++-14
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
PY=$HOME/carla-work/venv-sub/bin/python
ROOT=/mnt/data/suhlee/t-3d-space-20261230
cd "$ROOT" || exit 1
mkdir -p logs out_sem_wp_diag
exec "$PY" -u code/t_sem_wp_diag.py \
  --data /mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920 \
  --eval-data /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080 \
  --code /mnt/data/suhlee/g-plan-20261227/code \
  --out "$ROOT/out_sem_wp_diag" \
  --median-out "$ROOT/out_stage3_median" \
  --stage2-out "$ROOT/out_stage2" \
  --geom-dir "$ROOT/out_sem_wp_diag/map_geometry" \
  --ffmpeg ffmpeg \
  --workers "${WORKERS:-4}" \
  --steps "${1:-1500}" ${PREP_ONLY:+--prep-only} ${EVAL_ONLY:+--eval-only}
