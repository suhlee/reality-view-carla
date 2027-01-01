#!/usr/bin/env bash
# T parallel raw+geometry Spatial Adapter runner (sub1).
# Usage: bash code/run_t_parallel.sh [--smoke|--eval-only]
set -u
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$CUDA_HOME/bin:$PATH
export CC=gcc-14 CXX=g++-14
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
PY=$HOME/carla-work/venv-sub/bin/python
ROOT=/mnt/data/suhlee/t-3d-space-20261230
cd "$ROOT" || exit 1
mkdir -p logs out_t_parallel_fusion
OUT=${OUT:-$ROOT/out_t_parallel_fusion}
exec "$PY" -u code/t_parallel_fusion.py \
  --data /mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920 \
  --eval-data /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080 \
  --code /mnt/data/suhlee/g-plan-20261227/code \
  --prep-out "$ROOT/out_cam_sem_diag_a1536_r1920" \
  --fusion-out "$ROOT/out_fusion_bcd" \
  --out "$OUT" \
  --dino-weights /mnt/data/suhlee/g-plan-20261227/dinov2-weights/dinov2_vits14_pretrain.pth \
  --ffmpeg ffmpeg \
  --workers "${WORKERS:-8}" \
  --steps "${STEPS:-1500}" \
  "$@"
