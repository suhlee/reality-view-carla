#!/usr/bin/env bash
set -u
export PATH=$HOME/carla-work/venv-sub/bin:$PATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ROOT=/mnt/data/suhlee/t-3d-space-20261230
cd "$ROOT" || exit 1
exec flock -n /tmp/f2_diag3_sub1.lock $HOME/carla-work/venv-sub/bin/python -u code/f2_diag3.py \
  --data /mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920 \
  --eval-data /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080 \
  --code /mnt/data/suhlee/g-plan-20261227/code \
  --prep-out "$ROOT/out_cam_sem_diag_a1536_r1920" \
  --out "$ROOT/out_f2_diag3_20270102" --steps 1500 "$@"
