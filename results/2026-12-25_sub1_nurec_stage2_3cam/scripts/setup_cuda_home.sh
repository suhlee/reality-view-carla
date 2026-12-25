#!/usr/bin/env bash
# Assemble a full CUDA 12.8 home: nvcc/cudart/cccl from cuda-redist/cuda-home,
# remaining headers/libs (cusparse etc.) symlinked from torch's nvidia pip pkgs.
set -euo pipefail
SRC=$HOME/carla-work/cuda-redist/cuda-home
DST=$HOME/carla-work/nurec-stage2-3cam/cuda-home-full
NV=$HOME/carla-work/instant-nurec/.venv/lib/python3.11/site-packages/nvidia
rm -rf "$DST"; mkdir -p "$DST/include" "$DST/lib64"
cp -r "$SRC/bin" "$DST/bin"
cp -rn "$SRC/include/." "$DST/include/" 2>/dev/null || true
for d in "$NV"/*/include; do cp -rsn "$d/." "$DST/include/" 2>/dev/null || true; done
for d in "$NV"/*/lib; do cp -rsn "$d/." "$DST/lib64/" 2>/dev/null || true; done
[ -d "$SRC/lib64" ] && cp -rn "$SRC/lib64/." "$DST/lib64/" 2>/dev/null || true
[ -d "$SRC/nvvm" ] && cp -r "$SRC/nvvm" "$DST/nvvm" || true
ls "$DST/include/cusparse.h" "$DST/bin/nvcc"
"$DST/bin/nvcc" --version | tail -1
echo CUDA_HOME_FULL_OK
