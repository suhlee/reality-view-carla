#!/bin/bash
# T안 1단계 서브2 진입점 (O 캐시/G 렌더가 있어 0.6746 정확 비교 가능)
set -e
cd /mnt/hdd/suhlee/t-3d-space-20261230
mkdir -p out_stage1_full
nice -n 19 ~/carla-work/venv-sdxl/bin/python -u code/t_stage1.py \
  --data /mnt/hdd/suhlee/o-mesh-fill-20261228/b-depth-data-1080 \
  --code ~/carla-work \
  --out /mnt/hdd/suhlee/t-3d-space-20261230/out_stage1_full \
  --g-img /mnt/hdd/suhlee/l-plan-20261228/out_l_bound_hires/img \
  --ffmpeg /usr/bin/ffmpeg \
  --frames all --workers 4
