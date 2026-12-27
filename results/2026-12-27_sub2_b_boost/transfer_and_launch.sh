#!/usr/bin/env bash
# 메인 -> 서브2 전송 후 파이프라인 시작 (2026-12-27 B안 보강)
set -euo pipefail
DST=su_tesla2:/mnt/hdd/suhlee/sdxl-full-depth
ssh -o BatchMode=yes su_tesla2 'mkdir -p /mnt/hdd/suhlee/sdxl-full-depth/b-boost-20261227/media'
rsync -a ~/carla-work/b-boost-20261227/sdxl_b_boost.py \
  ~/carla-work/b-boost-20261227/run_b_boost.sh \
  ~/carla-work/b-boost-20261227/summarize_b_boost.py \
  ~/carla-work/b-boost-20261227/make_media_b_boost.py \
  $DST/b-boost-20261227/
rsync -aL ~/carla-work/c-expand-dataset/ $DST/b-boost-20261227/expand-dataset/
rsync -a ~/carla-work/sdxl-base-1.0 $DST/
rsync -a ~/carla-work/controlnet-canny-sdxl-1.0 $DST/
ssh -o BatchMode=yes su_tesla2 '
  cd /mnt/hdd/suhlee/sdxl-full-depth
  md5sum b-boost-20261227/*.py b-boost-20261227/*.sh
  ls sdxl-base-1.0 controlnet-canny-sdxl-1.0 b-boost-20261227/expand-dataset
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
  touch b-boost-20261227/transfer_done
  nohup bash b-boost-20261227/run_b_boost.sh > b-boost-20261227/pipeline_stdout.log 2>&1 &
  echo PIPELINE_PID=$!
  sleep 5; tail -5 b-boost-20261227/status.log'
echo TRANSFER_LAUNCH_OK
