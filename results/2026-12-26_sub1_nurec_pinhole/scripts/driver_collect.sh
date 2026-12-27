#!/usr/bin/env bash
# 서브1 핀홀 직접 수집: jk 우선. 시작 전 GPU 5% 이하 + compute app 없을 때만.
# usage: driver_collect.sh [only-clips]
set -uo pipefail
WORK=/mnt/data/suhlee/nurec-pinhole-20261226
mkdir -p $WORK/data-raw $WORK/logs
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
echo "gpu_util=${util}% apps: ${apps}"; date
if [ "$util" -gt 5 ] || [ -n "$apps" ]; then echo "GPU_BUSY jk 우선, 시작 안 함"; exit 3; fi
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > $WORK/logs/carla_server.log 2>&1 &
CARLA_PID=$!
cleanup() {
  kill "$CARLA_PID" 2>/dev/null || true; sleep 5
  pkill -9 -f "carla-rpc-port=2000" 2>/dev/null || true; sleep 3
  pgrep -af CarlaUnreal || echo CARLA_STOPPED
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
}
trap cleanup EXIT
sleep 45
ONLY_ARG=""
[ -n "${1:-}" ] && ONLY_ARG="--only $1"
~/carla-work/venv10/bin/python $WORK/scripts/collect_pinhole.py \
  --out $WORK/data-raw $ONLY_ARG
echo COLLECT_PINHOLE_EXIT=$?; date
