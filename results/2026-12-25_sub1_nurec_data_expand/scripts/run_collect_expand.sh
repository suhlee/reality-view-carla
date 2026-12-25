#!/usr/bin/env bash
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
OUT=/mnt/data/suhlee/nurec-expand-3cam/data-raw
mkdir -p $OUT /mnt/data/suhlee/nurec-expand-3cam/logs
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
echo "gpu_util=${util}% apps: ${apps}"
if [ "$util" -gt 5 ] || [ -n "$apps" ]; then echo "GPU_BUSY jk 우선, 시작 안 함"; exit 3; fi
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > /mnt/data/suhlee/nurec-expand-3cam/logs/carla_server.log 2>&1 &
CARLA_PID=$!
cleanup() { kill "$CARLA_PID" 2>/dev/null || true; sleep 5; pkill -9 -f "carla-rpc-port=2000" 2>/dev/null || true; sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader; }
trap cleanup EXIT
sleep 45
~/carla-work/venv10/bin/python $BASE/scripts/collect_expand.py --out $OUT
echo COLLECT_EXPAND_EXIT=$?
