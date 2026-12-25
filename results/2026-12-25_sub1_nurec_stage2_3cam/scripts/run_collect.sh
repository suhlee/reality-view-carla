#!/usr/bin/env bash
# 서브1 수집: jk 우선. 시작 전 GPU 5% 이하 + compute app 없음일 때만.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
echo "gpu_util=${util}% apps: ${apps}"
if [ "$util" -gt 5 ] || [ -n "$apps" ]; then echo "GPU_BUSY jk 우선, 시작 안 함"; exit 3; fi
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > $BASE/logs/carla_server.log 2>&1 &
CARLA_PID=$!
cleanup() { kill "$CARLA_PID" 2>/dev/null || true; sleep 5; pgrep -af CarlaUnreal || echo CARLA_STOPPED; }
trap cleanup EXIT
sleep 45
cd ~/carla-work
~/carla-work/venv10/bin/python $BASE/scripts/collect_3cam.py --out $BASE/data-raw
echo COLLECT_EXIT=$?
