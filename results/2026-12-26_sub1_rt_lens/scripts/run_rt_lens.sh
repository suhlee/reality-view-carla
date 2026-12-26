#!/usr/bin/env bash
# 서브1 rt_lens: GPU 유휴 확인 -> CARLA 기동 -> 프로브/수집 -> 반드시 중지
set -uo pipefail
OUT=$1; shift
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
echo "gpu_util=${util}% apps: ${apps}"
if [ "$util" -gt 5 ]; then echo "GPU_BUSY 시작 안 함"; exit 3; fi
mkdir -p "$OUT"
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > "$OUT/carla_server.log" 2>&1 &
CARLA_PID=$!
cleanup() {
  kill "$CARLA_PID" 2>/dev/null || true
  sleep 8
  pkill -f CarlaUnreal 2>/dev/null || true
  sleep 3
  if pgrep -af CarlaUnreal; then echo CARLA_STILL_RUNNING; else echo CARLA_STOPPED; fi
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
}
trap cleanup EXIT
sleep 50
cd ~/carla-work
~/carla-work/venv10/bin/python ~/carla-work/rt_lens_probe_collect.py --out "$OUT" "$@"
echo RT_EXIT=$?
