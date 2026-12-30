#!/usr/bin/env bash
set -u
ROOT=/mnt/data/suhlee/t-3d-space-20261230
OUT=$ROOT/out_sem_wp_diag
mkdir -p "$OUT/map_geometry" "$ROOT/logs"
cd ~/carla-1.0/Carla-1.0-Linux-Shipping || exit 1
if pgrep -af "CarlaUnreal.*carla-rpc-port=2100" >/dev/null; then
  echo "CARLA port2100 already running; abort"
  pgrep -af "CarlaUnreal.*carla-rpc-port=2100"
  exit 1
fi
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2100 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=500' \
  > "$OUT/carla-server.log" 2>&1 &
CARLA_PID=$!
echo "CARLA_PID=$CARLA_PID"
cleanup() {
  kill "$CARLA_PID" 2>/dev/null || true
  sleep 5
  pkill -f "CarlaUnreal.*carla-rpc-port=2100" 2>/dev/null || true
  sleep 3
  if pgrep -af "CarlaUnreal.*carla-rpc-port=2100" >/dev/null; then
    pkill -9 -f "CarlaUnreal.*carla-rpc-port=2100" 2>/dev/null || true
  fi
  if pgrep -af "CarlaUnreal.*carla-rpc-port=2100" >/dev/null; then
    echo "CARLA_STILL_RUNNING"
  else
    echo "CARLA_STOPPED"
  fi
}
trap cleanup EXIT
for i in $(seq 1 60); do
  if ~/carla-work/venv10/bin/python -c \
    "import carla; c=carla.Client('localhost',2100); c.set_timeout(5); print(c.get_available_maps())" \
    > "$OUT/carla-ready.log" 2>&1; then
    echo "CARLA_READY try=$i"
    cat "$OUT/carla-ready.log"
    break
  fi
  sleep 5
done
if ! grep -q "Town" "$OUT/carla-ready.log"; then
  echo "CARLA_NOT_READY"
  tail -50 "$OUT/carla-server.log" || true
  exit 1
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total \
  --format=csv,noheader
~/carla-work/venv10/bin/python -u "$ROOT/code/t_export_map_geometry.py" \
  --port 2100 --out "$OUT/map_geometry"
