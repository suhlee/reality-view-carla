#!/usr/bin/env bash
# 서브2 NuRec 확대 수집: CARLA 포트 2000 (gru 4200 방해 금지), GPU 50% 규칙
set -uo pipefail
OUT=/mnt/hdd/suhlee/nurec-expand5-data
mkdir -p "$OUT" ~/carla-work/nurec-expand5
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
echo "start $(date) gpu_util=${util}% vram=${used}/${total}MiB"
if [ "$util" -gt 50 ] || [ "$used" -gt $((total/2)) ]; then
  echo "GPU_BUSY: Lee 50% 규칙 초과, 시작하지 않음"; exit 3
fi
if ss -ltn | grep -q ':2000 '; then
  echo "PORT_2000_IN_USE"; ss -ltn | grep ':2000 '; exit 5
fi
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > ~/carla-work/nurec-expand5/carla-server.log 2>&1 &
CARLA_PID=$!
cleanup() {
  kill "$CARLA_PID" 2>/dev/null || true
  pkill -f "CarlaUnreal.*carla-rpc-port=2000" 2>/dev/null || true
  sleep 5
  pkill -9 -f "CarlaUnreal.*carla-rpc-port=2000" 2>/dev/null || true
}
trap cleanup EXIT
for i in $(seq 1 36); do
  if ss -ltn | grep -q ':2000 '; then echo "CARLA_PORT_UP after $((i*5))s"; break; fi
  sleep 5
done
ss -ltn | grep ':2000 ' || { echo CARLA_PORT_NOT_UP; tail -30 ~/carla-work/nurec-expand5/carla-server.log; exit 4; }
sleep 10
~/carla-work/venv10/bin/python ~/carla-work/nurec-expand5/collect_expand5.py \
  --out "$OUT" --port 2000 "$@"
RC=$?
echo "collect_rc=$RC"
cleanup
trap - EXIT
sleep 8
if pgrep -af "CarlaUnreal.*carla-rpc-port=2000"; then echo "CARLA_STILL_RUNNING"; else echo "CARLA_STOPPED"; fi
du -sh "$OUT"
find "$OUT" -name "*.png" | wc -l
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
echo "EXPAND_COLLECT_DONE rc=$RC $(date)"
exit $RC
