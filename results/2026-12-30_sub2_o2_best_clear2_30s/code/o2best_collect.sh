#!/bin/bash
# Collect 2 clear zones on sub2 in O2 input format:
# fisheye4 RGB1920x1080 + depth960x540 (depth only, no semantic GT),
# Model3 ego, stride3 skip10, 1000 ticks -> 330 saved frames/run.
set -u
ROOT=/mnt/hdd/suhlee/o2-best-clear2-30s-20261230
mkdir -p "$ROOT/data" "$ROOT/logs"
CARLA_PID=""

free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
total_mib(){ nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' '; }

wait_ready(){
  while true; do
    FREE=$(free_mib); TOTAL=$(total_mib)
    AVAIL=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    # Lee rule 2026-12-30: start when >=30% VRAM usable/free.
    if [ -n "$FREE" ] && [ $((FREE * 100)) -ge $((TOTAL * 30)) ] && [ "$AVAIL" -ge 20 ]; then break; fi
    echo "WAIT collect free=${FREE}/${TOTAL}MiB availGB=$AVAIL $(date -Is)"; sleep 60
  done
  echo "READY collect free=${FREE}/${TOTAL}MiB availGB=$AVAIL $(date -Is)"
}

start_carla(){
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping || return 1
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
    -carla-rpc-port=2200 -carla-streaming-port=2201 \
    -carla-secondary-port=2202 -nosound \
    '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
    >> "$ROOT/logs/carla_o2best.log" 2>&1 &
  CARLA_PID=$!
  cd "$ROOT"
  for i in $(seq 1 60); do
    (echo > /dev/tcp/127.0.0.1/2200) 2>/dev/null && break; sleep 3
  done
  sleep 25
  kill -0 "$CARLA_PID" 2>/dev/null
}

stop_carla(){
  # Only our CARLA on port 2200 (cmdline match), never other users'.
  pkill -f "carla-rpc-port=2200" 2>/dev/null
  [ -n "$CARLA_PID" ] && kill "$CARLA_PID" 2>/dev/null
  sleep 10; CARLA_PID=""
}
trap stop_carla EXIT

collect_run(){
  local run=$1 map=$2 spawn=$3 traffic=$4 seed=$5
  local out="$ROOT/data/$run"
  local have=$(ls "$out" 2>/dev/null | grep -c '^frame_' || true)
  if [ "$have" -ge 320 ]; then echo "SKIP $run have=$have"; return 0; fi
  wait_ready
  start_carla || { echo "CARLA_START_FAILED $run"; return 1; }
  echo "COLLECT $run map=$map spawn=$spawn traffic=$traffic seed=$seed have=$have $(date -Is)"
  timeout 7200 ~/carla-work/venv10/bin/python ~/carla-work/collect.py \
    --port 2200 --frames 1000 --out "$out" --map "$map" --weather ClearNoon \
    --spawn-index "$spawn" --traffic "$traffic" --traffic-seed "$seed" \
    --camera-mode fisheye10 --rig surface --depth \
    --rgb-width 1920 --rgb-height 1080 --face-size 768 \
    --depth-width 960 --depth-height 540 --depth-face-size 384 \
    --save-stride 3 --save-skip-first 10 --save-min-dist 0 \
    --traffic-radius 150 --sensor-timeout 180 \
    > "$ROOT/logs/collect_${run}.log" 2>&1
  local rc=$?
  stop_carla
  have=$(ls "$out" 2>/dev/null | grep -c '^frame_' || true)
  echo "COLLECT_DONE $run rc=$rc saved=$have $(date -Is)"
  tail -3 "$ROOT/logs/collect_${run}.log"
  [ "$have" -ge 320 ]
}

echo "COLLECT_START $(date -Is)"
collect_run o2best_town15_s500  Town15 500  15 43 || exit 1
collect_run o2best_town12_s3000 Town12 3000 15 48 || exit 1
echo "COLLECT_ALL_DONE $(date -Is)"
