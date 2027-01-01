#!/usr/bin/env bash
# Lee 2027-01-01 13:47 KST: 서브1에서 서브2 O2 캐시와 정렬되는
# 인스턴스+actor box 수집 (시맨틱은 서브2 캐시에 이미 정렬 존재).
# 스펙 출처: 서브2 q14_semantic/data/*/profile.json + code/sem_collect.sh.
# stage d shuffle 팔 뒤 순서. 실행 중인 팔 중단 금지.
# VRAM 30% 시작 규칙, free<6144MiB guard는 우리 수집기+CARLA 트리만 중단.
set -u
ROOT=/mnt/data/suhlee/aligned-3diag-20270101
OUTROOT=$ROOT/instance_box_data
COLLECTOR=/mnt/data/suhlee/t-3d-space-20261230/code/collect_instance_box.py
mkdir -p "$ROOT/logs" "$OUTROOT"
exec > >(tee -a "$ROOT/logs/collect_aligned_3diag.log") 2>&1
echo "ALIGNED_3DIAG_COLLECT_START $(date -Is) host=$(hostname) user=$(whoami)"

# stage d 체인이 아직 돌면 시작하지 않는다 (큐 순서 보호)
if pgrep -f "t_dedicated_fusion_bcd.py.*--stage d" > /dev/null; then
  echo "ABORT_STAGE_D_STILL_RUNNING $(date -Is)"
  exit 5
fi
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
THRESH=$(( (TOTAL * 30 + 99) / 100 ))
echo "VRAM_START_RULE free=${FREE}MiB total=${TOTAL}MiB need>=${THRESH}MiB (30%)"
if [ -z "$FREE" ] || [ "$FREE" -lt "$THRESH" ]; then
  echo "ABORT_VRAM_START_RULE free=$FREE thresh=$THRESH"; exit 3
fi
if (echo > /dev/tcp/127.0.0.1/2000) 2>/dev/null; then
  echo "CARLA_PORT_ALREADY_OPEN_ABORT"; exit 4
fi

CARLA_PID=""; GUARD_PID=""
kill_tree(){
  local pid=$1 sig=${2:-TERM} child
  for child in $(pgrep -P "$pid" 2>/dev/null); do kill_tree "$child" "$sig"; done
  kill -"$sig" "$pid" 2>/dev/null || true
}
cleanup(){
  [ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null || true
  pkill -f "collect_instance_box.py.*aligned-3diag-20270101" 2>/dev/null || true
  if [ -n "$CARLA_PID" ]; then
    kill_tree "$CARLA_PID" TERM; sleep 3; kill_tree "$CARLA_PID" KILL
  fi
  echo "CLEANUP_DONE $(date -Is)"
}
trap cleanup EXIT

cd ~/carla-1.0/Carla-1.0-Linux-Shipping || exit 1
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > "$ROOT/logs/carla_aligned_3diag.log" 2>&1 &
CARLA_PID=$!
echo "CARLA_PID=$CARLA_PID"
for i in $(seq 1 60); do (echo > /dev/tcp/127.0.0.1/2000) 2>/dev/null && break; sleep 3; done
sleep 5
if ! kill -0 "$CARLA_PID" 2>/dev/null; then echo "CARLA_START_FAILED"; exit 1; fi

(
  while true; do
    F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    echo "GUARD $(date -Is) free=${F}MiB"
    if [ -n "$F" ] && [ "$F" -lt 6144 ]; then
      echo "GUARD_STOP free<6144 (우리 수집기+CARLA 트리만 중단)"
      pkill -f "collect_instance_box.py.*aligned-3diag-20270101" || true
      [ -n "$CARLA_PID" ] && kill_tree "$CARLA_PID" TERM || true
      sleep 3
      [ -n "$CARLA_PID" ] && kill_tree "$CARLA_PID" KILL || true
      exit 0
    fi
    sleep 15
  done
) >> "$ROOT/logs/guard_aligned_3diag.log" 2>&1 &
GUARD_PID=$!

# run map weather spawn traffic seed frames stride skip expected
RUNS="
town15_clear Town15 ClearNoon 0 15 42 250 3 10 80
town10_rain Town10HD_Opt MidRainyNoon 120 12 42 250 3 10 80
town10_clear Town10HD_Opt ClearNoon 0 12 42 300 3 10 97
town12_clear Town12 ClearNoon 100 15 42 300 3 10 97
town12_cloudy Town12 CloudyNoon 5000 15 42 300 3 10 97
town10_disp Town10HD_Opt ClearNoon 30 12 42 110 1 0 110
o2best_town15_s500 Town15 ClearNoon 500 15 43 1000 3 10 330
o2best_town12_s3000 Town12 ClearNoon 3000 15 48 1000 3 10 330
"
cd ~/carla-work || exit 1
echo "$RUNS" | while read -r RUN MAP WEATHER SPAWN TRAFFIC SEED FRAMES STRIDE SKIP EXPECTED; do
  [ -n "$RUN" ] || continue
  OUT=$OUTROOT/$RUN
  HAVE=$(find "$OUT" -maxdepth 1 -name 'frame_*' 2>/dev/null | wc -l)
  HAVE_INST=$(find "$OUT" -maxdepth 2 -name 'front_instance.png' 2>/dev/null | wc -l)
  if [ "$HAVE" -ge "$EXPECTED" ] && [ "$HAVE_INST" -ge "$EXPECTED" ] && [ -f "$OUT/profile.json" ]; then
    echo "SKIP $RUN have=$HAVE instance=$HAVE_INST expected=$EXPECTED $(date -Is)"
    continue
  fi
  INDICES=$(python3 -c "print(','.join(map(str,range($SKIP,$FRAMES,$STRIDE))))")
  echo "COLLECT $RUN map=$MAP weather=$WEATHER spawn=$SPAWN traffic=$TRAFFIC seed=$SEED frames=$FRAMES stride=$STRIDE skip=$SKIP expected=$EXPECTED $(date -Is)"
  timeout 7200 venv10/bin/python "$COLLECTOR" \
    --frames "$FRAMES" --map "$MAP" --weather "$WEATHER" --spawn-index "$SPAWN" \
    --traffic "$TRAFFIC" --traffic-seed "$SEED" --traffic-radius 150 \
    --save-stride "$STRIDE" --save-skip-first "$SKIP" --save-min-dist 0 \
    --save-indices "$INDICES" --sensor-on-demand \
    --out "$OUT" --skip-rgb --instance --actor-boxes --depth \
    --camera-mode fisheye10 --rig surface \
    --rgb-width 1920 --rgb-height 1080 --face-size 768 \
    --instance-width 960 --instance-height 540 --instance-face-size 768 \
    --depth-width 960 --depth-height 540 --depth-face-size 384
  EC=$?
  HAVE=$(find "$OUT" -maxdepth 1 -name 'frame_*' 2>/dev/null | wc -l)
  echo "COLLECT_DONE $RUN exit=$EC have=$HAVE expected=$EXPECTED $(date -Is)"
  if [ "$EC" -ne 0 ] || [ "$HAVE" -lt "$EXPECTED" ]; then
    echo "STOP_ON_ERROR $RUN"; exit "$EC"
  fi
done
RC=$?
if [ "$RC" -ne 0 ]; then echo "ALIGNED_3DIAG_COLLECT_FAILED rc=$RC $(date -Is)"; exit "$RC"; fi
echo "ALIGNED_3DIAG_COLLECT_DONE $(date -Is)"
