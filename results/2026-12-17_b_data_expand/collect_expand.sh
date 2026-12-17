#!/bin/bash
# B안 데이터 확대 수집 (2026-12-17): 신규 train 10런 x 1000프레임.
# 교통 8대로 낮춰 정체 회피, 어안4 surface rig 기본값, PoolSize=500.
set -u
cd ~/carla-work
mkdir -p b-expand-data
echo "=== B EXPAND COLLECT START $(date '+%F %T %Z') ==="
uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h ~ | tail -1
start_server() {
  echo "--- start CARLA server $1 PoolSize=500 $(date '+%T') ---"
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=500' > ~/carla-work/b-expand-data/carla-server-$1.log 2>&1 &
  cd ~/carla-work
  python3 - <<'PY'
import socket, time, sys
for i in range(90):
    try:
        with socket.create_connection(("127.0.0.1",2000),timeout=2):
            print(f"port open after ~{i*2}s",flush=True); break
    except OSError: time.sleep(2)
else:
    print("port never opened"); sys.exit(1)
PY
  sleep 40
}
stop_server() {
  echo "--- stop CARLA server $(date '+%T') ---"
  pkill -f "[C]arlaUnreal" || true; sleep 5; pkill -9 -f "[C]arlaUnreal" || true; sleep 3
  pgrep -af "[C]arlaUnreal" || echo "no carla process"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
}
run() {
  name=$1; shift
  png=$(find b-expand-data/$name -name '*.png' 2>/dev/null | wc -l)
  if [ "$png" -ge 5000 ]; then echo "=== SKIP $name png=$png ==="; return 0; fi
  echo "=== RUN $name $(date '+%T') ==="
  uptime; df -h ~ | tail -1
  timeout 3600 ~/carla-work/venv10/bin/python collect.py --out b-expand-data/$name "$@" > b-expand-data/$name.log 2>&1
  echo "exit=$?"
  grep -E 'map loaded|map already|weather set|spawn_index|traffic vehicles|^(profile|phase|tick ms|segment)' b-expand-data/$name.log || tail -20 b-expand-data/$name.log
  echo "png: $(find b-expand-data/$name -name '*.png' 2>/dev/null | wc -l) meta: $(find b-expand-data/$name -name meta.json 2>/dev/null | wc -l)"
  du -sh b-expand-data/$name 2>/dev/null
}
start_server town12
run x_town12_clear_1000  --map Town12 --weather ClearNoon    --spawn-index 1000 --traffic 8 --traffic-radius 150 --traffic-seed 101 --frames 1000
run x_town12_cloudy_2000              --weather CloudyNoon   --spawn-index 2000 --traffic 8 --traffic-radius 150 --traffic-seed 102 --frames 1000
run x_town12_clear_3000               --weather ClearNoon    --spawn-index 3000 --traffic 8 --traffic-radius 150 --traffic-seed 103 --frames 1000
run x_town12_sunset_4000              --weather CloudySunset --spawn-index 4000 --traffic 8 --traffic-radius 150 --traffic-seed 104 --frames 1000
run x_town12_clear_6000               --weather ClearNoon    --spawn-index 6000 --traffic 8 --traffic-radius 150 --traffic-seed 105 --frames 1000
run x_town12_cloudy_7000              --weather CloudyNoon   --spawn-index 7000 --traffic 8 --traffic-radius 150 --traffic-seed 106 --frames 1000
stop_server
start_server town10
run x_town10_clear_10   --map Town10HD_Opt --weather ClearNoon    --spawn-index 10  --traffic 8 --traffic-radius 150 --traffic-seed 107 --frames 1000
run x_town10_cloudy_30                    --weather CloudyNoon   --spawn-index 30  --traffic 8 --traffic-radius 150 --traffic-seed 108 --frames 1000
run x_town10_sunset_50                    --weather CloudySunset --spawn-index 50  --traffic 8 --traffic-radius 150 --traffic-seed 109 --frames 1000
run x_town10_clear_100                    --weather ClearNoon    --spawn-index 100 --traffic 8 --traffic-radius 150 --traffic-seed 110 --frames 1000
stop_server
df -h ~ | tail -1; du -sh b-expand-data
echo "=== COLLECT DONE $(date '+%F %T %Z') ==="
