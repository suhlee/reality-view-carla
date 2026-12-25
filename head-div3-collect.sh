#!/bin/bash
# (깊이센서) 헤드 야간·안개 다양화 수집. Town15 미학습 유지.
set -u
cd ~/carla-work
echo "=== HEAD-DIV3 COLLECT START $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h ~ /mnt/data | tail -2
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=500' > ~/carla-work/b-depth-data/carla-server-headdiv3.log 2>&1 &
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
sleep 60
cd ~/carla-work
SEL="--depth --save-stride 3 --save-skip-first 10 --save-min-dist 0.8 --save-min-yaw-deg 10"
run() {
  name=$1; shift
  if [ -d "b-depth-data/$name" ] && [ "$(ls -d b-depth-data/$name/frame_* 2>/dev/null | wc -l)" -gt 20 ]; then echo "=== SKIP $name exists ==="; return; fi
  echo "=== RUN $name $(date '+%T') ==="
  timeout 2400 ~/carla-work/venv10/bin/python collect.py --out b-depth-data/$name "$@" > b-depth-data/$name.log 2>&1
  echo "exit=$?"
  grep -E 'map loaded|weather set|spawn_index|traffic vehicles' b-depth-data/$name.log || tail -15 b-depth-data/$name.log
  echo "saved meta: $(find b-depth-data/$name -name meta.json 2>/dev/null | wc -l)"
  du -sh b-depth-data/$name 2>/dev/null
}
run town10_fog      --map Town10HD_Opt --weather CloudyNoon  --fog-density 60 --spawn-index 70 --traffic 18 --traffic-seed 63 --frames 300 $SEL --force-map-load
run town12_fog      --map Town12       --weather WetCloudyNoon --fog-density 45 --spawn-index 5000 --traffic 20 --traffic-radius 150 --traffic-seed 64 --frames 300 $SEL
run town12_night    --map Town12       --weather CloudyNight --spawn-index 4000 --traffic 22 --traffic-radius 150 --traffic-seed 62 --frames 300 $SEL --force-map-load
run town10_night    --map Town10HD_Opt --weather ClearNight  --spawn-index 30   --traffic 18 --traffic-seed 61 --frames 300 $SEL --force-map-load
echo "=== KILL CARLA ==="
pkill -f CarlaUnreal || true; sleep 5; pkill -9 -f CarlaUnreal || true; sleep 2
pgrep -af CarlaUnreal | grep -v pgrep || echo "no carla process"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
for d in town10_night town12_night town10_fog town12_fog; do
  echo "$d frames=$(ls -d b-depth-data/$d/frame_* 2>/dev/null | wc -l)"
done
echo "=== HEAD-DIV3 COLLECT DONE $(date '+%F %T %Z') ==="
