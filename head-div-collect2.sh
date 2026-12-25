#!/bin/bash
# (깊이센서) 헤드 다양화 보충 수집: Town03/05/01 맵 없음 확인 후 대체.
# Town13 시도 + Town10 흐림(보행자) + Town12 비. 규약 동일.
set -u
cd ~/carla-work
echo "=== HEAD-DIV COLLECT2 START $(date '+%F %T %Z') ==="
rmdir b-depth-data/town03_clear b-depth-data/town05_cloudy b-depth-data/town01_wet 2>/dev/null || true
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=500' > ~/carla-work/b-depth-data/carla-server-headdiv2.log 2>&1 &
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
sleep 25
cd ~/carla-work
~/carla-work/venv10/bin/python -c "import carla; c=carla.Client('localhost',2000); c.set_timeout(30); print('MAPS:', c.get_available_maps())" || true
SEL="--depth --save-stride 3 --save-skip-first 10 --save-min-dist 0.8 --save-min-yaw-deg 10"
run() {
  name=$1; shift
  if [ -d "b-depth-data/$name" ]; then echo "=== SKIP $name exists ==="; return; fi
  echo "=== RUN $name $(date '+%T') ==="
  timeout 2400 ~/carla-work/venv10/bin/python collect.py --out b-depth-data/$name "$@" > b-depth-data/$name.log 2>&1
  echo "exit=$?"
  grep -E 'map loaded|weather set|spawn_index|traffic vehicles' b-depth-data/$name.log || tail -8 b-depth-data/$name.log
  echo "saved meta: $(find b-depth-data/$name -name meta.json 2>/dev/null | wc -l)"
  du -sh b-depth-data/$name 2>/dev/null
}
run town13_clear    --map Town13       --weather ClearNoon    --spawn-index 0    --traffic 20 --traffic-radius 150 --traffic-seed 56 --frames 300 $SEL
run town10_cloudy   --map Town10HD_Opt --weather CloudyNoon   --spawn-index 60   --traffic 22 --traffic-seed 57 --pedestrians 10 --pedestrian-ai --frames 300 $SEL
run town12_rain_tr  --map Town12       --weather MidRainyNoon --spawn-index 3000 --traffic 20 --traffic-radius 150 --traffic-seed 58 --frames 250 $SEL
echo "=== KILL CARLA ==="
pkill -f CarlaUnreal || true; sleep 5; pkill -9 -f CarlaUnreal || true; sleep 2
pgrep -af CarlaUnreal | grep -v pgrep || echo "no carla process"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
for d in town12_sunset town10_rain_tr town13_clear town10_cloudy town12_rain_tr; do
  echo "$d frames=$(ls -d b-depth-data/$d/frame_* 2>/dev/null | wc -l)"
done
echo "=== HEAD-DIV COLLECT2 DONE $(date '+%F %T %Z') ==="
