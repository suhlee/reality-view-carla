#!/bin/bash
# (깊이센서) 헤드 학습 다양화 수집: 맵/날씨/교통 다양화 5런 추가.
# Town15는 미학습 맵 평가로 남겨 학습에 넣지 않는다.
# 규약은 b-depth-collect.sh와 동일(어안4 RGB+depth_fisheye4+GT,
# 시맨틱 없음, 선택 저장 stride3/min-dist0.8, PoolSize=500).
set -u
cd ~/carla-work
echo "=== HEAD-DIV COLLECT START $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h ~ /mnt/data | tail -2
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=500' > ~/carla-work/b-depth-data/carla-server-headdiv.log 2>&1 &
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
SEL="--depth --save-stride 3 --save-skip-first 10 --save-min-dist 0.8 --save-min-yaw-deg 10"
run() {
  name=$1; shift
  if [ -d "b-depth-data/$name" ]; then echo "=== SKIP $name exists ==="; return; fi
  echo "=== RUN $name $(date '+%T') ==="
  timeout 2400 ~/carla-work/venv10/bin/python collect.py --out b-depth-data/$name "$@" > b-depth-data/$name.log 2>&1
  echo "exit=$?"
  grep -E 'map loaded|weather set|spawn_index|traffic vehicles' b-depth-data/$name.log || tail -15 b-depth-data/$name.log
  echo "saved meta: $(find b-depth-data/$name -name meta.json 2>/dev/null | wc -l)"
  du -sh b-depth-data/$name 2>/dev/null
  df -h ~ | tail -1
}
run town03_clear    --map Town03       --weather ClearNoon     --spawn-index 10   --traffic 18 --traffic-seed 51 --frames 300 $SEL
run town05_cloudy   --map Town05       --weather CloudyNoon    --spawn-index 20   --traffic 22 --traffic-seed 52 --pedestrians 10 --pedestrian-ai --frames 300 $SEL
run town12_sunset   --map Town12       --weather CloudySunset  --spawn-index 2000 --traffic 25 --traffic-radius 150 --traffic-seed 53 --frames 300 $SEL
run town10_rain_tr  --map Town10HD_Opt --weather MidRainyNoon  --spawn-index 45   --traffic 18 --traffic-seed 54 --frames 250 $SEL
run town01_wet      --map Town01       --weather WetCloudyNoon --spawn-index 5    --traffic 15 --traffic-seed 55 --frames 250 $SEL
echo "=== KILL CARLA ==="
pkill -f CarlaUnreal || true; sleep 5; pkill -9 -f CarlaUnreal || true; sleep 2
pgrep -af CarlaUnreal | grep -v pgrep || echo "no carla process"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h ~ | tail -1
for d in town03_clear town05_cloudy town12_sunset town10_rain_tr town01_wet; do
  echo "$d frames=$(ls -d b-depth-data/$d/frame_* 2>/dev/null | wc -l)"
done
echo "=== HEAD-DIV COLLECT DONE $(date '+%F %T %Z') ==="
