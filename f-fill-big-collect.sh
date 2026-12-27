#!/bin/bash
# 서브2 F안 데이터 확장 수집. 다른 사용자 CARLA(4200)는 건드리지 않고
# 자기 서버를 3200 포트로 띄운 뒤 자기 PID만 종료한다.
set -u
cd ~/carla-work
mkdir -p /mnt/hdd/suhlee/f-fill-big/logs
echo "=== F-BIG COLLECT START $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=3200 -carla-streaming-port=3201 -carla-secondary-port=3202 \
  -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > /mnt/hdd/suhlee/f-fill-big/logs/carla-server.log 2>&1 &
CARLA_PID=$!
echo "carla_pid=$CARLA_PID"
cleanup() {
  echo "=== KILL OWN CARLA pid=$CARLA_PID ==="
  kill $CARLA_PID 2>/dev/null || true
  sleep 5
  kill -9 $CARLA_PID 2>/dev/null || true
}
trap cleanup EXIT
python3 - <<'PY'
import socket, time, sys
for i in range(90):
    try:
        with socket.create_connection(("127.0.0.1",3200),timeout=2):
            print(f"port open after ~{i*2}s",flush=True); break
    except OSError:
        time.sleep(2)
else:
    print("port never opened"); sys.exit(1)
PY
sleep 25
cd ~/carla-work
SEL="--depth --save-stride 3 --save-skip-first 10 --save-min-dist 0.8 --save-min-yaw-deg 10"
run() {
  name=$1; shift
  if [ -d "b-depth-data/$name" ] && [ "$(ls -d b-depth-data/$name/frame_* 2>/dev/null | wc -l)" -ge 40 ]; then
    echo "=== SKIP $name exists frames=$(ls -d b-depth-data/$name/frame_* | wc -l) ==="; return
  fi
  echo "=== RUN $name $(date '+%T') ==="
  timeout 2400 ~/carla-work/venv10/bin/python collect.py --port 3200 \
    --out b-depth-data/$name "$@" $SEL \
    > /mnt/hdd/suhlee/f-fill-big/logs/$name.log 2>&1
  echo "exit=$?"
  grep -E 'map loaded|weather set|spawn_index|traffic vehicles|saved' \
    /mnt/hdd/suhlee/f-fill-big/logs/$name.log || tail -12 /mnt/hdd/suhlee/f-fill-big/logs/$name.log
  echo "frames=$(ls -d b-depth-data/$name/frame_* 2>/dev/null | wc -l)"
  du -sh b-depth-data/$name 2>/dev/null
}
# Town15는 평가 town15_clear(spawn0)와 다른 spawn/날씨로 수집해
# 평가 프레임과 겹치지 않게 한다. 비·흐림·노을·다른 경로 포함.
run town15_rain_tr    --map Town15       --weather MidRainyNoon   --spawn-index 120  --traffic 18 --traffic-radius 150 --traffic-seed 71 --frames 300
run town15_cloudy_tr  --map Town15       --weather CloudyNoon     --spawn-index 240  --traffic 18 --traffic-radius 150 --traffic-seed 72 --frames 300
run town15_sunset_tr  --map Town15       --weather ClearSunset    --spawn-index 360  --traffic 18 --traffic-radius 150 --traffic-seed 73 --frames 300
run town10_hardrain_tr --map Town10HD_Opt --weather HardRainNoon  --spawn-index 25   --traffic 20 --traffic-seed 74 --frames 300
run town12_clear2_tr  --map Town12       --weather ClearNoon      --spawn-index 1500 --traffic 20 --traffic-radius 150 --traffic-seed 75 --frames 300
run town10_fog_tr     --map Town10HD_Opt --weather CloudyNoon     --fog-density 35 --spawn-index 80 --traffic 18 --traffic-seed 76 --pedestrians 8 --pedestrian-ai --frames 300
for d in town15_rain_tr town15_cloudy_tr town15_sunset_tr town10_hardrain_tr town12_clear2_tr town10_fog_tr; do
  echo "$d frames=$(ls -d b-depth-data/$d/frame_* 2>/dev/null | wc -l)"
done
echo "=== F-BIG COLLECT DONE $(date '+%F %T %Z') ==="
