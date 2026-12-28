#!/bin/bash
# 서브2 N안 깊이 해상도 1920 팔: 같은 맵/날씨/스폰/교통/씨앗 재수집, 깊이만 960x540->1920x1080.
# RGB 1920x1080 face768 유지, 깊이 1920x1080 face768, GT 1280x720 고정.
# 다른 사용자 CARLA(4200)는 건드리지 않고 자기 서버 3200만 종료한다.
set -u
cd ~/carla-work
BASE=/mnt/hdd/suhlee/n-lichtfeld-20261228
mkdir -p $BASE/logs $BASE/data_d1920_src
echo "=== N D1920 COLLECT START $(date '+%F %T %Z') ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h /mnt/hdd | tail -1
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=3200 -carla-streaming-port=3201 -carla-secondary-port=3202 \
  -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > $BASE/logs/carla-server-d1920.log 2>&1 &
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
HI="--depth --rgb-width 1920 --rgb-height 1080 --face-size 768 --depth-width 1920 --depth-height 1080 --depth-face-size 768"
SEL="--save-stride 3 --save-skip-first 10 --save-min-dist 0"
run() {
  name=$1; shift
  if [ -f "$BASE/data_d1920_src/$name/profile.json" ]; then
    echo "=== SKIP $name done frames=$(ls -d $BASE/data_d1920_src/$name/frame_* 2>/dev/null | wc -l) ==="; return
  fi
  echo "=== RUN $name $(date '+%T') ==="
  timeout 3600 ~/carla-work/venv10/bin/python collect.py --port 3200 \
    --out $BASE/data_d1920_src/$name "$@" $HI \
    > $BASE/logs/collect_d1920_$name.log 2>&1
  echo "exit=$?"
  grep -E 'map loaded|weather set|spawn_index|traffic vehicles|pedestrians spawned|profile save' \
    $BASE/logs/collect_d1920_$name.log || tail -12 $BASE/logs/collect_d1920_$name.log
  echo "frames=$(ls -d $BASE/data_d1920_src/$name/frame_* 2>/dev/null | wc -l)"
  du -sh $BASE/data_d1920_src/$name 2>/dev/null
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
}
run town10_sunset    --map Town10HD_Opt --weather CloudySunset --spawn-index 77   --traffic 12 --traffic-seed 43 --frames 300 $SEL
run town12_clear     --map Town12       --weather ClearNoon    --spawn-index 100  --traffic 15 --traffic-radius 150 --traffic-seed 44 --frames 300 $SEL
run town12_cloudy    --map Town12       --weather CloudyNoon   --spawn-index 5000 --traffic 15 --traffic-radius 150 --traffic-seed 45 --frames 300 $SEL
run town10_clear     --map Town10HD_Opt --weather ClearNoon    --spawn-index 0    --traffic 12 --traffic-seed 42 --frames 300 $SEL
run town12_sunset    --map Town12       --weather CloudySunset --spawn-index 2000 --traffic 25 --traffic-radius 150 --traffic-seed 53 --frames 300 $SEL
run town10_rain_tr   --map Town10HD_Opt --weather MidRainyNoon --spawn-index 45   --traffic 18 --traffic-seed 54 --frames 250 $SEL
run town10_cloudy    --map Town10HD_Opt --weather CloudyNoon   --spawn-index 60   --traffic 22 --traffic-seed 57 --pedestrians 10 --pedestrian-ai --frames 300 $SEL
run town12_rain_tr   --map Town12       --weather MidRainyNoon --spawn-index 3000 --traffic 20 --traffic-radius 150 --traffic-seed 58 --frames 250 $SEL
run town15_clear     --map Town15       --weather ClearNoon    --spawn-index 0    --traffic 15 --traffic-radius 150 --traffic-seed 46 --frames 250 $SEL
run town10_rain      --map Town10HD_Opt --weather MidRainyNoon --spawn-index 120  --traffic 12 --traffic-seed 47 --frames 250 $SEL
run town10_disp      --map Town10HD_Opt --weather ClearNoon    --spawn-index 30   --traffic 12 --traffic-seed 48 --frames 110 --save-stride 1 --save-skip-first 0 --save-min-dist 0
for d in $BASE/data_d1920_src/*/; do
  echo "$d frames=$(ls -d $d/frame_* 2>/dev/null | wc -l)"
done
du -sh $BASE/data_d1920_src
echo "=== N D1920 COLLECT DONE $(date '+%F %T %Z') ==="
