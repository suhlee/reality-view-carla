#!/bin/bash
# 서브1 G안 어안 1920x1080 비교: 같은 런 재수집 -> 1080 학습/평가 -> 720 대조 재평가 -> 미디어
# 조건: 어안4+깊이센서, 시맨틱 GT 없음, ego Model3, GT 뒤8m 위5m
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
echo "START $(date -Is)"
check_free(){
  BAD=$(for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do ps -o user= -p $p 2>/dev/null; done | grep -v -x -e ollama -e suhlee | wc -l)
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  echo "check_free bad=$BAD util=$UTIL"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
  uptime; free -g | head -2; df -h /mnt/data | tail -1
  [ "$BAD" -eq 0 ]
}
watcher(){
  while true; do
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      u=$(ps -o user= -p $p 2>/dev/null | tr -d " ")
      if [ -n "$u" ] && [ "$u" != "ollama" ] && [ "$u" != "suhlee" ]; then
        echo "OTHER_USER_APPEARED pid=$p user=$u $(date -Is)"
        pkill -f CarlaUnreal-Linux; pkill -f collect.py; pkill -f geo_depth_g_fisheye1080.py
        exit 0
      fi
    done
    sleep 10
  done
}
check_free || { echo ABORT_BUSY; exit 3; }
watcher & WATCH=$!
trap "kill $WATCH 2>/dev/null; pkill -f CarlaUnreal-Linux" EXIT

RUNS="town10_sunset town12_clear town12_cloudy town10_clear town12_sunset town10_rain_tr town10_cloudy town12_rain_tr town15_clear town10_rain town10_disp big_town10_clear_s20 big_town12_clear_s150 big_town10_cloudy_s40 big_town12_cloudy_s200 more_town10_clear_s80 more_town12_clear_s350 more_town10_cloudy_s100 more_town12_clear_s10 more_town10_clear_s140 more_town12_cloudy_s80 more_town10_cloudy_s20 more_town12_clear_s220"

need_collect=0
for r in $RUNS; do
  want=$(ls b-depth-data/$r 2>/dev/null | grep -c frame_)
  have=$(ls b-depth-data-1080/$r 2>/dev/null | grep -c frame_)
  echo "existing1080 $r have=$have want720=$want"
  [ "$have" -lt "$want" ] && need_collect=1
done

if [ "$need_collect" -eq 1 ]; then
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping || exit 1
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' > /mnt/data/suhlee/g-plan-20261227/carla_fisheye1080.log 2>&1 &
  for i in $(seq 1 60); do (echo > /dev/tcp/127.0.0.1/2000) 2>/dev/null && break; sleep 3; done
  sleep 5
  cd ~/carla-work || exit 1
  for r in $RUNS; do
    want=$(ls /mnt/data/suhlee/g-plan-20261227/b-depth-data/$r 2>/dev/null | grep -c frame_)
    have=$(ls /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080/$r 2>/dev/null | grep -c frame_)
    if [ "$have" -ge "$want" ] && [ "$want" -gt 0 ]; then echo "skip $r $have/$want"; continue; fi
    # 기존 profile.json에서 맵/날씨/스폰/교통/시드/프레임/저장간격을 그대로 읽는다
    ARGS=$(python3 - "$r" <<'PYEOF'
import json, sys
r = sys.argv[1]
p = json.load(open(f"/mnt/data/suhlee/g-plan-20261227/b-depth-data/{r}/profile.json"))
m = p["map"].split("/")[-1]
a = [f"--frames {p['frames']}", f"--map {m}", f"--weather {p['weather']}",
     f"--spawn-index {p['spawn_index']}", f"--traffic {p['traffic']}",
     f"--traffic-seed {p['traffic_seed']}"]
if p.get("save_stride"):
    a.append(f"--save-stride {p['save_stride']}")
if p.get("save_skip_first"):
    a.append(f"--save-skip-first {p['save_skip_first']}")
if p.get("save_min_dist"):
    a.append(f"--save-min-dist {p['save_min_dist']}")
print(" ".join(a))
PYEOF
)
    echo "COLLECT1080 $r $ARGS $(date -Is)"
    rm -rf /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080/$r
    timeout 1800 venv10/bin/python collect.py $ARGS \
      --out /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080/$r \
      --depth --camera-mode fisheye10 --rig surface \
      --rgb-width 1920 --rgb-height 1080 --face-size 768 \
      --depth-width 960 --depth-height 540 --depth-face-size 384
    echo "collect1080 $r exit $? frames=$(ls /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080/$r 2>/dev/null | grep -c frame_) want=$want"
  done
  pkill -f CarlaUnreal-Linux; sleep 10
  echo "CARLA_STOPPED $(date -Is)"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  ps aux | grep -i carla | grep -v grep || echo "no carla process"
fi

cd /mnt/data/suhlee/g-plan-20261227 || exit 1
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
echo "TRAIN_EVAL_1080 $(date -Is)"
timeout 14400 ~/carla-work/venv-sub/bin/python -u code/geo_depth_g_fisheye1080.py --res 1080
echo "EXIT1080 $?"
echo "EVAL_720_CONTROL $(date -Is)"
timeout 7200 ~/carla-work/venv-sub/bin/python -u code/geo_depth_g_fisheye1080.py --res 720 --eval-only
echo "EXIT720 $?"
timeout 1800 ~/carla-work/venv-sub/bin/python -u code/geo_depth_g_fisheye1080.py --res 1080 --media
echo "EXITMEDIA $?"
echo "END $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
