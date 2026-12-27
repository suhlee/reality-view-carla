#!/bin/bash
# 서브1 G안 맑음 데이터 추가 확장: 수집 8런 -> 800스텝 씨앗 0/1/2 학습·평가
cd /mnt/data/suhlee/g-plan-20261227
echo "START $(date -Is)"
check_free(){
  BAD=$(for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do ps -o user= -p $p 2>/dev/null; done | grep -v -x -e ollama -e suhlee | wc -l)
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  echo "check_free bad=$BAD util=$UTIL"
  [ "$BAD" -eq 0 ]
}
watcher(){
  while true; do
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      u=$(ps -o user= -p $p 2>/dev/null | tr -d " ")
      if [ -n "$u" ] && [ "$u" != "ollama" ] && [ "$u" != "suhlee" ]; then
        echo "OTHER_USER_APPEARED pid=$p user=$u $(date -Is)"
        pkill -f CarlaUnreal-Linux; pkill -f collect.py; pkill -f geo_depth_g_clear_more.py
        exit 0
      fi
    done
    sleep 10
  done
}
check_free || { echo ABORT_BUSY; exit 3; }
watcher & WATCH=$!
trap "kill $WATCH 2>/dev/null; pkill -f CarlaUnreal-Linux" EXIT
need_collect=0
for r in more_town10_clear_s80 more_town12_clear_s350 more_town10_cloudy_s100 more_town12_clear_s10 more_town10_clear_s140 more_town12_cloudy_s80 more_town10_cloudy_s20 more_town12_clear_s220; do
  n=$(ls b-depth-data/$r 2>/dev/null | grep -c frame_)
  echo "existing $r $n"
  [ "$n" -lt 50 ] && need_collect=1
done
if [ "$need_collect" -eq 1 ]; then
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' > /mnt/data/suhlee/g-plan-20261227/carla_clear_more.log 2>&1 &
  for i in $(seq 1 60); do (echo > /dev/tcp/127.0.0.1/2000) 2>/dev/null && break; sleep 3; done
  sleep 5
  cd ~/carla-work
  collect_run(){
    name=$1; map=$2; weather=$3; spawn=$4; seed=$5; traffic=$6
    n=$(ls /mnt/data/suhlee/g-plan-20261227/b-depth-data/$name 2>/dev/null | grep -c frame_)
    if [ "$n" -ge 50 ]; then echo "skip $name $n"; return; fi
    echo "COLLECT $name $map $weather spawn=$spawn seed=$seed $(date -Is)"
    timeout 1200 venv10/bin/python collect.py --frames 270 \
      --out /mnt/data/suhlee/g-plan-20261227/b-depth-data/$name \
      --map $map --weather $weather --spawn-index $spawn --traffic $traffic --traffic-seed $seed \
      --depth --camera-mode fisheye10 --rig surface
    echo "collect $name exit $? frames=$(ls /mnt/data/suhlee/g-plan-20261227/b-depth-data/$name 2>/dev/null | grep -c frame_)"
  }
  collect_run more_town10_clear_s80 Town10HD_Opt ClearNoon 80 204 20
  collect_run more_town12_clear_s350 Town12 ClearNoon 350 205 20
  collect_run more_town10_cloudy_s100 Town10HD_Opt CloudyNoon 100 208 20
  collect_run more_town12_clear_s10 Town12 ClearNoon 10 211 20
  collect_run more_town10_clear_s140 Town10HD_Opt ClearNoon 140 212 20
  collect_run more_town12_cloudy_s80 Town12 CloudyNoon 80 213 20
  collect_run more_town10_cloudy_s20 Town10HD_Opt CloudyNoon 20 214 20
  collect_run more_town12_clear_s220 Town12 ClearNoon 220 215 20
  pkill -f CarlaUnreal-Linux; sleep 10
  echo "CARLA_STOPPED $(date -Is)"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
fi
cd /mnt/data/suhlee/g-plan-20261227
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
timeout 7200 ~/carla-work/venv-sub/bin/python -u code/geo_depth_g_clear_more.py
echo "EXIT_CODE $?"
echo "END $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
