#!/bin/bash
# G안 clear6: 전부 ClearNoon, 서로 다른 6구역 30초 영상 (2026-12-30 Lee 지시).
# 서브1 CARLA 1.0 가용 맵은 Town10HD_Opt/Town12/Town15뿐이라
# 맵당 멀리 떨어진 구역 2곳씩 6구역으로 구성한다.
# 수집 순차(CARLA 런마다 재시작) -> 렌더. 병렬 수집/렌더 금지(RAM OOM 선례).
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_headfeat_data/clear6_videos_feat_view
mkdir -p "$OUTD"
exec 9>"$OUTD/clear6.lock"
flock -n 9 || { echo CLEAR6_ALREADY_RUNNING; exit 0; }
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
read_vram(){ nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ','; }
wait_ready(){
  while true; do
    read -r USED TOTAL <<< "$(read_vram)"
    AVAIL=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    CARLA_N=$(pgrep -fc "CarlaUnreal-Linux" || true)
    if [ -n "$USED" ] && [ "$USED" -le $((TOTAL/2)) ] && [ "$AVAIL" -ge 20 ] && [ "$CARLA_N" -eq 0 ]; then break; fi
    echo "WAIT vram=$USED/$TOTAL availGB=$AVAIL carla=$CARLA_N $(date -Is)"; sleep 60
  done
  echo "READY vram=$USED/$TOTAL availGB=$AVAIL $(date -Is)"
}
watcher(){
  while true; do
    read -r U T <<< "$(read_vram)"
    if [ -n "$T" ] && [ $((T-U)) -lt 6144 ]; then
      echo "VRAM_FREE_UNDER_6GB used=$U total=$T $(date -Is)"
      pkill -f "collect.py --port 2100"; pkill -f "make_feat_view_clear6_videos"
      [ -n "$CARLA_PID" ] && kill "$CARLA_PID" 2>/dev/null
      exit 0
    fi
    sleep 15
  done
}
watcher & WATCH=$!
trap 'kill $WATCH 2>/dev/null; [ -n "$CARLA_PID" ] && kill $CARLA_PID 2>/dev/null' EXIT
start_carla(){
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping || return 1
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
    -carla-rpc-port=2100 -nosound \
    '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
    >> "$OUTD/carla_clear6.log" 2>&1 &
  CARLA_PID=$!
  cd /mnt/data/suhlee/g-plan-20261227
  for i in $(seq 1 60); do
    (echo > /dev/tcp/127.0.0.1/2100) 2>/dev/null && break; sleep 3
  done
  sleep 5
  kill -0 "$CARLA_PID" 2>/dev/null
}
stop_carla(){
  pkill -f "CarlaUnreal-Linux-Shipping CarlaUnreal" 2>/dev/null
  [ -n "$CARLA_PID" ] && kill "$CARLA_PID" 2>/dev/null
  sleep 10; CARLA_PID=""
}
# $1 run $2 map $3 weather $4 spawn $5 traffic $6 ticks $7 need $8 seed
collect_run(){
  local run=$1 out="b-depth-data-rgb1920-depth1920/$1"
  local have=$(ls "$out" 2>/dev/null | grep -c '^frame_')
  if [ "$have" -ge "$7" ]; then echo "SKIP $run have=$have"; return 0; fi
  wait_ready
  start_carla || { echo "CARLA_START_FAILED $run"; return 1; }
  echo "COLLECT $run map=$2 weather=$3 spawn=$4 traffic=$5 seed=$8 ticks=$6 have=$have $(date -Is)"
  timeout 2400 $HOME/carla-work/venv10/bin/python code/collect.py \
    --port 2100 --frames "$6" --out "$out" --map "$2" --weather "$3" \
    --spawn-index "$4" --traffic "$5" --traffic-seed "$8" \
    --camera-mode fisheye10 --rig surface --depth \
    --rgb-width 1920 --rgb-height 1080 --face-size 768 \
    --depth-width 1920 --depth-height 1080 --depth-face-size 768 \
    --save-stride 3 --save-skip-first 10 \
    > "$OUTD/collect_${run}.log" 2>&1
  local rc=$?
  stop_carla
  have=$(ls "$out" 2>/dev/null | grep -c '^frame_')
  echo "COLLECT_DONE $run rc=$rc saved=$have $(date -Is)"
  tail -3 "$OUTD/collect_${run}.log"
  [ "$have" -ge "$7" ]
}
echo "CLEAR6_START $(date -Is)"
ok=1
collect_run clear6_town15_s0    Town15       ClearNoon 0    15 1000 320 42  || ok=0
[ $ok -eq 1 ] && { collect_run clear6_town15_s500  Town15       ClearNoon 500  15 1000 320 43  || ok=0; }
[ $ok -eq 1 ] && { collect_run clear6_town12_s100  Town12       ClearNoon 100  15 1000 320 44  || ok=0; }
[ $ok -eq 1 ] && { collect_run clear6_town12_s1000 Town12       ClearNoon 1000 15 1000 320 45  || ok=0; }
[ $ok -eq 1 ] && { collect_run clear6_town10_s14   Town10HD_Opt ClearNoon 14   12 1000 320 46  || ok=0; }
[ $ok -eq 1 ] && { collect_run clear6_town10_s44   Town10HD_Opt ClearNoon 44   12 1000 320 47  || ok=0; }
[ $ok -eq 1 ] || { echo CLEAR6_COLLECT_FAILED; exit 1; }
wait_ready
echo "RENDER_START $(date -Is)"
timeout 21600 $HOME/carla-work/venv-sub/bin/python -u \
  code/make_feat_view_clear6_videos.py > "$OUTD/render.log" 2>&1
rc=$?
echo "RENDER_DONE rc=$rc $(date -Is)"; tail -10 "$OUTD/render.log"
ls -lh "$OUTD"/*.mp4 "$OUTD"/summary.json 2>/dev/null
sha256sum "$OUTD"/*.mp4 2>/dev/null
echo CLEAR6_ALL_DONE
