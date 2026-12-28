#!/bin/bash
# 서브1 G안 점 밀도 상향 큐 (2026-12-28 Lee 지시)
# 순서: 깊이1920 재개 큐(run_g_depth1920_resume.sh) 종료 + 다른 사용자
# GPU 작업 없음 + 다른 suhlee geo_depth 작업 없음일 때만 시작.
# 다른 사용자가 나타나면 본 실험 python만 중단하고 다시 대기(단계 멱등).
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_density
mkdir -p "$OUTD"
echo "DENSITY_QUEUE_START $(date -Is)"

wait_free(){
  while true; do
    RESUME=$(pgrep -f "run_g_depth1920_resume.sh" | grep -v "^$$\$" | wc -l)
    BAD=$(for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do ps -o user= -p $p 2>/dev/null; done | grep -v -x -e ollama -e suhlee | wc -l)
    OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_g_density || true)
    if [ "$RESUME" -eq 0 ] && [ "$BAD" -eq 0 ] && [ -z "$OTHER" ]; then break; fi
    echo "WAIT resume=$RESUME bad=$BAD other=[$OTHER] $(date -Is)"
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
    sleep 60
  done
  echo "DENSITY_FREE $(date -Is)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
  uptime; df -h / /mnt/data | tail -2
}

watcher(){
  while true; do
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      u=$(ps -o user= -p $p 2>/dev/null | tr -d " ")
      if [ -n "$u" ] && [ "$u" != "ollama" ] && [ "$u" != "suhlee" ]; then
        echo "OTHER_USER_APPEARED pid=$p user=$u $(date -Is)"
        pkill -f geo_depth_g_density.py
        exit 0
      fi
    done
    sleep 15
  done
}

export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python

run_stage(){
  name=$1; shift
  echo "STAGE $name START $(date -Is)"
  timeout 21600 $PY -u code/geo_depth_g_density.py "$@" > "$OUTD/stage_$name.log" 2>&1
  ec=$?
  echo "STAGE $name EXIT $ec $(date -Is)"
  tail -n 5 "$OUTD/stage_$name.log"
  return $ec
}

train_cap(){
  cap=$1
  echo "STAGE train_cap$cap START $(date -Is)"
  PIDS=""
  for s in 0 1 2; do
    timeout 21600 $PY -u code/geo_depth_g_density.py --stage train --cap $cap --seed $s > "$OUTD/stage_train_cap${cap}_s$s.log" 2>&1 &
    PIDS="$PIDS $!"
  done
  ec=0
  for p in $PIDS; do wait $p || ec=1; done
  echo "STAGE train_cap$cap DONE ec=$ec $(date -Is)"
  tail -n 2 "$OUTD"/stage_train_cap${cap}_s*.log
  return $ec
}

for attempt in $(seq 1 40); do
  wait_free
  watcher & WATCH=$!
  ok=1
  run_stage audit --stage audit || ok=0
  [ $ok -eq 1 ] && { run_stage infer --stage infer || ok=0; }
  [ $ok -eq 1 ] && { train_cap 150000 || ok=0; }
  [ $ok -eq 1 ] && { train_cap 300000 || ok=0; }
  [ $ok -eq 1 ] && { run_stage evaltrain --stage evaltrain || ok=0; }
  [ $ok -eq 1 ] && { run_stage curcap --stage curcap || ok=0; }
  [ $ok -eq 1 ] && { run_stage media --stage media || ok=0; }
  kill $WATCH 2>/dev/null
  if [ $ok -eq 1 ]; then
    echo "DENSITY_ALL_DONE $(date -Is)"
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
    ls -lh "$OUTD"/*.json "$OUTD"/*.pt "$OUTD"/*.jpg "$OUTD"/*.mp4 2>/dev/null
    df -h / /mnt/data | tail -2
    exit 0
  fi
  echo "DENSITY_RETRY attempt=$attempt $(date -Is)"
  sleep 60
done
echo "DENSITY_QUEUE_EXHAUSTED $(date -Is)"
exit 1
