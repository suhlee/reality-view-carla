#!/bin/bash
# 서브1 G안 깊이1920 재개 큐 (2026-12-28)
# 10:54 다른 사용자 jk GPU 등장으로 감시자가 본 큐를 중단(cap15 캐시 245/260).
# jk GPU 프로세스와 다른 suhlee 실험이 모두 끝난 뒤 남은 단계부터 재개한다.
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
echo "RESUME_QUEUE_START $(date -Is)"
while true; do
  BAD=$(for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do ps -o user= -p $p 2>/dev/null; done | grep -v -x -e ollama -e suhlee | wc -l)
  OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_g_depth1920 || true)
  if [ "$BAD" -eq 0 ] && [ -z "$OTHER" ]; then break; fi
  echo "WAIT bad=$BAD other=[$OTHER] $(date -Is)"
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
  sleep 60
done
echo "RESUME_FREE $(date -Is)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
uptime; df -h / /mnt/data | tail -2

watcher(){
  while true; do
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      u=$(ps -o user= -p $p 2>/dev/null | tr -d " ")
      if [ -n "$u" ] && [ "$u" != "ollama" ] && [ "$u" != "suhlee" ]; then
        echo "OTHER_USER_APPEARED pid=$p user=$u $(date -Is)"
        pkill -f geo_depth_g_depth1920.py
        exit 0
      fi
    done
    sleep 15
  done
}
watcher & WATCH=$!
trap "kill $WATCH 2>/dev/null" EXIT

export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_depth1920
cp -n "$OUTD/summary_eval.json" "$OUTD/summary_eval_s0.json" 2>/dev/null

run_stage(){
  name=$1; shift
  echo "STAGE $name START $(date -Is)"
  timeout 21600 $PY -u code/geo_depth_g_depth1920.py "$@" > "$OUTD/stage_$name.log" 2>&1
  ec=$?
  echo "STAGE $name EXIT $ec $(date -Is)"
  tail -n 5 "$OUTD/stage_$name.log"
  return $ec
}
cache_stage(){
  name=$1; stage=$2; shift 2
  echo "STAGE $name START $(date -Is)"
  WPIDS=""
  for w in 0 1 2 3 4 5; do
    timeout 21600 $PY -u code/geo_depth_g_depth1920.py --stage $stage --wid $w --nworkers 6 "$@" > "$OUTD/${name}_w$w.log" 2>&1 &
    WPIDS="$WPIDS $!"
  done
  wait $WPIDS
  echo "STAGE $name DONE $(date -Is)"
}

cache_stage cache_cap15 cache_cap15
echo "cap15 files=$(ls ~/d1920-cache/cap15/*.npz 2>/dev/null | wc -l)"
run_stage eval_cap15 --stage eval_cap15 --seeds 0
cache_stage cache_down960 cache_down960
echo "down960 files=$(ls ~/d1920-cache/down960/*.npz 2>/dev/null | wc -l)"
run_stage eval_down960 --stage eval_down960 --seeds 0
run_stage timing --stage timing
run_stage media --stage media

cache_stage cache_seeds cache --seeds 0,1,2
echo "main cache files=$(ls ~/d1920-cache/*.npz 2>/dev/null | wc -l)"
df -h / | tail -1
echo "STAGE train_s1_s2 START $(date -Is)"
timeout 21600 $PY -u code/geo_depth_g_depth1920.py --stage train --seed 1 > "$OUTD/stage_train_s1.log" 2>&1 &
P1=$!
timeout 21600 $PY -u code/geo_depth_g_depth1920.py --stage train --seed 2 > "$OUTD/stage_train_s2.log" 2>&1 &
P2=$!
wait $P1; E1=$?
wait $P2; E2=$?
echo "STAGE train_s1_s2 DONE exit $E1 $E2 $(date -Is)"
tail -n 2 "$OUTD/stage_train_s1.log" "$OUTD/stage_train_s2.log"
run_stage train_alpha0_s0 --stage train --seed 0 --alpha-w 0
run_stage eval_seeds --stage eval --seeds 0,1,2 --tag eval_seeds
echo "RESUME_ALL_DONE $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
ls -lh "$OUTD"/*.json "$OUTD"/*.pt "$OUTD"/*.jpg "$OUTD"/*.mp4 2>/dev/null
df -h / /mnt/data | tail -2
