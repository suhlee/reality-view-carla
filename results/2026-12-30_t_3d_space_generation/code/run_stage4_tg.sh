#!/usr/bin/env bash
set -u
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$CUDA_HOME/bin:$PATH
export CC=gcc-14 CXX=g++-14
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
PY=$HOME/carla-work/venv-sub/bin/python
ROOT=/mnt/data/suhlee/t-3d-space-20261230
mkdir -p "$ROOT/logs" "$ROOT/out_stage4_tg"
cd "$ROOT" || exit 1

guard() {
  # 여유 VRAM 6,144MiB 미만이면 우리 T-G 프로세스만 종료한다.
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -lt 6144 ]; then
      echo "$(date '+%F %T %Z') GUARD free=${free}MiB stop T-G only" >> logs/stage4_tg_guard.log
      pkill -TERM -f 't_stage4_tg.py --stage train' || true
      pkill -TERM -f 't_stage4_tg.py --stage eval' || true
      return
    fi
    sleep 20
  done
}

case "${1:-}" in
  smoke)
    exec "$PY" -u code/t_stage4_tg.py --stage smoke
    ;;
  train_all)
    steps=${2:-400}
    guard & guard_pid=$!
    rc=0
    for seed in 0 1 2; do
      pids=""
      for arm in tg_atlas tg_noatlas; do
        "$PY" -u code/t_stage4_tg.py --stage train --arm "$arm" --seed "$seed" --steps "$steps" \
          > "logs/stage4_tg_train_${arm}_s${seed}.log" 2>&1 &
        pids="$pids $!"
        echo "$arm s$seed pid $!"
      done
      for pid in $pids; do
        wait "$pid" || rc=1
      done
      echo "seed $seed batch done rc=$rc $(date '+%F %T %Z')"
      if [ "$rc" -ne 0 ]; then break; fi
    done
    kill "$guard_pid" 2>/dev/null || true
    echo "TRAIN_ALL_RC=$rc $(date '+%F %T %Z')"
    exit "$rc"
    ;;
  eval)
    guard & guard_pid=$!
    "$PY" -u code/t_stage4_tg.py --stage eval
    rc=$?
    kill "$guard_pid" 2>/dev/null || true
    exit "$rc"
    ;;
  *)
    echo "usage: $0 smoke|train_all [steps]|eval" >&2
    exit 2
    ;;
esac
