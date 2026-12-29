#!/usr/bin/env bash
set -u
ROOT=/mnt/hdd/suhlee/h-drivestudio-20261229
PY=$HOME/carla-work/venv-sdxl/bin/python
CODE=$ROOT/code/h_pvg_vcam2.py
RUNS=town15_clear,town10_rain,town10_clear,town12_clear,town12_cloudy,town10_disp
export H_ROOT=$ROOT H_OUT=out_vcam2
mkdir -p "$ROOT/out_vcam2" "$ROOT/logs"
LOG=$ROOT/logs/h_vcam2.log
exec >>"$LOG" 2>&1
echo "=== H vcam strengthen start $(date -Is) ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv,noheader
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  echo "wait_vram used=${used}MiB $(date -Is)"
  [ "$used" -le 48943 ] && break
  sleep 60
done
run_arm() {
  local name=$1; shift
  local tag=_$name
  echo "--- arm $name start $(date -Is) args: $*"
  if [ -f "$ROOT/out_vcam2/summary${tag}.json" ]; then
    echo "arm $name summary exists, skip"
    return 0
  fi
  "$PY" "$CODE" train --runs "$RUNS" --tag "$tag" --skip-existing "$@" && \
  "$PY" "$CODE" eval --runs "$RUNS" --tag "$tag" && \
  "$PY" "$CODE" media --tag "$tag" --label "H $name"
  echo "--- arm $name done rc=$? $(date -Is)"
}
run_arm vcamw10 --iters 20000 --vcam-weight 1.0 &
p1=$!
run_arm vcamevery --iters 20000 --vcam-weight 0.5 --vcam-interval 1 &
p2=$!
run_arm vcam768 --iters 20000 --vcam-weight 0.5 --vcam-w 768 --vcam-h 432 --vcam-stride 2 &
p3=$!
run_arm vcamcap35 --iters 20000 --vcam-weight 0.5 --scale-cap 0.35 &
p4=$!
(
  while kill -0 $p1 2>/dev/null || kill -0 $p2 2>/dev/null || kill -0 $p3 2>/dev/null || kill -0 $p4 2>/dev/null; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free" -lt 6144 ]; then
      echo "GUARD free=${free}MiB kill ours $(date -Is)"
      pkill -TERM -P $p1; pkill -TERM -P $p2; pkill -TERM -P $p3; pkill -TERM -P $p4
      kill -TERM $p1 $p2 $p3 $p4 2>/dev/null
      touch "$ROOT/out_vcam2/GUARD_KILLED"
      break
    fi
    sleep 20
  done
) &
guard=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
wait $p4; r4=$?
kill $guard 2>/dev/null
echo "=== H vcam strengthen end $(date -Is) rc vcamw10=$r1 vcamevery=$r2 vcam768=$r3 vcamcap35=$r4 ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv,noheader
du -sh "$ROOT"
