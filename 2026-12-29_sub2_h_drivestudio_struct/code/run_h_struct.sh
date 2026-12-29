#!/usr/bin/env bash
set -u
ROOT=/mnt/hdd/suhlee/h-drivestudio-20261229
PY=$HOME/carla-work/venv-sdxl/bin/python
CODE=$ROOT/code/h_pvg_struct.py
RUNS=town15_clear,town10_rain,town10_clear,town12_clear,town12_cloudy,town10_disp
export H_ROOT=$ROOT H_OUT=out_struct
mkdir -p "$ROOT/out_struct" "$ROOT/logs"
LOG=$ROOT/logs/h_struct.log
exec >>"$LOG" 2>&1
echo "=== H struct start $(date -Is) ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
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
  if [ -f "$ROOT/out_struct/summary${tag}.json" ]; then
    echo "arm $name summary exists, skip"
    return 0
  fi
  "$PY" "$CODE" train --runs "$RUNS" --tag "$tag" --skip-existing "$@" && \
  "$PY" "$CODE" eval --runs "$RUNS" --tag "$tag" && \
  "$PY" "$CODE" media --tag "$tag" --label "H $name"
  echo "--- arm $name done rc=$? $(date -Is)"
}
run_arm scalecap20 --iters 20000 --scale-cap 0.20 &
p1=$!
run_arm reganiso --iters 20000 --reg-aniso &
p2=$!
run_arm vcam --iters 20000 --vcam-weight 0.5 &
p3=$!
# guard: 여유 VRAM 6GB 미만이면 우리 팔만 중단
(
  while kill -0 $p1 2>/dev/null || kill -0 $p2 2>/dev/null || kill -0 $p3 2>/dev/null; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free" -lt 6144 ]; then
      echo "GUARD free=${free}MiB kill ours $(date -Is)"
      pkill -TERM -P $p1; pkill -TERM -P $p2; pkill -TERM -P $p3
      kill -TERM $p1 $p2 $p3 2>/dev/null
      touch "$ROOT/out_struct/GUARD_KILLED"
      break
    fi
    sleep 20
  done
) &
guard=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
kill $guard 2>/dev/null
echo "=== H struct end $(date -Is) rc scalecap20=$r1 reganiso=$r2 vcam=$r3 ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
du -sh "$ROOT"
