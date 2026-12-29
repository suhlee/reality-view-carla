#!/usr/bin/env bash
set -u
ROOT=/mnt/hdd/suhlee/h-drivestudio-20261229
PY=$HOME/carla-work/venv-sdxl/bin/python
CODE=$ROOT/code/h_pvg_retry.py
RUNS=town15_clear,town10_rain,town10_clear,town12_clear,town12_cloudy,town10_disp
export H_ROOT=$ROOT H_OUT=out_retry
mkdir -p "$ROOT/out_retry" "$ROOT/logs"
LOG=$ROOT/logs/h_retry_screen.log
exec >>"$LOG" 2>&1
echo "=== H retry screen start $(date -Is) ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
# 시작 조건: VRAM 사용 50% 이하일 때만 시작 (다른 사용자 방해 금지)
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
  if [ -f "$ROOT/out_retry/summary${tag}.json" ]; then
    echo "arm $name summary exists, skip"
    return 0
  fi
  "$PY" "$CODE" train --runs "$RUNS" --tag "$tag" "$@" && \
  "$PY" "$CODE" eval --runs "$RUNS" --tag "$tag" && \
  "$PY" "$CODE" media --tag "$tag" --label "H $name"
  echo "--- arm $name done rc=$? $(date -Is)"
}
run_arm density700 --iters 20000 --cap 700000 --max-points 1200000 &
p1=$!
run_arm densify95 --iters 20000 --densify-q 0.95 --max-points 1200000 &
p2=$!
run_arm steps40k --iters 40000 &
p3=$!
run_arm res1920 --iters 20000 --train-w 1920 --train-h 1080 &
p4=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
wait $p4; r4=$?
echo "=== H retry screen end $(date -Is) rc density700=$r1 densify95=$r2 steps40k=$r3 res1920=$r4 ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
du -sh "$ROOT"
