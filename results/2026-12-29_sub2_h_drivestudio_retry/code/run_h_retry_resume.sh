#!/usr/bin/env bash
set -u
ROOT=/mnt/hdd/suhlee/h-drivestudio-20261229
PY=$HOME/carla-work/venv-sdxl/bin/python
CODE=$ROOT/code/h_pvg_retry.py
RUNS=town15_clear,town10_rain,town10_clear,town12_clear,town12_cloudy,town10_disp
export H_ROOT=$ROOT H_OUT=out_retry
LOG=$ROOT/logs/h_retry_screen.log
exec >>"$LOG" 2>&1
echo "=== H retry resume start $(date -Is) ==="
# Lee 이번 실행 한정 오버라이드: VRAM 여유 39.6% 이상이면 시작 가능.
# 재개 시작 조건은 여유 >=38,763MiB로 둔다. 실행 중 여유 <6,144MiB면
# guard가 우리 실험만 양보시킨다.
while :; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  echo "resume_wait_free free=${free}MiB $(date -Is)"
  [ "$free" -ge 38763 ] && break
  sleep 60
done
run_arm() {
  local name=$1; shift
  local tag=_$name
  echo "--- resume arm $name start $(date -Is) args: $*"
  if [ -f "$ROOT/out_retry/summary${tag}.json" ]; then
    echo "resume arm $name summary exists, skip"
    return 0
  fi
  "$PY" "$CODE" train --runs "$RUNS" --tag "$tag" --skip-existing "$@" && \
  "$PY" "$CODE" eval --runs "$RUNS" --tag "$tag" && \
  "$PY" "$CODE" media --tag "$tag" --label "H $name"
  local rc=$?
  echo "--- resume arm $name done rc=$rc $(date -Is)"
  return $rc
}
# 다른 사용자 VRAM 급증에 대비해 2개씩만 병렬 실행한다.
run_arm density700 --iters 20000 --cap 700000 --max-points 1200000 &
p1=$!
run_arm densify95 --iters 20000 --densify-q 0.95 --max-points 1200000 &
p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
run_arm res1920 --iters 20000 --train-w 1920 --train-h 1080 &
p3=$!
run_arm steps40k --iters 40000 &
p4=$!
wait $p3; r3=$?
wait $p4; r4=$?
echo "=== H retry resume end $(date -Is) rc density700=$r1 densify95=$r2 res1920=$r3 steps40k=$r4 ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv,noheader
du -sh "$ROOT"
