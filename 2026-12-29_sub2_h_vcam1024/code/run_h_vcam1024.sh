#!/usr/bin/env bash
# H안 감독 해상도 1024x576 강화 (Lee 승인 2026-12-29 21:57 KST)
# 순서: clear30 큐 종료 대기 -> VRAM used<=48943 대기 -> 2팔 병렬.
# 여유 VRAM<6GB면 우리 것만 종료. 다른 사용자 방해 금지, 삭제 없음.
set -u
ROOT=/mnt/hdd/suhlee/h-drivestudio-20261229
PY=$HOME/carla-work/venv-sdxl/bin/python
CODE=$ROOT/code/h_pvg_vcam2.py
RUNS=town15_clear,town10_rain,town10_clear,town12_clear,town12_cloudy,town10_disp
export H_ROOT=$ROOT H_OUT=out_vcam1024
mkdir -p "$ROOT/out_vcam1024" "$ROOT/logs"
LOG=$ROOT/logs/h_vcam1024.log
exec >>"$LOG" 2>&1
echo "=== H vcam1024 start $(date -Is) ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv,noheader
# 먼저 등록된 clear30 큐가 끝날 때까지 대기 (자기 자신 제외)
while pgrep -f "run_clear30[.]sh" >/dev/null; do
  echo "wait_clear30 $(date -Is)"
  sleep 60
done
echo "clear30 done $(date -Is)"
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
  if [ -f "$ROOT/out_vcam1024/summary${tag}.json" ]; then
    echo "arm $name summary exists, skip"
    return 0
  fi
  nice -n 5 "$PY" "$CODE" train --runs "$RUNS" --tag "$tag" --skip-existing "$@" && \
  nice -n 5 "$PY" "$CODE" eval --runs "$RUNS" --tag "$tag" && \
  nice -n 5 "$PY" "$CODE" media --tag "$tag" --label "H $name"
  echo "--- arm $name done rc=$? $(date -Is)"
}
run_arm vcam1024 --iters 20000 --vcam-weight 0.5 --vcam-w 1024 --vcam-h 576 --vcam-stride 2 &
p1=$!
run_arm vcam1024s1 --iters 20000 --vcam-weight 0.5 --vcam-w 1024 --vcam-h 576 --vcam-stride 1 &
p2=$!
(
  while kill -0 $p1 2>/dev/null || kill -0 $p2 2>/dev/null; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free" -lt 6144 ]; then
      echo "GUARD free=${free}MiB kill ours $(date -Is)"
      pkill -TERM -P $p1; pkill -TERM -P $p2
      kill -TERM $p1 $p2 2>/dev/null
      touch "$ROOT/out_vcam1024/GUARD_KILLED"
      break
    fi
    sleep 20
  done
) &
guard=$!
wait $p1; r1=$?
wait $p2; r2=$?
kill $guard 2>/dev/null
echo "=== H vcam1024 end $(date -Is) rc vcam1024=$r1 vcam1024s1=$r2 ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv,noheader
du -sh "$ROOT/out_vcam1024"
ls -lh "$ROOT/out_vcam1024"/summary_vcam1024*.json "$ROOT/out_vcam1024"/contact_gt_base_h_vcam1024*.jpg "$ROOT/out_vcam1024"/gt_vs_h_vcam1024*.mp4 2>/dev/null
