#!/usr/bin/env bash
# O2 FLUX next queue (sub2). Runs BEFORE H vcam1024 resume per Lee order
# 2026-12-29 23:02 (O2 FLUX -> C FLUX -> H). H watcher is SIGSTOP-paused
# (not cancelled/deleted; original script backed up in this dir) and is
# SIGCONT-resumed by this queue on exit, plus by gpu_resume_watchdog.sh
# if this queue dies abnormally.
# Start condition: VRAM used <= 52000 MiB (sub2 Lee one-run GPU-use approval 2026-12-30 02:35 KST, standing rule unchanged).
# Guard: free < 6144 MiB -> kill only our python. Other users untouched.
set -u
ROOT=/mnt/hdd/suhlee/o2-flux-next-20261230
PY=$HOME/carla-work/venv-sdxl/bin/python
mkdir -p "$ROOT/logs"
exec >>"$ROOT/logs/gpu_queue.log" 2>&1
echo "=== gpu queue start $(date -Is) pid=$$ ==="
exec 9>"$ROOT/gpu_queue.lock"
if ! flock -n 9; then echo "another gpu queue holds lock, exit"; exit 0; fi

resume_h() {
  if [ -f "$ROOT/gpu_h_pid.txt" ]; then
    hpid=$(cat "$ROOT/gpu_h_pid.txt")
    if [ -d "/proc/$hpid" ] && tr '\0' ' ' < "/proc/$hpid/cmdline" | grep -q run_h_vcam1024; then
      kill -CONT "$hpid" 2>/dev/null
      echo "resumed H watcher pid=$hpid $(date -Is)"
    fi
  fi
}
trap resume_h EXIT

while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  echo "wait_vram used=${used}MiB $(date -Is)"
  [ "$used" -le 52000 ] && break
  sleep 30
done
echo "vram ok used=${used}MiB $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv,noheader

nice -n 5 "$PY" "$ROOT/code/gpu_o2_flux_next.py" >>"$ROOT/logs/gpu_next.log" 2>&1 &
child=$!
echo "python pid=$child"
(
  while kill -0 $child 2>/dev/null; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free" -lt 6144 ]; then
      echo "GUARD free=${free}MiB kill ours pid=$child $(date -Is)"
      kill -TERM $child 2>/dev/null
      touch "$ROOT/GUARD_KILLED"
      break
    fi
    sleep 20
  done
) &
guard=$!
wait $child; rc=$?
kill $guard 2>/dev/null
echo "=== gpu queue end $(date -Is) rc=$rc ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv,noheader
ls -lh "$ROOT"/gpu_summary.json "$ROOT"/gpu_media_* 2>/dev/null
touch "$ROOT/GPU_QUEUE_DONE"
