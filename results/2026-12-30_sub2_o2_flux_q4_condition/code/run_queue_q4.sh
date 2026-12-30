#!/bin/bash
# O2 FLUX Q4 runner: standing VRAM rule used<=48943MiB (Q2 exception does
# NOT carry over). H watcher 1588173 held SIGSTOP behind O2, re-held if
# awake. Guard free<6144MiB kills only our Q4 group. No deletion.
ROOT=/mnt/hdd/suhlee/o2-flux-queue-20261230
exec >>"$ROOT/logs/queue_runner.log" 2>&1
echo "[$(date '+%F %T %Z')] Q4 runner start pid $$ standing_limit=48943"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  hstat=$(ps -o stat= -p 1588173 2>/dev/null | tr -d ' ')
  if [ -n "$hstat" ] && [ "${hstat#T}" = "$hstat" ]; then
    kill -STOP 1588173 2>/dev/null; echo "[$(date '+%F %T %Z')] H watcher re-held SIGSTOP"
  fi
  echo "[$(date '+%F %T %Z')] Q4_wait_vram used=${used}MiB free=${free}MiB Hstat=${hstat:-gone}"
  [ "$used" -le 48943 ] && break
  sleep 60
done
echo "[$(date '+%F %T %Z')] start Q4 used=${used}MiB free=${free}MiB"
cd "$ROOT" || exit 1
setsid ~/carla-work/venv-sdxl/bin/python code/q4_condition.py > logs/q4.log 2>&1 &
qpid=$!; echo "$qpid" > "$ROOT/q4_pid.txt"
while kill -0 "$qpid" 2>/dev/null; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  hstat=$(ps -o stat= -p 1588173 2>/dev/null | tr -d ' ')
  if [ -n "$hstat" ] && [ "${hstat#T}" = "$hstat" ]; then kill -STOP 1588173 2>/dev/null; fi
  if [ "$free" -lt 6144 ]; then
    echo "[$(date '+%F %T %Z')] GUARD free=${free}MiB killing Q4 group $qpid"
    kill -TERM -"$qpid" 2>/dev/null; sleep 5; kill -KILL -"$qpid" 2>/dev/null
    echo Q4_GUARD_STOPPED > "$ROOT/Q4_GUARD_STOPPED"; exit 124
  fi
  sleep 20
done
wait "$qpid"; rc=$?
echo "[$(date '+%F %T %Z')] Q4 finished rc=$rc"
[ $rc -eq 0 ] && echo Q4_DONE > "$ROOT/Q4_DONE"
exit $rc
