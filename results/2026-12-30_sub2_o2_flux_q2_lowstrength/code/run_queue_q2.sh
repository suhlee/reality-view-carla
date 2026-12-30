#!/bin/bash
# O2 FLUX queue runner (Lee 2026-12-30 07:24 KST: from Q1 in order).
# Q1 done offline. This runner: Q2 GPU stage, waits for sub2 start rule
# (used VRAM <= 48943MiB), guard free<6144MiB kills only our process group.
# H vcam1024 watcher (pid 1588173) stays SIGSTOP-held behind O2 (Lee rule
# 2026-12-30 02:33 KST); re-held if found awake. Other users untouched.
ROOT=/mnt/hdd/suhlee/o2-flux-queue-20261230
LOG=$ROOT/logs/queue_runner.log
exec >>"$LOG" 2>&1
echo "[$(date '+%F %T %Z')] runner start pid $$ stage Q2"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  hstat=$(ps -o stat= -p 1588173 2>/dev/null | tr -d ' ')
  if [ -n "$hstat" ] && [ "${hstat#T}" = "$hstat" ]; then
    kill -STOP 1588173 2>/dev/null
    echo "[$(date '+%F %T %Z')] H watcher was $hstat, re-held SIGSTOP"
  fi
  echo "[$(date '+%F %T %Z')] wait_vram used=${used}MiB limit=48943 Hstat=${hstat:-gone}"
  [ "$used" -le 48943 ] && break
  sleep 60
done
echo "[$(date '+%F %T %Z')] start Q2 used=${used}MiB"
cd "$ROOT" || exit 1
setsid ~/carla-work/venv-sdxl/bin/python code/q2_lowstrength.py > logs/q2.log 2>&1 &
qpid=$!
echo "$qpid" > "$ROOT/q2_pid.txt"
while kill -0 "$qpid" 2>/dev/null; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -lt 6144 ]; then
    echo "[$(date '+%F %T %Z')] GUARD free=${free}MiB <6144, killing our Q2 group $qpid"
    kill -TERM -"$qpid" 2>/dev/null
    sleep 5; kill -KILL -"$qpid" 2>/dev/null
    echo "Q2_GUARD_STOPPED" > "$ROOT/Q2_GUARD_STOPPED"
    exit 124
  fi
  sleep 20
done
wait "$qpid"; rc=$?
echo "[$(date '+%F %T %Z')] Q2 finished rc=$rc"
[ $rc -eq 0 ] && echo "Q2_DONE" > "$ROOT/Q2_DONE"
exit $rc
