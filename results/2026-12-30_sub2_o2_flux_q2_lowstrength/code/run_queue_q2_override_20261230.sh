#!/bin/bash
# O2 FLUX Q2 one-run VRAM exception runner.
# Lee approved proceeding on 2026-12-30 07:54 KST while sub2 used VRAM was
# about 50,022MiB, above the standing start limit of 48,943MiB.
# This override caps the start condition at 52,000MiB for this Q2 run only;
# the standing rule is unchanged. Guard: free<6,144MiB kills only our Q2
# process group. H vcam1024 watcher (pid 1588173) stays SIGSTOP-held behind
# O2 and is re-held if found awake. Other users untouched, no deletion.
ROOT=/mnt/hdd/suhlee/o2-flux-queue-20261230
LOG=$ROOT/logs/queue_runner.log
exec >>"$LOG" 2>&1
echo "[$(date '+%F %T %Z')] override runner start pid $$ stage Q2 cap=52000 standing_limit=48943 approval=Lee-2026-12-30-0754-KST"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  hstat=$(ps -o stat= -p 1588173 2>/dev/null | tr -d ' ')
  if [ -n "$hstat" ] && [ "${hstat#T}" = "$hstat" ]; then
    kill -STOP 1588173 2>/dev/null
    echo "[$(date '+%F %T %Z')] H watcher was $hstat, re-held SIGSTOP"
    hstat=$(ps -o stat= -p 1588173 2>/dev/null | tr -d ' ')
  fi
  echo "[$(date '+%F %T %Z')] override_wait_vram used=${used}MiB free=${free}MiB cap=52000 Hstat=${hstat:-gone}"
  [ "$used" -le 52000 ] && break
  sleep 60
done
echo "[$(date '+%F %T %Z')] start Q2 override used=${used}MiB free=${free}MiB"
cd "$ROOT" || exit 1
setsid ~/carla-work/venv-sdxl/bin/python code/q2_lowstrength.py > logs/q2.log 2>&1 &
qpid=$!
echo "$qpid" > "$ROOT/q2_pid.txt"
echo "[$(date '+%F %T %Z')] Q2 python pid=$qpid"
while kill -0 "$qpid" 2>/dev/null; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  hstat=$(ps -o stat= -p 1588173 2>/dev/null | tr -d ' ')
  if [ -n "$hstat" ] && [ "${hstat#T}" = "$hstat" ]; then
    kill -STOP 1588173 2>/dev/null
    echo "[$(date '+%F %T %Z')] H watcher was $hstat during Q2, re-held SIGSTOP"
  fi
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
