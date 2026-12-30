#!/usr/bin/env bash
# Backup: if gpu queue process disappears for any reason (incl. SIGKILL,
# where its EXIT trap cannot run), SIGCONT the paused H watcher so H is
# never left stopped. Harmless if queue already resumed H.
set -u
ROOT=/mnt/hdd/suhlee/o2-flux-next-20261230
exec >>"$ROOT/logs/gpu_watchdog.log" 2>&1
qpid=$(cat "$ROOT/gpu_queue_pid.txt" 2>/dev/null || echo "")
hpid=$(cat "$ROOT/gpu_h_pid.txt" 2>/dev/null || echo "")
echo "watchdog start $(date -Is) queue=$qpid h=$hpid"
while [ -n "$qpid" ] && [ -d "/proc/$qpid" ] && \
      tr '\0' ' ' < "/proc/$qpid/cmdline" 2>/dev/null | grep -q gpu_run_queue; do
  sleep 30
done
if [ -n "$hpid" ] && [ -d "/proc/$hpid" ] && \
   tr '\0' ' ' < "/proc/$hpid/cmdline" 2>/dev/null | grep -q run_h_vcam1024; then
  kill -CONT "$hpid" 2>/dev/null
  echo "watchdog resumed H pid=$hpid $(date -Is)"
fi
echo "watchdog end $(date -Is)"
