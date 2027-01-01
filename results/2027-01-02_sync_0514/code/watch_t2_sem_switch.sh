#!/usr/bin/env bash
set -u
ROOT=/mnt/data/suhlee/t-3d-space-20261230
LOG="$ROOT/logs/t2_20270102.log"
WLOG="$ROOT/logs/t2_sem_switch.log"
OLDPID=4111354
echo "$(date '+%F %T %Z') watcher start oldpid=$OLDPID" >> "$WLOG"
while ! grep -q "ARM TRAIN DONE t2_main_on" "$LOG"; do
  if ! kill -0 "$OLDPID" 2>/dev/null; then
    echo "$(date '+%F %T %Z') ABORT old process gone before main_on done" >> "$WLOG"
    exit 1
  fi
  sleep 2
done
if [ ! -f "$ROOT/out_t2_20270102/t2_main_on.pt" ]; then
  echo "$(date '+%F %T %Z') ABORT checkpoint missing" >> "$WLOG"
  exit 1
fi
echo "$(date '+%F %T %Z') main_on done, switching to semantic arms" >> "$WLOG"
kill "$OLDPID" 2>/dev/null
for i in $(seq 1 90); do
  kill -0 "$OLDPID" 2>/dev/null || break
  sleep 2
done
for i in $(seq 1 90); do
  if flock -n /tmp/t2_sub1.lock -c true 2>/dev/null; then break; fi
  sleep 2
done
cd "$ROOT" || exit 1
echo "$(date '+%F %T %Z') relaunch run_t2.sh (semantic from second arm)" >> "$LOG"
nohup code/run_t2.sh >> "$LOG" 2>&1 &
echo "$(date '+%F %T %Z') relaunched pid=$!" >> "$WLOG"
