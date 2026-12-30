#!/bin/bash
# Q5 runner: wait VRAM free >=30% (29366MiB) and prior O2-best FLUX done.
# Guard inside python stops only our work if free <6144MiB.
ROOT=/mnt/hdd/suhlee/o2-flux-queue-20261230
OUT=$ROOT/q5_learned_condition
mkdir -p "$OUT" "$ROOT/logs"
echo "Q5_WAIT_START $(date '+%F %T %Z')" >> "$ROOT/logs/q5.log"
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader | awk '{print $1}')
  if pgrep -f "o2best_flux_videos.py" > /dev/null; then
    echo "$(date '+%T') wait o2best_flux free=${free}MiB" >> "$ROOT/logs/q5.log"
  elif [ "$free" -ge 29366 ]; then
    break
  else
    echo "$(date '+%T') wait vram free=${free}MiB" >> "$ROOT/logs/q5.log"
  fi
  sleep 60
done
echo "Q5_START $(date '+%F %T %Z') free=${free}MiB" >> "$ROOT/logs/q5.log"
cd "$ROOT"
~/carla-work/venv-sdxl/bin/python -u "$ROOT/code/q5_learned_condition.py" \
  >> "$ROOT/logs/q5.log" 2>&1
rc=$?
echo "Q5_EXIT rc=$rc $(date '+%F %T %Z')" >> "$ROOT/logs/q5.log"
if [ $rc -eq 0 ]; then touch "$ROOT/Q5_DONE"; fi
exit $rc
