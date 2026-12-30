#!/bin/bash
# Q12 lane-constraint loss: last in O2 queue, after Q6-Q11.
ROOT=/mnt/hdd/suhlee/o2-flux-queue-20261230
mkdir -p "$ROOT/logs" "$ROOT/q12_lane_loss"
echo "Q12_WAIT_START $(date '+%F %T %Z')" >> "$ROOT/logs/q12.log"
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader | awk '{print $1}')
  if pgrep -f "o2best_flux_videos.py|q5_learned_condition.py|run_queue_q5.sh|q6_q11.py|run_queue_q6_q11.sh" > /dev/null; then
    echo "$(date '+%T') wait prior free=${free}MiB" >> "$ROOT/logs/q12.log"
  elif [ "$free" -ge 29366 ]; then
    break
  else
    echo "$(date '+%T') wait vram free=${free}MiB" >> "$ROOT/logs/q12.log"
  fi
  sleep 60
done
echo "Q12_START $(date '+%F %T %Z') free=${free}MiB" >> "$ROOT/logs/q12.log"
cd "$ROOT"
~/carla-work/venv-sdxl/bin/python -u "$ROOT/code/q12_lane_loss.py" \
  >> "$ROOT/logs/q12.log" 2>&1
rc=$?
echo "Q12_EXIT rc=$rc $(date '+%F %T %Z')" >> "$ROOT/logs/q12.log"
if [ $rc -eq 0 ]; then touch "$ROOT/Q12_DONE"; fi
exit $rc
