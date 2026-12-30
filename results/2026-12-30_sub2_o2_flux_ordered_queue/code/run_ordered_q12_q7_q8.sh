#!/bin/bash
# Ordered O2 queue (Lee 2026-12-30 16:30 KST): Q12 -> Q7 -> Q8 -> rest by effect.
# Rest order chosen by expected quality effect: Q10 seed ensemble (proven gain)
# -> Q9 prompt (guidance=0, weak) -> Q11 SD3 (gated/blocked) -> Q6 metric (no quality effect).
# Completed summaries are skipped, never rerun: Q7/Q8/Q6/Q11 already done 2026-12-30.
# Waits for o2best FLUX video (prior our work) and VRAM. Start rule >=30% free
# (29366MiB); FLUX phases wait >=45000MiB because pipe alone took 33.4GiB and
# Q9/Q10 OOM-failed at lower headroom. Other users' jobs are never touched.
ROOT=/mnt/hdd/suhlee/o2-flux-queue-20261230
LOG="$ROOT/logs/ordered_q12_q7_q8.log"
mkdir -p "$ROOT/logs"
export SSL_CERT_FILE=/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem
export REQUESTS_CA_BUNDLE=/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem
export HF_HOME=/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache
PY=~/carla-work/venv-sdxl/bin/python
echo "ORDERED_QUEUE_START $(date '+%F %T %Z') order=q12,q7,q8,q10,q9,q11,q6" >> "$LOG"

wait_ready() {
  need=$1; phase=$2
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader | awk '{print $1}')
    if pgrep -f "o2best_flux_videos.py" > /dev/null; then
      echo "$(date '+%T') wait o2best before $phase free=${free}MiB" >> "$LOG"
    elif pgrep -f "q12_lane_loss.py|q6_q11.py" > /dev/null; then
      echo "$(date '+%T') wait other-phase before $phase free=${free}MiB" >> "$LOG"
    elif [ "$free" -ge "$need" ]; then
      echo "$(date '+%T') ready $phase free=${free}MiB need=${need}MiB" >> "$LOG"
      break
    else
      echo "$(date '+%T') wait vram before $phase free=${free}MiB need=${need}MiB" >> "$LOG"
    fi
    sleep 60
  done
}

run_phase() {
  phase=$1; sum=$2; need=$3; shift 3
  if [ -f "$sum" ]; then
    echo "PHASE_SKIP $phase summary exists $sum" >> "$LOG"
    return 0
  fi
  attempt=1
  while [ $attempt -le 2 ]; do
    wait_ready "$need" "$phase"
    echo "PHASE_START $phase attempt=$attempt $(date '+%F %T %Z')" >> "$LOG"
    "$@" >> "$LOG" 2>&1
    rc=$?
    echo "PHASE_EXIT $phase attempt=$attempt rc=$rc $(date '+%F %T %Z')" >> "$LOG"
    if [ $rc -eq 0 ] && [ -f "$sum" ]; then return 0; fi
    attempt=$((attempt+1))
    need=50000
  done
  echo "PHASE_FAILED $phase" >> "$LOG"
  return 1
}

cd "$ROOT"
run_phase q12 "$ROOT/q12_lane_loss/summary_q12.json" 29366 "$PY" -u "$ROOT/code/q12_lane_loss.py"
run_phase q7  "$ROOT/q7_uv/summary_q7.json"          45000 "$PY" -u "$ROOT/code/q6_q11.py" --phase q7
run_phase q8  "$ROOT/q8_multiview/summary_q8.json"   45000 "$PY" -u "$ROOT/code/q6_q11.py" --phase q8
run_phase q10 "$ROOT/q10_seed/summary_q10.json"      45000 "$PY" -u "$ROOT/code/q6_q11.py" --phase q10
run_phase q9  "$ROOT/q9_prompt/summary_q9.json"      45000 "$PY" -u "$ROOT/code/q6_q11.py" --phase q9
run_phase q11 "$ROOT/q11_sd3/summary_q11.json"       29366 "$PY" -u "$ROOT/code/q6_q11.py" --phase q11
run_phase q6  "$ROOT/q6_lpips/summary_q6.json"       29366 "$PY" -u "$ROOT/code/q6_q11.py" --phase q6
touch "$ROOT/ORDERED_Q12_Q7_Q8_DONE"
echo "ORDERED_QUEUE_DONE $(date '+%F %T %Z')" >> "$LOG"
