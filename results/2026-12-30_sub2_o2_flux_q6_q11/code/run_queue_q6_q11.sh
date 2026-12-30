#!/bin/bash
# Q6-Q11 sequential after Q5. Wait Q5 done + o2best FLUX done + VRAM free>=30%.
ROOT=/mnt/hdd/suhlee/o2-flux-queue-20261230
mkdir -p "$ROOT/logs" "$ROOT/q6_lpips"
echo "Q6Q11_WAIT_START $(date '+%F %T %Z')" >> "$ROOT/logs/q6_q11.log"
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader | awk '{print $1}')
  if pgrep -f "o2best_flux_videos.py" > /dev/null; then
    echo "$(date '+%T') wait o2best free=${free}MiB" >> "$ROOT/logs/q6_q11.log"
  elif pgrep -f "q5_learned_condition.py|run_queue_q5.sh" > /dev/null; then
    echo "$(date '+%T') wait q5 free=${free}MiB" >> "$ROOT/logs/q6_q11.log"
  elif [ "$free" -ge 29366 ]; then
    break
  else
    echo "$(date '+%T') wait vram free=${free}MiB" >> "$ROOT/logs/q6_q11.log"
  fi
  sleep 60
done
echo "Q6Q11_START $(date '+%F %T %Z') free=${free}MiB" >> "$ROOT/logs/q6_q11.log"
export SSL_CERT_FILE=/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem
export REQUESTS_CA_BUNDLE=/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem
export HF_HOME=/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache
if [ ! -d "$ROOT/q6_lpips/pylibs/lpips" ]; then
  ~/carla-work/venv-sdxl/bin/pip install --quiet --target "$ROOT/q6_lpips/pylibs" lpips \
    >> "$ROOT/logs/q6_q11.log" 2>&1 || echo "LPIPS_INSTALL_FAILED" >> "$ROOT/logs/q6_q11.log"
fi
cd "$ROOT"
for phase in q6 q7 q8 q9 q10 q11; do
  case $phase in
    q6) sum="$ROOT/q6_lpips/summary_q6.json";;
    q7) sum="$ROOT/q7_uv/summary_q7.json";;
    q8) sum="$ROOT/q8_multiview/summary_q8.json";;
    q9) sum="$ROOT/q9_prompt/summary_q9.json";;
    q10) sum="$ROOT/q10_seed/summary_q10.json";;
    q11) sum="$ROOT/q11_sd3/summary_q11.json";;
  esac
  if [ -f "$sum" ]; then
    echo "PHASE_SKIP $phase summary exists" >> "$ROOT/logs/q6_q11.log"
    continue
  fi
  # re-wait VRAM rule between GPU phases (q6/q11 may be light/blocked)
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader | awk '{print $1}')
    [ "$free" -ge 29366 ] && break
    echo "$(date '+%T') wait vram before $phase free=${free}MiB" >> "$ROOT/logs/q6_q11.log"
    sleep 60
  done
  ~/carla-work/venv-sdxl/bin/python -u "$ROOT/code/q6_q11.py" --phase "$phase" \
    >> "$ROOT/logs/q6_q11.log" 2>&1
  echo "PHASE_EXIT $phase rc=$? $(date '+%F %T %Z')" >> "$ROOT/logs/q6_q11.log"
done
touch "$ROOT/Q6_Q11_DONE"
echo "Q6Q11_DONE $(date '+%F %T %Z')" >> "$ROOT/logs/q6_q11.log"
