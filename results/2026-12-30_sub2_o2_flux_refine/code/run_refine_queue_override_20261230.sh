#!/usr/bin/env bash
# O2 FLUX refine GPU queue - ONE-TIME VRAM exception (Lee 2026-12-30 01:57 KST).
# Standing sub2 start rule unchanged: used <= 48943MiB (free >=50%).
# This run only: start allowed while used <= 52000MiB (measured ~50022MiB).
# Guard unchanged: free < 6144MiB stops only our pgid.
# Collision prevention: wait until H vcam1024 watcher is absent before starting.
set -uo pipefail
ROOT=/mnt/hdd/suhlee/o2-flux-refine-20261230
PY=~/carla-work/venv-sdxl/bin/python
export SSL_CERT_FILE=/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem
export REQUESTS_CA_BUNDLE=/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem
export HF_HOME=/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache
cd "$ROOT"
exec 9>logs/refine_queue.lock
if ! flock -n 9; then echo "already running"; exit 0; fi
log(){ echo "$(date '+%F %T %Z') $*" | tee -a logs/refine_queue.log; }
used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
free(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
log "REFINE_QUEUE_OVERRIDE_START used=$(used)MiB free=$(free)MiB limit_used=52000 standing_limit=48943 exception=lee_20261230_0157"
while pgrep -f "run_h_vcam1024[.]sh" >/dev/null; do
  log "wait_h_watcher_absent used=$(used)MiB free=$(free)MiB"
  sleep 10
done
while [ "$(used)" -gt 52000 ]; do
  log "wait_vram_override used=$(used)MiB free=$(free)MiB limit=52000"
  sleep 30
done
log "vram override ok used=$(used)MiB free=$(free)MiB starting o2_flux_refine_gpu"
setsid "$PY" code/o2_flux_refine_gpu.py > logs/gpu_refine.log 2>&1 &
pid=$!
log "GPU_STAGE pid=$pid guard_free_lt=6144MiB"
guard=0
while kill -0 "$pid" 2>/dev/null; do
  f=$(free)
  if [ "$f" -lt 6144 ]; then
    log "GUARD_STOP free=${f}MiB killing_own_pgid=$pid"
    kill -TERM -"$pid" 2>/dev/null; sleep 10; kill -KILL -"$pid" 2>/dev/null
    guard=1; break
  fi
  sleep 5
done
wait "$pid" 2>/dev/null; rc=$?
[ "$guard" -eq 1 ] && rc=124
log "GPU_STAGE rc=$rc used=$(used)MiB free=$(free)MiB"
tail -5 logs/gpu_refine.log | tee -a logs/refine_queue.log
log "REFINE_QUEUE_DONE rc=$rc"
exit $rc
