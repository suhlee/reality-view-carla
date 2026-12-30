#!/usr/bin/env bash
# Lee 2026-12-29 23:17 KST: O2 FLUX one-time VRAM exception.
# Standing start rule (used <= 48943MiB) is unchanged; only the O2 stage
# starts immediately. Guard: if free VRAM < 6144MiB, stop only our stage
# process group. C FLUX stage returns to the normal wait_vram rule.
# Order preserved: 1 O2 FLUX, 2 C FLUX, 3 H resume (vcam1024).
set -uo pipefail
ROOT=/mnt/hdd/suhlee/c-flux-sd3-20261229
PY=~/carla-work/venv-sdxl/bin/python
export SSL_CERT_FILE=$ROOT/ca-bundle-lge.pem
export REQUESTS_CA_BUNDLE=$ROOT/ca-bundle-lge.pem
export HF_HOME=$ROOT/hf-cache
cd $ROOT
log(){ echo "$(date '+%F %T %Z') $*" | tee -a logs/flux_queue.log; }
vram_used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
vram_free(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
wait_vram(){
  while true; do
    USED=$(vram_used)
    if [ "$USED" -le 48943 ]; then log "vram ok used=${USED}MiB"; break; fi
    log "wait_vram used=${USED}MiB limit=48943"
    sleep 60
  done
}
# run_guarded <stage_name> <log_file> <cmd...>
# Returns stage rc, or 124 if the free<6GB guard stopped it.
run_guarded(){
  local name=$1; local slog=$2; shift 2
  setsid "$@" > "$slog" 2>&1 &
  local pid=$!
  log "STAGE $name pid=$pid used=$(vram_used)MiB free=$(vram_free)MiB guard_free_lt=6144MiB"
  local guard=0
  while kill -0 "$pid" 2>/dev/null; do
    local free
    free=$(vram_free)
    if [ "$free" -lt 6144 ]; then
      log "GUARD_STOP stage=$name free=${free}MiB lt=6144MiB killing_own_pgid=$pid"
      kill -TERM -"$pid" 2>/dev/null
      sleep 10
      kill -KILL -"$pid" 2>/dev/null
      guard=1
      break
    fi
    sleep 5
  done
  wait "$pid" 2>/dev/null; local rc=$?
  if [ "$guard" -eq 1 ]; then rc=124; fi
  log "STAGE $name rc=$rc used=$(vram_used)MiB free=$(vram_free)MiB"
  tail -3 "$slog" | tee -a logs/flux_queue.log
  return $rc
}
log "FLUX_QUEUE_OVERRIDE_START order=O2_FLUX(exception),C_FLUX(normal_rule),H_resume"
# Wait for the schnell weight download (pid recorded 2026-12-29 23:12 KST)
# so the pipeline does not race the snapshot download.
while [ -d /proc/1195981 ]; do
  log "wait_download pid=1195981"
  sleep 30
done
log "download done or absent; hf_cache=$(du -sh hf-cache 2>/dev/null | cut -f1)"
log "O2 one-time VRAM exception (Lee 2026-12-29 23:17 KST) used=$(vram_used)MiB free=$(vram_free)MiB start_rule_limit=48943 bypassed_once"
run_guarded o2_flux logs/o2_flux.log $PY code/o2_flux.py
rc=$?
if [ "$rc" -ne 0 ]; then
  log "FLUX_QUEUE_HALTED o2_flux rc=$rc; C_FLUX and H_resume not started"
  exit $rc
fi
wait_vram
run_guarded c_flux logs/c_flux.log $PY code/c_flux_probe.py
rc=$?
if [ "$rc" -ne 0 ]; then
  log "FLUX_QUEUE_HALTED c_flux rc=$rc; H_resume not started"
  exit $rc
fi
log "STAGE h_resume vcam1024 restart"
cd /mnt/hdd/suhlee/h-drivestudio-20261229
nohup bash code/run_h_vcam1024.sh > logs/h_vcam1024_resume_nohup.log 2>&1 &
log "FLUX_QUEUE_DONE h_vcam1024_pid=$!"
