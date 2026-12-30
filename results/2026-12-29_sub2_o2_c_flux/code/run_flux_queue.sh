#!/usr/bin/env bash
# Lee 2026-12-29 23:02 KST: H pause -> queue behind. 1 O2 FLUX, 2 C FLUX, 3 H resume.
set -uo pipefail
ROOT=/mnt/hdd/suhlee/c-flux-sd3-20261229
PY=~/carla-work/venv-sdxl/bin/python
export SSL_CERT_FILE=$ROOT/ca-bundle-lge.pem
export REQUESTS_CA_BUNDLE=$ROOT/ca-bundle-lge.pem
export HF_HOME=$ROOT/hf-cache
cd $ROOT
log(){ echo "$(date '+%F %T %Z') $*" | tee -a logs/flux_queue.log; }
wait_vram(){
  while true; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$USED" -le 48943 ]; then log "vram ok used=${USED}MiB"; break; fi
    log "wait_vram used=${USED}MiB limit=48943"
    sleep 60
  done
}
log "FLUX_QUEUE_START order=O2_FLUX,C_FLUX,H_resume"
wait_vram
log "STAGE o2_flux start"
$PY code/o2_flux.py > logs/o2_flux.log 2>&1; rc=$?
log "STAGE o2_flux rc=$rc"; tail -3 logs/o2_flux.log
wait_vram
log "STAGE c_flux start"
$PY code/c_flux_probe.py > logs/c_flux.log 2>&1; rc=$?
log "STAGE c_flux rc=$rc"; tail -3 logs/c_flux.log
log "STAGE h_resume vcam1024 restart"
cd /mnt/hdd/suhlee/h-drivestudio-20261229
nohup bash code/run_h_vcam1024.sh > logs/h_vcam1024_resume_nohup.log 2>&1 &
log "FLUX_QUEUE_DONE h_vcam1024_pid=$!"
