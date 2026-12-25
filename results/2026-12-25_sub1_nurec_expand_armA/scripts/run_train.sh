#!/usr/bin/env bash
# usage: run_train.sh <config> <run_id> <log>
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
echo "pre gpu_util=${util}% apps: ${apps}"
if [ "$util" -gt 5 ] || [ -n "$apps" ]; then echo "GPU_BUSY jk 우선, 시작 안 함"; exit 3; fi
export INSTANT_NUREC_RUN_ID=$2
cd ~/carla-work/instant-nurec
date; echo "train start config=$1 run_id=$2"
.venv/bin/instant-nurec-train --config "$1"
echo "TRAIN_EXIT=$?"; date
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
