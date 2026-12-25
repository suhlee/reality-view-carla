#!/usr/bin/env bash
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
bash $BASE/scripts/run_opacity.sh
bash $BASE/scripts/export_opacity.sh
bash $BASE/scripts/run_eval_opacity.sh
cd ~/carla-work/instant-nurec && .venv/bin/python $BASE/scripts/aggregate_opacity.py
echo DRIVER_OPACITY_ALL_DONE; date
