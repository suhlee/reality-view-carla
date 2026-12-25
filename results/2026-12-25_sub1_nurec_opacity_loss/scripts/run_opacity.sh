#!/usr/bin/env bash
# 서브1 NuRec opacity/coverage loss arms: background 0.5 (weak) / 2.0 (official render_phase)
# init = phase1-expand100 last, same data100, 400step, paired vs expand_stage2 (background=0)
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
mkdir -p $BASE/logs
for arm in bg025; do
  echo "=== TRAIN $arm ==="; date
  bash $BASE/scripts/run_train.sh $BASE/scripts/carla_3cam504_render_expand100_${arm}.yaml phase2-expand100-${arm}-20261225 $BASE/logs/train_${arm}.log
  echo "TRAIN_${arm}_DONE rc=$?"; date
done
echo ALL_TRAIN_DONE; date
