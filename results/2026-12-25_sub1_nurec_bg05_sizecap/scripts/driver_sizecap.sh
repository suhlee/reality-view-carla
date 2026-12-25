#!/usr/bin/env bash
# 서브1 NuRec bg0.5 + size cap arms (cap020/cap015/cap010 effective metres).
# Same init/data/400step as bg05; only model.activations scale_max+shift differ.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
mkdir -p $BASE/logs
for arm in cap015 cap010 cap020; do
  echo "=== TRAIN bg05-$arm ==="; date
  bash $BASE/scripts/run_train.sh $BASE/scripts/carla_3cam504_render_expand100_bg05_${arm}.yaml \
    phase2-expand100-bg05-${arm}-20261225 $BASE/logs/train_bg05_${arm}.log
  echo "TRAIN_${arm}_DONE rc=$?"; date
done
echo ALL_TRAIN_DONE; date
