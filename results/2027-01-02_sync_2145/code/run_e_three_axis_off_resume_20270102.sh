#!/bin/sh
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
unset PYTORCH_CUDA_ALLOC_CONF
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/e-three-axis-20270102
mkdir -p "$OUT/logs" "$OUT/media"
LOG="$OUT/queue_e_three_axis.log"
PY="venv-sdxl/bin/python -u e_three_axis_experiment.py"
exec 9>"$OUT/.lock"
if ! flock -n 9; then echo "E_ALREADY_RUNNING $(date -Is)" >> "$LOG"; exit 0; fi
echo "E_THREE_AXIS_OFF_RESUME_START $(date -Is) pid=$$ expandable_segments=removed on_preserved=1" >> "$LOG"
run() { name="$1"; shift; echo "ITEM_START $name $(date -Is)" >> "$LOG"; "$@" > "$OUT/logs/$name.log" 2>&1; code=$?; echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"; return $code; }
fail() { echo "E_THREE_AXIS_FAIL $1 $(date -Is)" >> "$LOG"; exit 1; }
arm=off
run ${arm}_train $PY e-train --mode dedicated --contrastive --oversample --layer-inject $arm --hole-nointerp --steps 2424 --arm-name e_three_axis_$arm --out "$OUT/${arm}-train" || fail ${arm}_train
run ${arm}_eval15_s0 $PY e-eval --mode dedicated --layer-inject $arm --hole-nointerp --train-out "$OUT/${arm}-train" --out "$OUT/${arm}-eval15-s0" --pair-set eval15 --seed 0 || fail ${arm}_eval15_s0
run ${arm}_eval15_s1 $PY e-eval --mode dedicated --layer-inject $arm --hole-nointerp --train-out "$OUT/${arm}-train" --out "$OUT/${arm}-eval15-s1" --pair-set eval15 --seed 1 || fail ${arm}_eval15_s1
run ${arm}_disp50 $PY e-eval --mode dedicated --layer-inject $arm --hole-nointerp --train-out "$OUT/${arm}-train" --out "$OUT/${arm}-disp50" --pair-set disp50 --seed 0 || fail ${arm}_disp50
echo "OFF_CONTROLS_SKIPPED structural_identity residuals_zeroed $(date -Is)" >> "$LOG"
run ${arm}_media $PY media-ce --eval15-dir "$OUT/${arm}-eval15-s0" --disp-dir "$OUT/${arm}-disp50" --outdir "$OUT/media" --name "e_three_axis_$arm" --label "e_three_axis_$arm" || fail ${arm}_media
echo "ARM_DONE e_three_axis_$arm $(date -Is)" >> "$LOG"
echo "E_THREE_AXIS_DONE $(date -Is)" >> "$LOG"
