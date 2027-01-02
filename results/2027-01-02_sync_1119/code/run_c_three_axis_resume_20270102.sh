#!/bin/sh
# Recovery 2027-01-02 daily step: ON train done 07:17, eval crashed NVML assert.
# Resume ON eval/controls/media, then Lee-ordered shortcut arm, then OFF, summarize.
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
# removed 2027-01-02: expandable_segments triggers NVML assert with driver mismatch
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/c-three-axis-20270102
LOG="$OUT/queue_c_three_axis.log"
PY="venv-sdxl/bin/python -u c_three_axis_experiment.py"
exec 9>"$OUT/.lock"
if ! flock -n 9; then echo "C_RESUME_ALREADY_RUNNING $(date -Is)" >> "$LOG"; exit 0; fi
echo "C_RESUME_START $(date -Is) pid=$$ reason=on_eval_nvml_assert_0717" >> "$LOG"
run() { name="$1"; shift; echo "ITEM_START $name $(date -Is)" >> "$LOG"; "$@" > "$OUT/logs/$name.log" 2>&1; code=$?; echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"; return $code; }
fail() { echo "C_THREE_AXIS_FAIL $1 $(date -Is)" >> "$LOG"; exit 1; }
# ON remainder (train already done, do not retrain)
run on_eval15_s0 $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --train-out "$OUT/on-train" --out "$OUT/on-eval15-s0" --pair-set eval15 --seed 0 || fail on_eval15_s0
run on_eval15_s1 $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --train-out "$OUT/on-train" --out "$OUT/on-eval15-s1" --pair-set eval15 --seed 1 || fail on_eval15_s1
run on_disp50 $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --train-out "$OUT/on-train" --out "$OUT/on-disp50" --pair-set disp50 --seed 0 || fail on_disp50
for ctrl in zero_extra shuffle_extra zero_base shuffle_base; do
  run "on_${ctrl}15" $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --control "$ctrl" --train-out "$OUT/on-train" --out "$OUT/on-${ctrl}15" --pair-set eval15 --seed 0 || fail "on_$ctrl"
done
for scale in 0.5 1.5; do
  run "on_fusion$scale" $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --extra-scale "$scale" --train-out "$OUT/on-train" --out "$OUT/on-fusion$scale" --pair-set eval15 --seed 0 || fail "on_fusion$scale"
done
run on_media $PY media-ce --eval15-dir "$OUT/on-eval15-s0" --disp-dir "$OUT/on-disp50" --outdir "$OUT/media" --name "c_three_axis_on" --label "c_three_axis_on" || fail on_media
echo "ARM_DONE c_three_axis_on $(date -Is)" >> "$LOG"
# shortcut arm (Lee 2027-01-02: base_scale 0.25, hole_loss_weight 9.0)
run shortcut_train $PY c-train --mode dedicated --oversample --layer-inject on --hole-nointerp --steps 2424 --base-scale 0.25 --hole-loss-weight 9.0 --out "$OUT/shortcut-train" || fail shortcut_train
run shortcut_eval15_s0 $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --base-scale 0.25 --train-out "$OUT/shortcut-train" --out "$OUT/shortcut-eval15-s0" --pair-set eval15 --seed 0 || fail shortcut_eval15_s0
run shortcut_eval15_s1 $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --base-scale 0.25 --train-out "$OUT/shortcut-train" --out "$OUT/shortcut-eval15-s1" --pair-set eval15 --seed 1 || fail shortcut_eval15_s1
run shortcut_disp50 $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --base-scale 0.25 --train-out "$OUT/shortcut-train" --out "$OUT/shortcut-disp50" --pair-set disp50 --seed 0 || fail shortcut_disp50
for ctrl in zero_extra shuffle_extra zero_base shuffle_base; do
  run "shortcut_${ctrl}15" $PY c-eval --mode dedicated --layer-inject on --hole-nointerp --base-scale 0.25 --control "$ctrl" --train-out "$OUT/shortcut-train" --out "$OUT/shortcut-${ctrl}15" --pair-set eval15 --seed 0 || fail "shortcut_$ctrl"
done
run shortcut_media $PY media-ce --eval15-dir "$OUT/shortcut-eval15-s0" --disp-dir "$OUT/shortcut-disp50" --outdir "$OUT/media" --name "c_three_axis_shortcut" --label "c_three_axis_shortcut" || fail shortcut_media
echo "ARM_DONE c_three_axis_shortcut $(date -Is)" >> "$LOG"
# OFF arm
run off_train $PY c-train --mode dedicated --oversample --layer-inject off --hole-nointerp --steps 2424 --out "$OUT/off-train" || fail off_train
run off_eval15_s0 $PY c-eval --mode dedicated --layer-inject off --hole-nointerp --train-out "$OUT/off-train" --out "$OUT/off-eval15-s0" --pair-set eval15 --seed 0 || fail off_eval15_s0
run off_eval15_s1 $PY c-eval --mode dedicated --layer-inject off --hole-nointerp --train-out "$OUT/off-train" --out "$OUT/off-eval15-s1" --pair-set eval15 --seed 1 || fail off_eval15_s1
run off_disp50 $PY c-eval --mode dedicated --layer-inject off --hole-nointerp --train-out "$OUT/off-train" --out "$OUT/off-disp50" --pair-set disp50 --seed 0 || fail off_disp50
echo "OFF_CONTROLS_SKIPPED structural_identity residuals_zeroed $(date -Is)" >> "$LOG"
run off_media $PY media-ce --eval15-dir "$OUT/off-eval15-s0" --disp-dir "$OUT/off-disp50" --outdir "$OUT/media" --name "c_three_axis_off" --label "c_three_axis_off" || fail off_media
echo "ARM_DONE c_three_axis_off $(date -Is)" >> "$LOG"
run summarize $PY summarize --outdir "$OUT" || fail summarize
echo "C_THREE_AXIS_DONE $(date -Is)" >> "$LOG"
