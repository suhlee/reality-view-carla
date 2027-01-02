#!/bin/sh
# Lee 지시 2027-01-02 05:47 KST: C three-axis 지금 ON 팔 끝내고 다음 팔부터
# base shortcut 제거. OFF 팔은 잔차 0 구조라 약화가 무의미하므로, 다음 팔을
# shortcut 제거 팔(layer ON, base_scale 0.25, hole loss weight 9)로 바꾸고
# OFF 팔은 그 뒤에 그대로 유지해 층 주입 ON/OFF 대조를 보존한다.
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/c-three-axis-20270102
LOG="$OUT/queue_c_three_axis.log"
PY="venv-sdxl/bin/python -u c_three_axis_experiment.py"
START_LINES=$(wc -l < "$LOG")
echo "SHORTCUT_WATCHER_START $(date -Is) pid=$$" >> "$LOG"
while ! grep -q "ARM_DONE c_three_axis_on" "$LOG"; do
  if tail -n +"$((START_LINES + 2))" "$LOG" | grep -qE "C_THREE_AXIS_(FAIL|DONE)"; then
    echo "SHORTCUT_WATCHER_ABORT runner ended before ON arm done $(date -Is)" >> "$LOG"
    exit 0
  fi
  sleep 2
done
echo "SHORTCUT_SWITCH $(date -Is) ON arm done, stopping original runner before OFF" >> "$LOG"
pkill -f "run_c_three_axis_20270102.sh" 2>/dev/null
sleep 3
pkill -f "c_three_axis_experiment.py c-train .*off-train" 2>/dev/null
sleep 5
exec 9>"$OUT/.lock"
flock 9
run() {
  name="$1"; shift
  echo "ITEM_START $name $(date -Is)" >> "$LOG"
  "$@" > "$OUT/logs/$name.log" 2>&1
  code=$?
  echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"
  return $code
}
# shortcut 제거 팔 (다음 팔)
run shortcut_train $PY c-train --mode dedicated --oversample \
  --layer-inject on --hole-nointerp --steps 2424 \
  --base-scale 0.25 --hole-loss-weight 9.0 \
  --out "$OUT/shortcut-train" || { echo "C_THREE_AXIS_FAIL shortcut $(date -Is)" >> "$LOG"; exit 1; }
run shortcut_eval15_s0 $PY c-eval --mode dedicated --layer-inject on \
  --hole-nointerp --base-scale 0.25 --train-out "$OUT/shortcut-train" \
  --out "$OUT/shortcut-eval15-s0" --pair-set eval15 --seed 0 || exit 1
run shortcut_eval15_s1 $PY c-eval --mode dedicated --layer-inject on \
  --hole-nointerp --base-scale 0.25 --train-out "$OUT/shortcut-train" \
  --out "$OUT/shortcut-eval15-s1" --pair-set eval15 --seed 1 || exit 1
run shortcut_disp50 $PY c-eval --mode dedicated --layer-inject on \
  --hole-nointerp --base-scale 0.25 --train-out "$OUT/shortcut-train" \
  --out "$OUT/shortcut-disp50" --pair-set disp50 --seed 0 || exit 1
for ctrl in zero_extra shuffle_extra zero_base shuffle_base; do
  run "shortcut_${ctrl}15" $PY c-eval --mode dedicated --layer-inject on \
    --hole-nointerp --base-scale 0.25 --control "$ctrl" \
    --train-out "$OUT/shortcut-train" --out "$OUT/shortcut-${ctrl}15" \
    --pair-set eval15 --seed 0 || exit 1
done
run shortcut_media $PY media-ce --eval15-dir "$OUT/shortcut-eval15-s0" \
  --disp-dir "$OUT/shortcut-disp50" --outdir "$OUT/media" \
  --name "c_three_axis_shortcut" --label "c_three_axis_shortcut" || exit 1
echo "ARM_DONE c_three_axis_shortcut $(date -Is)" >> "$LOG"
# OFF 팔 유지 (층 주입 ON/OFF 대조 보존)
run off_train $PY c-train --mode dedicated --oversample \
  --layer-inject off --hole-nointerp --steps 2424 \
  --out "$OUT/off-train" || { echo "C_THREE_AXIS_FAIL off $(date -Is)" >> "$LOG"; exit 1; }
run off_eval15_s0 $PY c-eval --mode dedicated --layer-inject off \
  --hole-nointerp --train-out "$OUT/off-train" \
  --out "$OUT/off-eval15-s0" --pair-set eval15 --seed 0 || exit 1
run off_eval15_s1 $PY c-eval --mode dedicated --layer-inject off \
  --hole-nointerp --train-out "$OUT/off-train" \
  --out "$OUT/off-eval15-s1" --pair-set eval15 --seed 1 || exit 1
run off_disp50 $PY c-eval --mode dedicated --layer-inject off \
  --hole-nointerp --train-out "$OUT/off-train" \
  --out "$OUT/off-disp50" --pair-set disp50 --seed 0 || exit 1
echo "OFF_CONTROLS_SKIPPED structural_identity residuals_zeroed $(date -Is)" >> "$LOG"
run off_media $PY media-ce --eval15-dir "$OUT/off-eval15-s0" \
  --disp-dir "$OUT/off-disp50" --outdir "$OUT/media" \
  --name "c_three_axis_off" --label "c_three_axis_off" || exit 1
echo "ARM_DONE c_three_axis_off $(date -Is)" >> "$LOG"
run summarize $PY summarize --outdir "$OUT"
echo "C_THREE_AXIS_DONE $(date -Is)" >> "$LOG"
