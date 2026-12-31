#!/bin/sh
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/e2-20261231
mkdir -p "$OUT/logs" "$OUT/media"
LOG="$OUT/queue_e2.log"
PY="venv-sdxl/bin/python -u e2_experiment.py"
echo "E2_START $(date -Is) pid=$$ design=prev_warp_noise_generator_hint_raw_geometry_only_adapter_delivery_principles arms=1frame,seg8,seg8_latest" >> "$LOG"
run() {
  name="$1"; shift
  echo "ITEM_START $name $(date -Is)" >> "$LOG"
  "$@" > "$OUT/logs/$name.log" 2>&1
  code=$?
  echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"
  return $code
}
run_arm() {
  w="$1"
  run "smoke${w}_train" $PY train --width "$w" --steps 2 --out "$OUT/smoke${w}-train" || return 42
  run "smoke${w}_eval" $PY eval --width "$w" --train-out "$OUT/smoke${w}-train" --out "$OUT/smoke${w}-eval" --pair-set eval15 --mode seg8_latest --seed 0 --limit 3 || return 42
  python3 - "$OUT/smoke${w}-eval/metrics.json" <<'PYEOF' || return 42
import json, math, sys
m=json.load(open(sys.argv[1]))
std=sum(r['after']['image_std'] for r in m['pairs'])/len(m['pairs'])
ssim=m['summary']['ssim']
print('smoke check', {'ssim':ssim,'image_std':std})
if not math.isfinite(ssim) or std <= 5:
    raise SystemExit('collapse: non-finite SSIM or image_std<=5')
PYEOF
  run "train${w}" $PY train --width "$w" --steps 2424 --out "$OUT/train${w}" || return 42
  # 3-way comparison: 1-frame prev, 8-frame segment, seg8+latest layer injection
  run "eval${w}_1frame_s0" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-1frame-s0" --pair-set eval15 --mode fusion --seed 0 || return 43
  run "eval${w}_1frame_s1" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-1frame-s1" --pair-set eval15 --mode fusion --seed 1 || return 43
  run "eval${w}_seg8" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-seg8" --pair-set eval15 --mode seg8 --seed 0 || return 43
  run "eval${w}_seg8_latest" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-seg8-latest" --pair-set eval15 --mode seg8_latest --seed 0 || return 43
  run "disp${w}_1frame" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/disp${w}-1frame" --pair-set disp50 --mode fusion --seed 0 || return 43
  run "disp${w}_seg8" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/disp${w}-seg8" --pair-set disp50 --mode seg8 --seed 0 || return 43
  run "disp${w}_seg8_latest" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/disp${w}-seg8-latest" --pair-set disp50 --mode seg8_latest --seed 0 || return 43
  for branch in raw geometry all; do
    run "eval${w}_remove_${branch}" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-remove-${branch}" --pair-set eval15 --mode "remove_${branch}" --seed 0 || return 43
    run "eval${w}_shuffle_${branch}" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-shuffle-${branch}" --pair-set eval15 --mode "shuffle_${branch}" --seed 0 || return 43
  done
  for mode in prev_remove prev_shuffle prev_nowarp; do
    run "eval${w}_${mode}" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-${mode}" --pair-set eval15 --mode "$mode" --seed 0 || return 43
  done
  run "media${w}" $PY media --eval-dir "$OUT/eval${w}-seg8-latest" --disp-dir "$OUT/disp${w}-seg8-latest" --outdir "$OUT/media" || return 43
  echo "E2_ARM_DONE width=$w $(date -Is)" >> "$LOG"
  return 0
}
run prep $PY prep || { echo "E2_PREP_FAILED $(date -Is)" >> "$LOG"; exit 44; }
if run_arm 768; then
  echo "E2_DONE width=768 $(date -Is) next=C_parallel_position_loss" >> "$LOG"
else
  code=$?
  echo "E2_768_FAILED code=$code $(date -Is) measured_failure_in_logs fallback=512" >> "$LOG"
  if [ "$code" = "42" ]; then
    if run_arm 512; then
      echo "E2_DONE width=512_fallback $(date -Is) next=C_parallel_position_loss" >> "$LOG"
    else
      echo "E2_512_FAILED code=$? $(date -Is)" >> "$LOG"
      exit 45
    fi
  else
    echo "E2_STOPPED_NON_FALLBACK code=$code $(date -Is)" >> "$LOG"
    exit "$code"
  fi
fi
