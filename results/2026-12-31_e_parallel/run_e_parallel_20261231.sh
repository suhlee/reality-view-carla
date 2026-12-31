#!/bin/sh
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/e-parallel-20261231
mkdir -p "$OUT/logs" "$OUT/media"
LOG="$OUT/queue_e_parallel.log"
PY="venv-sdxl/bin/python -u e_parallel_experiment.py"
echo "E_PARALLEL_START $(date -Is) pid=$$ order=E_parallel_now,B_parallel_next,F2_item6_after_B" >> "$LOG"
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
  run "smoke${w}_eval" $PY eval --width "$w" --train-out "$OUT/smoke${w}-train" --out "$OUT/smoke${w}-eval" --pair-set eval15 --mode fusion --seed 0 --limit 3 || return 42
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
  run "eval${w}_fusion_s0" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-fusion-s0" --pair-set eval15 --mode fusion --seed 0 || return 43
  run "eval${w}_fusion_s1" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-fusion-s1" --pair-set eval15 --mode fusion --seed 1 || return 43
  run "disp${w}_fusion" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/disp${w}-fusion" --pair-set disp50 --mode fusion --seed 0 || return 43
  for branch in raw geometry temporal diagnostic; do
    run "eval${w}_remove_${branch}" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-remove-${branch}" --pair-set eval15 --mode "remove_${branch}" --seed 0 || return 43
    run "eval${w}_shuffle_${branch}" $PY eval --width "$w" --train-out "$OUT/train${w}" --out "$OUT/eval${w}-shuffle-${branch}" --pair-set eval15 --mode "shuffle_${branch}" --seed 0 || return 43
  done
  run "media${w}" $PY media --eval-dir "$OUT/eval${w}-fusion-s0" --disp-dir "$OUT/disp${w}-fusion" --outdir "$OUT/media" || return 43
  echo "E_PARALLEL_ARM_DONE width=$w $(date -Is)" >> "$LOG"
  return 0
}
run prep $PY prep || { echo "E_PARALLEL_PREP_FAILED $(date -Is)" >> "$LOG"; exit 44; }
if run_arm 768; then
  echo "E_PARALLEL_DONE width=768 $(date -Is) next=B_parallel" >> "$LOG"
else
  code=$?
  echo "E_PARALLEL_768_FAILED code=$code $(date -Is) measured_failure_in_logs fallback=512" >> "$LOG"
  if [ "$code" = "42" ]; then
    if run_arm 512; then
      echo "E_PARALLEL_DONE width=512_fallback $(date -Is) next=B_parallel" >> "$LOG"
    else
      echo "E_PARALLEL_512_FAILED code=$? $(date -Is)" >> "$LOG"
      exit 45
    fi
  else
    echo "E_PARALLEL_STOPPED_NON_FALLBACK code=$code $(date -Is)" >> "$LOG"
    exit "$code"
  fi
done_marker=1
fi
