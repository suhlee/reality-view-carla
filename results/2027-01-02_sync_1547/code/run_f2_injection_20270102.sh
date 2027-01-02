#!/bin/sh
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
unset PYTORCH_CUDA_ALLOC_CONF
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/f2-injection-20270102
mkdir -p "$OUT/logs"
LOG="$OUT/queue_f2_injection.log"
exec 9>"$OUT/.lock"
if ! flock -n 9; then
  echo "F2_INJECTION_ALREADY_RUNNING $(date -Is) pid=$$" >> "$LOG"
  exit 0
fi
echo "F2_INJECTION_START $(date -Is) pid=$$ hole_nointerp=1 expandable_segments=removed arms=geo_cap010_on,geo_cap025_on,geo_cap050_on,prev_selfroll_cap025_on,geo_cap025_off steps=1500" >> "$LOG"
run_arm() {
  name="$1"; shift
  echo "ITEM_START $name $(date -Is)" >> "$LOG"
  venv-sdxl/bin/python -u f2_injection_experiment.py --arm "$name" --steps 1500 --outdir "$OUT/$name" "$@" > "$OUT/logs/$name.log" 2>&1
  code=$?
  echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"
}
run_arm geo_cap010_on --layer-inject on --branches geo --inj-cap 0.10
run_arm geo_cap025_on --layer-inject on --branches geo --inj-cap 0.25
run_arm geo_cap050_on --layer-inject on --branches geo --inj-cap 0.50
run_arm prev_selfroll_cap025_on --layer-inject on --branches geo_prev --inj-cap 0.25 --self-rollout
run_arm geo_cap025_off --layer-inject off --branches geo --inj-cap 0.25
echo "F2_INJECTION_DONE $(date -Is)" >> "$LOG"
