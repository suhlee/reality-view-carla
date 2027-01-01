#!/bin/sh
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/f2-redo-20270102
mkdir -p "$OUT/logs"
LOG="$OUT/queue_f2_redo.log"
exec 9>"$OUT/.lock"
if ! flock -n 9; then
  echo "F2_REDO_ALREADY_RUNNING $(date -Is) pid=$$" >> "$LOG"
  exit 0
fi
echo "F2_REDO_START $(date -Is) pid=$$ hole_nointerp=1 dense_residual=e1+e2 steps=1500" >> "$LOG"
for layer in on off; do
  echo "ITEM_START f2_redo_$layer $(date -Is)" >> "$LOG"
  venv-sdxl/bin/python -u f2_redo_experiment.py \
    --arm "f2_redo_$layer" --layer-inject "$layer" \
    --steps 1500 --outdir "$OUT/$layer" > "$OUT/logs/$layer.log" 2>&1
  code=$?
  echo "ITEM_EXIT f2_redo_$layer $code $(date -Is)" >> "$LOG"
done
echo "F2_REDO_DONE $(date -Is)" >> "$LOG"
