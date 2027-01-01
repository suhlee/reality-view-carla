#!/bin/sh
# C2 runner (main queue front, Lee order via parent 2027-01-01).
# C position-loss + unobserved separation + many-info separate branches.
# Waits for a truly idle GPU (no CARLA, no other experiment python,
# free>=7000MiB) before starting; never contends with collection.
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/c2-20270101
mkdir -p "$OUT/logs" "$OUT/media-on" "$OUT/media-off"
LOG="$OUT/queue_c2.log"
exec 9>"$OUT/.lock"
if ! flock -n 9; then echo "C2_ALREADY_RUNNING $(date -Is)" >> "$LOG"; exit 0; fi
PY="venv-sdxl/bin/python -u c2_experiment.py"
echo "C2_RUNNER_START $(date -Is) pid=$$ design=c_posloss_unobserved_sep_raw_geometry_timepose_layer_on_off_ego_separate_hole_boundary gen768_first_not1920 gate_rep15_0.5589_edge80_disp50_nodrop" >> "$LOG"
# --- wait for idle (max ~2h), checking every 30s ---
wait_idle() {
waited=0
while :; do
  carla=$(pgrep -f CarlaUnreal-Linux-Shipping | wc -l)
  exp=$(ps -eo comm=,args= | awk '$1 ~ /^python/ && $0 ~ /(_experiment|collect_)/ && $0 !~ /c2_experiment/' | wc -l)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "$carla" = "0" ] && [ "$exp" = "0" ] && [ "$free" -ge 7000 ]; then break; fi
  echo "C2_WAIT_IDLE $(date -Is) carla=$carla exp_py=$exp gpu_free_mib=$free waited_s=$waited" >> "$LOG"
  if [ "$waited" -ge 7200 ]; then echo "C2_WAIT_TIMEOUT $(date -Is)" >> "$LOG"; exit 46; fi
  sleep 30; waited=$((waited+30))
done
echo "C2_IDLE_CONFIRMED $(date -Is) gpu_free_mib=$free" >> "$LOG"
}
wait_idle
run() { name="$1"; shift; echo "ITEM_START $name $(date -Is)" >> "$LOG"; "$@" > "$OUT/logs/$name.log" 2>&1; code=$?; echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"; return $code; }
# semantic/instance/actor-box diagnostic arm: blocked without aligned cache
run semantic_diag $PY semantic-diag
echo "C2_SEMANTIC_DIAG_EXIT $? recorded_blocked_if_3 $(date -Is)" >> "$LOG"
# token-collapse pre-training diagnostics gate (cosine>=0.99 blocks main train)
run diag768 $PY train --width 768 --layer-inject on --steps 0 --diag-only --out "$OUT/diag768"
code=$?
if [ "$code" != "0" ]; then echo "C2_BLOCKED_DIAG code=$code $(date -Is) see logs/diag768.log" >> "$LOG"; exit "$code"; fi
run_arm() {
  w="$1"; li="$2"
  wait_idle
  run "smoke${w}_${li}_train" $PY train --width "$w" --layer-inject "$li" --steps 2 --out "$OUT/smoke${w}-${li}-train" || return 42
  run "smoke${w}_${li}_eval" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/smoke${w}-${li}-train" --out "$OUT/smoke${w}-${li}-eval" --pair-set eval15 --mode fusion --seed 0 --limit 3 || return 42
  python3 - "$OUT/smoke${w}-${li}-eval/metrics.json" <<'PYEOF' || return 42
import json, math, sys
m=json.load(open(sys.argv[1])); std=sum(r['after']['image_std'] for r in m['pairs'])/len(m['pairs']); ssim=m['summary']['ssim']
print('smoke check', {'ssim':ssim,'image_std':std})
if not math.isfinite(ssim) or std <= 5: raise SystemExit('collapse')
PYEOF
  run "train${w}_${li}" $PY train --width "$w" --layer-inject "$li" --steps 2424 --out "$OUT/train${w}-${li}" || return 44
  run "eval${w}_${li}_fusion_s0" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/train${w}-${li}" --out "$OUT/eval${w}-${li}-fusion-s0" --pair-set eval15 --mode fusion --seed 0 || return 43
  run "eval${w}_${li}_fusion_s1" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/train${w}-${li}" --out "$OUT/eval${w}-${li}-fusion-s1" --pair-set eval15 --mode fusion --seed 1 || return 43
  run "disp${w}_${li}_fusion" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/train${w}-${li}" --out "$OUT/disp${w}-${li}-fusion" --pair-set disp50 --mode fusion --seed 0 || return 43
  for branch in raw geometry pose all; do
    run "eval${w}_${li}_remove_${branch}" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/train${w}-${li}" --out "$OUT/eval${w}-${li}-remove-${branch}" --pair-set eval15 --mode "remove_${branch}" --seed 0 || return 43
    run "eval${w}_${li}_shuffle_${branch}" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/train${w}-${li}" --out "$OUT/eval${w}-${li}-shuffle-${branch}" --pair-set eval15 --mode "shuffle_${branch}" --seed 0 || return 43
  done
  run "eval${w}_${li}_perturb_pose" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/train${w}-${li}" --out "$OUT/eval${w}-${li}-perturb-pose" --pair-set eval15 --mode perturb_pose --seed 0 || return 43
  run "eval${w}_${li}_nofix" $PY eval --width "$w" --layer-inject "$li" --train-out "$OUT/train${w}-${li}" --out "$OUT/eval${w}-${li}-nofix" --pair-set eval15 --mode nofix --seed 0 || return 43
  run "media${w}_${li}" $PY media --eval-dir "$OUT/eval${w}-${li}-fusion-s0" --disp-dir "$OUT/disp${w}-${li}-fusion" --outdir "$OUT/media-${li}" || return 43
  echo "C2_ARM_DONE width=$w layer=$li $(date -Is)" >> "$LOG"; return 0
}
run_both() { run_arm "$1" on || return $?; run_arm "$1" off || return $?; return 0; }
if run_both 768; then echo "C2_DONE width=768 layer_on_off $(date -Is)" >> "$LOG";
else code=$?; echo "C2_768_FAILED code=$code $(date -Is) measured_failure_in_logs" >> "$LOG";
  if [ "$code" = "42" ]; then
    echo "C2_FALLBACK_512 labelled_main8gb_not1920 $(date -Is)" >> "$LOG"
    if run_both 512; then echo "C2_DONE width=512_fallback layer_on_off $(date -Is)" >> "$LOG";
    else echo "C2_512_FAILED code=$? $(date -Is)" >> "$LOG"; exit 45; fi
  else echo "C2_STOPPED_NON_FALLBACK code=$code $(date -Is)" >> "$LOG"; exit "$code"; fi
fi
