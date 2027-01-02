#!/bin/bash
set -u
DIR=$HOME/suhlee/x-reinforce-rerun-20270102
cd "$DIR"
exec 9>"$DIR/runner.lock"
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN X reinforce rerun hole-interpolation-removed (queue 2027-01-01 20:01 + priority 2027-01-02 11:04 item4, after AB): WanDrive channel restriction geometry dense x2+FiLM output-aligned, pose global, time register+flow, RGB dedicated encoder weight axis 0/0.25/1.0 x layer ON/OFF 6 arms 500steps accum2 seed1 dropout0.25 parts both, composite=no_feather hole+boundary gen100% observed fixed-copy ego Model3 separate, no harmonic/feather shortcut, judgement hole L1(hole_mae)+remove/far-shuffle gap primary + gate eval15 0.6888 edge80 disp50 no-drop, raw generation eval separate, prev generator-start/hint only never adapter (prev_none control included), token-collapse diag geom cosine<=0.95 target >=0.99 abort, branch remove/far-shuffle/counterfactual, evidence only fusion>remove AND fusion>far-shuffle, diag3 semantic/instance/actor BLOCKED no READY_3DIAG_ALIGNED no partial substitute, 768x432 cache NOT native1920, output home NVMe HDD full, gru untouched, VRAM 30pct start rule" >> runner.log
for spec in "rgblow 0.25 on" "rgblow 0.25 off" "rgb0 0.0 on" "rgb0 0.0 off" "rgbexist 1.0 on" "rgbexist 1.0 off"; do
  set -- $spec; name=$1; w=$2; layer=$3
  out=$DIR/out_${name}_${layer}_nofeather
  mkdir -p "$out"
  for f in LATENT_DONE.json PREV_CACHE_DONE.json latent_base.npy latent_gt.npy latent_prevgen.npy latent_prevwarp.npy prev_gen.npy warped_prev.npy prompt_embeds.pt; do
    [ -e "$out/$f" ] || cp /mnt/hdd/suhlee/x-reinforce-20270101/out_rgblow_on/$f "$out/$f"
  done
  echo "ARM_START $name rgb_weight=$w layer=$layer composite=no_feather $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u "$DIR/x_rerun.py" --parts both --layer $layer --rgb-weight $w --geom-weight 2.0 --composite no_feather --steps 500 --accum 2 --seed 1 --dropout 0.25 --out "$out" > out_${name}_${layer}_nofeather.log 2>&1
  echo "ARM_EXIT $name $layer $? $(date -Is)" >> runner.log
done
echo "RUNNER_DONE $(date -Is)" >> runner.log
