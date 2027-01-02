#!/bin/bash
DIR=$HOME/suhlee/u-prev-20270102
SRC=$HOME/suhlee/ad-redo-20270102/out_combined_on
cd "$DIR" || exit 1
exec 9>runner.lock; flock -n 9 || { echo "already running"; exit 1; }
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN U mainline rerun sub2: prev generated screen ego-motion warp + noise-mix generator start/hint only never adapter, fisheye raw + output-aligned geometry dedicated encoders additive dense residual spatial channel direct layer injection (common rule 2027-01-02: spatial channel, shortcut removal observed fixed hole+boundary only ego separate harmonic/feather removed, perturbation controls in eval, diagnostic gate), layer ON/OFF, inj cap 0.05/0.15/0.30, 500steps accum2 seed1 dropout0.25 rgb1.0 geom2.0 composite=no_feather, branch remove/far-shuffle/perturb eval controls, diagnostic3 BLOCKED sub2 no aligned cache semantic-only not substituted U diagnostic arm stays sub1, gate dSSIM>=0.01 edge>=80 disp50 no-drop hole metrics, 768x432 cache NOT native1920, output home NVMe" >> runner.log
run_arm() {
  name=$1; layer=$2; cap=$3
  out=$DIR/out_$name
  mkdir -p "$out"
  for f in MEMORY_DONE.json memory_rgb.npy memory_valid.npy memory_filled.npy latent_memory_filled.npy LATENT_DONE.json latent_base.npy latent_gt.npy prompt_embeds.pt; do
    [ -e "$out/$f" ] || cp -al "$SRC/$f" "$out/$f" 2>/dev/null || cp "$SRC/$f" "$out/$f"
  done
  echo "ARM_START $name layer=$layer cap=$cap $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u "$DIR/u_probe.py" --ad-mode gen_only --inject additive --layer $layer --inj-cap $cap --parts both --rgb-weight 1.0 --geom-weight 2.0 --composite no_feather --steps 500 --accum 2 --seed 1 --dropout 0.25 --out "$out" > out_$name.log 2>&1
  echo "ARM_EXIT $name $? $(date -Is)" >> runner.log
}
run_arm prev_on on 0.15
run_arm prev_off off 0.15
run_arm prev_cap005_on on 0.05
run_arm prev_cap030_on on 0.30
echo "RUNNER_DONE $(date -Is)" >> runner.log
