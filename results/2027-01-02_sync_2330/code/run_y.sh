#!/bin/bash
DIR=$HOME/suhlee/y-additive-20270102
SRC=$HOME/suhlee/ad-redo-20270102/out_combined_on
cd "$DIR" || exit 1
exec 9>runner.lock; flock -n 9 || { echo "already running"; exit 1; }
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN Y mainline ControlNet-style additive dual branch: fisheye raw tokens (internal slot memory) + output-aligned geometry, multi-scale additive dense residual spatial channel (raw dense=observed base RGB hole-zeroed + hole ch, geom dense=weak+base) vs crossattn vs FiLM same encoders, layer ON/OFF, inj cap sweep 0.05/0.15/0.30, 500steps accum2 seed1 dropout0.25 parts both rgb1.0 geom2.0 composite=no_feather observed fixed hole+boundary only ego separate harmonic/feather removed, branch remove/far-shuffle eval controls, diagnostic gate cosine<=0.95 abort>=0.99, diagnostic3 BLOCKED sub2 no aligned cache (semantic-only not substituted, Y diagnostic arm stays sub1), gate dSSIM>=0.01 edge>=80 disp50 no-drop, 768x432 cache NOT native1920, output home NVMe" >> runner.log
run_arm() {
  name=$1; inject=$2; layer=$3; cap=$4
  out=$DIR/out_$name
  mkdir -p "$out"
  for f in MEMORY_DONE.json memory_rgb.npy memory_valid.npy memory_filled.npy latent_memory_filled.npy LATENT_DONE.json latent_base.npy latent_gt.npy prompt_embeds.pt; do
    [ -e "$out/$f" ] || cp -al "$SRC/$f" "$out/$f" 2>/dev/null || cp "$SRC/$f" "$out/$f"
  done
  echo "ARM_START $name inject=$inject layer=$layer cap=$cap $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u "$DIR/y_probe.py" --ad-mode gen_only --inject $inject --layer $layer --inj-cap $cap --parts both --rgb-weight 1.0 --geom-weight 2.0 --composite no_feather --steps 500 --accum 2 --seed 1 --dropout 0.25 --out "$out" > out_$name.log 2>&1
  echo "ARM_EXIT $name $? $(date -Is)" >> runner.log
}
run_arm additive_on additive on 0.15
run_arm additive_off additive off 0.15
run_arm crossattn_on crossattn on 0.15
run_arm film_on film on 0.15
run_arm additive_cap005_on additive on 0.05
run_arm additive_cap030_on additive on 0.30
echo "RUNNER_DONE $(date -Is)" >> runner.log
