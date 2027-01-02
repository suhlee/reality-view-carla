#!/bin/bash
DIR=$HOME/suhlee/ad-redo-20270102
SRC=$HOME/suhlee/ad-observed-memory-20270102/out_on
cd "$DIR" || exit 1
exec 9>runner.lock; flock -n 9 || { echo "already running"; exit 1; }
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN AD redo three arms memory_only(never-seen gray127, gen OFF)/gen_only(no memory fill/branch/hint, whole hole gen)/combined(memory fill+never-seen gen) x layer ON/OFF, 500steps accum2 seed1 dropout0.25 parts both rgb1.0 geom2.0 composite=no_feather observed fixed ego separate harmonic/feather removed, spatial channel memory/geometry, controls branch remove/far-shuffle in eval arms, gate eval15 0.6888 edge80 disp50 no-drop, never-seen handling+ratio recorded per arm, diagnostic3 BLOCKED sub2 no aligned cache (semantic-only not substituted), 768x432 cache NOT native1920, output home NVMe" >> runner.log
for mode in memory_only gen_only combined; do
 for layer in on off; do
  out=$DIR/out_${mode}_$layer
  mkdir -p "$out"
  for f in MEMORY_DONE.json memory_rgb.npy memory_valid.npy memory_filled.npy latent_memory_filled.npy; do
    [ -e "$out/$f" ] || cp "$SRC/$f" "$out/$f"
  done
  echo "ARM_START $mode layer=$layer $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u "$DIR/ad_probe.py" --ad-mode $mode --parts both --layer $layer --rgb-weight 1.0 --geom-weight 2.0 --composite no_feather --steps 500 --accum 2 --seed 1 --dropout 0.25 --out "$out" > out_${mode}_$layer.log 2>&1
  echo "ARM_EXIT $mode $layer $? $(date -Is)" >> runner.log
 done
done
echo "RUNNER_DONE $(date -Is)" >> runner.log
