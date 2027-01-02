#!/bin/bash
set -u
DIR=$HOME/suhlee/ad-observed-memory-20270102
cd "$DIR"
exec 9>"$DIR/runner.lock"
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN AD observed-memory priority (queue AA/AD common conditions, after AA done 2027-01-02 17:34:55): past same-run observed base renders lookback8 ECC ego-warped, warped-observed validity only, deterministic memory fill of hole&valid first, never-seen hole+boundary(dilate9) only generation, memory dedicated encoder RGB/valid/never-seen/hole 448 tokens + geometry dense x2 FiLM + pose separate + register + time, prev/generated screen not used as memory (no GT), layer ON then OFF 500steps accum2 seed1 dropout0.25 parts both memory_weight1.0 geom2.0 composite=no_feather observed+memory fixed ego separate no harmonic/feather; controls memory remove/far-shuffle disable/shuffle fill+branch, all remove/far-shuffle, branch remove/far-shuffle; judgement hole L1+gap primary evidence only fusion>remove AND >far-shuffle gate eval15 0.6888 edge80 disp50 no-drop; diagnostic gate cosine<=0.95 target >=0.99 abort adapter-output cosine injection RMS logged; semantic diagnostic-only instance/actor BLOCKED; 768x432 cache NOT native1920; output home NVMe HDD queue-append only VRAM 30pct rule other users untouched" >> runner.log
for layer in on off; do
  out=$DIR/out_$layer
  mkdir -p "$out"
  for f in LATENT_DONE.json latent_base.npy latent_gt.npy prompt_embeds.pt; do
    [ -e "$out/$f" ] || cp "$HOME/suhlee/aa-bev-query-20270102/out_on/$f" "$out/$f"
  done
  if [ "$layer" = off ]; then
    for f in MEMORY_DONE.json memory_rgb.npy memory_valid.npy memory_filled.npy latent_memory_filled.npy; do
      [ -e "$out/$f" ] || cp "$DIR/out_on/$f" "$out/$f"
    done
  fi
  echo "ARM_START ad layer=$layer $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u "$DIR/ad_probe.py" --parts both --layer $layer --rgb-weight 1.0 --geom-weight 2.0 --composite no_feather --steps 500 --accum 2 --seed 1 --dropout 0.25 --out "$out" > out_$layer.log 2>&1
  echo "ARM_EXIT ad $layer $? $(date -Is)" >> runner.log
done
echo "RUNNER_DONE $(date -Is)" >> runner.log
