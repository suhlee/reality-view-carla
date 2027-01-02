#!/bin/bash
cd ~/suhlee/o2-sem-dense-20270102
exec 9>runner.lock
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN O2 semantic adapter-channel re-experiment reduced probe (Lee 2027-01-02 09:01, X2 next queue): semantic_completed+uncertainty dense FiLM forced channel separate head from geometry dense, learned spatial resampler to 27x48 output token grid (not geometric projection, no output-view semantic cache/intrinsics in pcache), sem RMS cap sweep 0.05/0.15/0.30 layer ON + cap0.15 layer OFF (ctx only, dense inactive control), geom/attn cap 0.15, e1/e2 RMS pre/post recorded, pos-mean centering collapse fix (semantic cosine 0.990->0.583, dense 0.999->0.547 smoke), adapter-output cosine, observed fixed hole+boundary(dilate9) only, feather/harmonic removed, no prev hint, hole loss 1+9, ego separate, raw eval separate, sem_dense_off/only/remove/far-shuffle counterfactual, gate 0.6888 hole L1/gap, semantic diagnostic only instance/actor-box BLOCKED, 768x432 cache not native1920, rgb1.0 geom2.0 parts both 500 steps accum2 seed1 dropout0.25, VRAM 30% rule code min_free 36GiB guard, output home nvme HDD queue-append only" >> runner.log
for spec in "cap015 0.15 on" "cap005 0.05 on" "cap030 0.30 on" "cap015 0.15 off"; do
  set -- $spec; name=$1; cap=$2; layer=$3
  out=~/suhlee/o2-sem-dense-20270102/out_${name}_${layer}
  mkdir -p $out
  for f in LATENT_DONE.json PREV_CACHE_DONE.json latent_base.npy latent_gt.npy latent_prevgen.npy latent_prevwarp.npy prev_gen.npy warped_prev.npy prompt_embeds.pt; do
    [ -e $out/$f ] || cp ~/suhlee/o3-unobserved-20270102/out_on/$f $out/$f
  done
  echo "ARM_START $name sem_rms_cap=$cap layer=$layer $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u o2_sem_dense.py --parts both --layer $layer --rgb-weight 1.0 --geom-weight 2.0 --composite no_feather --steps 500 --accum 2 --seed 1 --dropout 0.25 --sem-rms-cap $cap --geom-rms-cap 0.15 --attn-rms-cap 0.15 --out $out > out_${name}_${layer}.log 2>&1
  echo "ARM_EXIT $name $layer $? $(date -Is)" >> runner.log
done
echo "RUNNER_DONE $(date -Is)" >> runner.log
