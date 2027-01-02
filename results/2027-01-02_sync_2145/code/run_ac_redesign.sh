#!/bin/bash
set -u
cd ~/suhlee/ac-redesign-20270102
exec 9>~/suhlee/ac-redesign-20270102/runner.lock
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN AC redesign: effbatch16(micro8xaccum2) lr-probe(5e-4/1e-3/2e-3) stage0 8scene-overfit70pct-gate(no-main-if-fail) stage1 flow-matching6000 -> stage2 MeanFlow6000 exact-JVP pseudo-Huber warmup/cosine EMA0.998 clip1.0 InfoNCE-separated-projhead diag-gate(cosine>=0.99 abort,target<=0.95,entropy) gate0.6888 edge80 fusion>remove&shuffle 384only 512/768-only-after-hole_l1<0.05&eval15>0.55 layerON-then-OFF no_feather/no_harmonic observed-fixed hole+boundary semantic-diagnostic-only instance/actor BLOCKED ego-mask-absent pcache768-not-native1920 official-weights-unverified VRAM30pct-rule other-users-untouched X2-auto-forbidden next-queue-AE/Azz-order-check-needed" >> runner.log
for layer in on off; do
  echo "ARM_START layer=$layer $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u ~/suhlee/ac-redesign-20270102/ac_redesign.py --layer $layer --stage1-steps 6000 --stage2-steps 6000 --seed 1 --out ~/suhlee/ac-redesign-20270102/out_$layer > out_$layer.log 2>&1
  echo "ARM_EXIT layer=$layer $? $(date -Is)" >> runner.log
done
echo "RUNNER_DONE $(date -Is)" >> runner.log
