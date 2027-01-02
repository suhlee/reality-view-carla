#!/bin/bash
set -u
cd ~/suhlee/ab-temporal-20270102
exec 9>runner.lock
if ! flock -n 9; then echo DUPLICATE_ABORT >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN AB re-exp time+prev+movement dxyz+anchor 96x54/384x216/768x432/1920x1080(b2 accum2) x ON/OFF 1200steps observed fixed hole+boundary no feather/harmonic remove/far-shuffle prev/time controls hole L1/gap gate 0.6888 semantic diag only instance/actor BLOCKED 768 cache supervision 1920 not native1920 geometry cosine rig-constant recorded output home NVMe gru untouched" >> runner.log
for res in "96 54" "384 216" "768 432" "1920 1080"; do
  set -- $res; AW=$1; AH=$2
  for layer in on off; do
    echo "ARM_START ${AW}x${AH} layer=$layer $(date -Is)" >> runner.log
    ~/carla-work/venv-sdxl/bin/python -u ab_temporal.py --layer $layer --aw $AW --ah $AH --steps 1200 --seed 1 --out out_${AW}x${AH}_$layer > out_${AW}x${AH}_$layer.log 2>&1
    echo "ARM_EXIT ${AW}x${AH} layer=$layer $? $(date -Is)" >> runner.log
  done
done
echo "RUNNER_DONE $(date -Is)" >> runner.log
