#!/bin/bash
set -u
cd ~/suhlee/ae-rerun-20270102
exec 9>runner.lock
if ! flock -n 9; then echo DUPLICATE >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN AE rerun lifespan cap0.85 decay forced, anchor 96x54 (AB higher worse), geometry cosine fix, spatial channel, observed fixed hole+boundary, layer ON/OFF, remove/far-shuffle, gate rep15 0.6888, semantic diag only instance/actor BLOCKED sub2 no aligned cache, pcache768 not1920" >> runner.log
for layer in on off; do echo "ARM_START $layer $(date -Is)" >> runner.log; ~/carla-work/venv-sdxl/bin/python -u ae_probe.py --layer $layer --steps 1200 --seed 1 --out out_$layer > out_$layer.log 2>&1; echo "ARM_EXIT $layer $? $(date -Is)" >> runner.log; done
echo "RUNNER_DONE $(date -Is)" >> runner.log
