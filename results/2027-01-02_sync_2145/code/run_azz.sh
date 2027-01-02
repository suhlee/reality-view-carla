#!/bin/bash
set -u
cd ~/suhlee/azz-af-ab-ae-20270102
exec 9>runner.lock
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN Azz AF hole+boundary Gaussian params, observed atlas fixed copy, ego Model3 in base composite separate, harmonic/feather removed; AB depth-anchor fixed center+dxyz residual+time/pose FiLM+prev ego-motion warp approx(cam_pose rig diff, no velocity cache)+anchor axis 96x54 vs 192x108; AE prev Gaussian state(color/occ/dyn/lifespan cap0.85 decay) dedicated encoder; parallel dedicated encoders spatial-channel maps, LN->centering->xy, injection cap sweep 0.25/0.5/1.0 RMS ratio recorded, layer ON/OFF, branch dropout; diag gate cosine<=0.95 abort>=0.99 (geometry rig-constant 0.9998 excluded labeled), entropy/overfit8/far-gap recorded; evidence fusion>remove AND >far-shuffle, hole L1/gap, gate rep15 0.7385 edge/disp50 in summary; semantic diag-only separate arm, instance/actor BLOCKED no sub2 aligned cache, sub1 cache not mixed; pcache 768x432 not native1920; output home NVMe, gru untouched, expandable_segments unset" >> runner.log
run_arm(){ name=$1; shift; echo "ARM_START $name $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u azz_probe.py --steps 1200 --seed 1 --out out_$name "$@" > out_$name.log 2>&1
  echo "ARM_EXIT $name $? $(date -Is)" >> runner.log; }
run_arm cap05_on --layer on --cap 0.5
run_arm cap025_on --layer on --cap 0.25
run_arm cap10_on --layer on --cap 1.0
run_arm cap05_off --layer off --cap 0.5
run_arm anchor192_cap05_on --layer on --cap 0.5 --aw 192 --ah 108
run_arm semdiag_cap05_on --layer on --cap 0.5 --semantic 1
echo "RUNNER_DONE $(date -Is)" >> runner.log
