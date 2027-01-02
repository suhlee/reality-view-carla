#!/bin/bash
cd ~/suhlee/v34-dense-20270102
exec 9>runner.lock
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN V3/V4 dense residual re-experiment 500steps/arm 8arms: v3dense_cap015_on,v4dense_cap015_on,v3dense_cap005_on,v4dense_cap005_on,v3dense_cap030_on,v4dense_cap030_on,v3dense_cap015_off,v4dense_cap015_off; V3 prev seg8+latest, V4 no prev; raw/geometry/semantic-diag tokens -> learned spatial resampler output-aligned 27x48 dense map pos-mean centred, pose global FiLM broadcast, separate bias-free FiLM per branch e2/e3/e4/d3/d2, injection RMS exactly cap x hidden RMS per branch/site cap sweep 0.05/0.15/0.30 layer ON(cross-attn+dense)+cap015 OFF(dense only); dense_off/dense_only controls, branch remove=dense zero far-shuffle=dense far scene, token/dense/adapter-output cosine gate le0.95 ge0.99 abort pose excluded rig-constant (smoke rgb-0.082 geom-0.397 sem0.532 adapter0.945), observed fixed hole+boundary dilate9 NO feather/harmonic ego separate hole loss x9, gate 0.6902 edge>=80% disp50 no decline hole L1/gap primary, semantic diagnostic only instance/actor BLOCKED, 768x432 cache NOT native1920, VRAM30% guard in code, output home NVMe HDD queue-append only, gru ffplay untouched" >> runner.log
~/carla-work/venv-sdxl/bin/python -u v34_dense.py --steps 500 > v34.log 2>&1
echo "RUNNER_EXIT $? $(date -Is)" >> runner.log
