#!/bin/bash
set -u
cd ~/suhlee/ac-redesign-20270102
exec 9>runner.lock
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RESUME_RUNNER_START $(date -Is) pid=$$ fix=math-sdpa-forwardAD resume-stage1 stage2-6000+eval" >> runner.log
for layer in on off; do
  if [ $layer = on ]; then LR=0.002; else LR=0.001; fi
  echo "RESUME_ARM_START layer=$layer $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u ac_redesign.py --layer $layer --stage1-steps 0 --stage2-steps 6000 --seed 1 --base-lr $LR --resume-stage1 out_$layer --out out_$layer > out_${layer}_resume.log 2>&1
  echo "RESUME_ARM_EXIT layer=$layer $? $(date -Is)" >> runner.log
done
echo "RESUME_RUNNER_DONE $(date -Is)" >> runner.log
