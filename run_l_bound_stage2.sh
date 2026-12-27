#!/bin/bash
# 서브2 L안 2단계: 크기/투명도 고정(fixso) 팔 학습+평가
set -u
cd /mnt/hdd/suhlee/l-plan-20261228 || exit 1
export G_ROOT=/mnt/hdd/suhlee/l-plan-20261228
export PYTHONPATH=/mnt/hdd/suhlee/l-plan-20261228/code
PY=~/carla-work/venv-sdxl/bin/python
echo "STAGE2 START $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
cp out_l_bound/summary.json out_l_bound/summary_stage1.json
for arm in l_tan_fixso l_anchor_fixso; do
  for seed in 0 1 2; do echo "$arm $seed"; done
done | xargs -P 3 -L 1 bash -c '
  arm=$0; seed=$1
  cd /mnt/hdd/suhlee/l-plan-20261228
  echo "TRAIN_START $arm s$seed $(date -Is)"
  ~/carla-work/venv-sdxl/bin/python -u code/geo_depth_l_bound.py \
    --phase train --arms $arm --seeds $seed \
    > logs/train_${arm}_s${seed}.log 2>&1
  echo "TRAIN_DONE $arm s$seed exit=$? $(date -Is)"'
echo "stage2 train done $(date -Is)"
$PY -u code/geo_depth_l_bound.py --phase eval \
  --eval-arms l_tan_fixso,l_anchor_fixso \
  --summary-name summary_stage2.json
echo "stage2 eval exit=$?"
$PY -u code/geo_depth_l_bound.py --phase media \
  --arms g_ctrl_s0,l_tan_s0,l_tan_fixso_s0
echo "stage2 media exit=$?"
ls -la out_l_bound/*.jpg out_l_bound/*.mp4 out_l_bound/summary*.json
echo "STAGE2 END $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
du -sh /mnt/hdd/suhlee/l-plan-20261228
df -h / /mnt/hdd | tail -2
