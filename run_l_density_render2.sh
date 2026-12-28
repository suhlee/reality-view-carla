#!/bin/bash
# 서브2 L안 밀도·렌더: 기준 헤드 자체 재학습(NVMe 캐시) 후 평가·속도·미디어
# 형제 hires 실험이 HDD 캐시로 느려, 동일 레시피 기준 헤드(cap75k·학습512)를
# 자체 학습해 OUT에 둔다. cap150/r768 헤드는 이미 완성(12개).
set -u
cd /mnt/hdd/suhlee/l-plan-20261228 || exit 1
export G_ROOT=/mnt/hdd/suhlee/l-plan-20261228
export PYTHONPATH=/mnt/hdd/suhlee/l-plan-20261228/code
PY=~/carla-work/venv-sdxl/bin/python
mkdir -p logs out_l_density_render
echo "START $(date -Is)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
for arm in g_ctrl l_tan; do
  for seed in 0 1 2; do echo "base $arm $seed"; done
done | xargs -P 4 -L 1 bash -c '
  kind=$0; arm=$1; seed=$2
  cd /mnt/hdd/suhlee/l-plan-20261228
  export G_ROOT=/mnt/hdd/suhlee/l-plan-20261228
  export PYTHONPATH=/mnt/hdd/suhlee/l-plan-20261228/code
  echo "TRAIN_START $kind $arm s$seed $(date -Is)"
  ~/carla-work/venv-sdxl/bin/python -u code/geo_depth_l_density_render_v2.py \
    --phase train --kind $kind --arm $arm --seed $seed \
    > logs/train_dr_${kind}_${arm}_s${seed}.log 2>&1
  echo "TRAIN_DONE $kind $arm s$seed exit=$? $(date -Is)"
  tail -2 logs/train_dr_${kind}_${arm}_s${seed}.log'
echo "base train done $(date -Is)"
ls out_l_density_render/*.pt | wc -l
for f in out_l_density_render/g_ctrl_s0.pt out_l_density_render/g_ctrl_s1.pt \
         out_l_density_render/g_ctrl_s2.pt out_l_density_render/l_tan_s0.pt \
         out_l_density_render/l_tan_s1.pt out_l_density_render/l_tan_s2.pt; do
  if [ ! -f "$f" ]; then echo "MISSING_HEAD $f ABORT"; exit 2; fi
done
echo "=== EVAL $(date -Is) ==="
$PY -u code/geo_depth_l_density_render_v2.py --phase eval
echo "eval exit=$?"
echo "=== TIMING $(date -Is) ==="
$PY -u code/geo_depth_l_density_render_v2.py --phase timing
echo "timing exit=$?"
echo "=== MEDIA $(date -Is) ==="
$PY -u code/geo_depth_l_density_render_v2.py --phase media
echo "media exit=$?"
ls -la out_l_density_render/*.jpg out_l_density_render/*.mp4 \
  out_l_density_render/rows_eval.json out_l_density_render/timing.json
echo "END $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
du -sh /mnt/hdd/suhlee/l-plan-20261228
