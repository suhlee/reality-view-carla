#!/bin/bash
# 서브2 L안 깊이 결합 가우시안: 캐시 -> 학습(5팔x씨앗3, 병렬3) -> 평가 -> 미디어
# 조건: 어안4+깊이센서, 시맨틱 GT 없음, ego Model3, GT 뒤8m 위5m
# 자원 규칙: 다른 사용자 프로세스 방해 금지, VRAM 50% 이상 여유 유지 확인
set -u
cd /mnt/hdd/suhlee/l-plan-20261228 || exit 1
export G_ROOT=/mnt/hdd/suhlee/l-plan-20261228
export PYTHONPATH=/mnt/hdd/suhlee/l-plan-20261228/code
PY=~/carla-work/venv-sdxl/bin/python
echo "START $(date -Is)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
uptime; free -g | head -2; df -h / /mnt/hdd | tail -2
du -sh /mnt/hdd/suhlee/l-plan-20261228 2>/dev/null

echo "=== CACHE $(date -Is) ==="
$PY -u code/geo_depth_l_bound.py --phase cache
echo "cache exit=$?"
du -sh out_l_bound/cache 2>/dev/null; ls out_l_bound/cache | wc -l

echo "=== TRAIN $(date -Is) ==="
for arm in g_ctrl l_anchor l_tan l_ray l_tight; do
  for seed in 0 1 2; do echo "$arm $seed"; done
done | xargs -P 3 -L 1 bash -c '
  arm=$0; seed=$1
  cd /mnt/hdd/suhlee/l-plan-20261228
  echo "TRAIN_START $arm s$seed $(date -Is)"
  ~/carla-work/venv-sdxl/bin/python -u code/geo_depth_l_bound.py \
    --phase train --arms $arm --seeds $seed \
    > logs/train_${arm}_s${seed}.log 2>&1
  echo "TRAIN_DONE $arm s$seed exit=$? $(date -Is)"
  tail -2 logs/train_${arm}_s${seed}.log'
echo "train all done $(date -Is)"
ls -la out_l_bound/*.pt 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader

echo "=== EVAL $(date -Is) ==="
$PY -u code/geo_depth_l_bound.py --phase eval
echo "eval exit=$?"

echo "=== MEDIA $(date -Is) ==="
$PY -u code/geo_depth_l_bound.py --phase media --arms g_ctrl_s0,l_tan_s0
echo "media exit=$?"
ls -la out_l_bound/*.jpg out_l_bound/*.mp4 out_l_bound/summary.json
echo "END $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
ps aux | grep -i carla | grep -v grep | awk '{print $1, $2, $11}' | head
du -sh /mnt/hdd/suhlee/l-plan-20261228
