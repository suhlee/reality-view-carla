#!/bin/bash
# 서브2 L안 점구름 밀도·렌더 해상도 각각 상향 검증 (Lee 지시 2026-12-28)
# 카메라·깊이 해상도 상향판(run_l_bound_hires.sh)이 끝난 뒤에만 시작한다.
# 조건: 어안4 RGB1920x1080+깊이960x540, 시맨틱 GT 없음, ego Model3, GT 뒤8m 위5m
# 자원 규칙: 다른 사용자 프로세스 방해 금지, VRAM 50% 이상 여유 확인
set -u
cd /mnt/hdd/suhlee/l-plan-20261228 || exit 1
export G_ROOT=/mnt/hdd/suhlee/l-plan-20261228
export PYTHONPATH=/mnt/hdd/suhlee/l-plan-20261228/code
PY=~/carla-work/venv-sdxl/bin/python
mkdir -p logs out_l_density_render
echo "QUEUE_START $(date -Is)"
# 재학습 팔은 본체 가중치에서 시작해 해상도 상향판 헤드를 기다릴 필요가
# 없다. GPU/VRAM 여유가 커서 병렬로 먼저 돌리고, 평가만 상향판 헤드
# 완성 뒤로 미룬다. 속도 측정은 평가 뒤 단독으로 한다.
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
uptime; free -g | head -2; df -h / /mnt/hdd | tail -2
du -sh /mnt/hdd/suhlee/l-plan-20261228 2>/dev/null

echo "=== TRAIN cap150 + r768 (2종x2팔x씨앗3, 병렬4) $(date -Is) ==="
for kind in cap150 r768; do
  for arm in g_ctrl l_tan; do
    for seed in 0 1 2; do echo "$kind $arm $seed"; done
  done
done | xargs -P 4 -L 1 bash -c '
  kind=$0; arm=$1; seed=$2
  cd /mnt/hdd/suhlee/l-plan-20261228
  echo "TRAIN_START $kind $arm s$seed $(date -Is)"
  ~/carla-work/venv-sdxl/bin/python -u code/geo_depth_l_density_render.py \
    --phase train --kind $kind --arm $arm --seed $seed \
    > logs/train_dr_${kind}_${arm}_s${seed}.log 2>&1
  echo "TRAIN_DONE $kind $arm s$seed exit=$? $(date -Is)"
  tail -2 logs/train_dr_${kind}_${arm}_s${seed}.log'
echo "train all done $(date -Is)"
ls -la out_l_density_render/*.pt 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader

while pgrep -f "run_l_bound_hires.sh" > /dev/null; do
  echo "waiting hires heads for eval $(date -Is)"
  sleep 60
done
echo "HIRES_DONE_WAIT_OVER $(date -Is)"
ls -la out_l_bound_hires/*.pt out_l_bound_hires/summary.json 2>/dev/null
for f in out_l_bound_hires/g_ctrl_s0.pt out_l_bound_hires/g_ctrl_s1.pt \
         out_l_bound_hires/g_ctrl_s2.pt out_l_bound_hires/l_tan_s0.pt \
         out_l_bound_hires/l_tan_s1.pt out_l_bound_hires/l_tan_s2.pt; do
  if [ ! -f "$f" ]; then echo "MISSING_HEAD $f ABORT"; exit 2; fi
done
echo "=== EVAL $(date -Is) ==="
$PY -u code/geo_depth_l_density_render.py --phase eval
echo "eval exit=$?"
echo "=== TIMING $(date -Is) ==="
$PY -u code/geo_depth_l_density_render.py --phase timing
echo "timing exit=$?"
echo "=== MEDIA $(date -Is) ==="
$PY -u code/geo_depth_l_density_render.py --phase media
echo "media exit=$?"
ls -la out_l_density_render/*.jpg out_l_density_render/*.mp4 \
  out_l_density_render/rows_eval.json out_l_density_render/timing.json
echo "END $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
ps aux | grep -i carla | grep -v grep | awk '{print $1, $2, $11}' | head
du -sh /mnt/hdd/suhlee/l-plan-20261228
