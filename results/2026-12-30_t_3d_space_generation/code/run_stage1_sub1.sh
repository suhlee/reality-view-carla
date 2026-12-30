#!/bin/bash
# T안 1단계 서브1 진입점 (Lee 지시: G 학습 종료 후 T 시작, G2보다 T 먼저)
# 호출 전 확인: G data_weather_prop 학습 종료, 다른 사용자 GPU/CPU 상태.
# CPU 전용, GPU 미사용. 체크포인트 재개 가능 (out_stage1/rows/*.json).
set -e
cd /mnt/data/suhlee/t-3d-space-20261230
mkdir -p out_stage1 logs
nice -n 10 ~/carla-work/venv-sub/bin/python -u code/t_stage1.py \
  --data /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080 \
  --code /mnt/data/suhlee/g-plan-20261227/code \
  --out /mnt/data/suhlee/t-3d-space-20261230/out_stage1 \
  --ffmpeg /home/suhlee/carla-work/venv-sub/bin/ffmpeg \
  --frames all --workers 4 2>&1 | tee -a logs/stage1_sub1.log
# 주의: 서브1에는 G 렌더 캐시가 없어 base_hybridG 팔이 빠진다.
# 기준은 자체 base_harmonic, O 0.6746은 서브2 데이터 참고값이다.
