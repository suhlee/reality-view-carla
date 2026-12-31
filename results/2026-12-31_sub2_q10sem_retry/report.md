# 서브2 Q14 q10sem 재시도 보고 (2026-12-31)

## 원인
CUDA 가용성 오류는 GPU 부족이 아니었다. `geo_depth_o_boundary_color.py`가 import 시 `CUDA_VISIBLE_DEVICES=""`로 GPU를 숨겼고, q10sem이 그 모듈을 import한 뒤 모델을 `.cuda()`로 올리면서 실패했다. 직접 torch 확인에서는 CUDA True, RTX PRO 6000 1대가 보였다.

## 수정
- `q14_semantic_train.py` phase_q10sem: geo 모듈 import 뒤 `CUDA_VISIBLE_DEVICES="0"` 복원. 백업 `q14_semantic_train.py.bak-20261231-q10cuda`.
- `q6sem_lpips.py`: 같은 복원 적용. 백업 `q6sem_lpips.py.bak-20261231-q6cuda`.
- venv-sdxl에 torchvision 0.29.2 설치 (q6sem AlexNet 지표용).

## q10sem 결과 (13:39 KST 완료)
- mean8: 대표15 0.6859, 표시50 0.6899, edge 대표15 0.5186 / 표시50 0.6106, PSNR 20.2173 / 20.2384
- median8: 대표15 0.6857, 표시50 0.6899, edge 0.5194 / 0.6107, PSNR 20.222 / 20.2358
- 비교: input 0.6788/0.6891, sem 0.6850/0.6898, semlane 0.6864/0.6900
- 게이트: input+0.01=0.6888 미달. 시드 앙상블은 sem 대비 +0.0009에 그쳤고 semlane보다 낮다. 시드 평균은 무작위 흔들림만 줄이고 위치 오류는 그대로다.

## q6sem 결과 (13:41 KST 완료)
- AlexNet 특징 거리 (낮을수록 좋음): 대표15 input 1.0224, sem_s0 1.0146, semlane_s0 1.0121
- 표시50 input 1.0066, sem_s0 1.0048, semlane_s0 1.0043
- 보조 지표만 개선, SSIM 게이트 판정 unchanged.

## 상태
Q14 완료 표식 생성, Q15 stage a가 13:43 KST 시작됐다. 다음 팔 입력 사용 설계(hard negative, 초기·중간층 반복 주입, dropout/bottleneck, 목표 지도 선명화, long-tail)는 큐 문서에 기록돼 있으며 Q15부터 적용 여부를 조건 줄로 확인해야 한다.
