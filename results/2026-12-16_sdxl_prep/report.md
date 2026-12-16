# B안 SDXL 생성 준비 + SAM 게이팅 임계값 고정 (2026-12-16)

## 한 줄 결론

SDXL + ControlNet 추론과 LoRA 학습 스모크가 RTX 3070 Ti 8GiB에서
실제로 돈다. 다만 조건(BEV 지도)과 목표(GT 관전 시점)의 시점이
달라서, 학습 없는 생성은 BEV 시점을 따라간다. 시점 변환을 LoRA
학습으로 가르치는 것이 B안의 핵심 과제다.

## SAM 게이팅 임계값 고정 (Lee 결정)

- 균형형 **0.05**로 고정: 오탐 3,240→1,066 (-67%), 재현율 0.902,
  IoU 0.416.
- 0.3은 오탐 최소(-77%, IoU 0.457)지만 재현율 0.824.
- `sam2_busy13.py`에 `DEFAULT_GATE_THRESHOLD = 0.05`로 기록.
  실차 화면을 보고 나중에 재조정할 수 있다.

## 환경 준비

- 서버 venv-sdxl: diffusers 0.43.0, accelerate 1.16.0, peft 0.22.0
  (torch 2.15.0+cu132, transformers 5.27.1은 기존 venv 재사용).
- 가중치: SDXL base 1.0 fp16 (약 6.5GB) +
  ControlNet canny SDXL 1.0 fp16 (약 2.4GB).
  Hugging Face는 회사 TLS 인터셉션(자가서명 인증서)으로 서버에서
  직접 받을 수 없어 ModelScope 미러에서 받았고, 주요 파일
  SHA-256이 미러 목록과 일치함을 확인했다
  (unet 83e012a8…, text_encoder 660c6f5b…,
  text_encoder_2 ec310df2…, vae eb6516ab…,
  controlnet b2e7d392…).
- 라이선스: SDXL CreativeML OpenRAIL++-M (상업 가능, 사용 제한
  조건 있음), ControlNet 체크포인트는 배포처 표기 기준.

## 데이터 파이프라인

- `sdxl_prep.py dataset`: busy13 frame 30–110 (9프레임)에서
  (BEV 조건 이미지, canny 엣지, GT 목표) 쌍 9개를 만들었다.
  서버 `~/carla-work/sdxl-dataset/`, manifest.json 포함.
- 조건은 현재 IPM BEV(±15m) 합성, 목표는 GT 관전 시점
  (차량 뒤 8m, 높이 5m). 해상도 768×432.

## 추론 검증 (8GiB)

- SDXL fp16 + ControlNet(canny), 20스텝, 768×432,
  frame_000070 canny 조건.
- model CPU offload는 U-Net+ControlNet 동시 적재로 OOM
  (7.07GiB 사용 중 20MiB 할당 실패).
- **sequential CPU offload**로 성공: 추론 59.0초
  (약 2.8초/스텝), 피크 VRAM 1,257MiB.
  느리지만 8GiB 안에 충분히 들어간다. 실시간과는 거리가 멀다.
- 결과 이미지: 생성물은 BEV(위에서 본) 시점을 따라가며
  GT 관전 시점과 다르다. canny 조건이 BEV 엣지라 모델이
  조건 기하를 따르는 것으로, 학습 전에는 시점 변환이 안 된다.

## LoRA 학습 스모크 (8GiB)

- U-Net에 LoRA r=4 (학습 파라미터 5,806,080개, 전체의 0.23%),
  gradient checkpointing, 512×288, forward/backward 2스텝.
- 피크 VRAM **5,165MiB**, 2스텝 4.7초.
- 단, 텍스트 인코더/VAE는 제외하고 임베딩을 무작위로 준
  메모리 검증이다. 실제 학습에서는 임베딩·latent 사전 계산
  캐싱이나 오프로드가 필요하다. 품질 검증이 아니다.

## 해석

- B안의 실행 가능성은 확인됐다: 추론(느림)과 LoRA 학습 모두
  8GiB에서 돈다.
- 핵심 과제는 조건→목표 시점 변환 학습이다. (BEV 조건, GT 목표)
  쌍으로 LoRA를 학습시켜야 하며, 지금 9쌍은 파이프라인 검증용
  최소 단위다. 실제 학습에는 수천 프레임 규모의 수집과
  마을·날씨 단위 학습/평가 분리가 필요하다.
- 환각 검사(SAM 분할 IoU 등)를 학습 평가에 붙여야 한다.

## 미검증

- LoRA 실제 학습 품질, 시점 변환 학습 가능 여부와 필요 데이터량
- 1024 해상도 추론, model offload 최적화(양자화 등) 속도 개선
- ControlNet 조건 종류 비교(canny 외 depth/segmentation 조건)
- 시간 일관성, 환각 검사 파이프라인
- 다른 맵/날씨 일반화

## 산출물

- 스크립트 `sdxl_prep.py`, 테스트 `tests/test_sdxl_prep.py` 3/3
- 비교 이미지 `sdxl_compare.jpg` (BEV 조건 / canny / GT / 생성)
- 서버: `~/carla-work/sdxl-base-1.0`,
  `~/carla-work/controlnet-canny-sdxl-1.0`,
  `~/carla-work/sdxl-dataset/`, `~/carla-work/venv-sdxl`
