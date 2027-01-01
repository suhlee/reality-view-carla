# T안 설계 그림

- 지시: Lee 2027-01-01 10:03 KST "T안 그림". 직전 확정: attention 집중할 곳은 구멍·경계.
- 그림: `t_design_diagram.png` (1920×1400), 생성 스크립트 `make_t_diagram.py`. 눈으로 확인 완료(글자 잘림 없음).

## 그림 내용

- 위: 원래 T안 — 어안 RGB 4대+깊이 센서 → 아틀라스(1536×1536, ±15m) 투영, 관측 고정·빈칸(구멍)만 UNet 생성 → 뒤 8m·높이 5m 렌더링. 대표15 0.7285, 표시50 0.6720 (현재 1위).
- 가운데: 지금 서브1 실행 중인 T 병렬 입력 융합 재실험 — raw branch(원본 어안 RGB, DINOv2 토큰+RGB CNN 전용 인코더) + geometry branch(아틀라스 정렬 투영 RGB, base RGB+관측/구멍 마스크, xy·LayerNorm·centering) → Spatial Adapter(patch xy·camera ray·카메라 위치/자세 yaw sin/cos·시간·modality, branch dropout·far-shuffle, far-scene InfoNCE 0.5만, aux 복원 손실 없음) → 층 주입 ON(UNet 여러 층)/OFF(입구 stem에만) 둘 다 → 아틀라스 UNet 빈칸만 생성 → 렌더링 1920×1080. 게이트 0.7285+0.01, 엣지 유지 80%.
- 아래 왼쪽: 본학습 전 진단 실측 — geometry cosine 0.989, attention entropy 0.995로 토큰 구분·집중 약함(기준 미달), gradient 비율 4.50·overfit 91.2% 통과. 집중할 곳 구멍·경계(Lee 확정) 표기.
- 아래 오른쪽: 대조군 raw/geometry/all remove·far-shuffle, 층 주입 ON vs OFF, fusion>remove 이고 fusion>far-shuffle일 때만 입력 사용 증거.

출처: `2027-01-01_t_parallel_fusion/report.md` (서브1 실행 중, PID 3203432, 09:51 KST 시작).
