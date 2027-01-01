# T2안 등록 — 아틀라스 + 시맨틱 진단 · 시간 · geometry

- 지시: Lee 2027-01-01 11:00 KST "그럼 이런거 고려한 t3 안을 만들어줘" → 11:00 KST 정정 "T3가 아니라 T2안으로 만들어라".
- 배경 대화: UNet에 시맨틱 진단 정보를 많이 주면 좋아지나(네), 시맨틱=어디에 무엇이 있나, 시간도 도움, geometry도 도움 → 이를 고려한 안.
- 그림: `t2_design_diagram.png` (1920×1250), 생성 스크립트 `make_t2_diagram.py`. 눈으로 확인 완료.

## 설계

- 바탕은 T안: 어안 RGB 4대+깊이 센서 → 아틀라스 1536×1536 ±15m 투영, 관측 칸 고정 복사, 구멍 칸만 비움 → 아틀라스 UNet이 구멍+경계 띠만 생성(집중 구멍·경계, Lee 확정) → 완성 아틀라스+ego Model3 따로 합성 → 뒤 8m·높이 5m 렌더링.
- 조건별 전용 통로(조건 분리 주입):
  - geometry branch: 아틀라스 정렬 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering(진단 통과 조합), dense residual로 UNet 층에 직접.
  - 시맨틱 진단 branch: 차선·도로·차·보행자 등 어디에 무엇이 있나, 전용 인코더 dense. ★ 진단 arm 전용 — CARLA 진단 정보라 본선 채택 근거 아님.
  - 시간 branch: 프레임 시각·Δt·ego-motion 변화·이전 아틀라스 memory, 전역 token.
  - pose: 카메라 위치/자세·ray, 전역 token (별도 branch).
- 층 주입 ON/OFF 둘 다 비교(생성 실험 공통 규칙).

## 대조·판정

- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란(RoboGeo), 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 T 대표15 0.7285+0.01, 엣지 유지 80%, 표시50 하락 없음. 구멍·경계 영역 SSIM/edge 따로 보고.
- 본선 판정은 geometry+시간만으로 따로 하고, 시맨틱 포함 결과는 진단 상한으로만 본다.

## 상태

- T2 등록 완료. 2027-01-01 11:03 KST Lee 지시로 서브1 큐 맨 뒤(심층 리서치 항목 뒤)에 투입 완료 — `queue_stage4_onward.md` 221행, 뒤에 G3안. O3안은 서브2 큐 맨 뒤. 기록: `../2027-01-01_o3_g3_t2_queue/report.md`. 실험 시작은 큐 순서가 왔을 때.
- T-G(0.6751)와 별개 안. 기존 T 병렬 재실험(서브1 실행 중)과도 별개.
