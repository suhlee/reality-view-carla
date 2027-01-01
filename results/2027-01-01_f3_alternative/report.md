# F3안 등록 + 메인 큐 투입 — F2 + 미관측 분리 · 정보 많이 입력

- 지시: Lee 2027-01-01 11:04 KST "F2도 그 기반으로 f3 만들어 큐에 넣어줘" (그 기반 = O2→O3, G2→G3처럼 미관측 나누고 T2처럼 정보 많이 입력 가능하게).
- 그림: `f3_design_diagram.png` (1920×1250), 생성 스크립트 `make_f3_diagram.py`. 눈으로 확인 완료.
- 큐 투입 스크립트: `append_queue.py`.

## 설계

- 바탕은 F2: 이전 생성 화면 ego-motion warp + 현재 geometry. 여기에 미관측 분리 적용 — 관측/구멍 마스크로 나눠 관측 영역은 고정 복사(생성기가 다시 안 만듦), 미관측 구멍+경계 띠만 생성. ego Model3 따로 합성, 최종 화면 뒤 8m·높이 5m.
- 정보 많이 입력, 조건별 전용 통로(조건 분리 주입):
  - geometry branch: 출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering(진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual.
  - raw 어안 RGB: 전용 인코더(DINOv2+RGB CNN) local/register.
  - 시맨틱 진단 branch: 어디에 무엇이 있나(차선·도로·차·보행자) 전용 인코더 dense. ★ 진단 arm 전용 — 본선 채택 근거 아님.
  - 시간·pose branch: 프레임 시각·Δt·ego-motion·카메라 자세·yaw sin/cos·ray → 전역 token.
- 이전 생성 화면은 ego warp+노이즈로 생성기 시작점만, adapter로 넣지 않는다. 층 주입 ON/OFF 둘 다 비교.

## 대조·판정

- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, prev remove/shuffle/nowarp, 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 F2 대표15 0.6227+0.01, 엣지 유지 80%, 표시50 하락 없음. 구멍·경계 영역 SSIM/edge 따로 보고.
- 메인 규칙: 생성 768 먼저, 측정된 실패 시에만 512 fallback 표기, native 1920 아니면 명시.

## 큐 상태

- 메인 큐 `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md` 맨 뒤에 append 완료, grep 검증(313행 "F3안 추가"). 기존 F2 adapter/redo/부품 재실험·F2 보강·Z·B/C/E 보강 뒤이며 기존 항목 중단·순서 변경 없음.
- 실험 시작은 하지 않음 — 큐 순서 도달 시 실행.
