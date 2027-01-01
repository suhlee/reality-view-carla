# B2·C2·E3안 등록 + 메인 큐 투입 — 미관측 분리 · 정보 많이 입력

- 지시: Lee 2027-01-01 11:08 KST "B,c,e도 이렇게 b2, c2,e2 만들어 메인 큐에 넣을수 잇나" (이렇게 = 미관측 나누고 정보 많이 입력).
- 이름 주의: **E2는 이미 이전 생성 화면 재투입 안**(대표15 0.5662)으로 존재하므로, 미관측 분리판은 이름 충돌을 피하려고 **E3**로 구분했다. B2·C2는 신규.
- 그림: `b2_c2_e3_design_diagram.png` (1920×1250), 생성 스크립트 `make_b2_c2_e3_diagram.py`. 눈으로 확인 완료.
- 큐 투입 스크립트: `append_queue.py`.

## 설계

- **B2안** — B(윤곽/BEV ControlNet+SDXL) + 미관측 분리. 관측 고정 복사, 구멍+경계 띠만 생성, ego Model3 따로 합성. 게이트 B 최고 대표15 0.4676+0.01.
- **C2안** — C 위치손실 구조(SDXL, ego 따로, 주변만, 대표15 0.5489) + 미관측 분리. 게이트 0.5489+0.01.
- **E3안** — E 병렬+이전 화면 warp+노이즈(생성기 시작점만, adapter 아님) + 미관측 분리. 게이트 E2 0.5662+0.01.
- 공통 정보 많이 입력, 조건별 전용 통로: geometry(출력 정렬 깊이 투영 RGB+마스크+거리, xy·LayerNorm·centering, 진단 통과 조합 base RGB+far-scene InfoNCE 0.5만·aux 없음) → dense residual; raw 어안 전용 인코더(DINOv2+CNN) local/register; 시맨틱 진단 전용 인코더 dense ★진단 arm 전용; 시간·pose 전역 token 별도 branch. 층 주입 ON/OFF 둘 다.

## 대조·판정

- 대조: geometry만/+시맨틱/+시간/전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, E3 prev remove/shuffle/nowarp.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 엣지 유지 80%, 표시50 하락 없음. 구멍·경계 SSIM/edge 따로 보고.
- 메인 규칙: 생성 768 먼저, 측정된 실패 시에만 512 fallback 표기, native 1920 아니면 명시.

## 큐 상태

- 메인 큐 `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md` 맨 뒤(F3 뒤)에 append 완료, grep 검증(325행 "B2·C2·E3안 추가", B2 326행→C2 329행→E3 332행). 기존 항목 중단·순서 변경 없음.
- 실험 시작은 하지 않음 — 큐 순서 도달 시 B2→C2→E3 실행.
