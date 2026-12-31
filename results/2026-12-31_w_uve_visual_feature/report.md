# W안 UVE식 시각 특징 대안 등록

- 등록일: 2026-12-31 21:54 KST Lee 제안
- 문자: **W안**. 기존 A–V, V2와 겹치지 않는 다음 문자다.
- 이름: **W안 UVE식 시각 특징 생성 — DINO+CNN 시각 특징 조건 + 이전 생성 구간 노이즈 시작점**
- 분류: 생성. atlas를 쓰지 않고, 기하 화면을 본체로 두지 않는다. 생성기가 화면 본체이며 시각 특징이 조건이다.
- 상태: **등록·실행 전**. 실행 중 작업은 중단하지 않는다.

## 왜 새 안인가

U안은 테슬라식 이전 화면+노이즈 생성안이지만, 재실험 geometry branch 조건으로 T 캐시 atlas를 재사용했다. 감사에서 atlas top-down 조건과 출력 후방 화면 사이 공간 정렬 부담, branch 토큰의 xy/ray 부족, adjacent shuffle 대조 약함이 입력 사용 증거 없음의 주요 원인으로 지목됐다.

W안은 테슬라 UVE처럼 카메라 영상을 주행 모델이 이해한 내부 시각 특징으로 바꾸는 쪽을 본체 조건으로 삼는다. 우리 구현은 DINOv2 토큰과 RGB CNN 다중 해상도 특징, 깊이 CNN 특징, 최근 시간 특징열로 UVE식 시각 특징을 만든다.

## 설계

1. 입력 본선: 어안 4대 RGB + 깊이 센서. semantic/map/instance/actor box는 진단 branch로만 분리한다.
2. 시각 특징 branch를 병렬로 둔다.
   - DINOv2-S 토큰 branch
   - RGB CNN 다중 해상도 branch
   - 깊이 CNN branch
   - 최근 시간 특징열 branch
   - 진단 입력 branch는 semantic/map/instance/box 전용 인코더로 분리
3. 모든 토큰에 patch xy, camera ray 방향, 카메라 위치/자세, 시간 위치, modality 임베딩을 붙인다. rear yaw ±180도 경계는 sin/cos로 표현한다.
4. Spatial Adapter는 출력 화면 격자를 query로 삼아 branch 토큰을 cross-attention으로 읽고, 생성기 초기·중간·후기 층에 반복 주입한다.
5. 이전 생성 화면은 어댑터로 보내지 않는다. 이전 구간 8프레임을 ego-motion warp로 정렬하고 노이즈를 섞어 생성기 시작점으로만 넣는다. 1프레임 생성·1개 입력과 8프레임 구간 생성·이전 8개 입력을 비교한다.
6. 최신 층 주입 팔을 둔다. 생성 중 어댑터에서 오는 최신 카메라 특징을 층마다 다시 주입한다.
7. atlas 미사용. geometry 조건이 필요하면 atlas가 아니라 출력 화면에 맞춘 깊이 투영 RGB latent + 관측/구멍 마스크를 별도 대조로만 둔다.

## 입력 사용 증거와 대조군

- far-shuffle을 쓴다. 바로 옆 프레임이 아니라 다른 장면/run의 조건을 negative로 쓴다.
- branch remove/shuffle, prev remove/shuffle, warp 유/무, 노이즈 비율 스윕, 최신 층 주입 on/off를 둔다.
- fusion이 remove보다 높고 shuffle보다도 높을 때만 입력 사용 증거로 인정한다.
- 위치 손실은 차선·횡단보도·canny/edge 가중 `1+18×edge`부터 시작한다.
- branch dropout 0.25, hard-negative 대조 margin 0.05·가중 3을 기본값으로 둔다.
- 본학습 전 진단: hidden 대비 주입 RMS 비율, correct vs far-shuffle 어댑터 출력 cosine, branch별 gradient norm, attention entropy, 8장면 overfit probe.
- 게이트: 대표15 ΔSSIM ≥ +0.01, 엣지 유지율 ≥ 80%, 표시50 하락 없음, 사진 확인. 비교 기준은 같은 조건의 U 재실험 최선 팔과 F2 대조군을 함께 적는다.
- 해상도 축은 supervision/render/generation/semantic/instance/depth를 분리 기록한다. 생성 해상도를 줄여야 하면 메인에서 하지 않는다.

## 실행 서버와 큐 위치 제안

- 제안 서버: **서브1**. U 재실험과 같은 구간 생성 코드 기반에서 U vs W를 직접 비교하기 쉽고, FLUX 생성 해상도를 메인 8GB 때문에 줄일 필요가 없다.
- 큐 위치: 실행 중 U 재실험은 중단하지 않는다. 서브1 큐에 W안 등록과 설계만 기록하고, 실제 시작 순서는 U 재실험 결과 보고 후 Lee가 정한다. 기본 제안은 U 재실험 직후 W 탐침이다.
- 메인/서브2 큐에는 등록 사실만 남기고 실행 순서는 바꾸지 않는다.
