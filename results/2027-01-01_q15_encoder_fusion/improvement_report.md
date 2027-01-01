# Q15 입력 사용 증거를 키우는 방법과 개선 방법 (2027-01-01)

## 현재 증거

Q15 stage a는 O2 잔차 UNet에 카메라 시맨틱(어디에 무엇이 있는지)을 채널로 붙이지 않고 전용 인코더로 읽어 FiLM(Feature-wise Linear Modulation, 내부 특징의 배율·이동을 조건으로 조절)으로 UNet e1~e4에 주입한 진단 실험이다.

- 입력 O: 대표15 0.6788, 표시50 0.6891
- channel: 대표15 0.6849, 표시50 0.6898
- fusion: 대표15 0.6866, 표시50 0.6900
- fusion_remove: 대표15 0.6846, 표시50 0.6897
- fusion_shuffle: 대표15 0.6845, 표시50 0.6898
- fusion_centered: 대표15 0.6853, 표시50 0.6899
- fusion_off: 대표15 0.6848, 표시50 0.6897

입력 사용 증거는 fusion-remove +0.0020, fusion-shuffle +0.0021, fusion-channel +0.0017이다. 증거는 있으나 작고, 게이트 대표15 +0.01에는 fusion +0.0078로 -0.0022 부족하다. 시맨틱은 CARLA 진단 정보이므로 본선 채택 근거가 아니다.

## 왜 증거가 작은가

1. 관측 기하 화면과 feather 합성이 점수 대부분을 만든다. 시맨틱을 제거·교체해도 화면 대부분이 유지된다.
2. 시맨틱도 구멍에서는 비어 있다. 정작 채워야 할 미관측 위치에는 종류 정보가 직접 없다.
3. FiLM은 특징 배율·이동 조절이라 차선·차량 경계를 픽셀 위치에 강하게 새기는 dense residual보다 공간 강제력이 약할 수 있다.
4. 전체 화면 SSIM은 구멍·경계의 작은 개선을 희석한다.
5. remove/shuffle 대조가 쉬우면 증거가 과장될 수 있고, 반대로 전체 점수만 보면 실제 위치 사용이 묻힌다.

## 증거를 키우는 방법 — 우선순위

### 1. 구멍+경계만 학습·평가하고 관측 고정

- 관측 픽셀은 O 화면으로 고정 복사하고, 생성 residual은 구멍+경계 띠에만 허용한다.
- 전체 대표15/표시50과 별도로 hole SSIM, boundary SSIM, hole edge, lane continuity를 보고한다.
- feather 비율을 낮추거나 관측 고정 ON/OFF를 대조해 합성이 증거를 희석하는지 분리한다.
- 기대 효과: 시맨틱이 실제로 필요한 영역에서 fusion-remove/shuffle 차이가 커져 보인다. 점수 자체보다 증거 판정이 선명해진다.

### 2. 시맨틱을 먼저 구멍까지 전파

- 관측 시맨틱을 지도/웨이포인트, 차선 topology, 깊이 평면, 경계 거리 변환으로 구멍 안쪽까지 연장한 `semantic_completed`를 만든다.
- 원본 관측 시맨틱, 전파 시맨틱, 전파+불확실성 마스크를 분리해 비교한다.
- 차선은 중심선·경계·방향·거리, 도로는 주행 가능 영역, 차량/보행자는 actor box와 함께 준다.
- 기대 효과: 빈 구멍에 종류·위치 가설이 생겨 생성기가 무엇을 어디에 그릴지 직접 받는다.

### 3. stage b/c/d를 조건 분리 전용 인코더로 추가

- stage b: 지도/웨이포인트 전용 인코더. 차선 연장, 교차로, 횡단보도, 방향, 거리.
- stage c: 인스턴스 전용 인코더. 붙은 차량·건물 경계와 개수.
- stage d: actor box 전용 인코더. 차량·보행자 3D 위치·크기·방향·속도.
- 각 조건은 별도 채널/주입 위치를 쓰고, 조건별 remove/far-shuffle/perturbation을 둔다.
- 기대 효과: 시맨틱만으로 부족한 위치·개수·동적 물체 정보를 보완한다. 특히 actor box는 옆차·앞차 위치 증거를 키울 가능성이 크다.

### 4. FiLM보다 공간 강제력이 큰 주입과 비교

같은 시맨틱 인코더로 다음을 같은 학습 예산에서 비교한다.

- 현재 FiLM
- dense spatial FiLM/SPADE식 위치별 배율·이동
- ControlNet식 additive dense residual
- local cross-attention + register token
- FiLM + additive residual 결합

주입 scale sweep, 층 주입 ON/OFF, gamma/beta 크기와 branch gradient를 기록한다. zero-init이 너무 약하면 작은 양의 초기값도 별도 팔로 둔다.

### 5. 학습 압력 강화

- branch dropout: 시맨틱을 무작위로 끄되, 켜진 경우에만 맞힐 수 있는 구멍 영역 손실을 둔다.
- hard-negative shuffle: 같은 날씨·도로 형태·차선 방향의 다른 장면 시맨틱으로 교체한다.
- counterfactual edit: 차선을 좌우로 이동, 차량 종류 교체, actor box 이동 후 출력이 따라 움직이는지 본다.
- correct vs far-shuffle contrastive loss와 시맨틱 경계 보조 예측을 추가한다.
- 구멍·경계·차선·차량 class-balanced loss를 둔다.
- dense 공간 평균 centering은 Q15에서 -0.0013이라 기본값으로 쓰지 않는다. 토큰 어댑터 centering과 구분한다.

### 6. 증거 측정 강화

- seed를 늘리고 paired bootstrap/신뢰구간으로 +0.002 차이가 우연인지 확인한다.
- remove, far-shuffle, near-shuffle, class-swap, lane-shift, box-shift를 모두 보고한다.
- 조건 scale를 0, 0.5, 1, 1.5, 2로 바꿔 출력 변화량과 점수가 단조롭게 변하는지 본다.
- fusion이 remove와 shuffle을 모두 이길 때만 입력 사용 증거로 인정하는 기준은 유지한다.

## 점수를 더 개선하는 방법

1. **hole-only residual + BCC 경계 채움**: 관측 고정, 구멍+경계만 생성해 기하 화면을 망치지 않는다.
2. **조건 분리 주입**: geometry dense residual, semantic dense spatial modulation, map/waypoint lane channel, instance boundary, actor box token, pose global token으로 나눈다.
3. **register token + flow loss**: 카메라·시간 동기화와 시간 일관성을 보강한다.
4. **학습 해상도·범위**: crop256에서 더 큰 crop/전체 화면, native 1920 supervision/render, 깊이 재수집으로 경계 선명도를 올린다.
5. **hard case 데이터**: 비, 야간, 옆차 가림, 교차로, 횡단보도, 먼 차선, 건물 경계 비중을 높인다.
6. **seed ensemble**: Q10에서 중앙값 앙상블이 올랐으므로 비용을 감수할 때만 별도 팔로 둔다. 입력 사용 증거와 섞지 않는다.
7. **본선 전이**: 진단 시맨틱으로 좋아지면, 실차 입력인 RGB+깊이에서 시맨틱을 예측하는 student를 학습하거나 시맨틱 teacher 특징을 증류한다. 진단 점수 자체를 본선 점수로 쓰지 않는다.

## 추천 실행 순서

1. Q15 stage a 구조 그대로 hole/boundary 지표 재평가 + 관측 고정/feather 대조
2. semantic_completed 전파 팔
3. FiLM vs dense spatial FiLM vs additive residual 같은 인코더 비교
4. stage b 지도/웨이포인트 캐시 준비 후 추가
5. stage c 인스턴스, stage d actor box 추가
6. hard shuffle/counterfactual/scale sweep으로 증거 확정
7. 효과가 확인되면 RGB+깊이 student 증류로 본선 전이

## 최종 의견

가장 먼저 할 일은 시맨틱을 더 세게 넣는 것이 아니라, **관측 고정을 유지한 채 구멍+경계에서만 증거를 재는 것**과 **빈 구멍까지 시맨틱·지도 정보를 전파하는 것**이다. 그 다음 stage b/c/d를 조건 분리로 붙이면 증거와 점수가 함께 커질 가능성이 가장 크다. FiLM만 키우거나 학습량만 늘리는 것은 geometry/feather shortcut을 그대로 둔 채 작은 차이만 흔들 수 있다.

## 미디어

- 사진: `media/contact_stagea_fusion_s1.jpg`
- 동영상: `media/gt_vs_q15_stagea_fusion_s1.mp4`, H.264 1024×288 yuv420p 10fps 50프레임, 서브2 원본과 SHA-256 일치
