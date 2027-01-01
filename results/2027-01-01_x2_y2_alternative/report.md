# X2안 · Y2안 — 관측/미관측 분리 · 미관측에 정보 많이 입력

Lee 지시 2027-01-01 11:11 KST: "이것들도 관측 미관측 분리하여 미관측에 많이 넣는거 같이 x2, y2 만들어줘 이거 없지? 그래서 x, y가 있는 큐에 넣어줘"

## 확인

- X2·Y2는 없었다. 새로 만들었다.
- X는 서브2 큐에 있다(우선순위 5 X 보강, `queue.md` 550행 확인). 그래서 X2는 서브2 큐 맨 뒤에 넣었다.
- Y는 서브1 큐에 있다(우선순위 1 Y안, `queue_stage4_onward.md` 195행 확인). 그래서 Y2는 서브1 큐 맨 뒤에 넣었다.
- 실행 중 항목은 중단하지 않았고, 기존 큐 순서도 바꾸지 않았다.

## 공통 설계 (T2/O3/G3/F3/V3/V4/W2/U2와 같은 기반)

- 마스크로 관측/미관측 분리: 출력 정렬 깊이 투영 관측/구멍 마스크로 나눠, 실제로 본 관측 영역은 고정 복사해 생성기가 건드리지 않고, 미관측 구멍+경계 띠만 생성기가 채운다.
- ego Model3 따로 렌더링·합성, 생성은 주변만, 최종 화면 뒤 8m·높이 5m.
- 미관측에는 정보를 최대한 주되 조건별 전용 통로로 분리한다(조건 분리 주입). 시맨틱 진단은 ★진단 arm 전용이라 본선 채택 근거가 아니며, 본선 판정은 진단 제외 팔로 따로 한다.
- 층 주입 ON/OFF 둘 다, branch dropout, hard-negative far-shuffle, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단, hidden 대비 주입 RMS 비율 기록.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 ΔSSIM ≥ +0.01, edge retention ≥ 80%, 표시50 하락 없음, 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.

## X2안 — X + 미관측 분리 (서브2)

- 바탕은 X안: 깊이(depth)·기하(geometry)·시간(time)·진단(diagnostic) 정보를 최대한 다 쓰고 어안 RGB 비중은 꽤 낮추는 안.
- geometry·깊이 branch(출력 정렬 투영+관측/구멍 마스크+거리, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual.
- 시간·pose branch(프레임 시각·Δt·ego-motion·pose 변화, 카메라 자세·ray·yaw sin/cos) → 전역 token 별도.
- 시맨틱 진단 branch(semantic/map/waypoint/instance/actor box, 어디에 무엇이 있나) → 전용 인코더 dense, 진단 arm 전용.
- 어안 RGB 전용 인코더(DINOv2+RGB CNN) 낮은 비중 → local/register. 비중 축 0/낮음/기존 비교, 어안 RGB remove/far-shuffle 포함.
- 이전 생성 화면은 ego-motion warp+노이즈로 생성기 시작점만(구멍/경계 마스크 안), adapter 아님.
- 어안 RGB 비중이 낮아 base RGB 포함 진단 통과 조합을 가정하지 않고 본학습 전 진단을 X2 조건에서 재측정한다.
- 대조: geometry만/+시간/+시맨틱/전부, branch별 remove·far-shuffle, pose 교란(RoboGeo식), prev remove/shuffle/nowarp, 관측 고정 ON/OFF(기존 X와 비교), 층 주입 ON vs OFF.

## Y2안 — Y + 미관측 분리 (서브1)

- 바탕은 Y안: ControlNet식 additive dual branch. 정렬 조건을 cross-attention이 위치를 찾게 하지 않고 multi-scale additive dense residual로 생성기 층에 직접 더한다.
- Y에 이미 있던 관측 고정·구멍/경계 집중을 마스크 분리로 명시 강화한 판이다.
- raw branch(원본 어안 RGB 출력 격자 warp/splat, DINOv2 토큰+RGB CNN 전용 인코더) → additive residual.
- geometry branch(출력 정렬 깊이 투영 latent+관측/구멍 마스크+거리, geometry 진단 통과 조합: base RGB+xy embedding+LayerNorm+token centering+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → additive residual.
- pose·시간 branch 추가(카메라 자세·ray·yaw sin/cos, 프레임 시각·Δt·ego-motion) → 전역 token 별도.
- 시맨틱 진단 branch 추가(어디에 무엇이 있나) → 전용 인코더 dense, 진단 arm 전용.
- 이전 생성 화면은 쓰면 ego warp+노이즈로 생성기 시작점만, adapter 금지.
- 대조: 같은 인코더 cross-attention vs additive vs FiLM, condition scale sweep 0/0.5/1/2/4, raw만/+geometry/+pose·시간/+시맨틱/전부, branch별 remove·far-shuffle·hard-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF(기존 Y와 비교), 층 주입 ON vs OFF. blur로 산 SSIM은 승리 아님.

## 큐 투입 검증 (실측 2027-01-01 11:11 KST 전후)

- 서브1 큐 `/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md`: Y2안 절 258행, 총 267행. 맨 뒤(U2 뒤) append, grep 검증 완료.
- 서브2 큐 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md`: X2안 절 603행, 총 612행. 맨 뒤(V4 뒤) append, grep 검증 완료.
- 실험 시작은 각 큐 순서가 도달할 때이며, Space/Git 동기화는 아직 하지 않았다.

## 파일

- 그림: `x2_y2_design_diagram.png` (1920×1350, 눈으로 확인)
- 그림 스크립트: `make_x2_y2_diagram.py`
- 큐 append 스크립트: `append_queues.py`
