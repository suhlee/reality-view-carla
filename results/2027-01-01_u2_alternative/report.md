# U2안 — U + 미관측 분리 · 정보 많이 입력

Lee 지시 2027-01-01 11:10 KST: "U2도 만들어 작업이 적은 서브 둘중 하나 큐에 넣어줘"

## 서버 선택 근거 (실측 2027-01-01 11:10 KST 전후)

- 서브1 큐 파일 244행, 서브2 큐 파일 600행 — 서브1이 작업이 적다.
- U 캐시/코드가 서브1(`/mnt/data/suhlee/u-flux-20261231/`)에 있어 이동 없이 실행 가능하다.
- 실행 중 항목(서브1 T 병렬)은 중단하지 않았다. U2는 서브1 큐 맨 뒤(W2 뒤)에 append했다.

## 설계

- 바탕은 U안: 이전 생성 화면 ego-motion warp + 노이즈 섞어 생성기 시작점으로 피드백하는 생성 구조(FLUX 계열, MeanFlow/LCM 공식 가중치 미확인 시 표기).
- U2 차이 — 미관측 분리: 출력 정렬 깊이 투영에서 만든 관측/구멍 마스크로 나눠, 실제로 본 관측 영역은 고정 복사해 생성기가 다시 만들거나 이전 화면으로 덮어쓰지 않고, 미관측 구멍+경계 띠만 생성기가 residual로 채운다. ego Model3 따로 합성, 최종 화면 뒤 8m·높이 5m.
- 정보 많이 입력, 조건별 전용 통로(조건 분리 주입):
  - raw 어안 RGB 전용 인코더(DINOv2 토큰+RGB CNN, patch xy·camera ray·카메라 위치/자세·시간·modality, rear yaw sin/cos) → local/register
  - geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy embedding+LayerNorm+token centering, geometry 진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual
  - 시맨틱 진단(어디에 무엇이 있나: 차선·도로·차·보행자, map/waypoint/instance/actor box 포함 시 각각 전용 인코더) → 전용 인코더 dense, ★ 진단 arm 전용이라 본선 채택 근거 아님. 본선 판정은 진단 제외 팔로 따로 한다.
  - pose branch 별도(카메라 자세·ray·yaw sin/cos)·시간 branch(프레임 시각·Δt·ego-motion 변화) → 전역 token
- 이전 생성 구간8은 ego warp+노이즈로 생성기 시작점만(구멍/경계 마스크 안에서만), adapter로 넣지 않는다. 1프레임 vs 구간8, 층 주입 ON/OFF 둘 다 비교. branch dropout, hard-negative far-shuffle, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단, hidden 대비 주입 RMS 비율 기록.
- 대조: raw만 / +geometry / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란(RoboGeo식), prev remove/shuffle/nowarp, 관측 고정 ON/OFF(기존 U 전체 생성과 비교), 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 F2 0.6230+0.01, edge retention ≥ 80%, 표시50 하락 없음. U 기존 결과(warp 0.3785, 강화 재실험 최고 0.3596) 대비 개선도 함께 보고. 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.

## 상태

- U2 등록 + 서브1 큐 맨 뒤 투입 완료(아래 검증 참조). 실험 시작은 큐 순서 도달 시.
- Space/Git 동기화는 아직 하지 않았다.
