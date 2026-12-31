
## Adapter branch 축소 실험: raw+geometry 두 개만 (Lee 승인 2026-12-31 22:27 KST)

- 목적: 어댑터로 들어가는 branch가 너무 많아 중복·평균화로 입력 사용 증거가 흐려지는지 확인한다.
- 조건: 어댑터 branch는 **raw**와 **geometry** 두 개만 남긴다.
  - raw: 원본 어안 RGB DINOv2 토큰 + RGB CNN 특징.
  - geometry: 출력 화면에 맞춘 깊이 투영 RGB latent + 관측/구멍 마스크 + 깊이/거리 특징.
  - diagnostic branch(camera semantic/map/waypoint/instance/actor box)는 이 실험에서는 제거한다. 진단 입력 기여도는 별도 diagnostic 팔로만 분리한다.
  - temporal branch는 이 실험에서는 제거한다. 이전 생성 화면이 필요한 안(E2/F2/U/V2/W)에서는 이전 화면을 어댑터로 보내지 않고 ego-motion warp 정렬 후 노이즈를 섞어 생성기 시작점/힌트로만 넣는다.
- 비교 팔:
  1. raw+geometry fusion
  2. raw only
  3. geometry only
  4. raw remove / raw shuffle(far-shuffle)
  5. geometry remove / geometry shuffle(far-shuffle)
  6. all remove / all shuffle(far-shuffle)
  7. 기존 4-branch(raw+geometry+temporal+diagnostic) 대조가 가능하면 같은 조건으로 병기한다.
- 입력 사용 증거 기준: fusion이 remove보다 높고 shuffle보다도 높아야 한다. raw/geometry 각각도 remove/shuffle보다 높아야 해당 branch 사용 증거로 인정한다. 제거·셔플해도 점수가 같거나 높으면 입력 사용 증거 없음으로 보고한다.
- 어댑터 전달 원칙 적용:
  - 토큰마다 patch xy, camera ray, 카메라 위치/자세, 시간, modality 임베딩을 붙인다. rear yaw는 sin/cos로 표현한다.
  - geometry 조건은 atlas top-down 변환을 cross-attention에 맡기지 말고, 기하 투영으로 출력 화면 위치에 맞춘다.
  - branch dropout과 far-shuffle 대조를 적용한다. 인접 프레임 shuffle만으로 대조하지 않는다.
  - hidden 대비 주입 RMS 비율을 층별로 기록한다. hook RMS 절대값만 기록하지 않는다.
  - 본학습 전 진단: correct vs far-shuffle 어댑터 출력 cosine, branch별 gradient norm, attention entropy, 8장면 overfit probe.
- 게이트/보고: 대표15 ΔSSIM ≥ +0.01, 엣지 유지율 ≥ 80%, 표시50 하락 없음, 사진 확인. 팔마다 점수·게이트·미달 이유·사진·동영상·의견을 따로 보고한다.
- 해상도: supervision/render/generation/semantic/instance/depth 1920 원칙을 적용하되, 제한 시 측정 후 라벨 우회로 기록한다. 생성 해상도를 줄여야 하는 안은 메인에서 하지 않고 서브에 배정한다.
- 운영: 실행 중 작업은 중단하지 않는다. 다음 어댑터 실험 팔부터 적용한다. 서브1/서브2는 VRAM 30% 이상 사용 가능할 때 시작하고, free<6GiB guard는 우리 작업만 대기/중단하며 다른 사용자 작업은 건드리지 않는다.
