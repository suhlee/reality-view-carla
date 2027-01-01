# Y안 등록: ControlNet식 additive dual branch (2027-01-01)

Lee 지시: 2027-01-01 10:38 KST, 심층 리서치 추가 대안 1순위를 Y안으로 등록.

## 정의

Y안은 기하+생성 대안이다. 출력 화면 격자에 정렬된 두 branch 특징을
cross-attention으로 위치를 찾게 하지 않고, multi-scale additive
(ControlNet/T2I-Adapter식 dense residual, zero convolution)로 생성기
층에 직접 더한다. attention은 비정렬·구멍 부분에만 보조로 둔다.

- raw branch: 원본 어안 RGB를 출력 격자에 warp/splat한 특징
  (DINOv2 토큰 + RGB CNN, 전용 인코더)
- geometry branch: 출력 정렬 깊이 투영 latent + 관측/구멍 마스크
  + 거리 (전용 인코더, geometry 진단 통과 조합: base RGB + xy
  임베딩 + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5만,
  aux 복원 손실 없음)
- 주입: 층별 additive residual, 층 주입 ON/OFF 둘 다 비교
- 관측 영역 고정, 구멍·경계 집중 (Lee 확정 2027-01-01 10:03 KST)
- ego 차 Model3 따로 렌더링·합성, 생성은 주변만
- 이전 생성 화면은 쓰면 ego warp+노이즈로 생성기 시작점에만,
  어댑터 금지

## 왜 Y인가

반복 실패 원인은 정렬된 조건까지 cross-attention이 위치를 찾게
맡겨 attention이 균일해지고(entropy 약 0.995) remove/far-shuffle이
fusion과 같아지는 것이다. additive는 위치 주소가 구조에 박혀 있어
이 실패를 직접 제거한다. 기존 인코더를 재사용할 수 있어 가장 빠른
원인 분리 검증이다.

## 대조와 판정

- 같은 인코더로 cross-attention vs additive vs FiLM 비교
- 층 주입 ON/OFF 둘 다, condition scale sweep 0/0.5/1/2/4
- raw/geometry/all remove, far-shuffle, hard-shuffle
  (patch shuffle, 좌우 flip, 같은 도로 다른 차선)
- RoboGeo 카메라 자세 교란 검증, gate·injection RMS/hidden RMS 기록
- 입력 사용 증거는 fusion > remove 이고 fusion > far-shuffle일 때만
- 게이트: 대표15 ΔSSIM ≥ +0.01, 엣지 유지 ≥ 80%, 표시50 하락 없음,
  hole-only SSIM/edge 분리 보고, blur로 산 SSIM은 승리 아님

## 위험

정렬이 틀리면 additive가 오류를 강하게 박는다. 정렬 오차와 신뢰도
마스크를 함께 봐야 한다.

## 상태

등록만 완료. 큐 투입·서버 배정·실험 시작은 아직 Lee 지시 없음.
부품(register token, 조건 분리 주입, flow loss, hole-only/BCC)은
Y안에도 팔로 분리해 적용할 수 있다.

출처: 심층 리서치 보고서
`../2027-01-01_deep_research/report.md` 후보 Y.
