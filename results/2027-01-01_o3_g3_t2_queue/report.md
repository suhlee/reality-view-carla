# O3안·G3안 설계 + T2/G3/O3 서브 큐 분배 (2027-01-01 11:03 KST Lee 지시)

지시: "O2, g2 에서 미관측 나누는걸 o3, g3라 하고 정보 많이 입력 가능하도록 해봐 t2 처럼. 그리고 t2 g3, o3 서브들 큐에 분배해서 넣어둬"

그림: `o3_g3_design_diagram.png` (1920×1400, 눈으로 확인 완료), 생성 `make_o3_g3_diagram.py`, 큐 추가 `append_queues.py`.

## O3안 — O2에서 미관측 분리
- 바탕 O2: O 기하 화면을 마지막 2D 픽셀 단계에서 생성 보정(기존은 전체 화면 보정, 최고 대표15 0.6864).
- O3 차이: 관측/미관측을 나눈다. 실제로 본 관측 픽셀은 O 기하 화면 그대로 고정 복사해 생성기가 건드리지 않고, 못 본 구멍+경계 띠만 FLUX 생성기가 residual로 채운다. ego Model3 따로 합성.

## G3안 — G2에서 미관측 분리
- 바탕 G2: G Gaussian 렌더 화면을 FLUX로 보정(서브1 큐, 아직 실행 전).
- G3 차이: Gaussian 커버리지(alpha)·깊이로 관측 마스크를 만들어 커버리지 높은 관측 픽셀은 렌더 그대로 고정 복사, 커버리지 낮은 구멍+경계 띠만 FLUX 생성기가 residual로 채운다. 정적/동적 분리 검토 포함.

## 정보 많이 입력 (T2처럼, 공통)
- geometry branch: 출력 정렬 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering(진단 통과 조합, far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual.
- raw branch: 어안 RGB 전용 인코더(DINOv2+CNN) → local/register.
- pose branch 별도: ego·카메라 자세, ray, yaw sin/cos → 전역 token.
- 시간 branch: 프레임 시각·Δt·ego-motion 변화·이전 화면 memory → 전역 token. 이전 생성 화면은 ego warp+노이즈로 생성기 시작점만(adapter 아님).
- 시맨틱·map·waypoint·instance·actor box: 전용 인코더, ★진단 arm 전용 — 본선 채택 근거 아님, 본선은 진단 제외 팔로 따로 판정.
- 층 주입 ON/OFF 둘 다(생성 실험 공통 규칙).

## 대조·판정 (공통)
- geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF(기존 전체 보정과 비교), 층 주입 ON/OFF.
- fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 구멍/경계 영역 SSIM/edge 분리 보고, 본학습 전 진단(cosine/gradient/entropy/overfit) 기록.
- O3 게이트 기준 O2 최고 0.6864+0.01. G3 게이트 기준 max(G 0.6778, G2 결과)+0.01 — G2가 아직 실행 전이라 실행 시점에 확정해 기록. T2 게이트 T 0.7285+0.01.

## 큐 분배 (실제 append + grep 검증 완료)
기존 큐와 심층 리서치 항목 뒤 맨 끝에 넣었고, 실행 중 항목(서브1 T 병렬 등)은 중단하지 않았다.

- 서브1 `/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md` 217행부터: T2안(221행) → G3안(227행).
  기존 순서 뒤: T 병렬 → stage d → target-map → atlas range → G2 → U 재실험 → W 재실험 → 심층 리서치 Y/T보강/AA/AD/W보강/G·T-G보강 → **T2 → G3**.
- 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 571행부터: O3안(575행).
  기존 순서 뒤: O2 FLUX 병렬 → O2 재투입 → V2 → Q15 → 깊이 재수집 → true1920 → Q14 → V 재실험 → O2 부품 재실험 → 심층 리서치 V2보강/O2보강/X보강/AB/AC/AE → **O3**.
- 분배 근거: T·G 캐시는 서브1, O2 캐시는 서브2에 있어 캐시 이동 없이 실행 가능. 그래서 서브1에 2개(T2, G3), 서브2에 1개(O3).
- 각 큐 항목에 공통 조건(관측 고정·구멍/경계만 생성·조건별 통로·층 주입 ON/OFF·remove/far-shuffle·게이트·해상도 표기·VRAM 30% 규칙)을 함께 기록했다.

## 상태
- O3·G3 등록+설계 완료, T2/G3/O3 큐 투입 완료. 실험 시작은 각 큐 순서가 왔을 때. Space/Git 동기화는 아직 안 함.
