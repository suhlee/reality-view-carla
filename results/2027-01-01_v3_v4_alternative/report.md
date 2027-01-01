# V3안·V4안 설계 + 서브2 큐 맨 뒤 투입 (2027-01-01 11:06 KST Lee 지시)

지시: "V2를 미관측만 생성하고 미관측은 최대한 정보 받는 방식으로 만들고, V도 이렇게 만들어 큐 맨 뒤에 넣어라. 이름은 V3와 V4로 구분하라."

그림: `v3_v4_design_diagram.png` (1920×1500, 눈으로 확인 완료), 생성 `make_v3_v4_diagram.py`, 큐 추가 `append_queue.py`.

## 이름 구분
- **V3안 = V2 기반** (이전 생성 화면 있음) + 미관측 분리 + 정보 최대 입력.
- **V4안 = V 기반** (이전 생성 화면 없음) + 미관측 분리 + 정보 최대 입력.
- V3와 V4의 차이는 이전 생성 화면 유무뿐이며, 그 외 조건을 동일하게 맞춰 이전 화면 기여만 분리한다.

## V3안 (V2에서 미관측 분리)
- 바탕 V2: ORV 구조 참고 병렬 인코더+Spatial Adapter → 공유 장면 표현 → MeanFlow 목적함수 생성 헤드 + 4DGS(gsplat) + Planner. 기존 V2 최고 대표15 0.6802.
- 차이: 전체 화면 생성이 아니라 관측/미관측을 나눈다. 실제로 본 관측 픽셀(geometry/4DGS 커버리지 높은 영역)은 고정 복사해 생성기가 건드리지 않고, 못 본 구멍+경계 띠만 생성 헤드가 residual로 채운다. ego Model3 따로 합성, 뒤 8m·높이 5m.
- 이전 생성 구간 8프레임은 ego-motion warp 정렬+노이즈 섞어 생성기 시작점만(adapter 아님). 비교 1프레임 vs 8프레임 vs 8프레임+최신 층 주입, 대조 prev remove/far-shuffle/nowarp, 노이즈 비율 축.

## V4안 (V에서 미관측 분리)
- 바탕 V: V3와 같은 구조, 이전 생성 화면 없음. 기존 V 본실험 대표15 0.6793, 입력 사용 증거 없음.
- 차이: V3와 동일하게 관측 픽셀 고정 복사, 미관측 구멍+경계 띠만 residual 생성. 이전 화면이 없는 대신 시간·pose 정보만 전역 token으로 넣는다.

## 미관측에 최대한 주는 정보 (공통, 조건별 전용 통로 분리)
- geometry branch: 출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리+4DGS 커버리지(alpha), xy·LayerNorm·centering(진단 통과 조합, far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual.
- raw branch: 어안 RGB 전용 인코더(DINOv2+CNN) → local/register.
- pose branch 별도: ego·카메라 자세, ray, yaw sin/cos → 전역 token.
- 시간 branch: 프레임 시각·Δt·ego-motion 변화 → 전역 token.
- 시맨틱·map·waypoint·instance·actor box: 전용 인코더, ★진단 arm 전용 — 본선 채택 근거 아님, 본선은 진단 제외 팔로 따로 판정, 시맨틱 포함 결과는 진단 상한.
- 층 주입 ON/OFF 둘 다(생성 실험 공통 규칙).

## 대조·판정 (공통)
- geometry만 / +시맨틱(진단) / +시간 / 전부, branch별 remove·far-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF(기존 V/V2 전체 생성과 비교), 층 주입 ON/OFF, no-4DGS.
- fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 V/V2 최고 대표15 0.6802+0.01=0.6902·edge retention 80%·표시50 하락 없음, 구멍/경계 영역 SSIM·edge 분리 보고, 본학습 전 진단(cosine/gradient/entropy/overfit) 기록, 사진/동영상 보고.
- 공식 MeanFlow 가중치 미확인 시 평균속도 목적함수 reduced로 표기. 해상도 축별 표기(native 1920 아니면 명시).

## 큐 투입 (실제 append + grep 검증 완료)
- 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 582행부터 V3·V4 절, V3안 586행 → V4안 594행. 기존 O3안(575행) 뒤, 즉 큐 맨 뒤 순서 V3 → V4.
- 기존 순서 뒤: O2 FLUX 병렬 → O2 재투입 → V2 → Q15 → 깊이 재수집 → true1920 → Q14 → V 재실험 → O2 부품 재실험 → 심층 리서치 V2보강/O2보강/X보강/AB/AC/AE → O3 → **V3 → V4**.
- 근거: V/V2 캐시와 코드가 서브2에 있어 이동 없이 실행 가능. 실행 중 항목은 중단하지 않았다.
- 각 항목에 공통 조건(관측 고정·구멍/경계만 생성·정보 최대 입력 통로·층 주입 ON/OFF·remove/far-shuffle·게이트·해상도 표기·VRAM 30% 규칙)을 함께 기록했다.

## 상태
- V3·V4 등록+설계 완료, 서브2 큐 맨 뒤 투입 완료. 실험 시작은 큐 순서가 왔을 때. Space/Git 동기화는 아직 안 함.
