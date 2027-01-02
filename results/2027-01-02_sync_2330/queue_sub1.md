# T안 4단계 이후 큐 (Lee 지시 2026-12-30 14:20~16:56 KST)

## 완료 (2026-12-30)

1. **T-G 4단계 (서브1) 완료**: 대표15 0.6751 (+0.0004), 게이트 미달, 단독 미채택.
2. **중앙값 누적 재학습 완료**: 대표15 0.6804 (-0.0059), 게이트 미달, 단독 미채택.
3. **SD3 비교 시도 완료(차단)**: 공식 저장소 라이선스/인증 게이트 401, 우회 없음, 성능 판정 없음.
- **위치 신호 진단 완료** (Lee 16:51 지시): 관측 신호 pos_obs 보류 오차 0.04369로 조화 채움 0.04158 미달, 정답 신호 진단 상한 0.01767. 위치 정보는 결정적이나 관측 신호가 부족함. 미채택.
- **렌더·지도 해상도 진단 완료** (Lee 16:53~16:56 지시, 큐보다 먼저): 렌더1920 지도1536+비대체 768축소 0.6533, 지도768과 동점. 해상도 단독 미채택, 병목은 차선 위치.
- **시맨틱·웨이포인트 진단 완료** (Lee 17:16 지시로 9번을 앞당겨 실행): 지도 정적 시맨틱 7채널/웨이포인트 6채널/둘 다를 아틀라스 UNet 입력에 추가. 대표15 base9 0.6802, sem 0.6800, wp 0.6803, both 0.6802, 전부 조화 채움 0.6863 미달·게이트 미달. 채널 추가 방식 미채택. 보고서 `report_sem_wp_diag.md`.

## 진행 중 / 다음 (Lee 2026-12-30 18:16~18:46 지시)

- **카메라 시맨틱 지도1536·렌더1920 진단 (서브1, 진행 중)**: CARLA 어안 시맨틱 카메라 라벨(건물/차량/표지 포함)을 깊이로 지도1536(±15m)에 투영해 10채널 입력, 최종 렌더1920×1080. 팔 순서 `cam_sem:1500` → `cam_sem_contrast:1500` → `cam_sem_long:6000`. CARLA 정답 라벨이라 진단 전용, 실차 입력 아님.
- **CARLA 입력 손실 강제 (Lee 18:46 큐 지시, 위 큐 2번)**: 올바른 시맨틱과 다른 샘플 시맨틱으로 바꾼 입력의 정답 오차 차이를 margin 0.005 이상 벌리도록 `0.5*relu(0.005-(L1_shuffled-L1_correct))` 벌칙. 모델이 CARLA 입력을 무시하면 벌칙을 받는다. 홀드아웃에서 shuffled 오차와 gap도 함께 보고한다. 지도 시맨틱/웨이포인트 채널 추가가 무효과였던 것과 달리, 정보 사용 자체를 손실로 강제하는 실험이다.

## 남은 큐 (렌더·지도 후 순서대로)

4. **동적 마스킹 재수집**: 동적 객체가 정답 아틀라스에 번지지 않게 마스킹 가능한 데이터 재수집/재구성.
5. **데이터 대폭 확대**: 학습 아틀라스 데이터 확대.
6. **조건 드롭아웃**: 잔차/부분 확산 또는 학습형 완성에 조건 드롭아웃 적용.
7. **근거리 제한 합성**: 맑음 near6 등 근거리 제한 합성의 손실 축소 채택 검토.
8. **차선 제약 손실**: 차선 위치·연속성을 제약하는 손실을 T 학습형 완성에 추가해, 생성 채움이 차선/횡단보도를 잘못된 위치에 그리는 문제를 줄인다. 시맨틱 GT는 쓰지 않고 관측 차선 기하에서 제약을 만든다. (시맨틱·웨이포인트 채널 입력이 무효과였으므로, 정보를 손실로 강제하는 이 항목의 우선순위가 올라감.)

9. **전용 인코더 융합 (Lee 2026-12-30 19:56 지시, T 큐 마지막)**: 카메라 시맨틱 → 지도/웨이포인트 → 인스턴스 → 액터 박스(마지막 진단 팔로 분리) 순서로 추가 CARLA 입력을 단순 채널로 붙이지 말고 입력 종류별 전용 인코더로 변환한 뒤 아틀라스 완성 UNet 중간층(병목+디코더 스킵)에 FiLM/concat으로 융합한다. 채널 방식 대조군, 전용 인코더 융합 팔, 입력 제거/셔플 팔을 분리하고 대표15·표시50·경계 유지율·배경 움직임·사진/영상으로 보고한다. 각 팔 완료 시 전체 큐를 기다리지 말고 하나씩 보고한다. 설계 `design_dedicated_encoder_fusion.md`. 현재 진행 중 큐를 중단하지 않고 그 뒤에 실행한다.

공통 조건: 깊이센서 모드, 어안4 RGB1920+깊이1920만, 시맨틱 GT 금지(진단 오라클 제외), Model3 자차, 뒤8m·위5m, 평가768×432, 대표15/맑음9/비6/표시50. 게이트 대표15 +0.01, 엣지 유지80%, 표시50 하락 없음. 서브1 산출물은 /mnt/data/suhlee, 다른 사용자 작업 무간섭, 삭제 없음, VRAM 여유<6,144MiB이면 우리 작업만 양보.

## Supervision resolution 1920 order (Lee, 2026-12-31 08:36 KST)
- From now on, every new experiment arm uses supervision (training/evaluation target screen) width 1920, i.e. 1920x1080 for 16:9 screen supervision, unless the arm has no screen-supervision target; then record why not applicable and keep its native target (e.g. T atlas-map loss) separate.
- Do NOT interrupt or change the currently running arm. Apply from the next arm onward.
- This is a condition change: do not compare directly with pre-1920-supervision baselines/gates as if matched. Report (a) 1920-supervision score, (b) 768-reduced score for continuity, (c) GT source: native 1920x1080 collection vs upscaled 1280x720 GT (upscaled = diagnostic label, not native detail). Adoption/gate verdict requires a matched 1920-supervision baseline/control rerun or must be labelled diagnostic-only.
- Generation resolution, render resolution, atlas resolution/range, camera/depth resolution are separate axes; record each beside the score. Raising supervision alone does not prove sharper input/generation.
- If 1920 supervision is infeasible on the host (e.g. main 8GB OOM), record the measured failure and use a labelled workaround (crop/sequential/CPU loss) without silently lowering supervision; quality verdict stays diagnostic until matched.

### Sub1 applicability (checked 2026-12-31 08:37 KST)
- Running, unchanged: T dedicated-encoder fusion stage d actor-box (elapsed 52:57 at check, GPU 52%, VRAM 43343MiB used). Its render is already 1920x1080; atlas 1536x1536 +-15m unchanged for this arm.
- Next arms (atlas range +-20m/2048, dynamic masking/data expansion/dropout/near composite, target-map improvement then camera-semantic rerun, lane/loss forcing, G2 FLUX): screen supervision/render target 1920x1080. T atlas-map loss target is not a screen; record atlas size/range/cell separately and do not call atlas 1536/2048 'supervision 1920'. G/G2 next arms: supervision/render 1920x1080 (was 768x432), matched baseline rerun required for gate. H is sub2, not here.

## Render resolution 1920 order (Lee, 2026-12-31 08:37 KST)
- From now on, every new experiment arm renders the final rear8m/above5m screen at width 1920, i.e. 1920x1080, together with supervision 1920x1080 (order 08:36 KST). Apply from the next arm onward; do not interrupt or change the currently running arm.
- Render, supervision, generation, atlas, camera, depth are separate axes; record each beside every score. A 1920 render of a lower-resolution generation/atlas does not prove native 1920 detail.
- Condition change: report 1920x1080 score plus 768-reduced continuity score, GT source native 1920 vs upscaled 1280x720, and label gate/adoption diagnostic-only until a matched 1920 render+supervision baseline/control rerun exists. Old 768-render baselines/gates are continuity only.
- Media: keep GT|result comparison readable; if GT is 1280x720 native, state upscale in caption. Do not silently downscale the 1920 result in the record; a 1024x288 chat video is a delivery copy, original 1920 frames/video retained where feasible.
- If 1920 render is infeasible on host (main 8GB), record measured OOM/time and labelled workaround; do not silently render 768 and call it 1920.

### Sub1 applicability
- Running unchanged at 08:37 KST check: T stage d actor-box, already render 1920x1080, atlas 1536x1536. Next T/G/G2 arms: render+supervision 1920x1080; atlas size/range/cell recorded separately. G was render 768x432 -> 1920x1080 next arm, matched baseline required.
2026-12-31 08:38 KST Lee order: semantic and instance resolution also 1920x1080 from next arm, together with supervision/render/generation 1920. If limited by OOM/time/collapse/sensor bundle, record measured limit and use labelled workaround; do not silently lower and call it 1920. Separate axes in score line: camera/depth/semantic/instance/atlas/generation/supervision/render.

## 인코더 융합 개선 원칙 (Lee 승인 2026-12-31 09:45 KST)

배경: 전용 인코더 융합을 해도 제거/셔플 대조군에서 점수가 거의 안 떨어진 사례가 반복됐다(T stage a/b/c, B SDXL, U SD1.5+LCM). 이는 융합 특징이 생성기 안에서 위치 결정에 쓰이지 않는다는 뜻이다. 앞으로 모든 서버의 다음 팔 설계에 아래를 고려한다. 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.

1. Hard negative 대조 손실: 무작위 셔플만이 아니라 비슷한 장면의 다른 지도/시맨틱/웨이포인트를 섞은 hard negative를 포함한다. 맞는 조건이 섞은 조건보다 확실히 잘 맞아야 하며, margin/weight를 기록한다.
2. Cross-attention 정렬: 인코더 출력을 단순 채널 연결/합산하지 않고, 생성기/UNet의 초기·중간층에서 cross-attention 또는 동등한 정렬 기제로 조건 특징을 참조하게 한다. FiLM만 쓰는 경우 그 한계를 기록한다.
3. 인코더 dropout/bottleneck: 조건 그룹 dropout으로 특정 입력 없이는 맞힐 수 없게 강제 의존성을 만들고, 필요하면 bottleneck token으로 압축해 핵심 위치 정보만 통과시킨다. dropout 비율과 bottleneck 크기를 기록한다.
4. 초기·중간층 반복 주입: 마지막 층 한 번이 아니라 초기·중간층에 반복 주입해 평균 도로 prior가 굳기 전에 위치를 정하게 한다. 주입 위치를 팔마다 명시한다.
5. 목표 지도/학습 목표 선명화: 동적 차량·그림자 마스킹 또는 하향 가중, 비·젖은 노면 분리, 신뢰도 높은 관측만 남기기, 차선·횡단보도 정렬, 근거리 가중치를 적용한다. 목표가 뭉개져 있으면 입력을 써도 날카로운 구조를 배울 수 없다.
6. Long-tail 데이터: 곡선, 교차로, 차량 많은 장면, 비, 비정형 도로처럼 평균 도로로는 맞힐 수 없는 장면을 늘린다. 데이터 구성 비율을 기록한다.
7. 인코더 사전학습: 본 학습 전에 인코더가 입력만으로 지도/웨이포인트/시맨틱의 공간 특징을 복원하는 보조 과제로 예열하는 팔을 고려한다.

사용 증거 확인(필수):
- 모든 융합 팔은 채널 연결 대조군, 입력 제거(remove), 입력 셔플(shuffle, 가능하면 hard negative 셔플) 대조군을 함께 둔다.
- 사용 증거는 fusion 점수가 remove와 shuffle보다 모두 높을 때만 인정한다. 제거/셔플에서 안 떨어지면 "입력 사용 증거 없음"으로 보고하고, 게이트 미달 이유에 융합 강도/주입 위치/대조 손실/목표 품질을 분리해 적는다.
- 게이트: 대표15 ΔSSIM >= +0.01, 엣지 유지율 >= 80%, 표시50 하락 없음, 사진 확인. 점수 옆에 입력별 인코더, 융합 위치, 감독/렌더/생성/시맨틱/인스턴스/깊이 해상도를 기록한다.
- 1920 원칙(2026-12-31 08:36-08:39 KST 지시)과 함께 적용한다. 제한이 있으면 OOM/시간/붕괴를 측정해 기록하고 라벨 붙인 우회를 쓰며 조용히 낮추지 않는다.
- 위 7가지를 한 팔에 다 넣을 수 없으면, 무엇을 넣고 무엇을 뺐는지와 이유를 기록한다. 우선순위는 대조 손실 강화, 초기·중간층 주입, 목표 선명화, long-tail 데이터 순이다.

## 입력 사용 강제 실험 (Lee 승인 2026-12-31 13:15 KST)
- 목적: 인코더 입력이 실제로 쓰이게 만든다. fusion이 remove와 shuffle보다 모두 높을 때만 입력 사용 증거로 인정한다.
- 다음 팔 적용: hard negative 대조(비슷한 장면의 틀린 조건), 초기·중간층 반복 주입(cross-attention/FiLM 다층), 인코더 dropout/bottleneck, 목표 지도 선명화, long-tail 데이터(곡선·교차로·차량 많음·비).
- 대조군 필수: channel, fusion, fusion_remove, fusion_shuffle(hard negative 포함). 제거/셔플에서 안 떨어지면 입력 사용 증거 없음으로 보고하고 융합 강도/주입 위치/대조 손실/목표 품질을 분리해 이유를 적는다.
- 실행 중 팔은 중단하지 않는다. 다음 팔 시작 시 조건 줄로 실제 적용 여부를 확인한다.

- V안 ORV 등록·보류 (2026-12-31 13:48 KST Lee 지시): DINO 특징 + 4D 공유 장면 표현 + 4DGS/MeanFlow/Planner 병렬 헤드. 프로젝트 https://openrealityview.github.io/open-reality-view/ GitHub https://github.com/OpenRealityView/open-reality-view 코드 Apache-2.0, 코드·모델·논문 coming soon, 데이터셋 비영리 라이선스 제한. 실행 검증 전이라 실행 큐에 넣지 않음.


## U 주입 강도·위치 재설계 + 위치 손실 강화 재실험 (Lee 승인 2026-12-31 21:03 KST)

- 배경: U FLUX 병렬 융합 대표15 0.3750/표시50 0.3115, 원래 설계 warp+노이즈 혼합 대표15 0.3785/표시50 0.4225로 게이트 대실패. remove_all/shuffle_all이 fusion 이상이라 입력 사용 증거 없음. 어댑터가 조건 위치 내용을 읽지 못하고 평균 도로 잔차로 FLUX 화면을 덮은 것이 주원인으로 판단됨.
- 재실험 설계: 어댑터 주입 강도(스케일 스윕)와 주입 위치(초기/중간/후기 층 조합)를 다시 설계하고, 차선·횡단보도·canny/edge 위치 손실을 강화한다. 이전 생성 화면은 어댑터로 보내지 않고 ego-motion warp 정렬 후 노이즈를 섞어 생성기 시작점으로만 넣는다. 어댑터는 어안 RGB/깊이 등 카메라 특징 조건을 넣는 쪽이다.
- 함께 적용: branch/modality dropout, hard-negative 대조 강화, 관측 영역 고정·빈 영역 중심 생성 검토, long-tail 장면(교차로·곡선·차량 많음) 가중.
- 대조군 필수: fusion, channel 대조, branch remove, branch shuffle(hard negative), warp 유/무, 노이즈 비율 스윕. fusion > remove 이고 fusion > shuffle일 때만 입력 사용 증거로 인정한다.
- 게이트: 대표15 ΔSSIM >= +0.01 (기준선 명시), 엣지 유지율 >= 80%, 표시50 하락 없음, 사진/영상 확인. 점수 옆에 생성/감독/렌더 해상도와 GT 출처를 기록하고, 1920 원칙 적용 여부와 제한 시 측정된 실패를 기록한다.
- 큐 위치: 기존 서브1 큐 순서를 임의로 바꾸지 않고 이 항목을 추가한다. 실행 중 작업은 중단하지 않으며, 시작 시 VRAM 30% 규칙과 다른 사용자 작업 무간섭, free<6GiB guard를 지킨다.

### U 재실험 시작 (Lee 2026-12-31 21:05~21:07 KST)
- 이유: 3개 비교 자체가 아니라 이전 U 결과가 너무 안 좋아서(대표15 0.375~0.379, 입력 사용 증거 없음) 보강 재실험이다. 비교는 보강 증거다.
- 21:14 KST 서브1 시작, 러너 PID 2547674, 코드 code/u_flux_retry8.py, 로그 out_retry8/logs/retry8.log, 요약 out_retry8/summary_retry8.json.
- 팔 순서 각 1500스텝: seg8_earlymid_rms005 -> seg8_earlymid_rms015 -> seg8_all_rms005. 주입 RMS 정규화(0.05/0.15), 초기/중간 vs 전체 사이트, 위치 손실 1+18*edge+기울기/시간차, 대조 margin 0.05 가중3, branch dropout 0.25.
- 3개 비교(같은 어댑터 표시50): 구간8(이전 구간 8개 warp+노이즈 -> 다음 8개 함께 생성) / 1프레임(이전 1개) / 구간8+층별 최신 특징 재주입. 대조 remove/shuffle/nowarp/sigma 스윕, fusion>remove 이고 >shuffle일 때만 입력 사용 증거.
- 생성/감독 512x288, 렌더 768 업스케일, native 1920 아님 연속성 진단. VRAM 시작 free 67%, free<6GiB guard, 다른 사용자 무간섭.

## W안 UVE식 시각 특징 대안 등록 (Lee, 2026-12-31 21:54 KST)
- W안: DINOv2 토큰+RGB CNN 다중 해상도+깊이 CNN+최근 시간 특징열을 UVE식 시각 특징으로 만들고, 이전 생성 구간 8프레임 warp+노이즈 시작점 생성기에 Spatial Adapter로 조건 주입. atlas 미사용.
- 이전 화면은 어댑터로 보내지 않고 생성기 시작점으로만 넣음. 1프레임 vs 8프레임 구간, 최신 층 주입 on/off 비교.
- 토큰 xy/ray/카메라/시간/modality 임베딩, rear yaw sin/cos, far-shuffle 대조, branch/prev remove/shuffle, 위치 손실 1+18*edge, branch dropout 0.25, hard-negative margin 0.05 weight 3.
- 본학습 전 진단: hidden 대비 주입 RMS 비율, correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe.
- 큐 위치: 실행 중 U 재실험 중단 없음. U 재실험 결과 보고 후 Lee 결정, 기본 제안은 U 재실험 직후 W 탐침.
## 어댑터 전달 문제 해결 원칙 (Lee, 2026-12-31 21:57 KST)
- 적용 범위: 어댑터를 쓰는 모든 실험. 실행 중 작업은 중단하지 않고 다음 팔부터 적용한다.
- 토큰마다 patch xy, camera ray, 카메라 위치/자세, 시간, modality 임베딩을 붙인다. rear yaw는 sin/cos로 표현한다.
- 기하 투영으로 출력 화면에 정렬한다. atlas top-down 조건을 cross-attention이 알아서 변환하게 두지 않는다.
- branch dropout과 far-shuffle 대조를 적용한다. fusion이 remove보다 높고 shuffle보다도 높을 때만 입력 사용 증거로 인정한다.
- hidden 대비 주입 RMS 비율을 기록한다.
- 본학습 전 진단: correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe.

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

## U 재실험 다시 큐 맨 뒤 (Lee 지시 2027-01-01 07:56 KST)
- 서브1 큐 맨 뒤에 U 재실험을 다시 넣는다.
- 어댑터 전달 원칙 적용: patch xy/camera ray/카메라 위치자세/시간/modality 임베딩, rear yaw sin/cos, 기하 투영 출력 정렬, branch dropout+far-shuffle, hidden 대비 주입 RMS 비율 기록, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit probe.
- raw+geometry 두 branch 조건 적용. diagnostic/temporal adapter branch 제거, diagnostic은 별도 팔로만 분리.
- 이전 생성 화면은 어댑터로 보내지 않고 ego-motion warp+노이즈로 생성기 시작점/힌트로만 입력.
- 입력 사용 증거: fusion이 remove와 shuffle보다 모두 높아야 인정.

## 본학습 전 geometry 진단 결과 (Lee 지시 2027-01-01 07:55 KST, 서브1 실행)
- 대리 Spatial Adapter 진단(U 캐시 264프레임, atlas 유래 cond 384, native 1920 아님, 출력 정렬 깊이 투영 아님). 시작 VRAM free 73.1%, 우리 메모리 8% 상한, 다른 사용자 무간섭.
- 통과 조합: geometry base RGB 포함 + xy + LayerNorm + 토큰 평균 제거 + far-scene InfoNCE 0.5만. geometry cosine 0.550, geometry/raw 주손실 gradient 비율 0.555, entropy 정규화 0.776, overfit 감소 64.4%, geometry shuffle gap 0.0572, remove gap 0.0897.
- geometry aux 복원 손실은 cosine 0.910, gradient 비율 0.011, shuffle gap 0.0000으로 해로워 넣지 않는다.
- 제안 통과 기준(assistant 제안): geometry cosine <=0.95, gradient 비율 0.2-5.0, entropy 정규화 <=0.95, overfit 감소 >=30%, geometry shuffle gap >=0.005. 본학습 직전 출력 정렬 조건에서 재측정하고, 본학습 판정은 fusion>remove 이고 fusion>far-shuffle로 다시 한다.
- 산출물: /mnt/data/suhlee/geometry-diag-20270101/summary.json, geometry_diag.py. W 탐침 시작 여부는 Lee 결정 대기.

## W 탐침 시작 (Lee 지시 2027-01-01 08:02 KST, 서브1 실행 중)
- geometry 진단 통과 조합 적용: geometry base RGB 포함(cond 0:9)+xy 임베딩+LayerNorm+토큰 centering+far-scene InfoNCE 0.5만, geometry aux 복원 손실 없음.
- raw+geometry 두 branch만. diagnostic/temporal adapter branch 제거. 이전 생성 구간8은 ego warp+노이즈로 생성기 시작점에만 입력, 어댑터로 보내지 않음.
- 어댑터 전달 원칙: patch xy, nominal camera yaw sin/cos+camera index(exact ray/pose 캐시에 없어 placeholder 라벨), 시간/modality 임베딩, branch dropout 0.25, far-shuffle 다른 run 대조, hidden 대비 주입 RMS 비율 cap 0.15 기록, 본학습 전 cosine/branch gradient/attention entropy/8장면 overfit 진단.
- 팔 w_probe_seg8_earlymid_cap015 600스텝 구간8, sites d0/d6/d12/s0/s12, 위치손실 1+18*edge, hard-negative margin 0.05 weight 3.
- 캐시 한계: cond atlas 유래 384 base, 출력 정렬 깊이 투영 아님, native 1920 아님. 생성/감독 512x288, 렌더/평가 768x432 업스케일. FLUX schnell 4스텝.
- 시작 VRAM free 71127/97287MiB 73.1%로 30% 규칙 충족, free<6GiB guard. 코드 /mnt/data/suhlee/w-probe-20270101/w_probe.py, 로그 logs/w_probe.log, 출력 /mnt/data/suhlee/u-flux-20261231/out_w_probe/.
- 게이트 대표15 F2 0.6230+0.01, 엣지 유지 80%, 표시50 하락 없음. 입력 사용 증거는 fusion>remove 이고 fusion>far-shuffle일 때만, all/raw/geometry 각각 판정.

## 층 주입 on/off 비교 원칙 (Lee 2027-01-01 08:10 KST)
- 생성 실험마다 층 주입(layer injection)을 한 팔과 하지 않은 팔을 모두 실험한다.
- 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.
- 같은 조건에서 층 주입 on/off만 바꿔 비교하고, 대표15/표시50, 게이트, remove/far-shuffle 입력 사용 증거, 사진/동영상을 함께 보고한다.
- 첫 실행은 주입 hook torch import 누락으로 진단 단계에서 중단, 수정 후 logs/w_probe2.log로 재시작. 코드 SHA-256 28fb2acc507a278f897e5b456e423f9334b0f784112e6124f45bdd82c1cad352.
- 두 번째 실행 gradient checkpointing 재계산 불일치 중단. 주입 비율 초기화 0.00007-0.00287로 작아 hidden 대비 RMS 비율 정확히 0.05 정규화, checkpointing 끄고 팔 w_probe_seg8_earlymid_ratio005로 logs/w_probe3.log 재시작. 진단 geometry cosine 0.802, gradient 비율 0.3342, entropy 정규화 0.9966, overfit 감소 62.8%, shuffle gap 0.04611. 코드 SHA-256 5b4504b7f634b5adbd49c66357183b8236b1579517f4e04ee3189bd361a2a7ca.
- 세 번째 실행 step50 VRAM guard free 931MiB 중단. 주입 scale detach 상수 분리+gradient checkpointing 복원해 logs/w_probe4.log 재시작. 진단 geometry cosine 0.89008 gradient 비율 0.3119 entropy 정규화 0.9952 overfit 감소 64.7% shuffle gap 0.04716. 코드 SHA-256 6085c81bf318c2d98521ae28818fde25b58ed48e2946416b3cf92f22b0d9b10c.
- 네 번째 실행 checkpoint 재계산 불일치 중단. 주입 scale no_grad float 상수로 바꿔 logs/w_probe5.log 재시작. 코드 SHA-256 e81c9b33b730bf6eb6a266663bff5e93042cd3d4870e084d13393613d41ac90a.
- 최종 실행 PID 3136755 step50 확인: loss_c 0.65889 far 0.67388 gap 0.01499 InfoNCE 0.52782 free 38927MiB. 진단 geometry cosine 0.84136 gradient 비율 0.5604 entropy 정규화 0.9959 overfit 감소 52.55% shuffle gap 0.0195.

## W 재실험 다시 큐 맨 뒤 (Lee 지시 2027-01-01 09:41 KST)
- 서브1 큐 맨 뒤에 W안 UVE식 시각 특징 생성을 다시 넣는다. 현재 큐의 앞 항목들을 건너뛰지 않고, 맨 뒤 순서로 실행한다.
- 직전 W 탐침 결과: 대표15 0.3543, 표시50 구간8 0.3872, 표시50 1프레임 0.3904로 게이트 대표15 0.6330/표시50 0.5883/엣지 유지 80%에 크게 미달. shuffle_raw 0.3870 등 remove/shuffle이 fusion과 같거나 높아 raw/geometry branch 입력 사용 증거 없음. remove_all 붕괴와 prev_remove 하락은 전체 경로 영향만 보여준다.
- 재실험 조건: raw+geometry 두 branch만 사용한다. raw는 원본 어안 RGB DINOv2 토큰+RGB CNN, geometry는 base RGB 포함+xy 임베딩+LayerNorm+토큰 centering+far-scene InfoNCE 0.5만 적용하고 geometry aux 복원 손실은 넣지 않는다. diagnostic/temporal adapter branch는 제거하고 diagnostic은 별도 팔로만 분리한다.
- 이전 생성 구간8은 ego-motion warp 정렬 후 노이즈를 섞어 생성기 시작점/힌트로만 입력하고 어댑터로 보내지 않는다. 1프레임 vs 구간8 비교를 유지한다.
- 어댑터 전달 원칙: 토큰마다 patch xy, camera ray, 카메라 위치/자세, 시간, modality 임베딩, rear yaw sin/cos, 기하 투영 출력 화면 정렬, branch dropout+far-shuffle, hidden 대비 주입 RMS 비율 기록, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit probe를 다시 측정한다.
- 생성 실험 공통 규칙: 층 주입(layer injection) ON 팔과 OFF 팔을 모두 같은 조건으로 비교한다.
- 부품 교체 후보를 팔로 분리해 적용할 수 있다: DriveWeave register token 동기화, MotionWorld hole-only 생성/backward warp+BCC, flow-guided consistency loss, WanDrive 조건 분리 주입, RoboGeo 카메라 자세 교란 검증. 한 번에 전부 섞지 말고 부품별 on/off와 remove/far-shuffle 대조로 판정한다.
- 입력 사용 증거: fusion이 remove보다 높고 far-shuffle보다도 높아야 인정한다. raw/geometry/register/prev 각각 remove/far-shuffle 대조를 둔다.
- 게이트/보고: 대표15 ΔSSIM ≥ +0.01, 엣지 유지율 ≥ 80%, 표시50 하락 없음, 사진 확인. 팔마다 점수·게이트·미달 이유·사진·동영상·의견을 따로 보고한다. 해상도는 1920 원칙을 적용하되 제한 시 측정 후 라벨 우회로 기록한다.
- 운영: 서브1 VRAM 30% 이상 사용 가능할 때 시작하고, free<6GiB guard는 우리 작업만 대기/중단하며 다른 사용자 작업은 건드리지 않는다.

## T 입력 융합 병렬 인코더 + Spatial Adapter 재실험 시작 (Lee 지시 2027-01-01 09:42 KST, 서브1 실행 중)
- 큐 앞 항목을 꺼내 실행: U 병렬 완료 후 2번 T 병렬 재실험. stage d 셔플은 뒤 항목이라 이번에 하지 않음. W 재실험은 위 09:41 기록대로 큐 맨 뒤 유지 (이 시작 기록은 실행 순서 변경이 아님).
- 시작 2027-01-01 09:51 KST, PID 3203432, 코드 code/t_parallel_fusion.py (SHA-256 ef8e41b9cd739429c86830169ccd31bddeab553bf675cac99663986110e5d843), 러너 code/run_t_parallel.sh, 로그 logs/t_parallel_main.log, 출력 out_t_parallel_fusion/, 요약 out_t_parallel_fusion/summary_t_parallel.json.
- 조건: 깊이센서 모드 어안4 RGB+깊이 본선, diagnostic(semantic/map/waypoint/instance/box) 입력 읽지 않음. 어댑터 branch raw+geometry 두 개만 (raw=DINOv2 ViT-S/14 동결 392x224/카메라 토큰 8x14+RGB CNN, geometry=아틀라스 정렬 harmRGB+obs/hole/logcnt/rain/ego/XY/radial CNN stride16 토큰). geometry 통과 조합 baseRGB+xy+LayerNorm+토큰 centering+far-scene InfoNCE 0.5만, aux 복원 손실 없음. UNet stem은 좌표/마스크만.
- 층 주입 ON(par_on: enc2/enc3/bottleneck/dec2 cross-attention, hidden 대비 주입 RMS 비율 0.15 기록) vs OFF(par_off: 어댑터 맵 stem concat만) 동일 구조/파라미터 9,833,303, 각 1500스텝 bs4 crop768 atlas1536, 렌더1920x1080 GT1920up, flip-TTA 없음 라벨.
- 본학습 전 진단(실제 T 조건 재측정): geometry correct vs far-shuffle cosine 0.98944 (제안 기준 <=0.95 미달), raw cosine 0.92621, gradient geometry/raw 비율 4.5048 (0.2-5.0 통과), attention entropy 정규화 0.9946 (<=0.95 미달), 8장면 overfit 감소 91.2% (통과), 주입 RMS 비율 0.150. smoke에서 pooled 상수 임베딩 지배 버그와 ON 속도 문제를 고친 뒤 재측정함.
- 입력 사용 증거: 평가 대조 fusion/remove_raw/farshuffle_raw/remove_geom/farshuffle_geom/remove_all/farshuffle_all, fusion>remove 이고 fusion>far-shuffle일 때만 branch별 인정. 게이트 대표15 base_atlas1536_rainfb 0.7285 대비 +0.01, 엣지 유지 80%, 표시50 하락 없음, 사진 확인.
- 시작 VRAM free 71127/97287MiB 73.1% (30% 규칙 충족), step100 free 52975MiB, free<6GiB guard는 우리 작업만 중단, 다른 사용자 무간섭, 삭제 없음, 기존 캐시/체크포인트 보존.
- 확인: 09:56 KST par_on step100 loss 0.70038 l1 0.01841 (step1 l1 0.04802). 다음 확인 지점 par_on step500 holdout, par_off 완료, 평가/사진/영상.

## 심층 리서치 보강·추가 대안 큐 맨 뒤 추가 (Lee 지시 2027-01-01 10:46 KST)
기존 큐(T 병렬 실행 중 → stage d → target-map → atlas range → G2 → U 재실험 → W 재실험)를 먼저 끝낸 뒤 아래 순서로 하나씩 실행한다. 전체 우선순위 번호를 함께 적는다.
공통 조건: pose branch를 raw/geometry와 별도로 추가(ego·카메라 자세, yaw sin/cos, ego-motion 변화, 전역 token, pose remove/far-shuffle/자세 교란 대조), 관측 영역 고정, 구멍·경계만 생성, 조건별 통로 분리(geometry dense residual / raw local·register / pose global / 이전 화면은 생성기 시작점만 / 진단 semantic·map·waypoint·instance·actor box는 진단 arm 전용), 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 지표·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 서브는 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지.

### [우선순위 1] Y안 ControlNet식 additive dual branch
- raw branch(어안 RGB 출력 격자 warp/splat, DINOv2+RGB CNN)와 geometry branch(출력 정렬 깊이 투영+관측/구멍 마스크, geometry 진단 통과 조합)를 cross-attention이 아니라 multi-scale additive dense residual로 생성기 층에 직접 더한다.
- 같은 인코더 cross-attention vs additive vs FiLM 대조, ego 따로 합성.

### [우선순위 2] T 보강 (아틀라스 hole-only)
- 관측 칸 고정, hole+경계 띠만 residual 생성, BCC 보수적 완성, 동적 객체 분리/SVME 검증, hole-only SSIM/edge 분리 보고.
- 실행 중인 T 병렬은 중단하지 않고 그 결과를 기준선으로 쓴다.

### [이동 완료] AA안 어안 BEV query deformable atlas — 서브2 큐 AB 재실험 앞으로 이동 (Lee 지시 2027-01-02 10:48 KST, 서브1에서 실행 금지)

### [이동 완료] AD안 관측 memory 우선, never-seen hole만 생성 — 서브2 큐 AB 재실험 앞으로 이동 (Lee 지시 2027-01-02 10:48 KST, 서브1에서 실행 금지)

### [우선순위 12] W 보강
- 단독 전체 생성으로 키우지 말고 T/O2 base 위 raw residual로 축소. DINOv2-with-registers, Plücker ray, camera register, additive/FiLM/local-window 비교.
- 큐 맨 뒤 W 재실험과 별도 항목으로 유지한다.

### [우선순위 13] G/T-G 보강
- Gaussian 중심 깊이 고정·잔차만 예측, 3DGUT 어안 렌더링 검토(라이선스 확인), 정적/동적 층+lifespan, 과거 Gaussian amodal 집계 후 남는 구멍만 생성.


## O3·G3·T2 큐 분배 (Lee 지시 2027-01-01 11:03 KST)
O2에서 미관측 나누는 것을 O3, G2에서 미관측 나누는 것을 G3라 하고 T2처럼 정보 많이 입력 가능하도록 설계했다. 기존 큐와 심층 리서치 항목을 먼저 끝낸 뒤 아래 순서로 실행한다. 실행 중 항목은 중단하지 않는다.
공통 조건(T2 방식): 관측 영역 고정 복사·구멍+경계 띠만 생성, 조건별 전용 통로 분리 — geometry(출력 정렬 투영 RGB+관측/구멍 마스크+거리, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만·geometry aux 복원 손실 없음) dense residual / raw 어안 RGB 전용 인코더(DINOv2+CNN) local·register / pose branch 별도(ego·카메라 자세, ray, yaw sin/cos, 전역 token) / 시간 branch(프레임 시각·Δt·ego-motion 변화·이전 화면 memory, 전역 token; 이전 생성 화면은 ego warp+노이즈로 생성기 시작점만, adapter 아님) / 시맨틱·map·waypoint·instance·actor box 전용 인코더는 ★진단 arm 전용(본선 채택 근거 아님, 본선은 진단 제외 팔로 따로 판정). 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF 대조, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 SSIM/edge 분리·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 본학습 전 진단(correct vs far-shuffle cosine/branch gradient/attention entropy/8-scene overfit) 기록, 서브 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지, ego Model3 따로 합성.

### T2안 (아틀라스 + 시맨틱 진단·시간·geometry) — 서브1
- 바탕 T안: 어안 RGB 4대+깊이 센서 → 아틀라스 1536×1536 ±15m 투영, 관측 칸 고정 복사, 구멍 칸만 비워 아틀라스 UNet이 구멍+경계 띠만 생성(집중 구멍·경계), 완성 아틀라스+ego Model3 따로 합성 → 뒤 8m·높이 5m 렌더링.
- geometry branch 아틀라스 정렬 dense residual, 시맨틱 진단 branch 전용 인코더 dense(진단 arm 전용), 시간 branch(시각·Δt·ego-motion·이전 아틀라스 memory) 전역 token, pose 전역 token.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 층 주입 ON/OFF. 게이트 T 대표15 0.7285+0.01·엣지 유지 80%·표시50 하락 없음. 본선 판정은 geometry+시간만, 시맨틱 포함은 진단 상한.
- 설계 기록: workspace results/2027-01-01_t2_alternative/report.md, t2_design_diagram.png.

### G3안 (G2에서 미관측 분리 + 정보 많이 입력) — 서브1
- 바탕 G2(G Gaussian 렌더 화면을 FLUX로 보정). G3는 전체 화면 보정이 아니라 관측/미관측을 나눈다: Gaussian 커버리지(alpha)·깊이로 관측 마스크를 만들어 커버리지 높은 관측 픽셀은 렌더 그대로 고정 복사, 커버리지 낮은 구멍+경계 띠만 FLUX 생성기가 residual로 채운다. 정적/동적 분리 검토 포함.
- 입력은 T2처럼 많이: geometry branch(G 렌더 RGB+alpha/커버리지+깊이+관측/구멍 마스크) dense residual, raw 어안 전용 인코더 local/register, 시맨틱 진단 전용 인코더(진단 arm 전용), 시간 branch 전역 token+이전 화면 생성기 시작점만, pose branch 전역 token.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF(G2식 전체 보정과 비교), 층 주입 ON/OFF. 게이트 기준 max(G 대표15 0.6778, G2 결과)+0.01·엣지 유지 80%·표시50 하락 없음(실행 시점 G2 결과로 확정해 기록).
- 설계 기록: workspace results/2027-01-01_o3_g3_t2_queue/report.md, o3_g3_design_diagram.png.


## W2안 추가 (Lee 지시 2027-01-01 11:07 KST)
### W2안 — W + 미관측 분리 · 정보 많이 입력 (T2/O3/G3/F3와 같은 기반)
- 바탕은 W: UVE식 시각 특징 생성(DINOv2 토큰+RGB CNN 다중 해상도+깊이 CNN+최근 시간 특징열), atlas 미사용, 이전 생성 구간8 ego warp+노이즈는 생성기 시작점만. 여기에 미관측 분리를 적용한다 — 출력 정렬 깊이 투영에서 만든 관측/구멍 마스크로 나눠 관측 영역은 고정 복사(생성기가 다시 안 만듦), 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성, 최종 화면 뒤 8m·높이 5m.
- 정보 많이 입력, 조건별 전용 통로(조건 분리 주입): 시각 특징 branch(DINOv2+RGB CNN, patch xy·camera ray·카메라 위치/자세·시간·modality, rear yaw sin/cos) → Spatial Adapter local/register; geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering, geometry 진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual; 시맨틱 진단(어디에 무엇이 있나: 차선·도로·차·보행자, map/waypoint/instance/actor box 포함 시 각각 전용 인코더) → 전용 인코더 dense, ★ 진단 arm 전용이라 본선 채택 근거 아님; pose branch 별도(카메라 자세·ray·yaw sin/cos)·시간 branch(프레임 시각·Δt·ego-motion) → 전역 token.
- 이전 생성 구간8은 ego warp+노이즈로 생성기 시작점만, adapter로 넣지 않는다. 1프레임 vs 구간8, 층 주입 ON/OFF 둘 다 비교. branch dropout 0.25, hard-negative far-shuffle, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단, hidden 대비 주입 RMS 비율 기록.
- 대조: 시각 특징만 / +geometry / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, prev remove/shuffle/nowarp, 관측 고정 ON/OFF, 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 F2 0.6230+0.01, edge retention ≥ 80%, 표시50 하락 없음. W 탐침 대표15 0.3543 대비 개선도 함께 보고. 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.
- 위치: 서브1 큐 맨 뒤 (기존 T 병렬→stage d→target-map→atlas range→G2→U 재실험→W 재실험→심층 리서치 항목→T2→G3 뒤). 기존 항목 중단·순서 변경 없음.
- 설계 그림/보고서: workspace/projects/reality-view-carla/results/2027-01-01_w2_alternative/



## U2안 추가 (Lee 지시 2027-01-01 11:10 KST)
### U2안 — U + 미관측 분리 · 정보 많이 입력 (T2/O3/G3/F3/W2와 같은 기반) — 서브1
- 서버 선택: 작업 적은 서브로 서브1 선택(실측 큐 파일 서브1 244행 vs 서브2 600행, U 캐시/코드도 서브1 /mnt/data/suhlee/u-flux-20261231/). 위치는 서브1 큐 맨 뒤(W2 뒤). 기존 항목 중단·순서 변경 없음.
- 바탕은 U: 이전 생성 화면 ego-motion warp+노이즈를 생성기 시작점으로 피드백하는 생성 구조(FLUX 계열, MeanFlow/LCM 공식 가중치 미확인 시 표기). U2는 미관측 분리를 적용한다 — 출력 정렬 깊이 투영 관측/구멍 마스크로 나눠 관측 영역은 고정 복사(생성기·이전 화면이 덮어쓰지 않음), 미관측 구멍+경계 띠만 생성기가 residual로 채운다. ego Model3 따로 합성, 최종 화면 뒤 8m·높이 5m.
- 정보 많이 입력, 조건별 전용 통로(조건 분리 주입): raw 어안 RGB 전용 인코더(DINOv2 토큰+RGB CNN, patch xy·camera ray·카메라 위치/자세·시간·modality, rear yaw sin/cos) → local/register; geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering, geometry 진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual; 시맨틱 진단(어디에 무엇이 있나: 차선·도로·차·보행자, map/waypoint/instance/actor box 포함 시 각각 전용 인코더) → 전용 인코더 dense, ★ 진단 arm 전용이라 본선 채택 근거 아님(본선은 진단 제외 팔로 따로 판정); pose branch 별도(카메라 자세·ray·yaw sin/cos)·시간 branch(프레임 시각·Δt·ego-motion) → 전역 token.
- 이전 생성 구간8은 ego warp+노이즈로 생성기 시작점만(구멍/경계 마스크 안에서만), adapter로 넣지 않는다. 1프레임 vs 구간8, 층 주입 ON/OFF 둘 다 비교. branch dropout, hard-negative far-shuffle, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단, hidden 대비 주입 RMS 비율 기록.
- 대조: raw만 / +geometry / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, prev remove/shuffle/nowarp, 관측 고정 ON/OFF(기존 U 전체 생성과 비교), 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 F2 0.6230+0.01, edge retention ≥ 80%, 표시50 하락 없음. U 기존 결과(warp 0.3785, 강화 재실험 최고 0.3596) 대비 개선도 함께 보고. 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.
- 설계 그림/보고서: workspace/projects/reality-view-carla/results/2027-01-01_u2_alternative/

### Y2안 — Y + 미관측 분리 · 미관측에 정보 많이 입력 (Lee 지시 2027-01-01 11:11 KST)

- 바탕은 Y안(ControlNet식 additive dual branch). Y안이 서브1 큐에 있어 Y2도 서브1 큐 맨 뒤에 둔다. 기존 항목 중단·순서 변경 없음.
- 미관측 분리: 출력 정렬 깊이 투영 관측/구멍 마스크로 나눠 관측 영역은 고정 복사해 생성기가 건드리지 않고, 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성, 뒤 8m·높이 5m. Y의 관측 고정·구멍/경계 집중을 마스크 분리로 명시 강화한 판이다.
- 미관측에 정보 많이, 조건별 전용 통로: raw branch(원본 어안 RGB 출력 격자 warp/splat, DINOv2 토큰+RGB CNN 전용 인코더) → multi-scale additive residual / geometry branch(출력 정렬 깊이 투영 latent+관측/구멍 마스크+거리, geometry 진단 통과 조합: base RGB+xy embedding+LayerNorm+token centering+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → additive residual / pose·시간 branch 추가(카메라 자세·ray·yaw sin/cos, 프레임 시각·Δt·ego-motion) → 전역 token 별도 / 시맨틱 진단 branch 추가(어디에 무엇이 있나) → 전용 인코더 dense, ★진단 arm 전용이라 본선 채택 근거 아님, 본선 판정은 진단 제외 팔로 따로.
- 이전 생성 화면은 쓰면 ego warp+노이즈로 생성기 시작점만, adapter 금지. 층 주입 ON/OFF 둘 다, 같은 인코더 cross-attention vs additive vs FiLM, condition scale sweep 0/0.5/1/2/4, branch dropout, hard-negative far-shuffle, 본학습 전 cosine/branch gradient/attention entropy/8장면 overfit 진단, gate·injection RMS/hidden RMS 기록.
- 대조: raw만/+geometry/+pose·시간/+시맨틱/전부, branch별 remove·far-shuffle·hard-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF(기존 Y와 비교), 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 ΔSSIM ≥ +0.01, edge retention ≥ 80%, 표시50 하락 없음, 구멍·경계 영역 SSIM/edge 따로 보고, blur로 산 SSIM은 승리 아님, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.
- 설계 기록: workspace/projects/reality-view-carla/results/2027-01-01_x2_y2_alternative/report.md, x2_y2_design_diagram.png


## 조건 토큰 붕괴 방지 공통 규칙 (Lee 지시 2027-01-01 11:53 KST)

Lee 지시: 조건 토큰 붕괴 방지를 고려해서 앞으로 모든 실험을 한다. 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.

배경: O2 FLUX 병렬(geometry cosine 1.0)과 V2 raw+geometry(geometry cosine 0.99917, pose cosine 0.99985, geometry/pose gradient가 raw의 약 1/17)에서 조건 토큰 구분이 붕괴해, 맞는 조건과 먼 장면 조건이 거의 같아졌고 remove/far-shuffle = fusion으로 입력 사용 증거가 없었다. 고치기로 한 보강이 반영된 실험에서도 발생했으므로, 구현이 실제로 토큰 구분을 살리는지 본학습 전에 반드시 확인한다.

필수 적용:
1. geometry 진단 통과 조합을 그대로 적용한다: base RGB 포함 + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5만, geometry aux 재구성 손실 제외.
2. centering 적용 순서·범위를 구현에서 직접 확인한다. V2 중복 구현에서 geometry cosine 0.79176이 나온 사례가 있어, centering/LayerNorm/xy embedding 순서 차이가 붕괴 원인이 될 수 있다. 순서가 다르면 통과 조합 순서로 맞추고 재측정한다.
3. 본학습 전 진단을 모든 branch(raw/geometry/pose/시간/진단)에 대해 측정·기록한다: correct vs far-shuffle cosine, branch gradient 비율(주손실 기준), attention entropy, 8장면 overfit probe, far-shuffle gap.
   - 통과 기준(진단 기준, Lee 게이트 아님): cosine ≤ 0.95, branch gradient 비율 0.2~5.0, attention entropy 정규화 ≤ 0.95, overfit 손실 감소 ≥ 30%, far-shuffle gap ≥ 0.005 L1.
   - cosine이 0.99 이상이거나 gradient 비율이 기준 밖이면 그대로 본학습에 들어가지 않는다. centering 순서, xy embedding 위치, token 정규화, InfoNCE 적용 범위를 고쳐 토큰 구분을 살린 뒤 재측정하고, 그래도 안 되면 그 사실을 결과에 명시하고 진행 여부를 판단한다.
4. 모든 토큰에 위치 정보를 넣는다: patch xy, camera ray, 카메라 위치·자세, yaw sin/cos, 시간, modality embedding. geometry는 출력 화면(또는 아틀라스)에 정렬해 투영한다.
5. branch dropout과 far-shuffle hard-negative 대조를 유지하고, 주입 RMS/hidden RMS 비율을 층별로 기록한다. InfoNCE 가중치를 올릴 때는 장면 정체성만 배우지 않도록 branch gradient를 계속 기록한다.
6. 최종 판정은 변하지 않는다: fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거로 인정한다. 게이트는 대표15 ΔSSIM ≥ +0.01, 엣지 유지 80%, 표시50 하락 없음.
7. base RGB가 없거나 비중이 낮은 안(X/X2 등)과 출력 정렬 조건이 바뀌는 안은 진단 통과 조합을 그대로 가정하지 말고 본학습 전 진단을 그 조건에서 재측정한다.

## T 병렬 완료 + stage d shuffle 시작 (2027-01-01 11:54 KST 확인)
- T 병렬 완료 11:23 KST: par_on/par_off 대표15 0.7285 (delta 0.0), 표시50 0.6719 (-0.0001), edge_ret 1.0007/1.0016, remove/far-shuffle 전부 0.7285, 입력 사용 증거 없음, 게이트 미달. 요약 out_t_parallel_fusion/summary_t_parallel.json, 미디어 contact_t_parallel.jpg, gt_vs_par_on.mp4, gt_vs_par_off.mp4.
- 다음 큐 stage d actor-box shuffle 시작: STAGE=d ONLY_ARM=fusion_d_shuffle_box LOW_MEM=1 WORKERS=2, 완료 후 STAGE=d EVAL_ONLY=1 LOW_MEM=1 WORKERS=2 체인. 로그 logs/fusion_stage_d_shuffle_resume_20270101.log. 시작 VRAM free 약 73% (30% 규칙 충족). 다른 사용자 무간섭.


## 공통 보고 규칙: 결과가 안 좋으면 무엇이 필요한지 함께 알려주기 (Lee 지시 2027-01-01 12:10 KST)
- 결과가 안 좋으면(게이트 미달, 입력 사용 증거 없음, 점수 하락, 붕괴 등) 점수·사진·영상만 보고하지 않는다.
- 반드시 함께 보고한다: (1) 왜 안 되었는지와 그 증거(진단값, remove/far-shuffle 대조, 층 주입 ON/OFF 차이 등), (2) 무엇이 필요한지 - 부족한 정보/입력, 구조 수정, 토큰 붕괴 방지·centering 확인, 데이터·해상도·학습량, 진단 추가 중 무엇이 병목인지 구분해서 명시, (3) 다음 조치 후보를 기대 효과 순으로, (4) 내 최종 의견(계속/보강/보류/종료 중 무엇이 맞는지와 이유).
- 각 큐 항목이 끝날 때마다 그 항목 단위로 즉시 보고하며, 전체 큐가 끝날 때까지 모아두지 않는다.
- 실행 중인 팔은 중단하지 않고, 다음 항목 보고부터 적용한다.

## 공통 규칙: 시맨틱·인스턴스·actor box 3종 동시 포함 (Lee 지시 2027-01-01 12:16 KST)
- 앞으로 실험에는 시맨틱, 인스턴스, actor box 세 가지를 모두 포함한다. 하나만 넣고 나머지를 빠뜨린 팔은 3종 포함 판정으로 쓰지 않는다.
- 세 입력은 한 채널로 섞어 붙이지 않고 각각 전용 인코더/branch로 분리한다: 시맨틱=픽셀 종류·위치, 인스턴스=개별 물체 ID·경계, actor box=개체 3D 상자 위치·크기·방향·속도.
- 조건별 remove/far-shuffle/perturbation 대조를 두고, fusion이 remove와 far-shuffle을 모두 이길 때만 해당 입력 사용 증거로 인정한다. 세 조건 동시 제거/섞기 대조도 함께 둔다.
- 세 입력은 CARLA 진단 정보이므로 진단 arm 전용이며 본선 채택 근거로 쓰지 않는다. 본선 RGB+깊이 판정은 진단 제외 팔과 분리해 보고한다.
- 실행 중인 팔은 중단하지 않고 다음 팔/다음 항목부터 적용한다. 캐시가 없으면 부분·대체 데이터로 실행하지 말고 막힘으로 기록한다.
- 기존 공통 원칙 유지: 관측 고정·구멍/경계만 생성, pose branch 분리, 조건 채널 분리, 생성 있으면 층 주입 ON/OFF, 토큰 붕괴 방지 진단, 게이트 ΔSSIM ≥ +0.01·엣지 유지 ≥80%·표시50 하락 없음, 결과가 안 좋으면 왜 안 됐는지와 무엇이 필요한지 함께 보고.

---
## 단기 목표: 관측/미관측 분리 + 미관측은 시맨틱·인스턴스·actor box로 생성 (Lee 지시 2027-01-01 12:18 KST)

- 단기 목표는 보이는 곳(관측 영역)과 안 보이는 곳(미관측 영역)을 분리하는 것이다.
- 보이는 곳은 카메라+깊이로 실제로 본 영역이므로 고정 복사하고, 생성기가 건드리지 않는다. ego Model3는 따로 렌더링해 합성한다.
- 안 보이는 곳(hole+boundary 띠)만 생성한다. 미관측 생성에는 진단 입력 중 필수 3종을 모두 쓴다: ① 시맨틱(픽셀마다 종류·위치: 도로/차선/차량/보행자/구조물/식생/하늘 등), ② 인스턴스(개별 물체 ID·경계, 붙은 물체 구분), ③ actor box(개체별 3D 상자 위치·크기·방향·속도).
- 세 입력은 한 채널로 섞어 붙이지 않고 각각 전용 인코더/branch로 분리해 조건 채널을 나눈다. raw/geometry/pose 등 기존 branch와도 채널을 분리한다.
- 판정: 조건별 remove/far-shuffle/perturbation 대조와 세 조건 동시 제거/섞기 대조를 두고, fusion이 remove와 far-shuffle을 모두 이길 때만 해당 입력 사용 증거로 인정한다. 전체 대표15/표시50과 별도로 hole/boundary SSIM·엣지를 보고한다.
- 경계: 시맨틱·인스턴스·actor box는 CARLA 진단 정보이므로 진단 arm 전용이며 본선 채택 근거로 쓰지 않는다. 본선 RGB+깊이 판정은 진단 제외 팔과 분리해 보고한다. 캐시가 없으면 부분·대체 데이터로 실행하지 말고 막힘으로 기록한다.
- 기존 공통 원칙 유지: 생성 있으면 층 주입 ON/OFF 둘 다, 토큰 붕괴 방지 본학습 전 진단(cosine/gradient/entropy/overfit/far-shuffle gap), 게이트 ΔSSIM ≥ +0.01·엣지 유지 ≥80%·표시50 하락 없음, 결과가 안 좋으면 왜 안 됐는지와 무엇이 필요한지(예: 시맨틱·진단 입력을 어디에 추가하면 좋아질 수 있는지) 함께 보고.
- 실행 중인 팔은 중단하지 않고, 다음 팔/다음 항목부터 적용한다.

## 서브2용 3종 정렬 수집 (Lee 지시 2027-01-01 13:47 KST, stage d 뒤)
- 목적: 서브2 CARLA 드라이버 불일치 기동 불가 + 인스턴스·actor box 캐시 없음으로 막힌 Q15 보강+Q14 결합 진단 arm 전제 해소. 서브1에서 서브2 O2 캐시와 정렬되는 인스턴스+actor box를 수집해 서브2로 복사한다. 시맨틱은 서브2 캐시에 이미 정렬 존재(전 런 front_semantic 1221/1221 확인).
- 순서: 지금 도는 stage d shuffle 팔과 EVAL_ONLY 체인 뒤, 다음 큐 항목보다 먼저 실행한다. 실행 중인 팔 중단 금지.
- 스펙(서브2 q14_semantic/data/*/profile.json + code/sem_collect.sh 직접 확인): 8런 town15_clear/town10_rain/town10_clear/town12_clear/town12_cloudy/town10_disp/o2best_town15_s500/o2best_town12_s3000, 총 저장 1221프레임. map/weather/spawn/traffic/seed/frames/stride/skip은 spec.json에 확정 기록. traffic-radius 150, pedestrians 0, fisheye10 surface 190도, RGB/GT 1920x1080 face768, 인스턴스 960x540 face768, 깊이 960x540 face384 (인스턴스·깊이 native 1920 아님 라벨).
- 준비 완료: /mnt/data/suhlee/aligned-3diag-20270101/spec.json, run_collect_aligned_3diag.sh (bash -n 통과), validate_alignment.py (py_compile 통과). 수집기는 기존 code/collect_instance_box.py, --sensor-on-demand --save-indices로 서브2 저장 인덱스만 저장, 출력 aligned-3diag-20270101/instance_box_data/<run>/.
- 실행 조건: stage d 체인 종료 확인, VRAM 30% 이상, CARLA 포트 2000 비어 있음, free<6144MiB guard는 우리 수집기+CARLA 트리만 중단, 다른 사용자 무간섭, 삭제 금지.
- 정렬 검증: 복사 전 전 프레임 ego_location 거리/yaw 대조(validate_alignment.py). 기준 거리 max<=0.05m, yaw max<=0.1deg, 누락 0. 초과 시 복사 금지·막힘 보고.
- 복사: 서브1에서 su_tesla2 이름 해석 불가 확인, 메인 경유로 서브2 /mnt/hdd/suhlee/o2-flux-queue-20261230/q15_3diag_aligned/instance_box_data/에 복사하고 파일 수·크기·체크섬 매니페스트 검증 후 READY_3DIAG_ALIGNED 표식 기록.

## 실험 교훈 점검 체크리스트 적용 (Lee 지시 2027-01-01 13:50 KST)
- 실행 중인 팔은 중단하지 않고 다음 실험/다음 팔부터 적용한다. 전체 체크리스트: workspace/projects/reality-view-carla/results/2027-01-01_experiment_lessons_checklist/checklist.md
- 본학습 전 진단: branch별 correct vs far-shuffle cosine, gradient 비율, attention entropy, 8장면 overfit, far-shuffle gap 측정. cosine>=0.99 또는 gradient 기준(0.2~5.0) 밖이면 본학습 금지하고 원인 수정 후 재측정. 기준 미달 진행 시 기록.
- centering 순서: 내용 토큰만 LayerNorm->centering->xy, 임베딩 재추가 금지, cosine 임베딩 전/후 기록. dense FiLM centering과 혼동 금지(Q15 centered 하락).
- geometry 인코더: base RGB 채널 zero-init/무시 점검, 학습된 인코더 재사용 시 cosine 먼저 측정, 붕괴 시 geometry/depth만 재초기화(V 재실험 cosine 0.99913->0.68902).
- 입력 사용 증거: fusion>remove 이고 fusion>far-shuffle일 때만 인정. branch별/전체 remove·far-shuffle·perturbation + counterfactual(correct/remove/hardshuffle/farshuffle) 보고.
- 관측 고정 복사, 미관측 hole+boundary만 생성, ego Model3 따로 합성, hole/boundary 지표 별도 보고.
- 층 주입 ON/OFF 둘 다, branch dropout 기록, 주입 RMS/hidden RMS 층별 기록.
- 대조 손실: nocontrast 기준 팔 분리(Q14 nocontrast 최고), 가중 증가 시 branch gradient 기록.
- attention entropy 정규화 >0.95면 균일 점검, 국소 attention/온도/FiLM 단순화 ablation 팔.
- 시맨틱 구멍 안쪽 비어 있음 전제, semantic_completed+불확실성 마스크를 원본과 비교.
- 진단 3종(시맨틱·인스턴스·actor box) 전용 branch 분리, 캐시 정렬(ego pose/timestamp) 검증 전 부분·대체 실행 금지, 진단 arm 전용·본선 분리.
- 해상도 축별 표기, native 1920 여부 명시, 제한 시 측정 후 라벨 우회.
- 게이트 대표15 +0.01·edge 80%·표시50 하락 없음·사진 확인. 나쁜 결과는 왜 미달인지, 무엇이 필요한지, 다음 후보 기대 효과 순, 최종 의견 함께 보고.
- 사진/동영상 육안 확인, GT|결과, H.264 1024x288 yuv420p 10fps, 파일 서로 다른지 검증.
- 중복 실행 방지: 시작 전 프로세스·큐 기록 직접 확인, VRAM 30% 규칙, 다른 사용자 무간섭.

## 3종 정렬 수집 실행 시도 막힘 (2027-01-01 15:01 KST)
- stage d 완료 후 서브1 idle 직접 확인, VRAM torch free 71110/97287MiB(73%)로 30% 규칙 충족, CARLA 포트 비어 있음.
- run_collect_aligned_3diag.sh 실행했으나 CARLA 기동 즉시 종료(CARLA_START_FAILED). NVIDIA Vulkan ICD만 지정한 시험도 VK_ERROR_INCOMPATIBLE_DRIVER(vkCreateInstance 실패, signal 11). nvidia-smi NVML driver/library mismatch와 같은 드라이버 불일치로 판단.
- 수집·정렬 검증·서브2 복사·READY 표식 모두 미실행. 드라이버 복구(재부팅/모듈 재로드, 공유 서버라 별도 결정) 후 재실행. 스크립트 VRAM 측정은 nvidia-smi에서 torch 측정으로 수정했고 백업 보존.

## target-map 개선 + 카메라 시맨틱 재실험 시작 (2027-01-01 15:1x KST, 서브1)
- 3종 정렬 수집 CARLA 드라이버 불일치 막힘 뒤 큐 다음 항목 실행. 서브1 idle, VRAM free 73% 확인, 중복 없음.
- 조건: 아틀라스1536 ±15m, 렌더1920, base9+카메라 시맨틱10 전용 인코더 FiLM, 관측 고정, ego 분리, 진단 전용(인스턴스·actor box 정렬 캐시 막힘이라 3종 판정 아님).
- 목표 지도 개선: cnt_t 신뢰도 가중, 동적 차량/동적 셀 하향 0.15, 근거리 방사 가중, 차선·목표 엣지 gradient 가중. 대조: oldtarget matched, 층 주입 OFF(FiLM 0 고정), remove, farshuffle 학습 팔 + counterfactual remove/farshuffle 평가. 시맨틱 dropout 0.10, nocontrast, 1500스텝 bs4 crop768 seed0.
- 코드 code/t_targetmap_camsem.py, 출력 out_targetmap_camsem_20270101, 로그 logs/targetmap_camsem_20270101.log. 게이트 대표15 0.7285+0.01, edge 80%, 표시50 하락 없음. 입력 사용 증거 fusion>remove이고 fusion>farshuffle일 때만.

## 실험 교훈 원장 누적 규칙 (Lee 지시 2027-01-01 15:42 KST)
- 각 실험 종료 시 교훈 원장(lessons_ledger.md)에 누적 기록한다. 항목: 실험/서버/조건, 점수·게이트, 입력 사용 증거(remove/far-shuffle), 토큰 진단(cosine/gradient/entropy/overfit/gap), 왜 미달/통과인지 증거, 무엇이 필요한지, 다음 실험에 적용한 조치와 그 결과(해결/미해결), 남은 구멍 후보 순위.
- 다음 실험 시작 전 원장에서 관련 구멍을 점검 체크포인트로 적용하고, 종료 시 조치 효과를 원장에 되먹임한다.
- 같은 구멍이 반복되면 구조 문제로 승격해 보고한다. 실행 중인 팔은 중단하지 않는다.

## target-map 개선 + 카메라 시맨틱 재실험 완료 (2027-01-01 17:09 KST, 서브1)
- 대표15/표시50: oldtarget 0.7283/0.6708, targetmap ON 0.7283/0.6709, OFF 0.7284/0.6711, remove 0.7285/0.6713, farshuffle 0.7284/0.6712, counter remove 0.7285/0.6715, counter farshuffle 0.7284/0.6710. 기준선 0.7285/0.6720, 게이트 0.7385 미달, edge 유지 약 100.5% 통과, 표시50 하락.
- 입력 사용 증거 없음: fusion이 remove/farshuffle/counterfactual보다 낮음. 목표 지도 손실 가중 개선만으로 카메라 시맨틱 FiLM 입력이 읽히지 않음.
- 진단: 시맨틱 특징 cosine 최대 0.424, overfit 감소 89.3%, FiLM zero-init이라 초기 시맨틱 인코더 gradient 0(FiLM gradient는 존재). 요약 out_targetmap_camsem_20270101/summary_targetmap_camsem.json, 미디어 contact_targetmap_camsem.jpg, gt_vs_targetmap_fusion_on.mp4.
- 다음 큐: atlas range.

## atlas range 시작 (2027-01-01 17:12 KST, 서브1)
- target-map 완료 후 바로 시작. range20_2048: atlas +-20m, 2048x2048, cell 1.953cm(범위만 변경), crop 768px=15m, render 1920x1080, steps 1500, workers 8.
- 중복 방지 flock /tmp/atlas_range_sub1.lock, VRAM free 73.1%(30% 규칙 통과), 로그 logs/atlas_range_20270101.log, 출력 out_atlas_range20_2048.
- 교훈 원장 체크포인트: 토큰 붕괴 진단(cosine/gradient/entropy/overfit/far-shuffle gap), fusion>remove 및 >far-shuffle일 때만 입력 증거, 관측 고정·구멍/경계 지표 분리, 게이트 대표15 +0.01/edge 80%/표시50 하락 없음.

## T 보강 target-map 교훈 반영 (Lee 지시 2027-01-01 17:15 KST)
- 적용 대상: 위 [우선순위 2] T 보강 (아틀라스 hole-only). target-map 개선+카메라 시맨틱 재실험(2027-01-01 17:09 완료, ON 0.7283/0.6709, 게이트 0.7385 미달, 입력 사용 증거 없음) 교훈을 T 보강 설계·실행에 반영한다. 실행 중 atlas range는 방해하지 않는다.
- semantic_completed+불확실도: 구멍까지 전파·완성한 시맨틱(semantic_completed)과 불확실도 지도를 함께 입력한다. 원본 카메라 시맨틱, 전파본, 전파본+불확실도를 팔로 분리 비교한다. 시맨틱 구멍이 빈 입력만으로 판정하지 않는다.
- FiLM 비-zero 초기화: FiLM zero-init으로 시맨틱 인코더 초기 gradient가 0이 되는 구조를 피한다. 비-zero 초기화와 scale sweep을 포함하고, 시맨틱 gradient 비율 목표 0.2~5.0을 본학습 전·학습 중 기록한다. 비율이 범위 밖이면 수정·재측정 후 판정한다.
- 구멍·경계 손실/평가 분리: 관측 고정, hole+boundary만 생성·손실 집중, hole SSIM/edge와 boundary SSIM/edge, 차선 연속성을 전체 대표15/표시50과 분리 보고한다. 관측 atlas/harmonic shortcut이 점수를 지배하지 않게 raw/구멍 기준 평가를 함께 둔다.
- 진단 3종 정렬 캐시 전제: 시맨틱·인스턴스·actor box 3종 진단 arm은 정렬 캐시(READY) 전제에서만 실행한다. 캐시가 없으면 3종 arm은 BLOCKED로 기록하고 부분·대체 판정하지 않는다. 각 진단은 전용 인코더/branch로 분리한다.
- 토큰 붕괴 진단: 본학습 전 correct vs far-shuffle cosine, branch gradient 비율, attention entropy, 8장면 overfit, far-shuffle gap을 기록한다. cosine 0.99 이상 또는 gradient 비율 목표 밖이면 본학습 판정 전에 수정·재측정한다. centering 순서와 임베딩 전후 cosine을 구분 기록한다.
- 대조: branch별 remove/far-shuffle/counterfactual remove·far-shuffle, 층 주입 ON/OFF 둘 다 같은 조건으로 비교한다. fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거로 인정한다.
- 게이트 대표15 +0.01, edge retention 80% 이상, 표시50 하락 없음, 사진/동영상 확인. 나쁜 결과는 왜 미달인지, 무엇이 필요한지, 다음 후보와 최종 의견을 함께 보고하고 교훈 원장에 누적한다.

## T 집중 큐 조정 (Lee 지시 2027-01-01 18:16 KST)
- 방침: T안(관측 아틀라스 고정, 대표15 0.7285)에 집중한다. 구멍 생성 개선이 1위 점수를 더 올릴 직접 경로이므로 T 계열을 앞당긴다.
- 조정 순서: 실행 중 atlas range 완료 직후 T 보강 → T2를 먼저 실행한다. T 보강에는 target-map 교훈(semantic_completed+불확실도, FiLM 비-zero 초기화, 구멍·경계 손실 분리, 진단 3종 정렬 캐시 전제)을 적용한다.
- 뒤로 미룸: G2, U 재실험, W 재실험, Y안, AA안, AD안, W 보강, G/T-G 보강, G3, W2, U2, Y2는 T 보강·T2 뒤로 미룬다. 기존 항목 삭제가 아니라 순서 조정이다.
- 실행 중 atlas range는 중단하지 않는다. 각 항목 완료 시 사진/동영상, 게이트, 입력 증거, 왜/필요한 것을 보고하고 교훈 원장에 누적한다.

## atlas range resume (2027-01-01 18:22 KST, sub1)
- Check: 17:12 run finished train/eval prep and channels 284+65, alignment bad 21, then main process ended during cache loading; no DONE/summary. BrokenPipeError was secondary worker error.
- Resume: reuse prep/channels cache, flock duplicate prevention, WORKERS=2, load_train_cache workers 8->2 only to reduce RAM pressure; variant/steps1500/conditions unchanged. VRAM free about 73%, passes 30% rule.
- Log logs/atlas_range_20270101_resume.log; after completion retrieve result, then start T reinforcement.

## AF안 공간생성 등록 (Lee 지시 2027-01-01 18:26 KST)
- 순서: atlas range 완료 → T 보강 → T2 → AF안. 기존 항목 삭제 아님.
- 설계: 관측 아틀라스 고정, 미관측 hole+boundary만 생성기가 Gaussian 파라미터(위치·크기·색·투명도)로 출력하는 3D 공간생성, ego 따로 합성.
- raw+geometry+pose 병렬 인코더, Spatial Adapter 융합, geometry 출력 정렬 dense residual/FiLM.
- 진단 3종(semantic·instance·actor box) 전용 branch, 정렬 캐시+READY 전제, 없으면 BLOCKED·부분 판정 금지. 메인라인 RGB+depth.
- 토큰 붕괴 진단(cosine ≤0.95 목표, 0.99 이상 본학습 금지, centering 순서, branch gradient, attention entropy, 8장면 overfit), 층 주입 ON/OFF, remove/far-shuffle/counterfactual, fusion>remove 및 >far-shuffle일 때만 입력 증거.
- 게이트: 대표15 T 0.7285+0.01=0.7385, edge 80%, 표시50 하락 없음, hole/boundary 분리, raw 평가 별도. 교훈 원장 체크포인트.
- 그림/보고서: workspace results/2027-01-01_af_space_generation/

## atlas range 완료 + T 보강 시작 (2027-01-01 19:1x KST, 서브1)
- atlas range20_2048 DONE: fusion_sem rainfb 대표15 0.7302/표시50 0.6727, 같은 summary base1536 0.7307/0.6742 대비 -0.0005/-0.0015, 게이트 0.7385 미달, edge_ret 1.0069 통과. remove/far-shuffle 대조가 없어 입력 사용 증거 없음/미측정. holdout 미관측 L1 0.03931 > harmonic 0.03672. 미디어 out_atlas_range20_2048/contact_cam_sem.jpg, gt_vs_fusion_sem_range20_2048.mp4.
- T 집중 순서대로 T 보강 바로 시작: semantic_completed+불확실도, FiLM 비-zero(std0.02, scale sweep 진단), 구멍·경계 손실/평가 분리, 층 주입 ON/OFF, remove/far-shuffle 학습 팔+counterfactual, 토큰 진단(cosine/gradient/overfit), 진단3종은 정렬 캐시 없어 BLOCKED·부분 판정 금지. 코드 code/t_reinforce.py, 출력 out_t_reinforce_20270101, 로그 logs/t_reinforce_20270101.log, flock 중복 방지, VRAM free 73.1%.
- T 보강 진단 후 FiLM std 조정: std0.02 gradient 비율 0.1446으로 목표 0.2~5.0 미달, std0.05 비율 0.3626 통과라 본학습 초기에 std0.05로 재시작. cosine max 0.42949, overfit 감소 88.35% 통과.

## T2·AF crop 확대·먼 곳 선명도 (Lee 지시 2027-01-01 19:20-19:22 KST)
- T2안과 AF안에 crop 1024px 이상 ±20m 축 비교를 넣는다. 기존 crop 768px=15m와 분리 비교하고 cell 크기·해상도 조건을 명시한다.
- far-distance sharpness를 분리 평가한다. 먼 거리 edge retention과 hole/boundary 지표를 따로 보고한다.
- semantic_completed+불확실도를 포함한다.
- 실행 중 T 보강은 중단하지 않는다. T 보강은 semantic_completed 효과 분리 목적이라 기존 crop 유지.

## 구멍 보간 제거 T2·AF안 (Lee 지시 2027-01-01 19:58 KST)
- T2·AF안부터 구멍 harmonic 보간 제거 팔을 따로 둔다: 구멍을 비워두고 생성만으로 채운다.
- 판정은 전체 SSIM이 아니라 구멍 L1과 remove/far-shuffle gap으로 한다. shortcut(관측 고정+보간) 지배를 줄인다.
- 실행 중 T 보강은 중단하지 않는다.

## T 보강 재실험 구멍 보간 제거 (Lee 지시 2027-01-01 20:01 KST, 맨 마지막 큐)
- 서브1 맨 마지막 항목으로 T 보강 재실험을 등록한다.
- 조건: 구멍 harmonic 보간 제거, 구멍 비움+생성만, 구멍 L1과 remove/far-shuffle gap으로 판정, dense residual, semantic_completed+불확실도, 토큰 붕괴 진단, 층 주입 ON/OFF, remove/far-shuffle/counterfactual, crop 확대·먼 곳 선명도 평가.

## C2+시맨틱 진단3종 (Lee 2027-01-01 20:44 KST, 서브1 맨 마지막)
- C2 구조(SDXL/생성기, 관측 고정, 구멍+경계만 생성, ego 분리, geometry dense residual, raw 전용 인코더, 시간·pose 전역 token)에 시맨틱·인스턴스·actor box 진단3종을 각각 전용 branch/encoder로 추가한다. 채널 concat은 대조군만.
- 구멍 보간 제거: 구멍 harmonic/feather shortcut 제거, 구멍 비움+생성만. 판정은 전체 SSIM이 아니라 구멍 L1과 remove/far-shuffle gap. raw 생성본 평가 분리.
- 토큰 붕괴 진단(centering 순서, cosine/gradient/entropy/overfit/far-shuffle gap), adapter 출력 cosine 재측정 게이트, 층 주입 ON/OFF 동일 조건, branch별 remove/far-shuffle/counterfactual, fusion>remove 및 fusion>far-shuffle일 때만 입력 사용 증거.
- 정렬 캐시 READY_3DIAG_ALIGNED 전제: 없으면 BLOCKED, 부분 실행/부분 판정 금지. semantic_completed+불확실도 포함.

## T 보강 종료 (ffmpeg 오류 포함) + 미디어 수정 + T2 시작 (2027-01-02 04:2x KST, 서브1)
- T 보강 종료: 학습 6팔+평가 65프레임 완료 후 make_media에서 ffmpeg PATH 없음(FileNotFoundError)으로 종료, summary JSON 소실. 수치 무영향(로그 재계산): base 0.7285/0.6720, completed_unc ON 0.7284/0.6715, OFF 0.7285/0.6716, remove 0.7284/0.6717, farshuffle 0.7285/0.6715, counter_remove 0.7286/0.6718. 게이트 0.7385 미달, 표시50 하락, 입력 사용 증거 없음, holdout 구멍 L1 0.04359>harmonic 0.04215. 진단 cosine max 0.429, gradient 비율 0.3626(std0.05), overfit 88.4% 통과. 진단3종 BLOCKED 유지.
- 미디어 수정 (Lee 04:26 지시): 원인 PATH에 venv bin 없음, 시스템 ffmpeg 없음, venv ffmpeg(imageio v9.0.2) 절대경로로 기존 프레임 50장에서 별도 출력 out_t_reinforce_20270101/media_fixed/gt_vs_t_reinforce.mp4 재생성, h264 1024x288 yuv420p 10fps 5초 검증, contact 복사. 교훈: summary 먼저 쓰기, 미디어 실패 non-fatal, ffmpeg 절대경로.
- T2 바로 시작: 코드 code/t2_unobserved.py, run code/run_t2.sh, 출력 out_t2_20270102, 로그 logs/t2_20270102.log, flock /tmp/t2_sub1.lock, VRAM free 73.1%(torch, 30% 규칙 통과), 중복 없음. 팔 main_on/off/remove/farshuffle+semdiag_on(진단 전용)+crop768_on, 1500스텝. 관측 고정·구멍+경계만 생성, 구멍 harmonic 제거, ego 분리, geometry dense residual(xy/LN/centering/InfoNCE0.5), raw local/register(아틀라스 관측 RGB 라벨, 어안 DINO 캐시 없음), pose/time proxy 전역 token, semantic_completed+불확실도 진단 팔, 진단3종 BLOCKED 부분판정 금지, 층 ON/OFF, remove/far-shuffle+counterfactual, crop1024(20m span) vs 768 축, far 구멍 L1 반경 분리, 구멍 L1/gap 우선 판정.
- T2 본학습 전 진단: cosine max 0.5354 통과, gradient 비율 geometry 0.2774/raw 0.2600 통과, overfit 감소 49.35% 통과, attention entropy 1.0 기준(0.95) 초과(초기 register 균일 attention, 학습 중 comps로 추적), diag far gap 0.00016/remove gap 0.00303. t2_main_on 학습 시작 확인.

## T2 다음 팔부터 시맨틱 투입 (Lee 지시 2027-01-02 05:03 KST, 서브1)
- 실행 중 첫 팔 t2_main_on(시맨틱 없음, 1000/1500스텝 확인)은 중단하지 않고 완료까지 유지한다. 완료 체크포인트 out_t2_20270102/t2_main_on.pt를 재사용한다.
- 다음 팔부터 semantic_completed+불확실도 전용 FiLM branch를 켠다: t2_main_off/t2_main_remove/t2_main_farshuffle/t2_semdiag_on/t2_crop768_on 모두 use_sem=True (팔 이름 유지, summary sem_diag 플래그로 구분). remove/farshuffle에서는 시맨틱도 함께 zero/roll 대조된다. layer OFF 팔은 층 주입 자체가 꺼져 FiLM도 주입되지 않는 ON/OFF 대조로 유지한다.
- 반영 방식: code/t2_unobserved.py ARMS 패치(백업 code/t2_unobserved.py.bak_20270102_presem, py_compile 통과) + code/watch_t2_sem_switch.sh watcher가 로그의 ARM TRAIN DONE t2_main_on 확인 후 구 프로세스를 종료하고 code/run_t2.sh로 재시작한다. 재시작 시 t2_main_on은 RESUME checkpoint skip으로 건너뛰고 남은 팔이 시맨틱 포함으로 돈다. watcher 로그 logs/t2_sem_switch.log.
- 인스턴스·actor box는 정렬 캐시 READY_3DIAG_ALIGNED 부재로 BLOCKED 유지, 부분 판정 금지. 시맨틱만 투입이며 진단3종 판정이 아니다.

## T2 재실험 — 구멍 생성 품질 + dense residual 강화 (Lee 지시 2027-01-02 10:24 KST, 서브1 맨 마지막 큐)
- T2를 서브1 큐 맨 마지막 항목으로 다시 등록한다. 기존 T2 결과: 최고 팔 t2_main_on(시맨틱 없음, 층 ON, crop1024) 대표15 0.7220/표시50 0.6660, base 0.7285·게이트 0.7385 미달, remove 0.7207/farshuffle 0.7200으로 입력 증거 약함, 구멍 생성 품질이 harmonic 보간보다 낮음.
- 구멍 생성 품질 상향: semantic_completed+불확실도 진단 branch 포함(인스턴스·actor box는 정렬 캐시 READY_3DIAG_ALIGNED 없으면 BLOCKED 유지, 부분 판정 금지), 학습량 증가 축(기존 1500스텝 대비 확대, 단계별 checkpoint·구멍 L1 추적), 해상도/crop 축(crop1024 이상, ±20m, 먼 거리 선명도 분리 평가), 구멍+경계 손실 가중 분리, 관측 아틀라스 고정·구멍 harmonic 보간 제거·구멍+경계만 생성·ego 분리 유지.
- dense residual 강화: geometry dense residual을 출력 정렬 공간 지도로 더 강하게 주입하되, injection RMS/hidden RMS 비율 sweep/cap으로 과주입(F2 redo e1 비율 2.22에서 구멍 L1 악화 교훈)을 피하고 비율별 구멍 L1/gap을 분리 기록한다. raw local/register·pose/time branch 유지, branch dropout, 층 주입 ON/OFF 동일 조건.
- 토큰 붕괴 방지: 진단 통과 조합(geometry base RGB+xy embedding+LayerNorm+token centering+far-scene InfoNCE 0.5), 본학습 전 게이트(cosine ≤0.95, gradient 비율 0.2–5.0, entropy ≤0.95, overfit ≥30%, far-shuffle gap ≥0.005 L1, cosine ≥0.99 본학습 금지), adapter 출력 cosine 재측정.
- 판정: 게이트 대표15 0.7385, 전체 SSIM이 아니라 구멍 L1과 remove/far-shuffle/counterfactual gap 우선, fusion>remove 이고 fusion>far-shuffle일 때만 입력 사용 증거, raw 생성본 평가 분리, edge retention ≥80%, 표시50 하락 금지. 교훈 원장(lessons ledger)에 결과·구멍 순위 반영.

## AF안 시작 (Lee 지시 2027-01-02 10:25 KST, 서브1 [HOST] suhlee)
- 설계: 미관측 hole+boundary만 Gaussian 파라미터(색3+투명도1+스케일2+오프셋2=8ch, 위치는 오프셋 warp) 생성, 관측 아틀라스 고정, ego 분리. splat 렌더는 고정 커널(sigma1/2/4) blur 근사라고 명시 라벨, gsplat/진짜 3DGS 아님, 외부 코드/가중치 없음.
- 코드: code/af_space.py (T2 code/t2_unobserved.py 583행 구조 재사용, T2 최고 0.7220 게이트 0.7385 미달), 실행 code/run_af.sh, 출력 out_af_20270102, 로그 logs/af_20270102.log, flock /tmp/af_sub1.lock 중복 방지. 팔 7개 각 1500스텝: af_main_on/off/remove/farshuffle/semdiag_on/crop768_on/injcap05_on.
- 교훈 원장(lessons ledger) 체크포인트 명시 적용: 본학습 전 토큰 진단(cosine≤0.95 목표·≥0.99 본학습 금지 강제, gradient 0.2-5, entropy≤0.95 위해 cosine-attention temp0.03, overfit≥30%, far gap, adapter 출력 cosine 재측정), centering 순서 LN→centering→xy(content만), geometry/FiLM 비-zero std0.05(zero-init 금지), injection RMS/hidden RMS 층별 기록+cap1.0/sweep cap0.5 팔(F2 redo 2.22 과주입 교훈), 구멍 harmonic/feather 제거, 구멍 L1/gap 우선 판정, fusion>remove AND >farshuffle일 때만 입력 증거, 층 ON/OFF, branch dropout 0.10, counterfactual, raw 생성본 평가 분리, edge≥80%, 표시50 하락 금지(≥0.6720), 게이트 0.7385, 미디어 H264 1024x288 yuv420p 10fps faststart 검증, summary 먼저/미디어 non-fatal/ffmpeg 절대경로.
- 진단3종: 인스턴스·actor box는 READY_3DIAG_ALIGNED 부재로 BLOCKED, 부분판정 금지. semantic_completed+불확실도는 진단 팔(af_semdiag_on 등) 분리, 진단3종 판정 아님.
- 자원: suhlee 유휴 확인, jk 작업 무간섭, VRAM free 30% 규칙(torch 측정, nvidia-smi 드라이버 불일치) 통과 후 시작.

## AA·AD 서브2 이동 기록 (Lee 지시 2027-01-02 10:48 KST)
- AA안·AD안을 서브1 큐에서 서브2 큐 AB 재실험 바로 앞으로 이동했다. 서브1에서는 중복 실행하지 않는다.

## 입력 통로 우선순위 조절 (Lee 지시 2027-01-02 11:04 KST, 서브1)
- 실행 중 AF안은 중단하지 않는다. AA·AD는 서브2로 이동 완료라 서브1에서 실행하지 않는다.
- AF 완료 후 남은 항목 새 순서(입력 통로 검증 우선): 1) T2 재실험(구멍 품질+dense residual 강화·injection sweep/cap·토큰 붕괴 방지, 기존 맨 마지막에서 앞당김) 2) T 보강 재실험 구멍 보간 제거(dense residual·semantic_completed·토큰 진단) 3) Zzz안(장면 그래프·점유 격자 생성, Y안 앞) 4) Y안(ControlNet식 additive dual branch, 통로 비교) 5) W2 6) U2 7) Y2(미관측 분리·dense 공통) 8) G2 9) G3 10) G/T-G 보강(Gaussian 양성 대조군 성격) 11) U 재실험 12) W 재실험 13) W 보강 14) C2+시맨틱 진단3종(READY_3DIAG_ALIGNED 없으면 BLOCKED, 맨 뒤 유지).
- 판정 공통: fusion>remove 이고 fusion>far-shuffle일 때만 입력 증거, 구멍 L1/gap 우선, 토큰·adapter 출력 cosine 게이트, injection RMS 기록.

## Zzz안 서브1 이동 — Y안 앞 (Lee 지시 2027-01-02 14:31 KST)
- Zzz안(장면 그래프·점유 격자 생성, 미관측 전용)을 서브2 큐에서 서브1 큐 Y안 앞으로 이동. 새 순서: T2 재실험 → F2+진단3종 → T 보강 재실험 → Zzz안 → Y안 → W2 이후 기존 순서. 서브2에서는 중복 실행 금지.
- 구조: 관측 기하 고정, 미관측 hole+boundary만 장면 그래프 노드 슬롯+점유 격자 완성 생성, 노드 앵커 Gaussian gsplat 렌더링, ego 별도 합성, harmonic/feather/이전 화면 hint 제거.
- 판정: 진단 게이트(cosine≤0.95, ≥0.99 본학습 금지), 증거는 fusion>remove 이고 fusion>far-shuffle일 때만, 노드 remove/far-shuffle/이동 counterfactual, 구멍 L1/gap, 게이트 대표15 0.7385. 시맨틱·인스턴스·actor box 진단 전용, 정렬 캐시 없으면 BLOCKED.
- 설계 참조: workspace/projects/reality-view-carla/results/2027-01-02_ag_scene_graph_occupancy/ (ag_diagram.png, report.md)

## T2 재실험 시작 (2027-01-02 15:26 KST, 서브1 [HOST] suhlee)
- AF 완료(15:12, summary_af.json) 후 suhlee 유휴 확인, 중복 없음. jk train_gs(PID 2641303)·young 무간섭. VRAM free 73.1%(torch, nvidia-smi 드라이버 불일치) 30% 규칙 통과, 학습 중 free 41.4%. swap 8/8GiB 가득(기존 상태)이나 Mem available 24GiB, RSS 24GB 안정 모니터링.
- 코드 code/t2_rerun.py (t2_unobserved.py 파생), 실행 code/run_t2_rerun.sh, 출력 out_t2_rerun_20270102, 로그 logs/t2_rerun_20270102.log, flock /tmp/t2_rerun_sub1.lock, PID 467038. 팔 8개 각 2000스텝(기존 1500 확대, 500마다 ckpt·holdout 구멍 L1): t2r_main_on/off/remove/farshuffle(sem 없는 본선, 기존 2번째 팔부터 시맨틱 혼입 교정)+t2r_semdiag_on(semantic_completed+불확실도 진단 전용, 본선 근거 아님)+t2r_crop768_on+t2r_injcap05_on+t2r_injcap15_on.
- 구멍 품질: 관측 고정·구멍 harmonic 제거·구멍+경계만 생성·ego 분리 유지, 구멍/경계 손실 가중 2/1→4/2, crop1024(20m span) 주축 vs 768, 먼 거리 구멍 L1 반경 분리, raw 생성본 L1 분리.
- dense residual 강화: geometry geo_res 1x1→3x3 공간 지도+층별 learnable gate, injection RMS/hidden RMS 층별 기록+cap sweep 0.5/1.0/1.5(F2 redo 2.22 과주입 교훈; 진단 pre-ratio bot 3.39→cap1.0 적용 확인).
- 토큰 붕괴 방지: LN→centering→xy, InfoNCE 0.5, 비-zero std0.05, cosine-attention temp0.03. 본학습 전 진단 cosine max 0.5354 통과, gradient geo 1.44/raw 0.30 통과, entropy 0.9231 통과, overfit 48.4% 통과, adapter 출력 cosine 0.00154, far gap 0.00022(기준 0.005 미달 기록). cosine≥0.99 본학습 금지 강제.
- 인스턴스·actor box: READY_3DIAG_ALIGNED 부재로 BLOCKED 유지, 부분 판정 금지. 판정 게이트 대표15 0.7385, 구멍 L1/gap 우선, fusion>remove AND >farshuffle일 때만 입력 증거, edge≥80%, 표시50 하락 금지.

## F2+진단3종(시맨틱·인스턴스·actor box) 삽입 — T2 재실험 다음, T 보강 재실험 앞 (Lee 지시 2027-01-02 16:47 삽입, 16:51 서브1 자료만으로 진단3종 확장)
- 위치: 실행 중 T2 재실험 완료 직후, T 보강 재실험 앞. 메인 큐가 아니라 서브1에서 실행한다. 실행 중 T2는 중단하지 않는다.
- 새 순서: T2 재실험 → F2+진단3종 → T 보강 재실험 → Zzz안 → Y안 → W2 → U2 → Y2 → G2 → G3 → G/T-G 보강 → U 재실험 → W 재실험 → W 보강 → C2+시맨틱 진단3종 → X+진단3종(맨 뒤).
- 정렬 확인(2027-01-02 16:52 KST, 서브1 내부 자료만): 시맨틱 캐시 out_cam_sem_diag/semantic_data(13G, 34 runs)와 인스턴스·actor box 캐시 out_instance_box_diag/instance_box_data(13G, 34 runs, meta.json에 actor_boxes 포함)는 같은 run 이름 34개, 공통 frame 디렉터리 2,582개. run별 표본 10프레임 ego 위치 거리 대조 결과 30개 run은 중앙값 0.000~0.008m로 정렬됨. 제외 run 4개(more_town12_clear_s10 중앙값 63.7m, row30_town12_cloudy 134.2m, town12_clear 21.2m, town12_cloudy 108.3m)는 정렬 불일치로 사용 금지. 정렬 부분집합은 30 runs·공통 2,400프레임이며, 실행 전 전 프레임 ego 거리≤0.05m와 actor_boxes 존재를 재검증해 통과 프레임만 쓴다. 서브2 캐시와 섞지 않는다.
- 목적: F2(이전 화면 warp 힌트+깊이 기하 주입, 관측 고정·미관측 구멍+경계만 생성)에 진단3종을 더하면 구멍 안 물체 구분·개체 경계·물체 위치가 좋아지는지 진단 전용으로 검증. F2 주입 후속(메인, 2027-01-02 16:32 완료)에서 기하 입력 증거는 일관됐으나 대표15 최고 0.6219(cap0.25 ON)로 게이트 0.6330 미달이었던 것이 출발점.
- 구조: 관측 고정, 미관측 구멍+경계만 생성, ego Model3 별도 합성. 구멍 harmonic 보간·feather 제거. 이전 화면 힌트는 ego-motion warp+noise-mix로 생성기 시작/힌트에만 넣고 어댑터를 거치지 않는다.
- 진단3종 입력: 시맨틱(semantic_completed+불확실도), 인스턴스(개체 ID 지도), actor box(물체 상자 위치·크기·방향)를 각각 전용 인코더로 받아 공간 채널(dense/FiLM)로 주입. 단순 토큰 추가·채널 concat은 대조군으로만 허용. 진단 전용이며 본선(RGB+깊이) 채택 근거로 쓰지 않는다.
- 기하 주입: injection cap 0.25 기준축 고정(cap sweep 반복 금지). injection RMS/hidden RMS 비율 층별 기록.
- 팔 구성: layer injection ON/OFF 동일 조건 쌍 필수. 진단3종 각각 remove(제거/zero)·far-shuffle(먼 장면 교체)·perturbation(시맨틱 클래스 교란/인스턴스 ID 섞기/actor box 위치 이동) 학습 팔 또는 counterfactual 평가, 세 조건 동시 remove/far-shuffle 팔 포함. 기하 remove/far-shuffle 대조도 유지해 각 기여를 분리.
- lessons 적용: 본학습 전 진단 게이트(cosine≤0.95 목표, ≥0.99 본학습 금지, gradient 비율 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far-shuffle gap≥0.005), 토큰 붕괴 방지(LayerNorm→centering→xy, content 토큰만, far-scene InfoNCE 0.5, 비-zero 초기화), adapter 출력 cosine 기록, branch/modality dropout, 지름길 기여 분리 기록.
- 판정: 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만 인정(조건별·동시 모두). 구멍 L1과 gap 우선, 구멍/경계 지표 분리, 대표15 게이트 0.6330, 표시50 하락 금지, edge retention≥80%.
- BLOCKED 범위: 위 정렬 부분집합 밖 프레임과 서브2 캐시 혼합은 BLOCKED. 정렬 재검증 실패 시 진단3종 판정 금지하고 사유 기록.
- 해상도: 적용 가능한 축은 1920 원칙 유지, 낮추면 사유·수준 명시하고 1920으로 표기 금지. 먼 거리 선명도 분리 평가.
- 기록: 완료 시 팔별 결과·사진·영상·게이트 미달 사유·입력 증거·다음 필요 조치를 Space와 lessons ledger에 남기고, 서브1 브랜치(sub1-depth-camera)에 코드/문서 커밋.

## 서브1 시맨틱 항목 전체 진단3종 업데이트 (Lee 지시 2027-01-02 16:52 KST, 서브1)
- 해석 확정: 서브1에서 "시맨틱 쓰라"고 한 실험은 전부 진단3종(시맨틱·인스턴스·actor box)을 모두 쓰라는 뜻이다. 시맨틱 단독 팔로 실행·판정하지 않는다. 이 섹션이 위 큐의 시맨틱 단독/BLOCKED 서술보다 우선한다(과거 완료 기록은 이력으로 유지).
- 자료: 서브1 자료만 사용한다(서브2 캐시와 섞지 않는다). 서브1 내부 시맨틱·인스턴스·actor box가 같은 프레임/ego pose/timestamp로 정렬됐는지 실행 전 확인이 전제다. 정렬이 확인된 프레임만 사용하고, 정렬 불일치 프레임은 제외·기록한다. 정렬 자체가 성립하지 않으면 그 항목은 BLOCKED로 기록하고 부분·대체 데이터로 판정하지 않는다.
- 구조: 세 입력 각각 전용 인코더/branch로 분리한다. 시맨틱=픽셀 종류·위치(semantic_completed+불확실도), 인스턴스=개별 물체 ID·경계, actor box=개체 3D 상자 위치·크기·방향·속도. 채널 concat·단순 토큰 추가는 대조군으로만 허용한다.
- 대조: 진단3종 각각 remove(zero/제거)·far-shuffle(먼 장면 교체)·perturbation(시맨틱 라벨 교란/인스턴스 ID 섞기/actor box 위치·크기·방향 교란) 학습 팔 또는 counterfactual 평가를 포함하고, 3종 동시 remove/far-shuffle 대조도 둔다. 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만 인정한다.
- 진단 전용: 진단3종은 CARLA 진단 정보이므로 진단 arm 전용이며 본선(RGB+깊이) 채택 근거로 쓰지 않는다. 본선 판정은 진단 제외 팔과 분리해 보고한다.
- 적용 항목(서브1 큐 전체): 1) T2 재실험의 t2r_semdiag_on 팔 → 진단3종 팔로 교체(실행 중 T2는 중단 금지, 아직 시작 안 한 다음 팔부터 적용; 이미 끝난 팔은 재실행하지 않고 이력 기록) 2) F2+시맨틱 진단 → F2+진단3종으로 명칭·조건 변경 3) T 보강 재실험(semantic_completed 항목) → 진단3종 포함 4) Zzz안 진단 입력 → 진단3종 5) Y안 6) W2 7) U2 8) Y2 9) G2 10) G3 11) G/T-G 보강 12) U 재실험 13) W 재실험 14) W 보강 — 이상 시맨틱 진단 branch가 있는 항목 전부 진단3종으로 확장 15) C2+시맨틱 진단3종은 기존대로 진단3종 유지하되 서브1 자료만·정렬 확인 전제로 갱신(BLOCKED 조건은 정렬 불성립 시에만).
- 공통 유지: 관측 고정·미관측 구멍+경계만 생성, ego 별도 합성, 구멍 harmonic/feather 제거, 층 주입 ON/OFF 쌍, 본학습 전 진단 게이트(cosine≤0.95 목표·≥0.99 본학습 금지·gradient 0.2~5.0·entropy≤0.95·overfit≥30%·far gap≥0.005), LN→centering→xy, 구멍 L1/gap 우선, 게이트·표시50·edge≥80% 기준은 각 항목 기존 값 유지.

## X+진단3종(시맨틱·인스턴스·actor box) — 서브1 큐 맨 뒤 (Lee 지시 2027-01-02 17:14 삽입, 17:25 맨 뒤로 이동, 서브1)
- 위치: 서브1 큐 맨 뒤(C2+시맨틱 진단3종 다음). 새 순서: T2 재실험 → F2+진단3종 → T 보강 재실험 → Zzz안 → Y안 → W2 → U2 → Y2 → G2 → G3 → G/T-G 보강 → U 재실험 → W 재실험 → W 보강 → C2+시맨틱 진단3종 → X+진단3종(맨 뒤). 실행 중 T2는 중단하지 않는다.
- 출발점: 서브2 X 보강 재실험(2027-01-02 16:35 완료) 최고 rgbexist 1.0 ON 대표15 0.6230·표시50 0.5794, 게이트 0.6888 미달, 입력 증거 없음, RGB 가중치 축 평탄, 이전 화면 힌트 해로움(prev_none이 전 팔 fusion보다 높음).
- 구조: X안 기하 우선 구조에 진단3종을 더한다. 관측 고정, 미관측 구멍+경계만 생성, ego 별도 합성, 구멍 harmonic 보간·feather 제거.
- 이전 화면 힌트 제거: prev hint를 넣지 않는다(prev_none 기준축). 이전 화면을 쓰는 팔은 만들지 않는다.
- 기하 공간채널: 깊이 기하는 토큰이 아니라 출력 화면 정렬 공간 채널(dense residual/FiLM)로 주입하고, injection RMS/hidden RMS 비율 층별 기록, cap sweep으로 과주입 방지.
- 진단3종 입력: 시맨틱(semantic_completed+불확실도), 인스턴스(개체 ID 지도), actor box(물체 상자 위치·크기·방향)를 각각 전용 인코더로 받아 공간 채널로 주입. 서브1 자료만 사용, 정렬 부분집합(30 runs·공통 2,400프레임) 재검증 통과 프레임만, 서브2 캐시 혼합 금지. 진단 전용이며 본선(RGB+깊이) 채택 근거 아님.
- 팔 구성: layer injection ON/OFF 동일 조건 쌍 필수. 진단3종 각각 remove·far-shuffle·perturbation(시맨틱 라벨 교란/인스턴스 ID 섞기/actor box 위치 이동) 학습 팔 또는 counterfactual 평가, 3종 동시 remove/far-shuffle 팔 포함. 기하 remove/far-shuffle 대조 유지.
- lessons 적용: 본학습 전 진단 게이트(cosine≤0.95 목표, ≥0.99 본학습 금지, gradient 0.2~5.0, entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005), LN→centering→xy, InfoNCE 0.5, 비-zero 초기화, branch dropout, 지름길 기여 분리, 1920 원칙.
- 판정: 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만 인정. 구멍 L1과 gap 우선, 구멍/경계 지표 분리, 대표15 게이트 0.6888, 표시50 하락 금지, edge retention≥80%.
- 기록: 완료 시 팔별 결과·사진·영상·게이트 미달 사유·입력 증거·다음 필요 조치를 Space와 lessons ledger에 남기고 sub1-depth-camera 커밋.

## AA+진단3종 (서브1 큐 맨 뒤, X+진단3종 뒤, 2027-01-02 Lee 지시)
- AA BEV query deformable atlas + 진단3종(시맨틱·인스턴스·actor box) 각각 전용 인코더 공간채널, 서브1 자료만·정렬 부분집합 재검증, 진단 전용
- 날씨별 점수 분리: 맑음·흐림·비·밤 SSIM·구멍오차·edge 분리 (비 강점 관찰 검증)
- layer ON/OFF 동일조건 쌍, 각각 remove·far-shuffle·perturbation + 3종 동시 대조
- 관측 고정 미관측 구멍+경계만 생성, 구멍 L1/gap 우선, 게이트 대표15 0.6888, 표시50 하락 금지, edge>=80%, 증거 fusion>remove 이고 >far-shuffle
- lessons 진단게이트·토큰붕괴방지·1920 원칙, 완료시 Space·ledger 기록·sub1-depth-camera 커밋

## 큐 목록·히스토리 규칙 (2027-01-02 Lee 지시)
- 완료했거나 큐에서 뺀 항목은 실제 작업 큐에서는 빼서 실행하되, 목록에서 삭제하지 않는다.
- 목록/히스토리 큐에는 체크 표시(- [x])로 남기고 완료/제거 사유와 날짜를 적는다.
- 서버 상태 보드도 같은 방식이다: 완료/뺀 항목은 체크 표시로 히스토리에 남기고 목록에서 지우지 않는다.

### 히스토리 큐 (체크 표시로 보존)
- [x] (이후 완료/제거 항목을 여기에 체크 표시로 누적한다)

## 공간 채널 원칙 (2027-01-02 20:14 KST Lee 지시, 모든 실험 적용)

- 어댑터를 거쳐도 되나, 어댑터가 위치를 뭉개면 안 된다. 조건 입력은 생성기 층에 위치 지도 형태(공간 채널)로 직접 주입한다. 한 줄 요약/전역 토큰만으로 넣지 않는다.
- 진단3종(시맨틱=위치 지도, 인스턴스=객체 구분, actor box=객체 위치 상자)은 각각 전용 인코더를 거쳐 공간 채널로 주입한다. 채널 concat은 대조군으로만.
- FLUX/SDXL/MeanFlow 등 생성기는 지름길이 있으면 조건을 무시하므로, 관측 고정·구멍+경계만 생성·자차 분리·보간/feather 제거와 함께 적용한다.
- 입력 사용 증거는 fusion > remove AND fusion > far-shuffle 일 때만 인정한다. 진단3종은 각각 remove/far-shuffle/perturbation + 3종 동시 대조군 필수.
- 실행 전 진단 게이트: 토큰 cosine ≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 비율 0.2–5.0, attention entropy ≤0.95, 8장면 overfit ≥30%, far gap ≥0.005, 주입 RMS/숨은 RMS 기록.

## Y안 본선 서브2 이동 · 진단 팔 서브1 유지 (Lee 지시 2027-01-02 20:19 KST)
- Y안 본선(ControlNet식 additive dual branch, 어안 RGB+깊이 기하만, 진단3종 없음)은 서브1 실제 작업 큐에서 빼서 서브2 큐로 이동한다. 서브1에서 Y 본선 중복 실행 금지.
- Y 진단 팔(시맨틱·인스턴스·actor box 진단3종, 각각 전용 인코더 공간 채널, remove/far-shuffle/perturbation+3종 동시 대조, 진단 전용·본선 채택 근거 아님)은 서브1에 그대로 남긴다. 정렬 부분집합 30 runs·2,400프레임, 실행 전 ego 거리≤0.05m·actor_boxes 재검증, 서브2 캐시와 섞지 않는다.
- 서브1 새 순서: T2 재실험 → F2+진단3종 → T 보강 재실험 → Zzz안 → Y 진단 팔(본선 제외) → W2 → U2 → Y2 → G2 → G3 → G/T-G 보강 → U 재실험 → W 재실험 → W 보강 → C2+진단3종 → X+진단3종 → AA+진단3종(맨 뒤).
- 큐 히스토리 규칙 적용: 실제 작업 큐에서는 Y 본선을 빼되 목록에서 삭제하지 않고 아래 체크 표시로 남긴다.

### 히스토리 큐 (체크 표시로 보존)
- [x] Y안 본선 — 2027-01-02 20:19 KST 서브2 큐로 이동(진단 팔은 서브1 유지), Lee 지시

## U·W 본선 서브2 이동 · 진단 팔 서브1 유지 (Lee 지시 2027-01-02 20:27 KST)
- U 재실험 본선(이전 생성 화면 노이즈 혼합 시작점 + 어안 RGB·깊이 기하 병렬 인코더, 진단3종 없음)과 W 재실험 본선(UVE식 시각 특징 구간 + 깊이, 진단3종 없음)은 서브1 실제 작업 큐에서 빼서 서브2 큐로 이동한다. 서브1에서 U·W 본선 중복 실행 금지.
- U 진단 팔과 W 진단 팔(시맨틱·인스턴스·actor box 진단3종, 각각 전용 인코더 공간 채널, remove/far-shuffle/perturbation+3종 동시 대조, 진단 전용·본선 채택 근거 아님)은 서브1에 기존처럼 그대로 남긴다. 정렬 부분집합 30 runs·2,400프레임, 실행 전 ego 거리≤0.05m·actor_boxes 재검증, 서브2 캐시와 섞지 않는다. W 보강은 이번 이동에 포함하지 않고 서브1에 유지한다.
- 서브1 새 순서: T2 재실험 → F2+진단3종 → T 보강 재실험 → Zzz안 → Y 진단 팔(본선 제외) → W2 → U2 → Y2 → G2 → G3 → G/T-G 보강 → U 진단 팔(본선 제외) → W 진단 팔(본선 제외) → W 보강 → C2+진단3종 → X+진단3종 → AA+진단3종(맨 뒤).
- 큐 히스토리 규칙 적용: 실제 작업 큐에서는 U·W 본선을 빼되 목록에서 삭제하지 않고 아래 체크 표시로 남긴다.

### 히스토리 큐 (체크 표시로 보존)
- [x] U 재실험 본선 — 2027-01-02 20:27 KST 서브2 큐로 이동(진단 팔은 서브1 유지), Lee 지시
- [x] W 재실험 본선 — 2027-01-02 20:27 KST 서브2 큐로 이동(진단 팔은 서브1 유지), Lee 지시

## 진단3종 실차 가정 (2027-01-02 20:36 KST Lee 지시)
- 진단3종(시맨틱·인스턴스·actor box)은 실차에서 얻을 수 있다고 가정해도 된다. 단 가정 표시는 유지한다.
- 진단 팔에서 좋아지면 실차 가정 하에 본선 후보로 올려볼 수 있으나 가정 기반 결과임을 명시한다.

## 모든 실험 진단3종 실차 가정 실험 추가 (2027-01-02 20:37 KST Lee 지시)
- 모든 실험에 본선(어안 RGB+깊이) 팔과 별도로, 진단3종(시맨틱·인스턴스·actor box)을 실차에서 얻을 수 있다고 가정하는 실험 팔을 추가한다. 가정 기반 결과임을 항상 명시한다.
- 진단3종은 각각 전용 인코더를 거쳐 공간 채널(위치 지도 형태)로 생성기 층에 직접 주입한다. 어댑터가 위치를 뭉개면 안 되며, 채널 concat은 대조군으로만 쓴다.
- 각 진단 입력마다 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다. 입력 사용 증거는 fusion > remove AND fusion > far-shuffle일 때만 인정한다.
- 층 주입 ON/OFF, 관측 고정·구멍+경계만 생성·자차 분리·보간/feather 제거, 진단 게이트(cosine≤0.95, centering 순서, gradient 0.2–5.0, entropy≤0.95, overfit≥30%, far gap≥0.005, 주입 RMS 기록)를 함께 적용한다.
- 정렬된 진단3종 캐시가 없으면 BLOCKED로 기록하고 부분 데이터로 대체하지 않는다. 서브1은 정렬 부분집합(30 runs·2,400프레임, 실행 전 ego 거리≤0.05m·actor_boxes 재검증)만 쓰고, 서버 간 캐시를 섞지 않는다.
- 진단3종 가정 팔에서 좋아지면 실차 가정 하에 본선 후보로 올려볼 수 있으나, 가정 표시를 유지한다.
- 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다.

## 핀홀 실험 이름 규칙 (2027-01-02 20:54 KST Lee 지시)
- 핀홀 카메라로 하는 실험은 실험 이름 마지막에 p를 붙인다. 예: Azz안의 핀홀 재실험은 Azzp안.
- 큐·순위표·보고·결과 폴더 이름에도 p를 유지해 어안 본선 실험과 구분한다. 핀홀 결과와 어안 결과를 섞어 판정하지 않고, 센서 조건(핀홀/어안, 카메라 수·위치·시야각·해상도, 깊이 센서 유무)을 항상 명시한다.
- 기존 어안 실험 이름은 소급 변경하지 않는다. 같은 구조라도 센서가 다르면 별도 실험으로 취급한다.

## Zzz vs Zzz2(CodeDrive 반영) 나란히 비교 — 서브1 큐 Zzz 항목 수정 (Lee 지시 2027-01-02 23:07 KST)
- 배경: CodeDrive(arXiv:2612.48247v1, 2026-12-30 공개)를 부품으로 등록(새 대안 아님, 부품 교체표 기록). 실행 가능한 장면 코드(객체 위치·형태·움직임)+생성 렌더러 분리, 코드 편집으로 배치·경로·시점 반사실 상태 구성, nuScenes FVD-16 보고(우리 구멍 SSIM과 다른 지표). 코드/가중치 공개 예정 미검증, 라이선스 미검증이라 외부 코드 사용 금지·개념만 차용, 어안190·깊이 입력 자리 미확인.
- 위치/순서 유지: 서브1 T2 완료 후 F2+진단3종 → T 보강 재실험 → Zzz/Zzz2 → Y 진단 팔 → W2 → U2 → Y2 → G2 → G3 → G/T-G 보강 → U 진단 팔 → W 진단 팔 → W 보강 → C2+진단3종 → X+진단3종 → AA+진단3종(맨 뒤). 실행 중 실험 중단 금지. 큐 히스토리 [x] 체크 규칙 유지(완료/이동 항목 삭제 금지).
- 공통 조건(Zzz·Zzz2 동일하게 유지): 어안 RGB 4대+깊이 본선, 관측 고정·구멍+경계만 생성·자차 Model3 분리·harmonic/feather 제거, 진단3종(시맨틱·인스턴스·actor box) 실차 가정 팔은 서브1 정렬 부분집합 30 runs·2,400프레임만(실행 전 전 프레임 ego 거리≤0.05m·actor box 존재 재검증, 통과 프레임만), 정렬 캐시 없으면 BLOCKED·시맨틱만 대체 금지·서버 간 캐시 혼합 금지, 층 주입 ON/OFF, 진단 게이트(cosine≤0.95, centering 순서 LN→centering→xy, gradient 0.2–5.0, entropy≤0.95, overfit≥30%, far gap≥0.005, injection RMS 기록, cosine≥0.99 본학습 금지), 게이트 대표15 0.7385·edge≥80%·표시50 하락 없음, 구멍 L1/gap·hole/boundary·날씨별·원거리 sharpness 분리 기록, native 1920 아니면 해상도 명시.
- 기존 Zzz: 장면 그래프 노드 슬롯+점유 격자 완성 생성(미관측 전용), 노드 앵커 Gaussian gsplat 렌더링, 노드 remove/far-shuffle/이동 counterfactual.
- Zzz2 차이(CodeDrive 반영, 차이 목록): ① 상태 표현 — 장면 그래프를 실행 가능한 장면 코드 상태로 명시(객체 위치·형태·움직임·카메라 시점을 코드로 편집 가능하게 기술) ② 조건 주입 — 구조 조건을 공간 채널 위치 지도로 생성 층에 직접 주입, 전역 토큰으로 위치 뭉개기 금지, 채널 concat은 대조군으로만 ③ 검증 — 코드 편집 perturbation 대조군 필수: 코드에서 객체 위치·이동 경로·시점을 바꾸면 출력도 따라 바뀌는지 측정하고, 안 바뀌면 입력 증거 없음으로 판정.
- 진단3종 대조: 각각 전용 인코더 공간 채널, 각각 remove/far-shuffle/perturbation+3종 동시 대조군. 증거 인정은 fusion>remove AND fusion>far-shuffle AND perturbation 반응이 모두 성립할 때만.
- 보고: Zzz와 Zzz2를 같은 표로 나란히 보고(조건 차이 목록, 대표15/표시50, 구멍 L1/gap, hole/boundary, 날씨별, 원거리 sharpness, 대조군 수치, perturbation 반응, 게이트 통과 여부, 어느 쪽이 나은지와 이유). 한쪽만 보고하고 끝내지 않는다.

## T2 재실험 완료 + F2+진단3종 시작 (2027-01-02 23:01 KST, 서브1 [HOST] suhlee)

### 히스토리 큐 (체크 표시로 보존)
- [x] T2 재실험 — 완료 2027-01-02 22:09 KST, 최고 injcap15_on 대표15 rainfb 0.7220·strict fixed 0.7017, 게이트 0.7385 미달, 입력 사용 증거 없음

### F2+진단3종 시작 기록
- 시작 2027-01-02 23:01:51 KST (첫 기동 22:52 후 extra-map RAM 캐시 패치로 재시작), flock PID 854716, 학습 PID 854718, 코드 code/f2_diag3.py (SHA-256 c71f31a93cc8d292f51725d377f268a8dcf566222fce07858d1463c0bd10f604), 실행 code/run_f2_diag3.sh, 로그 logs/f2_diag3_20270102.log, 출력 out_f2_diag3_20270102/, flock /tmp/f2_diag3_sub1.lock.
- 자원: 시작 전 VRAM free 71,110/97,287MiB=73.1% (torch 측정, nvidia-smi 드라이버 불일치) 30% 규칙 통과, suhlee 유휴 확인, jk/young 무간섭. 학습 중 VRAM free 약 39,299MiB(40.4%), free<6GiB guard는 우리 작업만 중단.
- 팔 6개 각 1500스텝 bs4 crop1024 seed0 ckpt500: f2_main_on/off(본선, 진단 없음), f2_diag3_on/off(진단3종 실차 가정 팔, 가정 표시 유지·본선 채택 근거 아님), f2_geo_remove_on, f2_geo_farshuffle_on. 층 주입 ON=전 층+병목, OFF=stem 단일 스케일만(라벨). counterfactual 평가: 진단3종 각각 remove/far-shuffle/perturbation + 3종 동시 remove/far-shuffle + 기하 remove/far-shuffle + prev remove/far-shuffle(진단 팔·본선 팔).
- 구조: 관측 고정·구멍+경계만 생성·자차 분리·harmonic/feather 제거(구멍 RGB 0). 이전 화면 힌트는 이전 프레임 관측 아틀라스를 ego-motion warp해 노이즈 혼합(train alpha0.25) 후 생성기 trunk 시작/힌트에만 주입, 어댑터 경유 금지. 라벨 한계: 이전 생성 화면 피드백이 아니라 이전 관측 아틀라스 근사, 순차 생성 없음.
- 기하 공간 채널 주입 cap 0.25/branch 고정축(cap sweep 없음), injection RMS/hidden RMS 층별·branch별 기록. branch dropout 0.10.
- 진단3종 각각 전용 인코더 공간 채널(전역 토큰·채널 concat 금지): 시맨틱 semantic_completed+불확실도(atlas1536), 인스턴스 ID 지도를 깊이 점으로 atlas768 투영(mask/dynamic/hash sin·cos/boundary/mean_z, 학습 임베딩 아님), actor box footprint를 atlas768에 rasterize(중심 offset dx/dy·log extent·yaw sin/cos·speed·occupancy).
- 정렬: 서브1 캐시만, 서브2 혼합 없음. 제외 4 runs(more_town12_clear_s10, row30_town12_cloudy, town12_clear, town12_cloudy) 학습 프레임 20장 전 팔 공통 제외. 학습 230장·홀드아웃 24장(cache 254, channels 없어 skipped 10). extra map 319장 중 diag_valid 317장(평가 town12_clear/cloudy 2장은 인스턴스/box 0으로 무효 표시, 진단 팔은 rep13_aligned 주판정·rep15 보조 라벨). 재시작 시 캐시된 extra map 정보 파일의 diag_valid 표시는 319로 남을 수 있어 실제 무효 2장은 이 기록이 기준.
- 해상도 라벨: supervision atlas1536(±15m), render 1920x1080, generation crop1024 atlas(native 1920 아님, 아틀라스 인프라·스텝 예산 사유), 시맨틱 960x540/카메라→atlas1536, 인스턴스/box/prev atlas768 업샘플, 깊이 960x540/카메라. flip-TTA 없음.
- 본학습 전 진단 게이트(실측): cosine max 0.58877(actor_box, ≤0.95 통과, ≥0.99 본학습 금지 강제), entropy 0.8932 통과, 8장면 overfit 53.9% 통과, gradient 비율 geometry 0.435/raw 0.254/semantic 0.425/actor_box 0.310 통과·instance 0.174 미달 기록, far-shuffle gap -0.00134(기준 0.005 미달 기록), adapter 출력 cosine 0.39309, centering LN→centering→xy content 토큰만.
- 판정: 대표15 게이트 0.6330, 표시50 하락 금지, edge retention ≥80%, 구멍 L1/gap·hole/boundary 분리, 증거는 fusion>remove AND fusion>far-shuffle일 때만. 완료 시 팔별 결과·사진·영상·게이트 미달 사유·입력 증거·다음 필요 조치를 보고하고 sub1-depth-camera 커밋.
- 실측 진행: f2_main_on step100 loss 0.08258 l1_hole 0.05496 (약 2.6초/스텝, 전체 약 8시간 추정·예측 라벨).

## T2 재설계 실험 — 서브1 큐 맨 마지막 (Lee 지시 2027-01-02 23:21 KST)
- [2027-01-02 23:24 KST Lee 지시 반영] 생성 학습 전체 crop: 전체 1536×1536 crop 팔을 기준 팔로 두고, crop1024 팔은 비교용으로만 둔다. 무작위 crop으로 앞쪽 먼 영역을 학습에서 빼는 방식 금지. 앞쪽 먼 영역 지표(반경 구간별 구멍 L1, 앞쪽 각도 구간)를 분리 보고한다. ±15m 밖 셀 없음은 측정 없음으로 명시하고, ±20m 범위 확장 축 검토를 별도 기록한다. 메모리/시간 한계 시 실측 기록·라벨링, 조용히 해상도/범위 낮추기 금지.
- 위치: 기존 맨 마지막이던 AA+진단3종 뒤에 실행하며, **T2 재설계 실험이 새 맨 마지막**이다. 실행 중 실험(F2+진단3종 등) 중단 금지. 큐 히스토리 [x] 체크 규칙 유지(완료/이동 항목 삭제 금지, 체크 표시로 보존).
- 배경: T2 재실험(관측 아틀라스 고정·구멍+경계만 생성) 게이트 대표15 0.7385 전 팔 미달, 최고 injcap15_on 0.7220으로 기존 T2 대표 동률·교체 없음, 최종 입력 증거 없음(따로 학습한 farshuffle 0.7221 > fusion), 시맨틱 단독 진단 팔 0.7197로 본선보다 낮음, 인스턴스·actor box는 진단3종 규칙 제정 전 시작이라 없었음. 문제: harmonic 제거 구멍 생성이 base fallback을 넘지 못하고, 비 구간 구멍 비율 0.897로 strict 점수 0.65대까지 하락하며, 조건 반응과 정확도가 분리됨(조건을 바꾸면 출력은 흔들리나 정확도 이득 없음).
- 목적: 조건이 장면 구조를 실제로 실어 나르게 재설계해, 구멍 생성이 fallback을 구멍 지표에서 넘는지와 진단3종 구조 입력이 정확도로 이어지는지를 판정한다.

### 네 가지 강제 방법 (전부 반영)
1. 공간 채널 강제: 시맨틱=위치 지도, 인스턴스=객체 구분 지도, actor box=객체 위치 상자 지도로, 화면 좌표에 정렬해 생성 층에 직접 주입한다. 전역 요약 토큰으로 위치를 뭉개는 방식 금지, 채널 concat은 대조군으로만 쓴다. injection cap sweep과 층 주입 ON/OFF 팔을 둔다.
2. 지름길 제거: 관측 고정 복사, 구멍+경계만 생성, 자차 Model3 분리, harmonic 보간·feather 제거. base fallback이 점수를 지탱하게 하지 않는다 — rainfb(비 프레임 fallback 합성)와 strict(fallback 없음) 둘 다 보고하되 판정은 strict·구멍 지표 중심으로 한다.
3. 편집 검증 perturbation: actor box 위치·인스턴스 배치를 조건에서 옮기면 출력에서도 객체가 따라 옮겨지는지 측정한다. 안 옮겨지면 입력 증거 없음으로 판정한다. 진단3종 각각 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다.
4. 학습 압력: far-shuffle 대조를 학습에 반영하고, 본학습 전 진단 게이트를 통과해야 한다 — cosine≤0.95, centering 순서 LayerNorm→centering→xy(content 토큰만, 임베딩 전후 cosine 기록), branch gradient 비율 0.2–5.0, attention entropy≤0.95, 8장면 overfit≥30%, far-shuffle gap≥0.005 L1, injection RMS를 hidden RMS 비율로 층별·branch별 기록. cosine≥0.99이면 본학습 금지.

### 진단3종 규칙
- 시맨틱·인스턴스·actor box는 실차에서 얻을 수 있다고 가정하는 가정 팔로, 각각 전용 인코더 공간 채널로 넣고 가정 표시를 유지한다.
- 서브1 정렬 부분집합 30 runs·2,400프레임만 사용하고, 실행 전 전 프레임 ego 거리≤0.05m·actor box 존재를 재검증해 통과 프레임만 쓴다. 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하거나 서버 간 캐시를 섞지 않는다.
- 본선 어안 RGB+깊이 팔과 진단3종 가정 팔을 나란히 보고한다. 가정 팔이 좋아지면 가정 기반 본선 후보로 분리해 보고하고, 가정 없는 본선과 섞어 판정하지 않는다.

### 판정
- 게이트 대표15 0.7385, edge retention≥80%, 표시50 하락 없음. 구멍 L1/gap, hole/boundary 분리 지표, 날씨별, 원거리 sharpness를 분리 기록한다. 전체 SSIM만이 아니라 구멍 안에서 harmonic/fallback보다 나은지를 본다.
- 입력 사용 증거는 fusion>remove AND fusion>far-shuffle AND perturbation 반응이 모두 성립할 때만 인정한다.
- 해상도는 native 1920이 아니면 명시한다(감독/생성/렌더 해상도 각각 라벨).
- 보고: 팔별 대표15 rainfb·strict, 표시50, 구멍/경계 L1, 대조군 수치, perturbation 반응, 게이트 통과 여부와 미달 사유, 입력 증거 판정, 다음 필요 조치, 최고 팔 사진·영상(GT|결과)을 함께 보고한다.

### 아틀라스 범위 확장 축 (Lee 지시 2027-01-02 23:25 KST)
- 배경: T2 재실험 아틀라스 1536×1536 ±15m 셀 1.95cm, 생성 crop1024 무작위, 앞쪽 15m 밖은 셀 자체가 없어 측정 없음. Lee 지시: "아틀라스 범위를 15가 아니라 더 크게 잡아봐". 이전 range 실험 기록: ±20m/2048 대표15 0.7302, base1536 0.7307 대비 -0.0005 (큐 기록, 조건이 달라 직접 판정 근거 아님).
- 범위 축 분리(같은 조건 비교): ① ±15m/1536 기준 팔 ② ±20m/2048 팔(셀 1.95cm 유지) ③ ±25m/2560 팔(셀 1.95cm 유지, 메모리·시간 실측, 불가능하면 한계 라벨링하고 조용히 해상도/범위 낮추기 금지). 같은 해상도(1536)로 범위만 넓혀 셀이 굵어지는 방식은 별도 대조로 명시하고 셀 유지 팔과 섞어 판정하지 않는다.
- 각 범위 팔은 아틀라스 전체 crop 학습(무작위 crop으로 먼 영역·앞쪽 영역 빼기 금지, 전체 crop 규칙 적용). 공간 채널·지름길 제거·편집 검증 perturbation·학습 압력 네 가지 강제 방법, 진단3종 실차 가정 팔 각각 전용 인코더 공간 채널, 층 주입 ON/OFF, branch remove/far-shuffle 대조군을 범위 팔마다 동일하게 적용한다.
- 지표: 대표15 rainfb·strict, 표시50, 게이트 0.7385·edge≥80%, 구멍 L1/gap, 반경 구간별(0-5/5-10/10-15/15-20/20-25m) 구멍 L1, 앞쪽 각도 구간 지표, 원거리 sharpness, 날씨별 분리. 범위 밖 구간은 측정 없음으로 명시한다(예: ±15m 팔의 15-20/20-25m 구간).
- 보고: 범위 확장이 가까운 곳 해상도·점수를 해치는지, 앞쪽 먼 곳(15m 초과 구간·앞쪽 각도)이 실제로 나아지는지를 범위 팔들을 같은 표로 나란히 보고한다. 셀 굵어짐 대조 팔이 있으면 별도 행으로 분리한다.

## 공통 규칙 — 조건이 장면 구조를 실어 나르게 하는 네 가지 강제 방법 (Lee 지시 2027-01-02 23:22 KST, 모든 실험 적용)
- 배경: T2 재설계에 반영한 네 가지 강제 방법을 Lee 지시로 모든 실험 공통 규칙으로 승격한다. 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 공간 채널: 조건을 전역 요약 토큰/한 줄 요약으로 주지 말고, 위치 지도로 화면 좌표에 정렬해 생성기 층에 직접 주입한다. 시맨틱=위치 지도, 인스턴스=객체 구분 지도, actor box=객체 위치 상자 지도, 기하=출력 정렬 투영 지도. 어댑터를 거쳐도 위치를 뭉개면 안 된다. 채널 concat은 대조군으로만 쓴다. injection cap sweep과 층 주입 ON/OFF 팔을 둔다.
2. 지름길 제거: 관측 고정 복사, 구멍+경계만 생성, 자차 분리, harmonic 보간·feather·base fallback 점수 지탱 금지. fallback 합성 점수(예: rainfb)와 strict(fallback 없음) 점수를 둘 다 보고하되, 판정은 strict·구멍 지표 중심으로 한다.
3. 편집 검증 perturbation: 조건에서 객체 위치·배치·경로·시점을 바꾸면 출력도 따라 바뀌는지 측정한다. 안 바뀌면 입력 증거 없음으로 판정한다. 진단3종 각각 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다.
4. 학습 압력: far-shuffle 대조를 학습에 반영하고, 본학습 전 진단 게이트를 통과해야 한다 — cosine≤0.95, centering 순서 LayerNorm→centering→xy(content 토큰만, 임베딩 전후 cosine 기록), branch gradient 비율 0.2–5.0, attention entropy≤0.95, 8장면 overfit≥30%, far-shuffle gap≥0.005 L1, injection RMS를 hidden RMS 비율로 층별·branch별 기록. cosine≥0.99이면 본학습 금지.
- 진단3종 규칙과 함께 적용: 시맨틱·인스턴스·actor box 실차 가정 팔을 모든 실험에 추가하고 가정 표시를 유지한다. 각각 전용 인코더 공간 채널로 주입한다. 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하거나 서버 간 캐시를 섞지 않는다.
- 증거 기준 강화: 입력 사용 증거는 fusion>remove AND fusion>far-shuffle AND perturbation 반응이 모두 성립할 때만 인정한다.

- 서브1 명시: T2 재설계 항목에 이미 반영된 네 가지를 중복 없이 모든 실험 공통 규칙으로 승격한다.

## 공통 규칙 — 생성 학습 전체 crop (Lee 지시 2027-01-02 23:24 KST, 모든 실험 적용)
- 배경: T2 재실험 아틀라스 1536×1536 ±15m, 생성 학습 crop1024 무작위 위치 20m 구간, crop768 비교 팔, 렌더 1920×1080, native 1920 생성 아님. 앞쪽 15m 밖은 셀 자체가 없고, 무작위 crop이라 앞쪽 먼 영역이 매 스텝 학습에 포함되지 않았다. Lee 지적: "생성학습을 왜 1024만 잘라서 했어 전체 다 해야지". 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 생성 학습은 아틀라스/작업 범위 전체를 한 번에 학습하는 것을 기본으로 한다. 무작위 crop으로 먼 영역·앞쪽 영역을 학습에서 빼는 방식은 금지한다.
2. crop 축 실험을 할 때는 전체 crop 팔을 반드시 기준 팔로 포함하고, crop 팔은 비교용으로만 둔다.
3. 메모리/시간 한계로 전체가 불가능하면 한계를 실측 기록하고 라벨링하며, 조용히 해상도/범위를 낮추지 않는다. 메인 8GB에서 불가능하면 서브 배정 규칙을 적용한다.
4. 범위 자체가 부족한 경우(예: ±15m 밖 셀 없음)는 범위 확장 축(±20m 등)을 별도로 기록하고, 범위 밖은 측정 없음으로 명시한다.
5. 원거리/앞쪽 영역 지표(반경 구간별 구멍 L1, 앞쪽 각도 구간)를 분리 보고한다.

## Y 진단 팔 어안 투영 지도 팔 추가 (Lee 지시 2027-01-02 23:28 KST)
- 배경: Y 본선 서브2 완료, 최고 additive cap0.05 ON 대표15 0.6628로 게이트 0.6888 미달, 입력 증거 없음(all_shuffle 동률). 한계: raw dense 지도가 관측 base RGB에서 구멍을 zeroing한 지도라 구멍 안 어안 정보 자체가 없었다. Y 진단 팔은 서브1 큐 Zzz/Zzz2 뒤 순서 그대로 유지하고, 실행 중 실험 중단·큐 순서 변경 금지.
- 어안 투영 지도 팔: 어안 RGB 4대 원본을 깊이/기하로 구멍 위치·출력 화면 좌표에 투영한 위치 지도(splat/projection map, 유효 마스크·거리·카메라 출처 채널 포함)를 전용 인코더 공간 채널로 생성 층에 직접 주입한다. 구멍 zeroing 지도 팔과 나란히 비교해 구멍 안 정보 유무 차이를 분리한다.
- 팔 구성: 본선(어안+깊이, 투영 지도 없음) vs 투영 지도 팔 vs 진단3종 실차 가정 팔 vs 투영+진단3종 팔. 각각 층 주입 ON/OFF, injection cap sweep.
- 네 가지 강제: ① 구멍 안 정보 조건(투영 지도·진단3종) ② 공간 채널(전역 요약 토큰 금지, 채널 concat은 대조군만) ③ 지름길 제거(관측 고정·구멍+경계만 생성·자차 분리·harmonic/feather 제거) ④ 편집 검증 perturbation(actor box·인스턴스·투영 지도를 이동시키면 출력이 따라 반응하는지 측정, 안 반응하면 입력 증거 없음). 학습 압력 진단 게이트(cosine≤0.95, centering 순서 LayerNorm→centering→xy, gradient 0.2–5.0, entropy≤0.95, overfit≥30%, far gap≥0.005, injection RMS 기록, cosine≥0.99 본학습 금지) 적용.
- 진단3종: 시맨틱·인스턴스·actor box 각각 전용 인코더 공간 채널, 각각 remove/far-shuffle/perturbation+3종 동시 대조군. 서브1 정렬 부분집합 30 runs·2,400프레임만 사용하고 실행 전 전 프레임 ego 거리≤0.05m·actor box 존재 재검증, 통과 프레임만. 정렬 캐시 없으면 BLOCKED, 시맨틱만 대체 금지, 서버 간 캐시 혼합 금지, 실차 가정 표시 유지.
- 전체 범위 학습(무작위 crop으로 먼 영역·앞쪽 영역 빼기 금지, 전체 crop 기준 팔 포함). 판정: 게이트 대표15 0.6888·edge≥80%·표시50 하락 없음, 구멍 L1/gap·hole/boundary·날씨별·원거리/앞쪽 지표 분리, native 1920 아니면 감독/생성/렌더 해상도 명시. 입력 사용 증거는 fusion>remove AND fusion>far-shuffle AND perturbation 반응이 모두 성립할 때만 인정한다.
- 보고: 네 팔을 같은 표로 나란히 보고(구멍 zeroing 지도 vs 투영 지도 차이, 대표15/표시50, 구멍 L1/gap, 대조군 수치, perturbation 반응, 게이트 통과 여부와 미달 사유, 최고 팔 사진·영상).
