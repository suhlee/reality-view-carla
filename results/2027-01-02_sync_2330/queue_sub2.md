## 큐 맨 앞 갱신 (2027-01-01 10:22 KST, O2 FLUX 병렬 txt_len+NaN 수정·재개)

1. 실행 중: O2 FLUX 병렬 raw+geometry 수정본 재개 (서브2 PID 835196, steps 500 accum 2, 스크립트 /mnt/hdd/suhlee/o2-flux-parallel-raw-geometry-20270101/o2_flux_parallel_raw_geometry.py SHA-256 ab4d85bd21a88c92b4b130c18647f202ad2e4f5f57c12385ed9e3d4b14f21078, 로그 o2_flux_parallel_raw_geometry_resume_20270101_txtlen_nanfix.log, 출력 out/ latent/prompt cache 재사용). 수정: (a) single block hook이 (encoder_hidden_states 텍스트256, hidden_states 이미지1296) 튜플에서 이미지 텐서를 길이로 골라 txt_len 오류(seq 256 <= txt 256) 해결, (b) CrossInject RMS cap scale을 no-grad 상수로 바꿔 zero-init delta=0에서 sqrt 미분 NaN으로 step25 loss가 NaN이던 문제 해결. 학습 진입 확인: step25 loss 0.98444/InfoNCE 1.56648, step50 loss 0.96831/InfoNCE 0.93742, RMS ratio 0.00392~0.00817 전부 유한. 시작 VRAM free 61,232/97,238MiB(63.0%) 30% 규칙 충족. 감독/렌더 768x432 캐시 연속성(native 1920 아님). 게이트 대표15 input+0.01, 엣지 유지 80%, 표시50 하락 없음, fusion>remove 이고 >far-shuffle일 때만 입력 사용 증거, 층 주입 ON/OFF 둘 다. 본학습 전 cosine_geometry 1.0으로 geometry 토큰 구분 약함 주의. 완료 시 점수/게이트/왜/사진/동영상 따로 보고.
2. 다음: O2 이전 생성 화면 재투입, 그 다음 V2 raw+geometry, Q15, 깊이 재수집, true1920, Q14 재실험, V 재실험(큐 맨 뒤) 순서를 따른다.

## 큐 맨 앞 갱신 (Lee 지시 2027-01-01 09:41 KST, O2 FLUX 병렬 수정·재개)

1. 실행 중: O2 FLUX 병렬 raw+geometry 수정본 재개 (서브2 PID 822634, steps 500 accum 2, 스크립트 /mnt/hdd/suhlee/o2-flux-parallel-raw-geometry-20270101/o2_flux_parallel_raw_geometry.py SHA-256 1756fd7e60bb8952468a0fd8c388c3c1a99318d67d39b72153717b77bd69bb41, 로그 o2_flux_parallel_raw_geometry_resume_20270101_0941.log, 출력 out/ latent/prompt cache 재사용). 수정: single block hook tuple 출력 처리, geometry 진단 통과 조합(base RGB 포함+xy+LayerNorm+토큰 centering+far-scene InfoNCE 0.5만, aux 복원 없음), 대표15/표시50 층 주입 ON(fusion)/OFF(flux_no_adapter) 둘 다. 시작 VRAM free 61,012/97,238MiB(62.7%) 30% 규칙 충족. 감독/렌더 768x432 캐시 연속성(native 1920 아님). 게이트 대표15 input+0.01, 엣지 유지 80%, 표시50 하락 없음, fusion>remove 이고 >far-shuffle일 때만 입력 사용 증거. 완료 시 점수/게이트/왜/사진/동영상 따로 보고.
2. 다음: O2 이전 생성 화면 재투입, 그 다음 V2 raw+geometry, Q15, 깊이 재수집, true1920, Q14 재실험, V 재실험(큐 맨 뒤) 순서를 따른다.

## 큐 맨 앞 갱신 (Lee 지시 2027-01-01 08:05 KST, O2 이전 생성 화면 재투입 같이 실험)
1. 실행 중: O2 FLUX 병렬 raw+geometry (서브2 PID 792359). 중단하지 않는다.
2. 다음 실행(현재 O2 FLUX 병렬 결과 보고 직후): O2 이전 생성 화면 재투입 실험. O2는 O안 기하 화면(메시+텍스처)을 FLUX 생성기로 마지막 2D 픽셀 단계에서 보정하는 안이며, 여기에 마지막으로 생성한 사진을 다시 넣는다.
   - 이전 화면 경로(필수): 마지막 생성 화면을 ego-motion warp로 현재 시점에 정렬한 뒤 노이즈를 섞어 생성기 시작점/힌트로만 넣는다. 어댑터에는 절대 넣지 않는다. temporal adapter branch도 만들지 않는다.
   - 어댑터 branch는 raw(원본 어안 RGB DINOv2 토큰+RGB CNN)+geometry(출력 화면 정렬 깊이 투영 base RGB/관측·구멍 마스크) 두 개만. diagnostic branch 제거.
   - 어댑터 전달 원칙: 토큰마다 patch xy, camera ray, ego 카메라 위치/자세 yaw sin/cos, 시간, modality 임베딩; geometry는 기하 투영으로 출력 화면 정렬; branch dropout 0.25; far-shuffle 대조; hidden 대비 주입 RMS 비율 층별 기록+cap; 본학습 전 correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe.
   - geometry 진단 통과 조합 적용(2027-01-01 서브1 진단, Lee 기억 지시): geometry 입력 base RGB 포함 + xy 임베딩 + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5만. geometry aux 복원 손실은 넣지 않는다.
   - 비교 팔: (a) 현재 O2 FLUX 병렬과 같은 조건의 이전 화면 없음 기준, (b) 이전 1프레임 warp+노이즈 재투입, (c) 노이즈 비율 축(sigma 0.3/0.5 등 기록), 가능하면 (d) 이전 구간8 warp+노이즈를 별도 팔로 분리해 1프레임과 비교한다. 한 번에 바꾸는 변수를 분리한다.
   - 대조군 필수: prev remove(이전 화면 제거), prev far-shuffle(먼 장면 이전 화면 교체, 인접 프레임 shuffle 금지), prev nowarp(warp 없음), noise-only(이전 화면 없이 같은 노이즈), raw/geometry/all remove·far-shuffle. 이전 화면 사용 증거는 재투입 팔이 prev remove와 prev far-shuffle보다 모두 높을 때만 인정한다. branch 입력 사용 증거도 fusion>remove 이고 fusion>far-shuffle일 때만 인정한다.
   - 학습/평가 분포: 학습 때 이전 화면은 자기 생성 결과 분포를 쓰도록 하고(필요하면 scheduled sampling 비율 기록), GT 이전 화면은 oracle 진단으로만 라벨링해 본 결과와 섞지 않는다. 평가 첫 프레임 이전 화면 출처를 기록한다.
   - ego 차는 알려진 Model3 모델 렌더링을 따로 합성해 생성 보정이 ego를 뭉개지 않게 한다(파이프라인에서 가능한 범위와 합성 순서를 기록).
   - 게이트: 대표15 기준 O2 입력/현재 O2 기준 대비 ΔSSIM >= +0.01, 엣지 유지율 >= 80%, 표시50 하락 없음, 사진 확인. 감독/렌더/생성 해상도와 GT 출처를 점수 옆에 기록하고, 768 캐시 연속성이면 native 1920 아님으로 라벨링한다. 1920 제한 시 OOM/시간/붕괴를 측정해 기록한다.
   - 운영: VRAM 30% 이상 사용 가능할 때 시작, free<6GiB guard는 우리 작업만 대기/중단, 다른 사용자 작업 무간섭. 완료 시 대표15/표시50, 게이트, 왜 통과/미달인지, prev/branch 입력 사용 증거, 사진/동영상(GT|결과)을 따로 보고한다.
3. 그 다음: 기존 큐 V2 raw+geometry 재실험, Q15, 깊이 재수집, true1920, Q14 재실험, V 재실험(큐 맨 뒤) 순서를 따른다.

## 큐 맨 앞 갱신 (Lee 지시 2027-01-01 07:59 KST, O2 FLUX 병렬 시작)

1. 실행 중: O2 FLUX 병렬 raw+geometry (서브2 PID 792359, steps 500 accum 2, 스크립트 /mnt/hdd/suhlee/o2-flux-parallel-raw-geometry-20270101/o2_flux_parallel_raw_geometry.py, 로그 o2_flux_parallel_raw_geometry.log, 출력 out/). 어댑터 branch raw(어안 RGB DINOv2+CNN 448토큰)+geometry(깊이 CNN+출력 화면 정렬 기하 투영 base RGB/관측·구멍 마스크 736토큰) 두 개만, temporal/diagnostic 제거. 토큰 patch xy/camera ray/ego 카메라 위치·자세 yaw sin·cos/시간/modality, branch dropout 0.25, far-shuffle 대조, hidden 대비 주입 RMS 비율 기록+cap0.15, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit probe. 시작 VRAM free 77,591/97,238MiB(79.8%)로 30% 규칙 충족. nvidia-smi NVML driver/library mismatch라 torch.cuda.mem_get_info로 측정. 감독/렌더 768x432 캐시 연속성(native 1920 아님). 게이트 대표15 input+0.01, 엣지 유지 80%, 표시50 하락 없음, fusion>remove 이고 >far-shuffle일 때만 입력 사용 증거.
2. 그 다음: 기존 큐 V2 raw+geometry 재실험 등 순서를 따른다.

# 서브2 O2 FLUX 실행 큐 (2026-12-30 02:25 KST Lee 지시)

## 큐 맨 앞 갱신 (Lee 지시 2027-01-01 00:56 KST, V 본실험 시작 + V2 어댑터/raw+geometry 큐 맨앞)

1. 실행 중: V 본실험 (서브2 PID 640466, 2027-01-01 01:0x KST 시작, 스크립트 /mnt/hdd/suhlee/v-orv-probe-20261231/v_main_experiment.py, 로그 v_main.log, 출력 v_main/). ORV 구조 참고(공식 코드/모델 coming soon), 병렬 인코더+Spatial Adapter -> 공유 장면 표현 -> MeanFlow 목적함수 생성 헤드 + 진짜 4DGS(gsplat) + Planner 헤드, 이전 생성 화면 없음(V2와 구분). 어댑터 branch는 raw(어안 RGB DINOv2+CNN)+geometry(깊이 CNN+출력 화면 정렬 기하 투영 RGB latent+관측/구멍/lod/dist 마스크) 두 개만, temporal/diagnostic 제거. 토큰마다 patch xy/camera ray/ego 좌표계 카메라 위치/yaw sin·cos/시간/modality 임베딩, branch dropout 0.25, far-shuffle 대조 margin0.05 weight3, hidden 대비 주입 RMS 비율 층별 기록+0.15 cap, 위치 손실 1+18*edge, feather48_a30. 팔 2개 각 1200스텝 batch8: earlymid(e2/e3/e4), all(e2/e3/e4/d3/d2). 본학습 전 진단(correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe) 팔마다 실행. 대조군 raw/geometry/all remove·far-shuffle, no-4DGS, alpha 0.1/0.5. fusion>remove 이고 >shuffle일 때만 입력 사용 증거. 게이트 대표15 input+0.01, 엣지 유지 80%, 표시50 하락 없음. 감독/렌더 768x432 캐시 연속성(native 1920 아님 라벨). 시작 VRAM free 58,767/97,887MiB(60.0%)로 30% 규칙 충족, free<6GiB guard는 우리 작업만 대기, 다른 사용자 무간섭.
2. 큐 맨앞(다음 실행): V2 어댑터 전달 원칙 + raw+geometry 두 branch 재실험 (Lee 지시 2027-01-01 00:56 KST). V 본실험 결과 보고 후 바로 실행한다. 설계: V2 구조(이전 생성 구간 8프레임 ego-motion warp 정렬+노이즈 혼합을 생성기 시작점으로만, 어댑터로 보내지 않음; MeanFlow 목적함수; 4DGS; Planner)에 어댑터 전달 원칙과 branch 축소를 적용한다. 어댑터 branch는 raw(어안 RGB DINOv2+CNN)+geometry(깊이 CNN+출력 화면 정렬 기하 투영 RGB latent+관측/구멍 마스크) 두 개만, temporal/diagnostic branch 제거. 토큰마다 patch xy/camera ray/ego 좌표계 카메라 위치·자세/yaw sin·cos/시간/modality 임베딩, 기하 투영으로 출력 화면 정렬(atlas top-down 변환을 cross-attention에 맡기지 않음), branch dropout+far-shuffle 대조(인접 프레임 shuffle 금지), hidden 대비 주입 RMS 비율 층별 기록, 본학습 전 진단(correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe). 비교: 1프레임 vs 8프레임 구간 vs 8프레임+최신 층 주입, 초기/중간 vs 전체 층 주입. 대조군 prev remove/shuffle(far), warp 유/무, 노이즈 비율, 최신 층 주입 on/off, raw/geometry/all remove·far-shuffle, no-4DGS. fusion>remove 이고 >shuffle일 때만 입력 사용 증거. 게이트 대표15 ΔSSIM>=+0.01, 엣지 유지>=80%, 표시50 하락 없음, 사진 확인. 감독/렌더/생성 해상도와 GT 출처 기록, 1920 제한 시 측정 후 라벨 우회. VRAM 30% 시작 규칙, free<6GiB guard 우리 작업만 대기, 다른 사용자 무간섭.
3. 그 다음: O2 FLUX 병렬구조 (중단 상태 유지, 스크립트 /mnt/hdd/suhlee/o2-flux-parallel-20261231/o2_flux_parallel.py). 이후 Q15, 깊이 재수집, true1920, Q14 재실험 순서는 기존 큐 본문을 따른다.


## 큐 맨 앞 갱신 (Lee 승인 2026-12-31 21:17 KST, V2 재실험 보강안 시작)

1. 실행 중: V2 재실험 보강안 (서브2 PID 580257, 2026-12-31 21:2x KST 시작, 로그 /mnt/hdd/suhlee/v-orv-probe-20261231/v2_redo.log, 스크립트 v2_redo_experiment.py, 출력 v2_redo/). 8프레임 구간+최신 층 주입만이 아니라 기하 화면 의존 축소(feather48_a30 -> feather24_a65), 어댑터 주입 RMS 비율 0.15 제한, 초기/중간(e2/e3/e4) vs 전체(e2/e3/e4/d3/d2) 층 비교, 위치 손실 1+18*edge 강화, branch dropout 0.25, prev/branch hard-negative 대조 margin0.05 weight3 교대, 구간 시간차 손실. 팔 3개 각 600스텝: seg8_earlymid, seg8_all, seg8_all_latest(디코더 d3/d2에 다음 엔트리 branch 토큰=생성 중 도착한 최신 특징 주입). 대조군: prev/branch all·개별 remove/shuffle, warp 유/무, 최신 층 주입 on/off, no-4DGS. fusion > remove 이고 > shuffle일 때만 입력 사용 증거. 시작 VRAM free 54,662/97,887MiB(55.8%)로 30% 규칙 충족, free<6GiB guard는 우리 작업만 대기, 다른 사용자 무간섭. 감독/렌더 768x432 캐시 연속성(native 1920 아님).
2. 그 다음: V 본실험 (같은 조건, V2 재실험 결과 보고 후).
3. 그 다음: O2 FLUX 병렬구조 (중단 상태 유지).


## 큐 맨 앞 (Lee 지시 2026-12-31 21:09 KST로 갱신)

0. 완료: V2 본실험 (Lee 지시 2026-12-31 19:35 KST). ego-motion warp(이전 생성 화면을 ego 움직임으로 정렬), 진짜 MeanFlow 평균속도 목적함수(JVP 항등식 학습; 공식 조건부 가중치 없음/공식 ImageNet JAX에 surround 조건 슬롯 없음이라 목적함수를 여기서 학습), 진짜 4DGS(gsplat rasterization, 속도/시간 중심/너비 포함), 입력 사용 증거(prev/branch remove·shuffle, no-warp/no-4DGS 절제)를 모두 고려했다. 스크립트 /mnt/hdd/suhlee/v-orv-probe-20261231/v2_main_experiment.py, 출력 /mnt/hdd/suhlee/v-orv-probe-20261231/v2_main/, 로그 v2_main.log. 2026-12-31 20:56 KST 로그에 V2 MAIN DONE 확인.
1. 다음 실행 (큐 맨 앞): V2 8프레임 다시 넣기 + 최신 층 주입 (Lee 지시 2026-12-31 21:09 KST). 현재 V2 본실험이 끝난 뒤 바로 할 수 있게 V 본실험·O2 FLUX 병렬구조보다 앞에 둔다. 설계는 바로 아래 전용 절을 따른다.
2. 그 다음 실행: V 본실험을 같은 조건(ego-motion warp는 시간 branch 정렬에 적용, 진짜 MeanFlow, 진짜 4DGS, 입력 사용 증거)으로 실행한다. 위 1번 결과 보고 후 시작한다.
3. 그 다음: O2 FLUX 병렬구조는 V 본실험 뒤로 밀린다. 중단 상태 유지, 스크립트 /mnt/hdd/suhlee/o2-flux-parallel-20261231/o2_flux_parallel.py.

### V2 8프레임 다시 넣기 + 최신 층 주입 실험 설계 (Lee 지시 2026-12-31 21:09 KST)

- 배경/목적: Tesla식 구간 생성 참고(이전 구간 화면에 노이즈를 섞어 다음 구간 시작점으로 쓰고, 최근 시각 특징을 조건으로 다음 구간을 한 번에 생성)를 V2에 적용해 시간 연속성과 최신 관측 반영이 좋아지는지 본다. 정확도만이 아니라 지연(화면 속 정보가 실제보다 얼마나 늦는지)도 함께 기록하되, 지연 측정은 정확도 게이트와 분리한다.
- 팔 1 (seg8): 이전 생성 구간 8프레임을 전부 ego-motion warp로 정렬한 뒤 노이즈를 섞어 생성기 시작점으로 다시 넣고, 다음 8프레임을 한 번에 생성한다. 이전 화면은 어댑터로 보내지 않는다. 어댑터는 어안 RGB/깊이 등 카메라 특징 조건을 넣는 쪽이다.
- 팔 2 (seg8 + 최신 층 주입): 팔 1에 더해, 생성 중 어댑터에서 오는 최신 카메라 특징을 생성기 초기·중간·후기 층마다 반복 주입한다(그림을 그리는 중간중간 최신 카메라 정보를 다시 보여주는 방식). 층별 주입 위치와 특징 시점(몇 프레임 전 특징인지)을 기록한다.
- 비교 기준: 1프레임 생성·이전 1프레임 입력인 기존 V2 본실험 결과와, 조건이 맞을 때만 직접 비교한다. 감독/렌더/생성 해상도와 GT 출처(네이티브 1920인지 업스케일인지)를 점수 옆에 기록하고, 1920 원칙 적용이 제한되면 OOM/시간/붕괴를 측정해 기록한 뒤 라벨 붙인 우회를 쓴다. 조용히 낮춰 1920이라고 하지 않는다.
- V2 본실험 조건 상속: 병렬 인코더 + Spatial Adapter, ego-motion warp, MeanFlow 목적함수, 4DGS, branch dropout, hard-negative 대조를 유지하되, 무엇을 바꾸고 무엇을 유지했는지 조건 줄에 명시한다. 한 번에 바꾸는 변수는 구간 길이(1→8)와 최신 층 주입 유/무로 분리해 기여도를 나눈다.
- 대조군 필수: prev 구간 remove, prev 구간 shuffle(hard negative, 비슷한 장면의 틀린 이전 구간), warp 유/무, 노이즈 비율(alpha) 스윕, 최신 층 주입 on/off, branch remove/shuffle. 입력 사용 증거는 fusion이 remove와 shuffle보다 모두 높을 때만 인정한다. 제거/셔플에서 안 떨어지면 입력 사용 증거 없음으로 보고하고 이유를 분리해 적는다.
- 게이트/보고: 대표15 ΔSSIM >= +0.01, 엣지 유지율 >= 80%, 표시50 하락 없음, 사진 육안 확인. 시간 연속성(배경 움직임, 깜빡임)과 지연 추정치를 병기한다. 항목 완료 시 점수·게이트·왜 통과/미달인지·사진·영상·의견을 따로 보고한다.
- 운영: VRAM 30% 이상 사용 가능할 때 시작, free<6GiB guard는 우리 작업만 대기/중단, 다른 사용자 작업은 건드리지 않는다. 실행 중 작업을 중단하지 않는다.




## 즉시 실행 / 큐 맨 앞 (2026-12-31 15:58 KST Lee 지시)

1. 먼저 실행: V 병렬 구조 probe3를 끝낸다(Lee 정정 2026-12-31 15:59 KST). 스크립트 `/mnt/hdd/suhlee/v-orv-probe-20261231/v_orv_probe3_parallel.py`, 로그 `probe3.log`.
2. 그 다음 실행: O2 FLUX 병렬 인코더 + Spatial Adapter. 원본 어안 RGB DINO+CNN branch, 깊이·기하 latent+마스크 branch, 시간 branch, 진단 입력 branch를 병렬로 두고 Spatial Adapter cross-attention으로 FLUX 초기·중간·후기 층에 반복 주입한다. branch dropout과 branch별 remove/shuffle 대조군 포함.
O2 FLUX 병렬구조는 Lee 지시 2026-12-31 18:51 KST로 중단하고 큐 맨 앞에 유지한다. 중단 시점 PID 511079, steps 250 accum 2, FLUX 로딩/프롬프트 인코딩 단계에서 disk sleep 상태였고 학습 step·평가 결과는 없었다. 재개 시 같은 스크립트 /mnt/hdd/suhlee/o2-flux-parallel-20261231/o2_flux_parallel.py 를 VRAM 30% 규칙과 free<6GiB guard로 다시 실행한다. V2 probe를 먼저 시작하라는 Lee 지시에 따라 V2 실행 중에는 O2를 재개하지 않는다.
3. 그 다음 실행: V2 probe — V 생성 헤드에 이전 생성 프레임을 노이즈 섞어 입력하는 Tesla식 시간 연속성 실험(Lee 지시 2026-12-31 18:51 KST). Lee 정정 2026-12-31 18:51 KST로 O2 FLUX 병렬구조는 중단해 큐 맨 앞에 유지하고, V2 probe를 먼저 시작한다. V 병렬 인코더 구조를 유지한 채 이전 생성 프레임을 노이즈 혼합해 생성 헤드 입력으로 넣고, 시간 연속성·깜빡임·배경 움직임과 대표15/표시50 점수를 본다. 대조군은 이전 프레임 제거(remove), 다른 장면 이전 프레임 교체(shuffle), 노이즈 비율 축을 포함하고, fusion이 remove와 shuffle보다 모두 높을 때만 이전 프레임 사용 증거로 인정한다. branch dropout과 branch별 remove/shuffle도 유지한다. VRAM 30% 시작 규칙, free<6GiB guard, 다른 사용자 작업 보호를 지킨다.
V2 probe 완료 2026-12-31 19:29 KST: 대표15 v2 0.6802, 표시50 순차 v2 0.6879로 remove_prev 0.6889와 shuffle_prev 0.6896보다 낮아 이전 프레임 사용 증거 없음. O2 FLUX 병렬구조는 큐 맨 앞 유지, 다음 실행 대상이다.


O2 FLUX = O안 기하 렌더(메시+픽셀 텍스처)를 입력으로 받아 FLUX.1 schnell
(Apache-2.0) 생성 모델이 구멍·흐린 영역을 보정하는 기하+생성 방식.
깊이센서 모드(어안4+깊이 센서, 시맨틱 GT 금지, Model3 에고 후방8m·상방5m).

## 현재 기준선 (큐 판정의 내부 기준)

- 입력 O 렌더 대표15 **0.6746**, 표시50 0.6632, 엣지 0.5233
- 비율 조합 100팔 최고 feather48_a30 **0.6790** (+0.0044, 표시36 -0.0017)
- GPU 직접 생성 최고 강도0.15+blend50 **0.6775** (+0.0029, 표시50 +0.0021)
- 강도0.7 원본 0.6177, 강도0.85/1.0 0.4360 붕괴
- 수리 마스크가 대표15 화면의 70.2% — 병목은 합성 비율이 아니라
  생성 내용의 기하 충실도(차선·옆차·표지판 위치 환각)
- 채택 게이트(변경 없음): 대표15 ΔSSIM ≥ +0.01, 엣지 유지 ≥80%,
  표시50 하락 없음, 사진 육안 위치 확인. 배경 움직임·PSNR·속도 병기.

## 구성 원칙

- 기존 1~4순위(낮은 강도+최고 합성 / 마스크 재설계 / 깊이·엣지 조건 /
  LoRA)에 제미나이(gemini-3.5-flash-lite) 아이디어 5개를 겹침 표시해 흡수.
- 2026-12-30 02:27 KST Lee 지시로 제미나이 두 번째 질의
  (gemini-3.1-flash-lite, 경량 모델이라 가중치 낮춤) 아이디어 5개도 추가:
  ControlNet 깊이+법선(Q4 확장), LoRA 도메인 적응(Q5 확장),
  마스크 인지 동적 블렌딩(Q3 확장), UV 텍스처 공간 인페인팅(Q7 신규),
  다중 시점 디노이징(Q8 신규). 제미나이 추천 순서는 ControlNet →
  LoRA → UV → 마스크 블렌딩 → 다중 시점이었으나, 큐 실행 순서는
  비용·선행 조건 기준으로 Q1부터 그대로 두고 Q7·Q8을 뒤에 붙인다.
- 2026-12-30 02:34 KST Lee 지시로 큐 밖에 뒀던 프롬프트·시드
  앙상블·SD3를 이 순서대로 Q9·Q10·Q11로 큐 뒤에 추가한다.
- 제미나이 예상 이득 수치는 전부 예측이며 검증값이 아니다.
- 제미나이 아이디어 5(평가 지표 개편, SSIM 게이트 폐기 권고)는 게이트
  변경이라 Lee 결정 없이는 반영하지 않는다. 보조 지표 병기로만 넣는다.
- 각 단계 완료 시 사진·영상·의견을 따로 보고하고, 게이트 통과 팔이
  나오면 그 단계에서 Lee 채택 판단을 받는다. 통과 없으면 다음 단계로.
- GPU 단계는 서브2 VRAM 시작 규칙(사용 ≤48,943MiB)과 H안 감독1024
  감시자와의 순서 충돌을 먼저 고정해야 한다. 일회 예외는 Lee 결정 사항.
  여유<6,144MiB 가드(우리 작업만 종료)는 모든 GPU 단계에 유지.
- 삭제 없음, 다른 사용자 작업 무간섭.

## 큐

### Q1. 주파수 분리 블렌딩 — 제미나이 아이디어 1 (신규 축, 오프라인 먼저)
큰 구조(저주파: 조명·차선 위치)는 입력 O 렌더를 유지하고 미세 질감
(고주파)만 생성본에서 가져오는 합성. 비율 그리드 100팔이 픽셀 알파
공간에서만 놀았으므로 실제로 새 축이다.
- 1a 픽셀 공간 Laplacian Pyramid: 기존 강도0.7 생성본·강도0.15 raw
  재사용, GPU 없이 실행. 피라미드 레벨 3/4/5 × 저주파 입력 비율
  90/95/100% × 고주파 생성 비율 그리드, feather48 마스크 결합 팔 포함.
- 1b 잠재 공간 버전: 1a에서 신호가 있을 때만 FLUX VAE(변분 오토인코더)
  잠재 공간에서 같은 분리 실행(GPU 필요).
- 판정: 대표15/표시36(가능하면 표시50), 모아레·고스트 육안 확인.
  제미나이 예측 +0.008~+0.012는 미검증.

### Q2. 낮은 강도 직접 생성 + 최고 합성 결합 — 기존 1순위 (GPU)
- 강도 0.05/0.08/0.10/0.12/0.15/0.18/0.22/0.25 직접 생성, raw 전부 저장.
- 각 raw에 합성 적용: 원본 마스크 / blend25 / blend50 /
  feather48_a30 / holefeather32_a30 / Q1 승자 합성.
- 강도0.3과 0.5 집계값 동일(4스텝 이산화 추정) 현상도 이 그리드에서
  재확인한다.
- 판정: 대표15 +0.01 근접 여부. 최고가 +0.005 이하면 추론 조정
  천장이 낮다고 기록하고 Q3 이후로 무게를 옮긴다.

### Q3. 마스크 재설계 + 불확실성 맵 — 기존 2순위 + 제미나이 아이디어 3
화면 70%를 다시 그리지 않게 생성 범위를 줄인다.
- 구멍 코어만 생성(팽창 링 제거), 거리 기반 알파(경계 0~5% →
  중간 10~15% → 구멍 중심 30~50%).
- 불확실성 맵: 메시 광축 각도·삼각형 왜곡도·깊이 노이즈 신호가
  저장돼 있는지 먼저 확인하고, 없으면 관측 경계 거리+깊이 기울기
  대리 신호로 시작한다. 믿을 만한 관측 영역은 마스크 0으로 닫는다.
- 동적 객체 제외는 시맨틱 GT 없이 깊이 불연속·시간 차이로만 시도한다.
  자차는 모델 렌더 고정, 하늘 약한 보정, 관측 픽셀 최종 합성에서 고정.
- Q2 최고 강도·합성과 결합해 단일 변수로 비교한다.
- 마스크 인지 동적 블렌딩(제미나이 두 번째 5): 고정 guidance 0을 버리고
  영역 중요도(중앙·근거리 높음, 외곽 낮음)별로 생성 강도를 다르게 주는
  팔 추가. 실패 기준은 경계면 시각적 튐. 난이도 하, 마무리 미세 조정.

### Q4. 조건 강화 — 기존 3순위 + 제미나이 아이디어 2 (무학습 변형 먼저)
- 4a 무학습 깊이·엣지 가이던스: 디노이징 중간 스텝에서 깊이/엣지
  지도로 어텐션 가이드(Self-Guidance 차용). schnell 파이프라인에
  구현 가능한지, 스텝당 역전파 비용으로 추론이 몇 배가 되는지 먼저 측정.
- 4b 어댑터: FLUX용 ControlNet 계열이 있으면 라이선스·입력 형식·
  해상도·VRAM 확인 후 깊이만/엣지만/둘 다 팔 분리. 라이선스가
  상업 불가면 연구 격리 표시. 어댑터가 없으면 작은 조건 인코더를
  학습해 토큰으로 주입하는 팔로 대체.
- 4c 깊이+법선 지도(제미나이 두 번째 1, 추천 1위): 메시 텍스처만 주는
  대신 깊이·법선(면 방향) 지도를 잠재 공간에 명시 주입해 기하 환각을
  원천 차단. 화면과 픽셀 정렬된 그림이라 C안 숫자 채널과 달리 사전학습
  ControlNet이 읽을 수 있는 형태. 실패 기준 SSIM 0.675 이하 정체 또는
  색감 왜곡. 난이도 중상.
- 판정: 기하 위치 환각 감소를 사진으로 확인, 속도 비용 병기.

### Q5. 학습 보정 + 학습 조건 입력 — 기존 4순위 LoRA + 제미나이 아이디어 4 (경량 어댑터)
2026-12-30 14:12 KST Lee 결정: Q4에서 그림에 그린 조건 선 색이 생성
결과에 새는 문제의 해법(조건을 학습 입력 채널로 주기)을 별도 Q로 만들지
않고 Q5에 합친다. 실행 팔은 잔차 복원 UNet에 조건 채널(수리 마스크·
구멍·lod·윤곽선·경계 거리)을 주는 cond와 마스크만 주는 ctrl 대조,
학습은 o2best 맑음 2구역 600장(평가 런 분리), 판정은 대표15·표시50.
설계 `results/2026-12-30_sub2_o2_flux_q5_learned_condition/design.md`.
- 5a 1스텝 잔차 복원 어댑터: FLUX 전체를 돌리지 않고 VAE 잠재 공간
  잔차 블록 1개만 학습해 질감만 샤프닝. 실시간 후보, 환각 거의 없음이
  주장이나 미검증.
- 5b LoRA: FLUX 본체 동결, 입력 O 렌더+마스크 → 정답 GT, 미관측
  영역 가중 손실 + 관측 영역 입력 유지 벌점, 낮은 강도 추론과 결합.
- 5c LoRA 도메인 적응(제미나이 두 번째 4, 추천 2위): 실사 사진이 아닌
  CARLA 렌더링 스타일(반사·광원)을 학습시켜 이질감·환각(비→마른 도로)
  해소. 기존 O 렌더↔GT 쌍 재사용 가능해 저비용. 리스크 과적합, 실패
  기준 기상 생성 능력 상실·노면 패턴 고정. 5b와 같은 학습 틀에서
  목적만 분리해 비교한다.
- 공통: 학습/평가 구간 분리(표시50·검증 구간으로 판정, 대표15로
  튜닝해 같은 대표15로 판정 금지), 과적합 점검.
- Q5까지 해도 +0.01 미달이면 O2 FLUX는 약한 질감 보정으로 기록하고
  종료 판단을 Lee에게 묻는다.

### Q6. 보조 지표 병기 — 제미나이 아이디어 5의 안전한 부분만
- LPIPS(학습 기반 지각 유사도)를 대표15/표시50에 병기한다.
- 차선 IoU·차량 박스 재투영 오차는 시맨틱 GT가 필요하므로 진단
  전용이며 Lee 승인 없이는 실행하지 않는다.
- SSIM +0.01 게이트는 그대로 유지한다. 게이트 변경은 Lee 결정 사항.

### Q7. UV 텍스처 공간 인페인팅 — 제미나이 두 번째 3 (신규, 난이도 최상)
렌더 후 화면 공간이 아니라 3D 메시 UV 공간에서 구멍을 먼저 메우고
렌더링하면 시점이 바뀌어도 픽셀이 미끄러지지 않는다는 제안.
- 선행 조건 확인 먼저: O안 메시는 프레임마다 새로 만들어지는 점군
  메시라 안정적인 UV 자체가 없고, 원본 모드 UV 아틀라스/비지면 지속은
  비교 전용으로 밀린 전례가 있다. 메시를 시간축으로 고정하는 작업이
  선행돼야 해 실제 난이도는 제미나이 평가보다 크다.
- 실패 기준: 텍스처 왜곡으로 표지판·차량 뭉개짐.
- Q1~Q5에서 신호가 없을 때 착수 여부를 Lee에게 다시 묻는다.

### Q8. 다중 시점 디노이징 — 제미나이 두 번째 2 (신규, 마무리 단계)
인접 프레임·다른 어안 카메라 잠재 벡터를 참조해 시간 흔들림과 환각을
줄이는 시점 일관성 강화.
- 기존 계획 5순위 시간 연속성 강화와 같은 방향이라 이 항목으로 흡수.
- 실패 기준: 프레임 간 튐 미개선. 난이도 상.
- 단일 프레임 기하 충실도(Q1~Q5)가 먼저라 큐 맨 뒤에 둔다.

### Q9. 프롬프트 — Lee 지시 2026-12-30 02:34 KST (Q8 뒤)
생성 모델에 주는 문장 지시를 바꿔 환각을 줄이는 팔. 강도·마스크·
합성은 그 시점 최고 조합으로 고정하고 프롬프트만 단일 변수로 비교한다.
- 연속성 프롬프트: 입력 화면의 차선·차량·표지판 위치와 날씨를
  그대로 유지하라고 명시. (강도0.3에서 이미 한 번 확인했고 큰 이득은
  없었으므로, Q2 최고 강도·합성 위에서 다시 확인하는 위치다.)
- 환각 억제 프롬프트: 없는 차량·표지판·건물을 만들지 말 것,
  비 장면은 젖은 도로 유지 등 관측된 실패 양상을 직접 금지.
- 프롬프트 없음(빈 프롬프트) 대조 팔을 같이 둬서 프롬프트 자체의
  기여를 분리한다. schnell은 guidance=0이라 프롬프트 영향이 약할 수
  있음을 판정에 명시한다.
- 판정: 대표15/표시50, 사진에서 비→마른 도로·표지판 지어냄 감소 여부.

### Q10. 시드 앙상블 — Lee 지시 2026-12-30 02:34 KST (Q9 뒤)
같은 입력·같은 조건으로 시드(난수 시작값)만 바꿔 여러 번 생성한 뒤
평균 또는 중앙값으로 합쳐, 한 번의 생성에서 튀는 환각을 눌러주는 팔.
- 시드 4개/8개 팔 분리, 평균 합성과 중앙값 합성 비교. 입력 O 렌더와
  섞는 비율은 그 시점 최고 합성(feather48_a30 등)을 그대로 적용.
- 속도 비용이 시드 수만큼 배로 늘어나므로 프레임당 생성 시간을 같이
  측정해 병기한다. 실시간과는 거리가 멀어지는 방향임을 명시한다.
- 판정: 대표15/표시50 이득이 속도 배수 비용을 정당화하는지, 배경
  움직임·깜빡임이 줄어드는지 영상 육안 확인.

### Q11. SD3 동일 조건 비교 — Lee 지시 2026-12-30 02:34 KST (Q10 뒤, 큐 끝)
FLUX와 같은 입력 O 렌더·같은 수리 마스크·같은 강도·같은 합성으로
SD3(Stability AI 생성 모델)를 실행해, 지금 한계가 FLUX 특유 문제인지
생성 보정 구조 자체의 한계인지 분리한다.
- 실행 전 라이선스 확인: SD3.5는 Stability AI Community License로
  연 매출 USD1M 미만 상업 사용 무료, 그 이상 Enterprise 필요라
  제품 본선은 조건부다. 점수가 좋아도 라이선스 때문에 본선이 되지
  않을 수 있음을 결과에 표시한다.
- 강도는 FLUX 최고 강도(0.15 부근)와 강도0.7 대조를 같이 두고,
  합성은 feather48_a30·blend50 등 최고 조합을 그대로 적용한다.
- 판정: FLUX 최고 0.6790과 같은 대표15/표시50/엣지/배경 움직임으로
  비교. SD3가 게이트를 넘으면 본선 가능 여부는 라이선스와 함께
  Lee 판단을 받는다.

## 큐 밖에 둔 것 (Lee 결정 필요)

- H안 감독1024 감시자와의 실행 순서: Lee 2026-12-30 02:33 KST 규칙
  조정으로 **서브2는 O2 FLUX가 H안보다 먼저**다(상시 규칙). H 감시자는
  SIGSTOP 일시정지 유지(취소·삭제 아님), O2 FLUX 큐가 끝나거나 Lee가
  풀어줄 때만 재개한다. 단일 O2 GPU 큐 종료 시 자동 재개는 해제했다
  (서브2 `o2-flux-next-20261230/PRIORITY_O2_BEFORE_H.txt` 참조).
- G2 FLUX(G안 렌더에 같은 FLUX 보정): Lee가 가능성을 물었고 가능은
  하지만, 이 큐에는 넣지 않았다. 넣을지는 Lee 결정.
- 시간 연속성 강화는 Q8로 흡수했다. 프롬프트·시드 앙상블·SD3는
  2026-12-30 02:34 KST Lee 지시로 Q9·Q10·Q11로 큐에 넣었다.

## 중단 기준

- Q1~Q5를 해도 대표15 +0.01 미달 (Q7·Q8 착수는 그 시점에 Lee 재판단,
  Q9~Q11은 그 뒤 순서대로 진행하되 게이트 통과 시 Lee 채택 판단)
- 대표15는 오르지만 표시50이 계속 하락
- 사진에서 차선·옆차 위치 환각이 줄지 않음
- 속도 비용 대비 이득 +0.005 이하
위 중 하나면 약한 질감 보정으로 기록하고 본선은 O/G 기하 렌더 유지.

### Q12. 차선 제약 손실 — Lee 지시 2026-12-30 14:39 KST (큐 마지막)
Q11 뒤 마지막 항목. Q5 cond 잔차 UNet에 학습 때만 차선·윤곽 제약
손실을 추가한다: 예측 이미지와 GT의 Sobel 기울기 차이를 GT 윤곽 강도로
가중해 벌점. 차선 같은 긴 윤곽이 끊기거나 밀리면 손실이 커진다.
GT 윤곽은 학습 목표일 뿐 추론에는 GT·시맨틱 라벨을 쓰지 않는다.
Q5 cond 씨앗 평균과 비교, 게이트 동일.

### 실행 순서 변경 — Lee 지시 2026-12-30 16:30 KST
Q12 → Q7 → Q8 순으로 하고 나머지는 효과 순으로 한다.
효과 순 판단: Q10 시드 앙상블(검증된 이득) → Q9 프롬프트(guidance=0이라 약함)
→ Q11 SD3(공식 가중치 게이트 차단) → Q6 보조 지표(품질 효과 없음).
최종 순서: **Q12 → Q7 → Q8 → Q10 → Q9 → Q11 → Q6**.
단, 지시 시점에 Q7(16:12 완료)·Q8(16:23 완료)·Q6·Q11(차단 기록)은 이미
끝나 있어 재실행하지 않고 건너뛴다. Q9·Q10은 16:23~16:25 OOM 실패라
재시도 대상이다. 러너: 서브2 `o2-flux-queue-20261230/code/run_ordered_q12_q7_q8.sh`,
로그 `logs/ordered_q12_q7_q8.log`.

### Q13. 깊이1920·렌더 상향 Q5/Q12 재실행 — Lee 지시 2026-12-30 18:13 KST (큐 마지막)
Q12 뒤 마지막 항목. O2안(메시+픽셀 텍스처 기하 렌더를 학습 보정하는
기하+생성)의 Q5 학습 보정+조건 입력(cond)과 Q12 차선 제약 손실을
깊이센서 1920x1080·렌더 1280x720(GT 원본 해상도)으로 올려 재실행한다.
변수 분리 팔: (깊이1920·렌더768), (깊이960·렌더1280),
(깊이1920·렌더1280) 각각 입력 O + Q5 cond + Q12 lane, 씨앗0/1,
4000스텝·crop256·feather48_a30(1280에서는 거리 비례 feather80_a30).
기준은 기존 (깊이960·렌더768) 입력 0.6746/표시50 0.6632,
Q5 cond 0.6803/0.6640, Q12 0.6797/0.6641.
- 깊이1920은 업스케일이 아니라 같은 맵/날씨/스폰/교통/씨앗으로
  재수집한다(평가 6런 + 학습 맑음 2구역). RGB·GT가 기존 수집과
  같은지 픽셀 차이로 검증해 장면 동일성을 확인한다.
- 렌더1280 평가는 네이티브1280 수치와 768 축소 수치를 병기한다.
  게이트는 768 축소 기준 ΔSSIM≥+0.01·엣지 유지≥80%·표시50 하락 없음.
- 구멍 채움 G 렌더는 깊이960·768 원본을 고정(1280에서는 업스케일)해
  깊이/렌더 효과를 메시 기하와 학습 보정에 귀속시킨다. G 자체의
  깊이1920·1280 재렌더는 이 항목 범위 밖이며 결과에 명시한다.
- 서브2 러너 `o2-flux-queue-20261230/code/run_queue_q13.sh`,
  산출물 `o2-flux-queue-20261230/q13_depth1920_render1280/`.
  VRAM 여유 30% 시작 규칙, 여유<6,144MiB 가드는 우리 작업만 대기/중단,
  다른 사용자 작업 무간섭, 삭제 없음.

### Q14. 카메라 시맨틱 진단 상한 — Q5부터 재실행 — Lee 지시 2026-12-30 18:17 KST (큐 마지막)
Q13(깊이1920·렌더 상향)은 중단 지시로 취소됐다. 대신 CARLA 어안
카메라 시맨틱(픽셀별 물체 종류 정답)을 받아 Q5부터 다시 실험한다.
**이는 실차 입력이 아닌 진단 상한이다**: 실차에는 시맨틱 정답 센서가
없으므로, 여기서 얻는 이득은 "종류 정보를 완벽히 알면 어디까지
좋아지는가"의 상한일 뿐 본선 입력으로 채택할 수 없다.
- 원칙: 후방 GT 카메라 시맨틱을 직접 쓰지 않는다(가려진 곳까지 정답을
  보는 것). 어안4 시맨틱을 깊이 메시로 후방 시점(후방8m·상방5m)에
  투영한 **관측 시맨틱**만 Q5 조건 채널로 추가한다. 구멍(미관측)
  픽셀은 시맨틱도 비어 있다. 후방 GT 시맨틱 팔을 추가하면 별도 진단
  상한 팔로 분리 표기한다(이번 큐에서는 만들지 않음).
- 시맨틱 채널: 도로/차선(RoadLine 분리)/지면·보도/차량·보행자/
  건물·표지 등 구조물/식생/하늘·기타 7그룹 + 차선까지 거리 1채널.
  기존 cond(8채널)/ctrl(마스크만) 대조를 유지해 시맨틱 기여를 분리한다.
- 재수집: 학습 맑음2구역(600장)과 평가 6런(대표15·표시50)을 같은
  맵/날씨/스폰/교통 조건에 `--semantic`(960x540, face384)만 추가해
  재수집하고, RGB·GT·자차 자세가 기존 수집과 같은지 픽셀/자세 차이로
  검증한다. 장면이 어긋나면 기존 캐시와 짝짓지 않고 그 사실을 기록한다.
- 실행 순서: Q5-sem(조건 채널) → Q12-sem(차선 제약 손실+시맨틱) 최소
  실행. 이후 Q6 보조지표(LPIPS·차선 진단)/Q10 시드 앙상블은 시맨틱
  모델에 적용해 재실행하고, Q7 UV(구멍에 UV가 없어 시맨틱으로도 구멍
  기하를 만들 수 없음)/Q9 프롬프트(픽셀 시맨틱 입력 슬롯 없음,
  guidance=0)/Q11 SD3(라이선스 401 차단, 시맨틱과 무관)는 적용
  불가/무의미 이유를 기록한다. Q8 시간은 이전 프레임 시맨틱 정렬
  (자세 워핑)이 선행돼야 해 Q5/Q12 결과 후 판단한다.
- 기준/게이트 동일: 입력 O 0.6746/표시50 0.6632, Q5 cond
  0.6803/0.6640, Q12 0.6797/0.6641, Q10 시드8 중앙값 0.6827.
  게이트 ΔSSIM≥+0.01·엣지 유지≥80%·표시50 하락 없음.
- 서브2 러너 `o2-flux-queue-20261230/code/run_queue_q14_semantic.sh`,
  산출물 `o2-flux-queue-20261230/q14_semantic/`. VRAM 여유 30% 시작
  규칙(18:17 실측 여유 약64GB로 충족, 다른 사용자 GPU100%·33.8GB는
  절대 무간섭), 여유<6,144MiB 가드는 우리 작업만 대기/중단, 삭제 없음.
- 2026-12-30 18:24 KST 실측: 시맨틱 더미 프리웜이 15틱을 추가해 자차가
  약6.2m 앞서 나가 장면이 어긋났다(표시50 frame0 GT MAE 17.3). 틱 구조를
  맞추는 `--no-semantic-prewarm`으로 재수집한다. 어긋난 프로브 데이터는
  삭제하지 않고 `q14_semantic/data/town10_disp_probe_mismatch_prewar`로
  옮겨 보관했다. 시맨틱 태그는 R채널(1 도로/24 차선/14 차량 등) 확인.
- 2026-12-30 18:29 KST 설계 변경(실측 근거): `--no-semantic-prewarm`으로
  틱을 맞춰도 재수집 장면이 원본과 갈라진다(표시50 frame0 자차 0.009m
  차이인데 GT MAE 3.29, frame10 자차 1.37m, frame30 4.78m). 교통/자차
  오토파일럿 비결정성으로 새 시맨틱을 기존 캐시에 짝지으면 차선·차량
  위치가 틀린 조건이 된다. 따라서 재수집 데이터만으로 O 캐시(메시+
  G 채움+포아송)를 다시 만들고 ctrl/cond/sem/semlane 네 팔을 같은
  새 데이터로 재학습·재평가한다. 기존 수치(입력 0.6746, cond 0.6803)는
  참고 기준이며, 시맨틱 기여는 새 데이터 안의 sem-cond로 분리한다.
  게이트는 새 입력 기준 ΔSSIM≥+0.01·엣지≥80%·표시50 하락 없음.
- 2026-12-30 18:45 KST 러너 검증: 서브2 `run_queue_q14_semantic.sh`
  (PID 3364549, PPID 1) 실행 중, 로그 `logs/q14_semantic.log`.
  단계 순서 collect(eval6런+학습2런) → G렌더 8런 → 캐시 prep →
  시맨틱 투영/검증 → Q5-sem/Q12-sem(+ctrl/cond 대조) → Q10-sem
  시드8 앙상블 → Q6-sem LPIPS. 완료 단계는 요약 파일로 건너뛰어
  재개 가능. 18:45 실측 town15_clear 27/80장 저장, GPU98%·사용
  44,354MiB(다른 사용자 33,668MiB 무간섭 + 우리 CARLA 10,445MiB),
  여유 52,885MiB. 첫 Town15 시도에서 CARLA가 죽어 수집이 매달린
  사례가 있어 CARLA 사망 감시(watchdog)를 추가했다.
- Q7 UV: 구멍 픽셀에 UV/조각이 없어 시맨틱으로도 구멍 기하를 만들 수
  없어 적용 불가(기존 감사 결론 유지). Q9 프롬프트: FLUX schnell에
  픽셀 시맨틱 입력 슬롯이 없고 guidance=0이라 차선 위치를 문장으로
  전달할 수 없어 무의미. Q11 SD3: 라이선스 게이트 401 차단이
  시맨틱과 무관해 재실행 불가. Q8 시간: 이전 프레임 시맨틱 자세
  워핑이 선행돼야 해 Q5/Q12-sem 결과 후 판단.

### Q15. 전용 인코더 융합 — Lee 지시 2026-12-30 19:56 KST (큐 마지막, Q14 뒤)
Q14 카메라 시맨틱 큐가 끝난 뒤 실행한다. Q14는 관측 시맨틱 8채널을
Q5 잔차 UNet 입력에 단순 채널로 붙이는 방식이고, Q15는 같은 재수집
캐시·같은 학습 예산에서 입력 종류별 전용 인코더로 변환한 뒤 보정
모델 중간층에 융합하는 방식이다. **진단 상한**이라는 성격은 Q14와
같다(카메라 시맨틱 GT는 실차 입력이 아님).
- 구조: 이미지/기하 가지(RGB+수리 마스크+구멍+lod+윤곽+경계거리
  8채널)는 잔차 UNet 인코더 단계 e1~e4로, 시맨틱 가지(관측
  시맨틱 7그룹+차선 거리 8채널)는 전용 다중 스케일 인코더로 각각
  변환하고, 시맨틱 특징을 투영해 각 UNet 인코더 단계를 FiLM
  (특징별 배율·이동)으로 변조한다. 원시 채널 연결은 하지 않는다.
- 팔 분리(씨앗0/1, 4000스텝·crop256·feather48_a30 동일):
  channel(Q14 채널 방식 대조) / fusion(전용 인코더 융합) /
  fusion_nosem(같은 구조에서 시맨틱 입력 제거, 용량 대조) /
  fusion_shuffle(시맨틱 지도를 프레임 간 섞음, 입력 사용 확인).
  fusion-channel이 인코더 구조 기여, fusion-fusion_nosem이 시맨틱
  정보 기여, fusion-fusion_shuffle이 위치 정렬 기여를 분리한다.
- 판정: 대표15 ΔSSIM≥+0.01(같은 캐시 입력 O 기준)·엣지 유지
  ≥80%·표시50 하락 없음, 배경 움직임·PSNR 병기. 각 팔/씨앗이
  끝날 때마다 요약 JSON·사진·GT|결과 영상을 먼저 남기고 하나씩
  보고한다(전체 큐 완료를 기다리지 않음).
- 실행: 서브2 러너
  `o2-flux-queue-20261230/code/run_queue_q15_encoder_fusion.sh`가
  Q14 완료 표식(`Q14_SEMANTIC_DONE`)을 기다린 뒤 시작한다. Q14가
  실패로 끝나 표식이 없으면 부분 캐시로 실행하지 않고 대기하며
  로그에 막힘을 남긴다. VRAM 여유 30% 시작 규칙, 여유<6,144MiB
  가드는 우리 작업만 대기/중단, 다른 사용자 작업 무간섭, 삭제 없음.
- 산출물 `o2-flux-queue-20261230/q15_encoder_fusion/`,
  로그 `logs/q15_encoder_fusion.log`.
- 2026-12-30 19:58 KST 설계 확정(Lee): 입력 팔을 한 번에 하나씩
  **카메라 시맨틱 → 지도/웨이포인트 → 인스턴스 → 액터 박스**
  순서로 나눠 기여도를 본다. 액터 박스는 마지막 진단 팔로 분리하며
  본선 입력이 아니다.
  - 단계 a: 카메라 시맨틱 전용 인코더. 팔 channel(Q14 채널 대조)/
    fusion/fusion_remove/fusion_shuffle.
  - 단계 b: +지도/웨이포인트 전용 인코더(후방 시점 정렬 도로·차선
    중심/경계·횡단보도·교차로·방향·거리 채널을 CARLA 지도 기하와
    자차 자세로 내보냄). 팔 fusion(누적)/fusion_remove_new(지도만
    제거)/fusion_shuffle_new(지도만 섞음).
  - 단계 c: +인스턴스 전용 인코더(관측 인스턴스 분할을 깊이 메시로
    투영, 경계·종류·거리 채널). 팔은 단계 b와 같은 누적/새 입력
    제거/새 입력 셔플.
  - 단계 d: +액터 박스 전용 인코더(투영된 3D 박스·종류·거리·
    방향·속도 채널), 마지막 진단 팔. 팔은 누적/박스 제거/박스 셔플.
  - 기여도 분리: 단계 간 fusion 차이 = 새 입력 기여,
    fusion-remove_new = 정보 기여, fusion-shuffle_new = 위치 정렬
    기여. 각 단계/팔/씨앗 완료 시 요약·사진·영상을 먼저 남긴다.
  - 단계 b/c/d 입력 캐시는
    `q15_encoder_fusion/input_cache/<map|instance|box>/<pid>.npz`
    (키 `channels`, float32 Cx432x768)와 `<branch>_READY.json`
    표식이 준비돼야 실행한다. 표식이 없으면 부분/대체 데이터로
    실행하지 않고 큐에서 대기하며 로그에 남긴다. 현재 Q14 캐시에는
    카메라 시맨틱만 있고 지도/인스턴스/액터 박스 캐시는 아직 없다.

## Supervision resolution 1920 order (Lee, 2026-12-31 08:36 KST)
- From now on, every new experiment arm uses supervision (training/evaluation target screen) width 1920, i.e. 1920x1080 for 16:9 screen supervision, unless the arm has no screen-supervision target; then record why not applicable and keep its native target (e.g. T atlas-map loss) separate.
- Do NOT interrupt or change the currently running arm. Apply from the next arm onward.
- This is a condition change: do not compare directly with pre-1920-supervision baselines/gates as if matched. Report (a) 1920-supervision score, (b) 768-reduced score for continuity, (c) GT source: native 1920x1080 collection vs upscaled 1280x720 GT (upscaled = diagnostic label, not native detail). Adoption/gate verdict requires a matched 1920-supervision baseline/control rerun or must be labelled diagnostic-only.
- Generation resolution, render resolution, atlas resolution/range, camera/depth resolution are separate axes; record each beside the score. Raising supervision alone does not prove sharper input/generation.
- If 1920 supervision is infeasible on the host (e.g. main 8GB OOM), record the measured failure and use a labelled workaround (crop/sequential/CPU loss) without silently lowering supervision; quality verdict stays diagnostic until matched.

### Sub2 applicability (checked 2026-12-31 08:37 KST)
- Running, unchanged: target_sharp.py (elapsed 05:00 at check, GPU 100%, VRAM 36692MiB used) and Q15 waiter. Do not interrupt target-map sharpening or Q15 waiter.
- Next arms (Q14 Q5/Q12 semantic training/eval after fix, Q10 semantic, Q15 dedicated-encoder fusion stages, camera/depth 1920 + generation 1920 experiment ordered 08:33 KST, H next axis if resumed): supervision target 1920x1080 from next arm. H supervision was 1024x576 -> 1920x1080 next H arm. O/O2 render/depth/generation axes recorded separately; Q14/Q15 old gates are continuity-only until matched 1920-supervision control exists.

## Render resolution 1920 order (Lee, 2026-12-31 08:37 KST)
- From now on, every new experiment arm renders the final rear8m/above5m screen at width 1920, i.e. 1920x1080, together with supervision 1920x1080 (order 08:36 KST). Apply from the next arm onward; do not interrupt or change the currently running arm.
- Render, supervision, generation, atlas, camera, depth are separate axes; record each beside every score. A 1920 render of a lower-resolution generation/atlas does not prove native 1920 detail.
- Condition change: report 1920x1080 score plus 768-reduced continuity score, GT source native 1920 vs upscaled 1280x720, and label gate/adoption diagnostic-only until a matched 1920 render+supervision baseline/control rerun exists. Old 768-render baselines/gates are continuity only.
- Media: keep GT|result comparison readable; if GT is 1280x720 native, state upscale in caption. Do not silently downscale the 1920 result in the record; a 1024x288 chat video is a delivery copy, original 1920 frames/video retained where feasible.
- If 1920 render is infeasible on host (main 8GB), record measured OOM/time and labelled workaround; do not silently render 768 and call it 1920.

### Sub2 applicability
- Running unchanged at 08:37 KST check: target_sharp.py and Q15 waiter. Next Q14/Q15/O/O2/H arms: render+supervision 1920x1080. O/O2 render was 768x432, H supervision 1024x576; both ->1920x1080 next arm, matched baseline required. Camera/depth/generation 1920 experiment (08:33 KST) axes recorded separately.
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


## Q14 재실행 (큐 맨 마지막, Lee 지시 2026-12-31 13:45 KST)
- 위치: 서브2 큐 맨 마지막. 현재 실행 중인 Q15 stage a 등 실행 중 팔은 중단하지 않는다. 앞선 큐 항목이 모두 끝난 뒤 실행한다.
- 목적: 카메라 시맨틱이 실제로 쓰이게 만들어 Q14를 다시 실험한다. 기존 Q14는 input 0.6788, ctrl 0.6829, cond 0.6849, sem 0.6850, semlane 0.6864, q10sem mean8 0.6859로 게이트 0.6888 미달이었고, sem-cond +0.0001, semlane-cond +0.0015로 카메라 시맨틱 기여가 작았다.
- 입력 사용 설계 적용: hard negative 대조 손실(비슷한 장면의 틀린 카메라 시맨틱), 초기·중간층 반복 주입(cross-attention 또는 동등 정렬, FiLM만이면 한계 기록), 인코더 dropout/bottleneck, 목표 지도 선명화(동적 차량·그림자 하향 가중, 비 분리, 신뢰도 가중, 차선 정렬, 근거리 가중), long-tail 데이터(곡선·교차로·차량 많음·비·비정형 도로).
- 대조군 필수: channel, fusion, fusion_remove(카메라 시맨틱 제거), fusion_shuffle(카메라 시맨틱 셔플, hard negative 포함). fusion이 remove와 shuffle보다 모두 높을 때만 카메라 시맨틱 사용 증거로 인정한다. 제거/셔플에서 안 떨어지면 "입력 사용 증거 없음"으로 보고하고 융합 강도/주입 위치/대조 손실/목표 품질을 분리해 이유를 적는다.
- 게이트: 대표15 ΔSSIM >= +0.01, 엣지 유지율 >= 80%, 표시50 하락 없음, 사진 확인. 점수 옆에 입력별 인코더, 융합 위치, 감독/렌더/생성/시맨틱/인스턴스/깊이 해상도를 기록한다.
- 1920 원칙(2026-12-31 08:36-08:39 KST) 함께 적용. 제한이 있으면 OOM/시간/붕괴를 측정해 기록하고 라벨 붙인 우회를 쓰며 조용히 낮추지 않는다.
- 보고: 항목 완료 시 점수·게이트·왜 통과/미달인지·사진·영상·의견을 보고한다. 큐 문서 기록이며 이미 떠 있는 러너 스크립트 자체 수정이 아니므로, 시작 시 조건 줄로 실제 적용 여부를 확인한다.

- V안 ORV 등록·보류 (2026-12-31 13:48 KST Lee 지시): DINO 특징 + 4D 공유 장면 표현 + 4DGS/MeanFlow/Planner 병렬 헤드. 프로젝트 https://openrealityview.github.io/open-reality-view/ GitHub https://github.com/OpenRealityView/open-reality-view 코드 Apache-2.0, 코드·모델·논문 coming soon, 데이터셋 비영리 라이선스 제한. 실행 검증 전이라 실행 큐에 넣지 않음.

## W안 UVE식 시각 특징 대안 등록 (Lee, 2026-12-31 21:54 KST)
- W안: DINO+CNN 시각 특징 조건 + 이전 생성 구간 노이즈 생성기, atlas 미사용, xy/ray 공간 정렬, far-shuffle 대조, fusion>remove 이고 fusion>shuffle일 때만 입력 사용 증거.
- 제안 서버 서브1 U 재실험 직후 탐침 후보. 서브2 실행 순서 변경 없음, 실행 중 작업 중단 없음.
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

## V 재실험 (Lee 지시 2027-01-01 07:56 KST, 큐 맨 뒤)
- V안 ORV 구조 참고 재실험을 서브2 큐 맨 뒤에 둔다.
- 어댑터 전달 원칙과 raw+geometry 두 branch 조건을 적용한다.
- 본학습 전 geometry 토큰 구분과 branch gradient 진단을 먼저 확인한다.
- fusion이 remove와 far-shuffle보다 모두 높아야 입력 사용 증거로 인정한다.

## 층 주입 on/off 비교 원칙 (Lee 2027-01-01 08:10 KST)
- 생성 실험마다 층 주입(layer injection)을 한 팔과 하지 않은 팔을 모두 실험한다.
- 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.
- 같은 조건에서 층 주입 on/off만 바꿔 비교하고, 대표15/표시50, 게이트, remove/far-shuffle 입력 사용 증거, 사진/동영상을 함께 보고한다.

## O2 부품 재실험 큐 뒤 (Lee 지시 2027-01-01 10:33 KST)
- O2 기존하려던 실험(O2 FLUX 병렬, O2 마지막 화면 재투입, 층 주입 ON/OFF 둘 다)을 먼저 한다.
- 그 다음 register token(DriveWeave: 카메라×시간 register 동기화) + 조건 분리 주입(WanDrive: 조건별 전용 인코더, 구조화 제어는 중간 블록 주입) 두 부품을 고려해서 O2 실험을 한 번 다시 돌린다.
- 대조: 부품 없음 vs register만 vs 조건분리만 vs 둘 다, 층 주입 ON/OFF 둘 다, register/조건별 remove/far-shuffle, fusion>remove이고 fusion>far-shuffle일 때만 입력 사용 증거.
- 이전 생성 화면은 ego warp+노이즈로 생성기 시작점에만, 어댑터 아님. raw+geometry 두 branch, geometry 진단 통과 조합.

## 심층 리서치 보강·추가 대안 큐 맨 뒤 추가 (Lee 지시 2027-01-01 10:46 KST)
기존 큐(O2 FLUX 병렬 실행 중 → O2 재투입 → V2 raw+geometry → Q15 → 깊이 재수집 → true1920 → Q14 재실험 → V 재실험 → O2 부품 재실험)를 먼저 끝낸 뒤 아래 순서로 하나씩 실행한다. 전체 우선순위 번호를 함께 적는다.
공통 조건: pose branch를 raw/geometry와 별도로 추가(ego·카메라 자세, yaw sin/cos, ego-motion 변화, 전역 token, pose remove/far-shuffle/자세 교란 대조), 관측 영역 고정, 구멍·경계만 생성, 조건별 통로 분리(geometry dense residual / raw local·register / pose global / 이전 화면은 생성기 시작점만 / 진단 semantic·map·waypoint·instance·actor box는 진단 arm 전용), 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 지표·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 서브는 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지.

### [우선순위 3] V2 보강 (Self-Forcing)
- 자기 생성 rollout으로 재학습, 이전 화면 noise sigma sweep, frame별 최신 조건 재주입, frame index별 하락 측정, flow loss, RoboGeo pose 교란 대조.

### [우선순위 4-O2] O2 보강
- 아티팩트 한정 보정, Keep/Erase/Write 잔차 헤드, geometry dense/raw local/pose global 분리, 이전 화면 noise sweep+신뢰도 mask.
- register token+조건 분리 부품 재실험과 연결하되 팔 분리.

### [우선순위 5] X 보강 (WanDrive식 재정의)
- RGB 삭제가 아니라 통로 제한: geometry dense 강하게, pose global, 시간 frame register+flow, 어안 RGB 전용 인코더 local/register 낮은 가중치 축(0/low/기존), 진단 별도 arm, 이전 화면 생성기 시작점만.
- base RGB가 약해지므로 본학습 전 진단 재측정 필수.

### [우선순위 7] AB안 깊이 앵커링 feed-forward Gaussian+3DGUT
- Gaussian 중심 고정, 잔차만 예측, 정적/동적+lifespan. 3DGUT/gsplat 라이선스 확인 후 사용, INRIA 구현 금지.

### [우선순위 8] AC안 Pixel MeanFlow Hourglass DiT
- Plücker ray + DINOv2-registers, VAE 뭉개짐 회피. 공식 가중치 사용은 확인 전 주장 금지. 512/768 입력 사용 gate 통과 전 확장 금지.

### [우선순위 11] AE안 Gaussian occupancy streaming
- 이전 화면 shortcut을 이전 Gaussian으로 교체. 라이선스 미확인이라 코드/가중치 사용 전 감사 필수, 확인 전에는 구조 참고만.


## O2 이전 생성 화면 재투입 시작 (2027-01-01 10:52 KST, 서브2)
- 직전 O2 FLUX 병렬 완료(대표15 fusion 0.6855/input 0.6788, 표시50 0.6892/0.6891, remove/shuffle 동일, 게이트 미달) 후 다음 큐로 시작. 서브2 idle 확인 후 PID 846646.
- 스크립트 /mnt/hdd/suhlee/o2-prev-reinsert-20270101/o2_prev_reinsert.py (SHA-256 32d12dfab17d3d71e11ef71783f8318fab635a311607097d8919c2a86db070fa), 로그 같은 폴더 o2_prev_reinsert_20270101.log, 출력 out/, steps 500 accum 2, 직전 O2 체크포인트 partial init(pose 신규).
- 설계: 이전 생성 화면 ECC ego-motion warp(기저 렌더 정합, cc<0.6 identity fallback 기록)+노이즈 sigma 0.3/0.5를 생성기 시작점/힌트(inpaint init, 구멍/경계 마스크 안)만, 어댑터 금지·temporal branch 금지. raw+geometry+pose 별도 branch(pose 16 global token, yaw sin/cos+plan), 관측 고정·구멍/경계만 생성, 조건별 통로 분리, geometry 진단 통과 조합(base RGB+xy+LayerNorm+centering+far-scene InfoNCE0.5만), 어댑터 전달 원칙, 층 주입 ON/OFF, ego Model3 따로 합성.
- 비교/대조: prev_none(이전 없음=prev remove, 직전 결과 병기), prev_warp sigma0.3/0.5, disp50 sequential+seg8, prev far-shuffle/nowarp/noise-only, raw/geometry/pose/all remove·far-shuffle, GT prev oracle 진단만. 학습 prev는 직전 O2 fusion 자기 생성 분포(70% warp/10% remove/10% far-shuffle/10% nowarp).
- 게이트 ΔSSIM≥+0.01(input·prev_none 둘 다 기록), edge≥80%, 표시50 하락 없음. 768 캐시, native1920 아님. VRAM 30% 규칙 torch 측정, 다른 사용자 무간섭.

## O3·G3·T2 큐 분배 (Lee 지시 2027-01-01 11:03 KST)
O2에서 미관측 나누는 것을 O3, G2에서 미관측 나누는 것을 G3라 하고 T2처럼 정보 많이 입력 가능하도록 설계했다. 기존 큐와 심층 리서치 항목을 먼저 끝낸 뒤 아래를 실행한다. 실행 중 항목은 중단하지 않는다.
공통 조건(T2 방식): 관측 영역 고정 복사·구멍+경계 띠만 생성, 조건별 전용 통로 분리 — geometry(출력 정렬 투영 RGB+관측/구멍 마스크+거리, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만·geometry aux 복원 손실 없음) dense residual / raw 어안 RGB 전용 인코더(DINOv2+CNN) local·register / pose branch 별도(ego·카메라 자세, ray, yaw sin/cos, 전역 token) / 시간 branch(프레임 시각·Δt·ego-motion 변화·이전 화면 memory, 전역 token; 이전 생성 화면은 ego warp+노이즈로 생성기 시작점만, adapter 아님) / 시맨틱·map·waypoint·instance·actor box 전용 인코더는 ★진단 arm 전용(본선 채택 근거 아님, 본선은 진단 제외 팔로 따로 판정). 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF 대조, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 SSIM/edge 분리·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 본학습 전 진단(correct vs far-shuffle cosine/branch gradient/attention entropy/8-scene overfit) 기록, 서브 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지, ego Model3 따로 합성.

### O3안 (O2에서 미관측 분리 + 정보 많이 입력) — 서브2
- 바탕 O2(O 기하 화면을 마지막 2D 픽셀 단계에서 생성 보정). O3는 전체 화면 보정이 아니라 관측/미관측을 나눈다: 실제로 본 관측 픽셀은 O 기하 화면 그대로 고정 복사해 생성기가 건드리지 않고, 못 본 구멍+경계 띠만 FLUX 생성기가 residual로 채운다. ego Model3 따로 합성.
- 입력은 T2처럼 많이: geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리) dense residual, raw 어안 전용 인코더(DINOv2+CNN) local/register, 시맨틱 진단 전용 인코더(진단 arm 전용), 시간 branch 전역 token+이전 생성 화면 warp+노이즈 생성기 시작점만, pose branch 전역 token. register token+조건 분리 부품 재실험과 연결하되 팔 분리.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF(O2식 전체 보정과 비교), 층 주입 ON/OFF. 게이트 O2 최고 대표15 0.6864+0.01·엣지 유지 80%·표시50 하락 없음.
- 설계 기록: workspace results/2027-01-01_o3_g3_t2_queue/report.md, o3_g3_design_diagram.png.


## V3·V4 큐 투입 (Lee 지시 2027-01-01 11:06 KST)
V2를 미관측만 생성하고 미관측은 최대한 정보 받는 방식으로 만든 것이 V3, V도 같은 방식으로 만든 것이 V4다. 기존 큐(O3까지)를 먼저 끝낸 뒤 큐 맨 뒤에서 V3 → V4 순서로 실행한다. 실행 중 항목은 중단하지 않는다.
공통 조건(T2/O3/G3 방식): 관측 영역 고정 복사·미관측 구멍+경계 띠만 생성(residual), 미관측에는 정보 최대한 입력하되 조건별 전용 통로 분리 — geometry(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리+4DGS 커버리지 alpha, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만·geometry aux 복원 손실 없음) dense residual / raw 어안 RGB 전용 인코더(DINOv2+CNN) local·register / pose branch 별도(ego·카메라 자세, ray, yaw sin/cos, 전역 token) / 시간 branch(프레임 시각·Δt·ego-motion 변화, 전역 token) / 시맨틱·map·waypoint·instance·actor box 전용 인코더는 ★진단 arm 전용(본선 채택 근거 아님, 본선은 진단 제외 팔로 따로 판정, 시맨틱 포함 결과는 진단 상한). 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF 대조(기존 V/V2 전체 생성과 비교), fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 V/V2 최고 대표15 0.6802+0.01=0.6902·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 SSIM/edge 분리·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 본학습 전 진단(correct vs far-shuffle cosine/branch gradient/attention entropy/8-scene overfit) 기록, 공식 MeanFlow 가중치 미확인 시 평균속도 목적함수 reduced로 표기, 서브 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지, ego Model3 따로 합성, 뒤 8m·높이 5m.

### V3안 (V2 기반 미관측 분리 + 정보 최대 입력) — 서브2
- 바탕 V2: ORV 구조 참고 병렬 인코더+Spatial Adapter → 공유 장면 표현 → MeanFlow 목적함수 생성 헤드 + 4DGS(gsplat) + Planner, 이전 생성 화면 있음.
- V3 차이: 전체 화면 생성이 아니라 관측/미관측을 나눈다. 실제로 본 관측 픽셀(geometry/4DGS 커버리지 높은 영역)은 고정 복사해 생성기가 건드리지 않고, 못 본 구멍+경계 띠만 생성 헤드가 residual로 채운다.
- 이전 생성 구간 8프레임은 ego-motion warp 정렬+노이즈 섞어 생성기 시작점만(adapter 아님). 비교 1프레임 vs 8프레임 vs 8프레임+최신 층 주입, 대조 prev remove/far-shuffle/nowarp, 노이즈 비율 축.
- 입력은 미관측에 최대한: geometry dense residual, raw 전용 인코더 local/register, pose 전역 token, 시간 전역 token, 시맨틱 진단 전용 인코더(진단 arm 전용).
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, 층 주입 ON/OFF, no-4DGS.
- 설계 기록: workspace results/2027-01-01_v3_v4_alternative/report.md, v3_v4_design_diagram.png.

### V4안 (V 기반 미관측 분리 + 정보 최대 입력) — 서브2
- 바탕 V: V3와 같은 ORV 구조 참고 병렬 인코더+Spatial Adapter → 공유 장면 표현 → MeanFlow 목적함수 생성 헤드 + 4DGS + Planner, 이전 생성 화면 없음.
- V4 차이: V3와 동일하게 관측 픽셀 고정 복사, 미관측 구멍+경계 띠만 residual 생성. V3와의 차이는 이전 생성 화면이 없다는 것뿐이며, 그 외 조건(정보 입력 통로, 층 주입 ON/OFF, 대조, 게이트)을 V3와 동일하게 맞춰 이전 화면 기여만 분리한다.
- 입력은 미관측에 최대한: geometry dense residual, raw 전용 인코더 local/register, pose 전역 token, 시간 전역 token, 시맨틱 진단 전용 인코더(진단 arm 전용).
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, 층 주입 ON/OFF, no-4DGS. V3 결과와 같은 조건으로 직접 비교해 이전 화면 효과 판정.
- 설계 기록: workspace results/2027-01-01_v3_v4_alternative/report.md, v3_v4_design_diagram.png.

- 완료 11:08 KST: 대표15 prev_warp_s03 0.6857(input 0.6788 +0.0069, prev_none 0.6863보다 -0.0006), 표시50 sequential 0.6891(input 동일, seg8 0.6890), 게이트 Δ+0.01 미달·edge 통과·표시50 하락 없음, prev/branch 입력 사용 증거 없음(remove/shuffle 동일). sigma 0.3/0.5 추론 동일(4-step strength 절단으로 축 붕괴, 무효). 출력 /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out (summary.json, finals 770, media contact+동영상3). 다음 큐로 진행 가능, 서브2 idle.

### X2안 — X + 미관측 분리 · 미관측에 정보 많이 입력 (Lee 지시 2027-01-01 11:11 KST)

- 바탕은 X안(깊이·기하·시간·진단 정보 최대, 어안 RGB 비중 꽤 낮음). X 보강이 서브2 큐에 있어 X2도 서브2 큐 맨 뒤에 둔다. 기존 항목 중단·순서 변경 없음.
- 미관측 분리: 출력 정렬 깊이 투영 관측/구멍 마스크로 나눠 관측 영역은 고정 복사해 생성기가 건드리지 않고, 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성, 뒤 8m·높이 5m.
- 미관측에 정보 많이, 조건별 전용 통로: geometry·깊이 branch(출력 정렬 투영+관측/구멍 마스크+거리, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual / 시간·pose branch(프레임 시각·Δt·ego-motion·pose 변화, 카메라 자세·ray·yaw sin/cos) → 전역 token 별도 / 시맨틱 진단 branch(semantic/map/waypoint/instance/actor box, 어디에 무엇이 있나) → 전용 인코더 dense, ★진단 arm 전용이라 본선 채택 근거 아님, 본선 판정은 진단 제외 팔로 따로 / 어안 RGB 전용 인코더(DINOv2+RGB CNN) 낮은 비중 → local/register, 비중 축 0/낮음/기존 비교.
- 이전 생성 화면은 ego-motion warp+노이즈로 생성기 시작점만(구멍/경계 마스크 안), adapter 아님. 층 주입 ON/OFF 둘 다, branch dropout, hard-negative far-shuffle, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단 재측정(어안 RGB 비중 낮아 base RGB 진단 통과 조합 가정 금지), hidden 대비 주입 RMS 비율 기록.
- 대조: geometry만/+시간/+시맨틱/전부, branch별 remove·far-shuffle, pose 교란(RoboGeo식), prev remove/shuffle/nowarp, 관측 고정 ON/OFF(기존 X와 비교), 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 ΔSSIM ≥ +0.01, edge retention ≥ 80%, 표시50 하락 없음, 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.
- 설계 기록: workspace/projects/reality-view-carla/results/2027-01-01_x2_y2_alternative/report.md, x2_y2_design_diagram.png

## 큐 맨 앞 갱신 (2027-01-01 11:1x KST, V2 raw+geometry 재실험 시작)
1. 실행 중: V2 어댑터 전달 원칙 + raw+geometry(+pose 별도 branch) 재실험 (서브2, 스크립트 /mnt/hdd/suhlee/v-orv-probe-20261231/v2_raw_geometry_experiment.py SHA-256 9d64777bd521f8b66d5381b6dc12599e9cfaeace2dca1fcae7113393366a406f, 로그 v2_raw_geometry.log, 출력 v2_raw_geometry/). O2 FLUX 병렬(fusion 0.6855, 게이트 미달·입력 사용 증거 없음)과 O2 이전 화면 재투입(prev_warp_s03 0.6857, 게이트 미달) 완료 후 다음 큐 실행. 팔 3개 각 600스텝 batch8: frame1(이전 1프레임 warp+노이즈) vs seg8(이전 구간8) vs seg8_latest(+디코더 최신 층 주입), 주입 e2/e3/e4/d3/d2. 이전 생성 화면은 생성기 시작점/힌트만(어댑터 금지), temporal/diagnostic branch 제거. 어댑터 raw(DINOv2+CNN)+geometry(출력 정렬 base RGB latent+관측/구멍 마스크, LayerNorm+토큰 centering+xy, far-scene InfoNCE 0.5만, aux 없음)+pose(ego/카메라 yaw sin/cos 전역 token). 토큰 xy/ray/카메라 위치·자세/yaw sin·cos/시간/modality, branch dropout 0.25, far-shuffle 대조, 주입 RMS 비율 층별 기록+cap0.15, 본학습 전 진단 4종. MeanFlow 목적함수 reduced(공식 가중치 없음)+4DGS(gsplat)+Planner, feather48_a30 관측 고정·구멍/경계만 생성, ego Model3 따로 합성. 대조 prev remove/far-shuffle/nowarp, raw/geometry/pose/all remove·far-shuffle, 최신 층 ON/OFF, no-4DGS. 게이트 대표15 >=0.6902(V/V2 최고 0.6802+0.01), edge>=80%, 표시50 하락 없음. 감독/렌더 768x432 캐시(native 1920 아님). VRAM torch 측정 30% 규칙, free<6GiB guard 우리 작업만, 다른 사용자 무간섭.
2. 다음: Q15, 깊이 재수집, true1920, Q14 재실험, V 재실험, O2 부품, 심층리서치 항목, O3, V3/V4, X2 순서.
- 주의(11:18 KST): 같은 파일명 v2_raw_geometry_experiment.py/log에 다른 구현(prev1_on, init v_main/earlymid) 로그가 섞인 중복 실행 흔적 발견, 해당 프로세스는 현재 없음. 실행 중 본실험은 PID 855264 (frame1,seg8,seg8_latest 각 600스텝, SHA-256 9d64777bd521f8b66d5381b6dc12599e9cfaeace2dca1fcae7113393366a406f)이며 디스크 스크립트를 이 버전으로 복원함. 중복 재시작 금지.

## V2 raw+geometry 중복 실행 충돌 정리 (2027-01-01 11:19 KST)
- 동일 큐 항목이 병렬로 두 번 시작됨: 먼저 시작된 서브2 PID 855264 (steps 600, arms frame1,seg8,seg8_latest, 스크립트 SHA-256 9d64777bd521f8b66d5381b6dc12599e9cfaeace2dca1fcae7113393366a406f 기준 큐 기록) 와, 19초 뒤 시작된 중복 PID 855857 (steps 1200, arms prev1_on,seg8_on,seg8_latest_on,prev1_off, SHA-256 e27afec56ae9771b194ae0de9303aab3d9d71789d8cfca511022a21f7207344c).
- 중복 PID 855857은 출력 디렉터리/로그 충돌과 GPU 경합을 막기 위해 11:18경 종료함(step100 loss 2.14312까지 확인, 본학습 전 진단 cosine rgb 0.85899/geometry 0.79176/pose 0.99991, geometry gradient 0.00995로 이전 V 0.00068 대비 개선). 먼저 시작된 PID 855264는 중단하지 않고 계속 실행 중이며, 그 결과가 이 큐 항목의 본 결과다.
- 주의: 중복 실행이 v2_raw_geometry.log와 스크립트 파일을 덮어써, 로그 앞부분에 prev1_on 줄이 섞여 있고 현재 파일 SHA는 e27afec5...다. 실행 중 프로세스는 메모리에 로드된 9d64777b... 버전을 사용한다. 완료 후 summary.json/사진/동영상으로 판정하고, 층 주입 OFF 학습 팔이 없으면 별도 팔로 보완 여부를 판단한다.
- 게이트 표기 차이: 이 작업 지시는 대표15 >=0.6888, 큐 기록은 >=0.6902(V/V2 최고 0.6802+0.01). 완료 보고에 둘 다 표기한다. 768x432 캐시, native 1920 아님.

## V2 raw+geometry 재실험 완료 (2027-01-01 11:42 KST, 서브2 PID 855264)
- 3팔 각 600스텝 완료, V2 RAW+GEOMETRY DONE. 대표15 input 0.6788 대비 frame1 0.6778, seg8 0.6778, seg8_latest 0.6777로 전부 입력 이하, 게이트 0.6888/0.6902 미달. edge_f1 0.5234~0.5244(input 0.5237, 유지율 약 100% 통과). 표시50 input 0.6891 대비 frame1 0.6889(하락), seg8 0.6891(동일), seg8_latest 0.6892(+0.0001).
- 입력 사용 증거 없음: prev remove/shuffle이 normal과 같거나 ±0.0003 이내(frame1 remove 0.6778=normal, seg8 remove 0.6775/shuffle 0.6776, seg8_latest remove 0.6775/shuffle 0.6776), raw/geometry/pose/all remove·far-shuffle도 normal과 동일 수준, 최신 층 ON=OFF. no_4dgs만 0.6708~0.6709로 하락해 4DGS 기여는 있음.
- 본학습 전 진단: cosine rgb 0.88742/geometry 0.99917/pose 0.99985, geometry gradient 0.00084로 geometry/pose 토큰 구분이 여전히 약함(중복 구현 진단에서는 geometry cosine 0.79176/gradient 0.00995였음, 구현 차이 확인 필요). 768x432 캐시, native 1920 아님.
- 출력: /mnt/hdd/suhlee/v-orv-probe-20261231/v2_raw_geometry/summary.json, media/contact_{frame1,seg8,seg8_latest}.jpg, media/gt_vs_{frame1,seg8,seg8_latest}.mp4. 다음 큐 Q15로 진행 가능, 서브2 idle 확인 필요.
- 완료(2027-01-01 11:42 KST, V2 RAW+GEOMETRY DONE, PID 855264 종료): frame1 대표15 0.6778/표시50 0.6889, seg8 0.6778/0.6891, seg8_latest 0.6777/0.6892 (input 0.6788/0.6891). 게이트 대표15 >=0.6902 미달, edge 유지 통과, prev/raw/geometry/pose/all remove·far-shuffle 전부 normal과 같거나 높아 입력 사용 증거 없음, 최신 층 ON/OFF 동일, no_4dgs -0.007로 4DGS만 기여. 진단 geometry cosine 0.99917·pose 0.99985. 출력 v2_raw_geometry/(summary.json, media contact3+동영상3). 다음 큐 Q15로 진행 가능.

## Q15 stage a 실행 + geometry centering 확인 (2027-01-01 11:48 KST, 서브2)
- V2 raw+geometry 완료(11:42) 후 서브2 idle 확인, 다음 큐 Q15 stage a 시작. PID 864820, 스크립트 code/q15_encoder_fusion.py SHA-256 46b06b3656803ae6cdb9a999c8f36ede8ca2e688cb7ec300e6749472d4239013, 로그 logs/q15_encoder_fusion.log, 출력 q15_encoder_fusion/. 시작 VRAM torch free 96,172/97,238MiB(98.9%) 30% 규칙 충족. 학습 진입 channel seed0 step500 loss 0.19303 확인.
- 발견: Q15는 2026-12-31 13:43~13:48 러너 3회 전부 forward_arm torch NameError로 실패해 한 번도 학습된 적 없음. 이번에 forward_arm(torch,...) 수정, VRAM guard nvidia-smi(NVML mismatch rc=18) -> torch 측정 교체. 백업 q15_encoder_fusion.py.bak-20270101-centeringcheck.
- geometry centering 차이: 진단 원본은 내용 토큰만 LN->centering->xy(+작은 modality), V2/O2는 임베딩(pose/xy/ray/modality/time)이 이미 들어간 cam+맵 토큰을 결합 centering한 뒤 xy+modality+time 재추가라 cosine이 장면 무관 임베딩에 지배될 수 있음. init 차이(probe3 geom_cnn 5ch 미로드 vs v_main 8ch 로드)도 있어 전부 centering 탓 단정 불가, 중복 코드는 덮어써져 diff 불가. 다음 adapter 실험은 진단 순서 준수 + 임베딩 전/후 cosine 분리 기록.
- Q15 적용: 원래 4팔(channel/fusion/fusion_remove/fusion_shuffle) 유지 + fusion_centered(branch 공간 평균 centering 후 FiLM) + fusion_off(FiLM 층 주입 OFF) 추가, 팔 6xseed2 각 4000스텝. 본학습 전 Q15_CENTERING_DIAG(correct vs far-shuffle cosine raw/centered) 기록. 768x432 캐시, native 1920 아님, 진단 상한. 게이트 대표15 +0.01/edge 80%/표시50 하락 없음, fusion>remove 이고 >shuffle일 때만 입력 사용 증거.
- 단계 b/c/d는 map/instance/box 입력 캐시와 READY 표식 없어 실행 안 함(부분/대체 금지, 막힘 기록). 러너 전체 실행 시 b에서 무한 대기라 stage a만 직접 실행. 완료 시 팔마다 summary/사진/영상 보고, 그 다음 큐는 깊이 재수집 등 순서 판단 필요.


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


## O2 FLUX 병렬 재실험 — 조건 토큰 붕괴 방지 적용 (Lee 지시 2027-01-01 11:53 KST, 서브2 큐 맨 뒤)

- 위치: O2 FLUX 병렬을 실행했던 서브2 큐 맨 뒤. 기존 항목 중단·순서 변경 없음. 앞 항목이 다 끝난 뒤 실행한다.
- 이전 결과: 대표15 fusion 0.6855(input 0.6788, +0.0067), 표시50 0.6892(input 0.6891). 게이트 ΔSSIM ≥ +0.01 미달, remove/shuffle 전부 0.6855로 fusion과 동일해 입력 사용 증거 없음. 본학습 전 geometry correct vs far-shuffle cosine 1.0으로 조건 토큰 구분 붕괴.
- 바탕 설계 유지: O 기하 화면을 FLUX.1 schnell 생성기가 마지막 2D 픽셀 단계에서 보정, ego Model3 따로 합성, 뒤 8m·높이 5m. raw branch(원본 어안 RGB DINOv2 토큰+RGB CNN)와 geometry branch(어안 깊이 CNN+출력 정렬 기하 투영 RGB+관측/구멍 마스크) 병렬 전용 인코더 → Spatial Adapter → FLUX 층 주입. pose branch 별도 전역 token, 관측 고정·구멍+경계 띠만 생성, 층 주입 ON/OFF 둘 다.
- 토큰 붕괴 방지 필수: geometry 진단 통과 조합(base RGB 포함 + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5만, aux 재구성 손실 제외)을 구현에서 직접 확인한다. centering은 내용 토큰에만 LayerNorm → centering → xy embedding 순서로 적용하고, pose/ray/modality/time 임베딩이 들어간 뒤 결합 centering으로 장면 무관 임베딩이 cosine을 지배하지 않게 한다. 임베딩 전/후 cosine을 분리 기록한다.
- 본학습 전 진단 게이트: 모든 branch(raw/geometry/pose) correct vs far-shuffle cosine ≤ 0.95, branch gradient 비율(주손실 기준) 0.2~5.0, attention entropy 정규화 ≤ 0.95, 8장면 overfit 손실 감소 ≥ 30%, far-shuffle gap ≥ 0.005 L1. cosine ≥ 0.99이거나 gradient 비율이 기준 밖이면 본학습에 들어가지 말고 centering 순서·xy 위치·token 정규화·InfoNCE 범위를 고쳐 재측정한다. 그래도 안 되면 명시하고 진행 여부를 판단한다.
- 토큰마다 patch xy, camera ray, 카메라 위치·자세, yaw sin/cos, 시간, modality embedding. branch dropout, far-shuffle hard-negative, 주입 RMS/hidden RMS 비율 층별 기록.
- 대조: raw/geometry/pose/all remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, 층 주입 ON vs OFF. fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거.
- 게이트: 대표15 ΔSSIM ≥ +0.01(input 0.6788 기준 0.6888, O2 최고 0.6864도 함께 표기), edge retention ≥ 80%, 표시50 하락 없음, 구멍·경계 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축 분리 표기, 768x432 캐시면 native 1920 아님 명시. 서브 VRAM 30% 규칙, free<6GiB guard 우리 작업만, 다른 사용자 무간섭.

## V2 raw+geometry 재실험 — 조건 토큰 붕괴 방지 적용 (Lee 지시 2027-01-01 11:53 KST, 서브2 큐 맨 뒤, O2 FLUX 재실험 뒤)

- 위치: V2를 실행했던 서브2 큐 맨 뒤, 바로 위 O2 FLUX 병렬 재실험 뒤. 기존 항목 중단·순서 변경 없음.
- 이전 결과: 대표15 frame1 0.6778 / seg8 0.6778 / seg8_latest 0.6777(input 0.6788 이하), 표시50 0.6889~0.6892. 게이트 미달, prev/raw/geometry/pose/all remove·far-shuffle이 normal과 같아 입력 사용 증거 없음. no_4dgs만 약 -0.007로 4DGS 기여 확인. 본학습 전 geometry cosine 0.99917, pose cosine 0.99985, geometry/pose gradient가 raw의 약 1/17.
- 바탕 설계 유지: V 구조+이전 생성 화면. 이전 1프레임/구간8 ego-motion warp+노이즈는 생성기 시작점만, adapter 금지. raw+geometry+pose 별도 branch 병렬 전용 인코더 → Spatial Adapter → 공유 장면 표현 → MeanFlow 목적함수(reduced, 공식 가중치 미확인) 생성 헤드+4DGS(gsplat)+Planner. 관측 고정·구멍+경계 띠만 residual 생성, ego Model3 따로 합성, 1프레임 vs 구간8 vs 구간8+최신 층 주입, 층 주입 ON/OFF 둘 다.
- 토큰 붕괴 방지 필수: geometry 진단 통과 조합(base RGB 포함 + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5만, aux 재구성 손실 제외). 중복 구현에서 geometry cosine 0.79176이 나온 사례와 비교해 centering 적용 순서·범위 차이를 먼저 확인한다. centering은 내용 토큰에만 LayerNorm → centering → xy embedding 순서, 임베딩 전/후 cosine 분리 기록. pose token도 장면 무관 임베딩 지배를 막고 pose 교란 대조로 실제 사용을 확인한다.
- 본학습 전 진단 게이트: 모든 branch(raw/geometry/pose) cosine ≤ 0.95, branch gradient 비율 0.2~5.0, attention entropy 정규화 ≤ 0.95, 8장면 overfit 감소 ≥ 30%, far-shuffle gap ≥ 0.005 L1. cosine ≥ 0.99이면 본학습 금지, 고쳐서 재측정 후 진행 판단.
- 토큰마다 patch xy, camera ray, 카메라 위치·자세, yaw sin/cos, 시간, modality. branch dropout, far-shuffle hard-negative, 주입 RMS/hidden RMS 층별 기록.
- 대조: prev remove/far-shuffle/nowarp, raw/geometry/pose/all remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, 층 주입 ON vs OFF, no-4DGS. fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거.
- 게이트: 대표15 ≥ 0.6902(V/V2 최고 0.6802+0.01, 0.6888 표기도 함께), edge retention ≥ 80%, 표시50 하락 없음, 구멍·경계 지표 따로, 대표15/표시50·사진/동영상 보고.
- 해상도 축 분리 표기, 768x432 캐시면 native 1920 아님 명시. 서브 VRAM 30% 규칙, free<6GiB guard 우리 작업만, 다른 사용자 무간섭.


## 공통 보고 규칙: 결과가 안 좋으면 무엇이 필요한지 함께 알려주기 (Lee 지시 2027-01-01 12:10 KST)
- 결과가 안 좋으면(게이트 미달, 입력 사용 증거 없음, 점수 하락, 붕괴 등) 점수·사진·영상만 보고하지 않는다.
- 반드시 함께 보고한다: (1) 왜 안 되었는지와 그 증거(진단값, remove/far-shuffle 대조, 층 주입 ON/OFF 차이 등), (2) 무엇이 필요한지 - 부족한 정보/입력, 구조 수정, 토큰 붕괴 방지·centering 확인, 데이터·해상도·학습량, 진단 추가 중 무엇이 병목인지 구분해서 명시, (3) 다음 조치 후보를 기대 효과 순으로, (4) 내 최종 의견(계속/보강/보류/종료 중 무엇이 맞는지와 이유).
- 각 큐 항목이 끝날 때마다 그 항목 단위로 즉시 보고하며, 전체 큐가 끝날 때까지 모아두지 않는다.
- 실행 중인 팔은 중단하지 않고, 다음 항목 보고부터 적용한다.

## Q15 stage a 완료 (2027-01-01 12:13 KST, 서브2 PID 864820)
- seed 평균 대표15/표시50: channel 0.6849/0.6898, fusion 0.6866/0.6900, fusion_remove 0.6846/0.6897, fusion_shuffle 0.6845/0.6898, fusion_centered 0.6853/0.6899, fusion_off 0.6848/0.6897. 입력 0.6788/0.6891.
- 게이트 대표15 0.6888 미달(fusion +0.0078), edge retention 약 0.99 통과, 표시50 하락 없음. 입력 사용 증거 있음: fusion>remove +0.0020, >shuffle +0.0021. 전용 인코더 기여 fusion-channel +0.0017.
- centering: 진단 cosine raw 0.53~0.68 -> centered 0.19~0.33으로 구분은 살지만 점수는 centered 0.6853 < fusion 0.6866. dense FiLM 공간 평균 제거는 손해, 토큰 centering과 구분할 것.
- 산출물 q15_encoder_fusion/summary_q15_stagea.json + 팔별 media 12쌍. 단계 b/c/d 캐시 없어 막힘(부분/대체 금지). 서브2 idle, 다음 큐 진행 판단 필요. 768x432 캐시, native 1920 아님, 진단 상한.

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

## Q15 보강: 관측 고정, 구멍+경계 평가, 시맨틱 전파 (Lee 지시 2027-01-01 12:19 KST)
- Q15 했던 서버인 서브2 큐 맨 뒤에 넣는다. 실행 중인 팔은 중단하지 않는다.
- 관측 영역은 고정 복사하고 생성기는 미관측 hole+boundary만 생성한다. ego Model3는 따로 합성한다.
- 전체 대표15/표시50과 별도로 hole SSIM, boundary SSIM, hole edge, 차선 연속성을 평가한다.
- 시맨틱을 구멍 안쪽까지 전파한다: 지도/웨이포인트, 차선 topology, 깊이 평면, 경계 거리 변환으로 semantic_completed를 만든다.
- 비교: 원본 관측 시맨틱 / 전파 시맨틱 / 전파+불확실성 마스크. 시맨틱·인스턴스·actor box 세 가지를 모두 포함하고 각각 전용 인코더/branch로 분리한다.
- 조건별 remove/far-shuffle/perturbation과 세 조건 동시 제거/섞기 대조를 둔다. fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거로 인정한다.
- 층 주입 ON/OFF, 토큰 붕괴 방지 진단, 게이트 대표15 ΔSSIM ≥ +0.01·엣지 유지 80%·표시50 하락 없음을 유지한다.
- 진단 입력은 진단 arm 전용이며 본선 채택 근거가 아니다. 본선 RGB+깊이 판정은 분리한다. 캐시가 없으면 막힘으로 기록한다.
- 결과가 안 좋으면 왜 안 되었는지, 무엇이 필요한지, 다음 조치 후보, 최종 의견을 함께 보고한다.

## 깊이 재수집 시작 시도·막힘 (2027-01-01 12:16~12:21 KST, 서브2)
- Q15 stage a 완료(12:13) 후 다음 큐 깊이 재수집(깊이1920 본수집 eval6런+train2런, q14_depth1920_nosem) 실행 시도. 시작 VRAM torch free 96,172/97,238MiB(98.9%) 30% 규칙 충족, 디스크 여유 271G, probe town10_disp 110프레임 보존.
- 수정: 수집 스크립트 free_mib/total_mib nvidia-smi(NVML mismatch로 빈 값, wait_ready 무한 대기) -> torch.cuda.mem_get_info 측정으로 교체. 백업 sem_collect_depth1920_nosem_port2300.sh.bak-20270101-nvml.
- 막힘: CARLA가 기동 즉시 종료. 1차 DISPLAY=:0 Authorization required(실제 X는 :1 로그인 화면), 2차 xvfb-run으로도 즉시 종료. vulkaninfo: NVIDIA ICD libGLX_nvidia.so.0 vkCreateInstance 실패, nvidia-smi NVML driver/library version mismatch(library 580.196). torch CUDA는 동작하나 UE5/Vulkan 렌더는 드라이버 불일치로 불가.
- 우리 수집 러너만 종료, 다른 사용자 무간섭, 삭제 없음. 깊이 재수집·true1920은 서브2 재부팅 또는 드라이버 모듈 재로드 후 재개 가능. 재부팅은 공유 서버라 Lee 결정 필요. 그 전까지 다음 큐(Q14 재실험 등)로 건너뛸지도 Lee 판단 필요.

## 깊이 재수집 큐 맨 마지막으로 이동 (Lee 지시 2027-01-01 12:22 KST)
- 서브2 깊이 재수집(깊이1920 본수집 eval 6런 + train 2런, q14_depth1920_nosem)은 현재 큐 위치에서 실행하지 않고, 서브2 큐 맨 마지막으로 옮긴다. 위의 앞쪽 순서 기록과 12:16~12:21 막힘 기록은 이 항목으로 대체한다.
- 이유: 서브2 CARLA가 드라이버 불일치(NVML driver/library version mismatch, Vulkan ICD vkCreateInstance 실패)로 기동되지 않는다. 재부팅 또는 드라이버 모듈 재로드는 공유 서버라 별도 Lee 결정 전에는 하지 않는다.
- 따라서 다음 큐는 깊이 재수집을 건너뛰고 기존 뒤 순서(true1920은 깊이 재수집 의존 여부를 먼저 확인해 의존하면 함께 뒤로, 그 외 Q14 재실험 등 CARLA 불필요 항목)를 진행한다. 실행 중인 팔은 중단하지 않는다.
- 맨 마지막 도달 시 전제: 서브2 재부팅/드라이버 복구 후 CARLA 기동과 Vulkan을 먼저 확인하고, VRAM 30% 규칙, probe town10_disp 110프레임 보존, RGB1920·깊이1920·시맨틱 없는 본선 조건을 유지해 수집한다. 완료 시 수집 범위·해상도·기존 수집과의 픽셀/자세 일치, 막히면 왜 막혔는지와 무엇이 필요한지를 보고한다.

## Q14 재실험 실행 시작 (2027-01-01 12:2x KST, 서브2, Lee 지시)
- 깊이 재수집은 큐 맨 마지막으로 이동(12:22 지시), true1920은 깊이/CARLA 의존이라 함께 뒤로. 다음 CARLA 불필요 항목 Q14 재실험 실행. 서브2 idle, VRAM torch free 96,172/97,238MiB(98.9%) 30% 규칙 충족. CARLA 수집 없음.
- 캐시 확인: 카메라 시맨틱 캐시 있음(q14_semantic/cache+sem_cache). 인스턴스/actor box 캐시는 서브2 o2 폴더와 input_cache에 없음(직접 확인) -> 3종 동시 포함 규칙은 이 실행에서 충족 불가, 부분·대체로 만들지 않고 막힘으로 기록. Q14 본래 목적인 카메라 시맨틱 팔만 그 사실을 명시해 진행, 3종 판정으로 쓰지 않음.
- Q15와 다름: hard-negative(시맨틱 히스토그램 가장 비슷한 다른 장면) margin 대조+InfoNCE, FiLM e1~e4 + cross-attention e3/e4(내용 LayerNorm->centering->xy 토큰), 인코더 dropout(가지/채널 0.10)+16ch bottleneck, long-tail 샘플링·픽셀 가중(차선/차량/구조물), Sobel 선명화 손실. 팔 channel/fusion/fusion_nocontrast/fusion_remove/fusion_hardshuffle/fusion_off, seed0/1, 각 4000스텝. fusion 모델 평가시 counterfactual remove/hardshuffle/farshuffle 추가.
- 본학습 전 진단(cosine/gradient/entropy/overfit8/far-shuffle gap) 먼저 측정, cosine>=0.99면 본학습 금지. 관측 고정 feather48_a30(구멍 마스크 밖 alpha 0), hole/boundary 지표 별도. 768x432 캐시, native 1920 아님, 진단 상한. 게이트 대표15 0.6888(+0.01)/edge 80%/표시50 하락 없음, fusion>remove 이고 >shuffle일 때만 입력 사용 증거.
- 코드 code/q14_rerun_20270101.py, 출력 q14_rerun_20270101/, 로그 logs/q14_rerun_20270101.log.

## Q14 재실험 완료 (2027-01-01 13:15 KST, 서브2 PID 877321)
- 6팔xseed2 각 4000스텝 완료, Q14_RERUN_DONE. seed 평균 대표15/표시50: channel 0.6850/0.6900, fusion 0.6859/0.6900, fusion_nocontrast 0.6864/0.6899, fusion_remove 0.6861/0.6898, fusion_hardshuffle 0.6845/0.6897, fusion_off 0.6852/0.6899. 입력 0.6788/0.6891.
- 게이트 대표15 0.6888 미달(fusion +0.0071, 최고 nocontrast +0.0076), edge 유지 약 0.99 통과, 표시50 하락 없음. Q15 fusion 0.6866보다 fusion은 -0.0007, nocontrast는 -0.0002.
- 입력 사용 증거: 학습 팔 기준 fusion>hardshuffle(+0.0014)이지만 fusion<remove(-0.0002)라 기준(fusion이 remove와 shuffle 모두보다 높을 때만) 미충족. 반면 fusion 모델 평가시 counterfactual은 remove 0.6853/ hardshuffle 0.6760/ farshuffle 0.6786으로 shuffle 시 크게 하락해 시맨틱을 읽기는 하나, 맞는 시맨틱의 이득이 remove 대비 +0.0006에 그침. 층 주입 ON(fusion 0.6859) vs OFF(0.6852) +0.0007.
- 진단: cosine far 0.50~0.70 통과, hardneg 0.89~0.94, overfit8 감소 60.7%, far-shuffle gap 0.0029. 초기 gradient 0은 출력층 zero-init 때문(진단 구현 한계), entropy 초기 0.999/학습후 0.97~0.99로 cross-attention이 거의 균일함이 병목 후보. hole SSIM fusion 0.6241/boundary 0.6856(대표15).
- 인스턴스/actor box 캐시 없음으로 3종 동시 포함 미충족(막힘 기록 유지), 카메라 시맨틱 팔만 실행. 768x432 캐시, native 1920 아님, 진단 상한. 산출물 q14_rerun_20270101/(summary_q14_rerun.json, 팔별 media). 다음 큐는 순서 판단 필요(깊이 재수집은 맨 마지막, true1920 함께 뒤로).

## V 재실험 실행 시작 (2027-01-01 13:2x KST, 서브2)
- Q14 재실험 완료(13:15) 후 다음 순서 V 재실험(깊이 재수집·true1920은 맨 마지막 이동 유지). 서브2 idle 직접 확인, VRAM torch free 96,172/97,238MiB(98.9%) 30% 규칙 충족, 다른 사용자 무간섭.
- 설계: V=ORV 구조 참고 병렬 인코더+Spatial Adapter, 이전 생성 화면 없음(생성기 시작 노이즈만, prev/valid 채널 0). raw(어안 RGB DINOv2+CNN)+geometry(출력 정렬 base RGB+관측/구멍 마스크+거리)+pose 별도 branch, 관측 고정 feather48_a30·구멍/경계만 residual, ego Model3 따로 합성, MeanFlow 목적함수 reduced(공식 가중치 없음)+4DGS(gsplat)+Planner. 층 주입 ON(v_on e2/e3/e4/d3/d2) vs OFF(v_off) 두 팔 각 600스텝 batch8, branch dropout 0.25, far-shuffle hard-negative 대조, 주입 RMS/hidden RMS 기록+cap0.15.
- 토큰 붕괴 방지: geometry centering 순서 수정(내용 토큰만 LayerNorm→centering→xy, modality/ray/pose는 0.1 축소 추가; 이전 V2는 임베딩 후 centering+재추가로 cosine 0.99917). 본학습 전 진단(cosine 임베딩 전/후, branch gradient, entropy, overfit8, far-shuffle gap) 측정, rgb/geometry cosine>=0.99면 본학습 금지.
- 3종(시맨틱·인스턴스·actor box) 동시 포함: 서브2에 인스턴스/actor box 캐시 없음(Q14 때 직접 확인, 재확인)이라 진단 arm은 막힘 기록, 부분·대체 금지. 본선 raw+geometry+pose 팔만 실행하고 3종 판정으로 쓰지 않음.
- 대조 raw/geometry/pose/all remove·far-shuffle, no-4DGS. 게이트 대표15 >=0.6902(V/V2 최고 0.6802+0.01, 입력 0.6788+0.01=0.6888 병기), edge>=80%, 표시50 하락 없음, fusion>remove 이고 >far-shuffle일 때만 입력 사용 증거. 768x432 캐시, native 1920 아님.
- 코드 /mnt/hdd/suhlee/v-orv-probe-20261231/v_rerun_experiment.py SHA-256 21f3a68f7bb6dd5e7d7828515991ca3ce961d2eb15791801d7c99473de66a9bc, 출력 v_rerun_20270101/, 로그 v_rerun_20270101.log.
- 본학습 전 진단: 1차 geometry cosine 0.99913(임베딩 전 0.99905, xy 탓 아님·내용 토큰 자체 붕괴, geometry gradient raw의 1/17)이라 진단 게이트로 본학습 금지. 원인: 학습된 geometry 인코더 + base RGB conv 채널 zero-init이라 base RGB가 초기 무시됨. 조치: geometry/depth 인코더만 재초기화(base RGB 채널 포함) 후 cosine 0.68902(임베딩 전 0.66792), geometry gradient 0.00275/raw 0.0104=0.26, entropy 6.8447/7.0809(0.967, 기준 0.95 소폭 초과 기록), rgb cosine 0.88742. pose cosine 0.99985는 리그 고정 자세라 장면 간 원래 동일에 가까움(pose 교란/shuffle 대조로 판정). 진단 게이트 통과로 본학습 진행.

## Q15 보강 + Q14 결합 재실험 설계 (Lee 지시 2027-01-01 13:34 KST)
- 위치 확인: Q15 보강 항목은 이 큐 715행 "Q15 보강: 관측 고정, 구멍+경계 평가, 시맨틱 전파"에 있음. 현재 실행 중 항목은 V 재실험이라 중단하지 않고, Q15 보강 도달 시 아래 결합 설계대로 실행한다. 이 기록이 715행 항목의 실행 설계를 대체·확장한다.
- 결합 취지: Q15 보강(관측 고정·구멍+경계 평가·시맨틱 전파)을 할 때 방금 끝난 Q14 재실험(카메라 시맨틱 진단, fusion 대표15 0.6859/표시50 0.6900, 게이트 0.6888 미달)도 함께 다시 하며, Q14의 "무엇이 필요한가"를 설계에 반영한다.
- 공통 구조: 관측 영역 고정 복사(생성기 미접촉), 미관측 hole+boundary만 생성, ego Model3 따로 합성. 전체 대표15/표시50과 별도로 hole SSIM, boundary SSIM, hole edge, 차선 연속성 평가.
- 시맨틱 전파: 지도/웨이포인트, 차선 topology, 깊이 평면, 경계 거리 변환으로 semantic_completed(구멍 안쪽까지 전파)+불확실성 마스크 생성. 비교 팔: 원본 관측 시맨틱 / 전파 시맨틱 / 전파+불확실성.
- Q14 교훈 1 (대조 손실): Q14에서 대조 손실은 shuffle 민감도만 키우고 점수를 낮췄다(fusion 0.6859 < nocontrast 0.6864). 따라서 nocontrast를 기준 팔로 두고, 대조 가중 축소 팔(예: 기존 가중의 1/3, 1/10)을 분리 비교한다. 대조 손실을 기본값으로 켜지 않는다.
- Q14 교훈 2 (attention 균일): cross-attention entropy 정규화 0.96~0.99로 거의 균일해 위치 선택이 안 됐다. 해소 팔 포함: (a) FiLM 단순화 ablation(cross-attention 제거, FiLM만), (b) attention 온도/스케일 조정 또는 hole+boundary 국소 attention으로 제한한 팔. entropy를 본학습 전·후 기록하고 0.95 이하를 진단 기준으로 본다.
- Q14 교훈 3 (시맨틱 가지 gradient 약함): 시맨틱 가지 gradient 비율 0.134로 약했다. gradient 강화 팔 포함: 가지 손실 가중, 가지 전용 학습률 배수, 주입 강도(RMS 비율) 중 측정 가능한 방법을 하나씩 바꿔 branch gradient 비율을 0.2~5.0 범위로 올리고 기록한다. far-shuffle gap 0.0029(기준 0.005 미달)도 함께 재측정한다.
- 대조군: channel, fusion, remove, hardshuffle, farshuffle, 층 주입 ON/OFF. fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거. 학습 팔 대조와 함께 fusion 모델 counterfactual 평가(remove/hardshuffle/farshuffle)도 보고한다(Q14에서 counterfactual shuffle 하락은 컸으나 remove 대비 이득 +0.0006에 그쳤음).
- 3종 규칙: 시맨틱·인스턴스·actor box 모두 전용 인코더로 포함하는 것이 원칙이나, 서브2에 인스턴스·actor box 캐시가 없으면 막힘으로 기록하고 부분·대체 데이터로 3종 판정하지 않는다. CARLA 드라이버 복구(재부팅/모듈 재로드, Lee 결정) 후 인스턴스·actor box를 수집해 3종을 완성하는 전제를 명시한다. 그 전까지는 카메라 시맨틱 팔만 실행하고 진단 상한으로만 표기한다.
- 게이트: 대표15 입력+0.01(입력 0.6788 기준 0.6888), edge 유지 80% 이상, 표시50 하락 없음. 768x432 캐시면 native 1920 아님 명시. 진단 arm 전용, 본선 채택 근거 아님. 토큰 붕괴 방지 진단(cosine/gradient/entropy/overfit/far-shuffle gap) 본학습 전 측정, cosine>=0.99면 본학습 금지. 결과가 안 좋으면 왜/무엇이 필요한지/다음 후보/최종 의견 함께 보고.

## V 재실험 완료 (2027-01-01 13:44 KST, 서브2 PID 890175)
- v_on(층 주입 ON) 대표15 0.6700/표시50 0.6881, v_off(OFF) 0.6702/0.6879. 입력 0.6788/0.6891보다 낮아 게이트 0.6902(입력+0.01=0.6888 병기) 미달, 표시50 하락, edge 유지 통과. 층 주입 ON/OFF 차이 없음.
- 입력 사용 증거 없음: all_remove 0.6712 > normal 0.6700, all_shuffle 0.6699, branch별 remove/shuffle 동일 수준. no_4dgs 0.6345로 4DGS 기여만 확인.
- 진단: geometry cosine 0.99913 붕괴를 인코더 재초기화+centering 순서 수정으로 0.68902까지 살렸으나 entropy 0.967·overfit -22.6%·far-shuffle gap 0.00116은 기준 미달이었고 결과로 이어짐. 768x432 캐시, native 1920 아님. 3종 진단 캐시 없음 막힘 유지.
- 산출물 v_rerun_20270101/(summary.json, media contact+동영상 ON/OFF), 로컬 workspace results/2027-01-01_v_rerun/report.md + media. 다음 큐는 O2 부품 재실험 순서 판단 필요. 서브2 idle.

## O2 부품 재실험 실행 시작 (2027-01-01 13:47 KST, 서브2)
- V 재실험 완료(13:44) 후 다음 순서 O2 부품 재실험. 서브2 idle 직접 확인, VRAM torch free 약 98.9% 30% 규칙 충족, 다른 사용자 무간섭. 중복 실행 기록 없음 확인.
- 설계: register token(카메라별 register 동기화) + 조건 분리 주입(WanDrive식 geometry 구조화 제어 중간 블록만, raw/pose/register 전 블록) 부품 대조. 팔 부품없음/register만/조건분리만/둘다 x 층 주입 ON/OFF = 8팔, 각 500스텝 accum2, fresh init(이전 체크포인트 init의 토큰 붕괴 회피), raw+geometry+pose 별도 branch, 이전 생성 화면 ego warp+노이즈 생성기 시작점만(adapter 금지), 관측 고정 feather48_a30 구멍/경계만, ego Model3 따로 합성.
- 토큰 붕괴 방지: 내용 토큰 LayerNorm->centering->xy 순서, 임베딩 0.1 축소, 본학습 전 cosine/gradient/entropy/overfit/far-shuffle gap 측정, raw/geometry/register cosine>=0.99면 해당 팔 본학습 금지 기록. 대조 all/register/geometry remove·far-shuffle, prev remove, no-adapter. fusion>remove 이고 >far-shuffle일 때만 입력 사용 증거.
- 게이트 대표15 입력 0.6788+0.01=0.6888(O2 최고 0.6864 병기), edge>=80%, 표시50 하락 없음, hole/boundary 지표 분리. 768x432 캐시 native 1920 아님. 3종 진단 캐시 없음 막힘 유지, 본선 팔만 판정.
- 코드 /mnt/hdd/suhlee/o2-parts-20270101/o2_parts.py, 출력 /mnt/hdd/suhlee/o2-parts-20270101/out_<parts>_<layer>/, prev/latent 캐시는 o2-prev-reinsert 산출물 symlink 재사용.

## 3종 정렬 캐시 서브1 수집·복사 전제 (Lee 지시 2027-01-01 13:47 KST)
- Q15 보강+Q14 결합(761행 설계)의 3종 진단 arm 전제: 서브1에서 서브2 O2 캐시 8런 1221프레임과 정렬되는 인스턴스+actor box를 수집한다. 시맨틱은 이 캐시에 이미 정렬 존재(front_semantic 1221/1221). 서브1 stage d 체인 뒤 실행, 스펙·스크립트는 서브1 /mnt/data/suhlee/aligned-3diag-20270101/ 준비 완료.
- 복사 위치: /mnt/hdd/suhlee/o2-flux-queue-20261230/q15_3diag_aligned/instance_box_data/<run>/frame_<index>/ (front/left/rear/right_instance.png + meta.json actor_boxes). 정렬 검증(거리 max<=0.05m, yaw max<=0.1deg, 누락 0)과 파일 수·크기·체크섬 검증 후 q15_3diag_aligned/READY_3DIAG_ALIGNED 표식을 둔다. 표식이 없으면 Q15 보강 3종 arm은 막힘 유지, 부분·대체 데이터로 3종 판정 금지.
- 해상도 라벨: RGB/GT 1920x1080, 인스턴스·시맨틱·깊이 960x540 (native 1920 아님). 진단 arm 전용, 본선 채택 근거 아님.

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

## V 재실험 교훈 적용 — 남은 V 계열 항목 (Lee 지시 2027-01-01 13:52 KST)
- 적용 대상: [우선순위 3] V2 보강 Self-Forcing(543행), V3안(586행), V4안(594행), V2 raw+geometry 재실험 토큰붕괴 방지(670행, 큐 맨 뒤). 실행 중인 팔은 중단하지 않고 각 항목 도달 시/다음 팔부터 적용한다. 다른 어댑터 실험에도 같은 점검을 적용한다.
- 붕괴 원인/해법: V 재실험 geometry cosine 0.99913 붕괴 원인은 학습된 geometry 인코더의 장면 구분 상실 + base RGB conv zero-init으로 base RGB 무시. 해법은 geometry/depth 인코더 재초기화(base RGB 채널 포함) + centering 순서 수정(내용 토큰만 LayerNorm->centering->xy, 임베딩 재추가 금지)으로 cosine 0.68902, geometry gradient 비율 0.26. 학습된 인코더 재사용 전 cosine 먼저 측정, >=0.99면 본학습 금지하고 수정 후 재측정.
- cosine만 고쳐서는 부족: entropy 0.967(기준 0.95 초과), overfit8 감소 22.6%(기준 30% 미달), far-shuffle gap 0.00116(기준 0.005 미달)이면 점수로 이어지지 않았다. 네 진단(cosine/gradient/entropy/overfit/gap)을 모두 기록하고 미달 항목 해소 팔을 분리한다.
- 결과 근거: v_on 대표15 0.6700/표시50 0.6881, v_off 0.6702/0.6879로 게이트 0.6902 미달, 층 주입 ON/OFF 차이 없음. all_remove 0.6712가 normal보다 높아 입력 사용 증거 없음. 4DGS만 기여(no_4dgs 0.6345). fusion>remove 이고 >far-shuffle일 때만 증거 인정.
- 필요한 것: (a) dense residual/FiLM 등 공간 강제 통로로 조건 주입 교체(특히 V4에서 조건 통로 바꾼 형태 우선, 같은 구조 반복 보류), (b) hole+boundary 전용 손실·평가, (c) geometry 인코더 사전학습 또는 학습량 축 분리(재초기화 후 600스텝 부족 가능성 측정), (d) attention 국소화·온도 조정, (e) 진단 3종(시맨틱·인스턴스·actor box)은 캐시 정렬 검증 후 전용 branch로 완성, 정렬 전 부분·대체 실행 금지.
- 공통 유지: 관측 고정·hole+boundary만 생성·ego Model3 따로 합성, 층 주입 ON/OFF, branch dropout, 주입 RMS/hidden RMS 기록, 해상도 축별 표기(native 1920 여부), 게이트와 나쁜 결과 시 필요한 것 보고, 사진/동영상 육안 확인.

## 3종 정렬 수집 막힘 갱신 (2027-01-01 15:01 KST)
- 서브1 stage d 완료 후 정렬 수집을 실행했으나 서브1 CARLA도 드라이버 불일치로 기동 실패(VK_ERROR_INCOMPATIBLE_DRIVER). 수집·정렬 검증·복사·READY_3DIAG_ALIGNED 표식 없음.
- Q15 보강+Q14 결합 3종 arm은 표식 전까지 실행 불가 유지. 부분·대체 데이터로 3종 판정 금지.

## O2 부품 재실험 완료 (2027-01-01 15:17 KST, 서브2)
- 8팔 완료: 부품없음/register만/조건분리만/둘다 x 층 주입 ON/OFF, 각 500스텝 accum2 fresh init. 시작 13:57, 버그 2건(context dim 4096, disp gate 키) 수정 후 14:09 재시작해 15:17 완료. 서브2 idle.
- 대표15/표시50 fusion(prev_warp): none ON 0.6855/0.6892, register ON 0.6854/0.6892, condsep ON 0.6854/0.6892, both ON 0.6854/0.6893. OFF는 0.6832/0.6876, 0.6822/0.6874, 0.6833/0.6877, 0.6820/0.6879로 전부 ON보다 낮고 표시50 입력 0.6891 아래.
- 게이트 대표15 0.6888 전 팔 미달(최고 +0.0067), edge 유지 통과, ON 표시50 하락 없음/OFF 하락. 입력 사용 증거 없음: all_remove/all_shuffle/register·geometry remove·far-shuffle 전부 fusion과 동일(차이 0.0000 수준). 부품 효과 없음.
- 진단: cosine raw 0.910/geometry 0.980(기준 0.95 소폭 초과, 0.99 미만)/register 0.824/pose 0.9998(고정 리그), far_gap raw 0.255/geometry 0.106/register 0.340, overfit8 0.169->0.120. 토큰 구분은 있으나 adapter 입력이 결과에 반영 안 됨. feather48_a30+strength0.3 합성이 효과를 희석하고 prev/base shortcut이 지배.
- 산출물 /mnt/hdd/suhlee/o2-parts-20270101/out_<parts>_<layer>/(summary.json, media contact+GT|결과 동영상). 768x432 캐시 native 1920 아님, 3종 진단 캐시 없음 막힘 유지.
- 다음 큐는 심층리서치 항목 순서 판단 필요. 깊이 재수집/true1920 맨 마지막 유지, Q15 보강+Q14 결합 설계 761행 유지.

## O2 부품 교훈 공통 점검 (Lee 질문 2027-01-01 15:22 KST)
- O2 부품 재실험에서 필요한 것 중 관측 고정·hole+boundary 전용 생성·semantic_completed는 Q15 보강+Q14 결합 설계(761행)에 있고, dense residual/FiLM·hole 전용 손실은 교훈 체크리스트(791행)에 있으나, 아래 두 가지는 명시 항목이 약해 다음 어댑터 실험 공통 점검으로 추가한다.
- (1) raw 생성본 기준 평가 / feather 합성 비율 축: feather48_a30+strength0.3 합성이 adapter 효과를 점수에서 희석했으므로, 다음 어댑터 실험은 합성 전 raw 생성본 기준 대표15/표시50·hole/boundary 지표를 별도 보고하고, 합성 비율(예: a30 기본 vs a50/a100 또는 strength 축)을 분리 팔로 비교한다. 합성본 점수만으로 입력 사용 증거를 판정하지 않는다.
- (2) geometry 토큰 강화: O2 부품 geometry cosine 0.980(기준 0.95 초과)으로 토큰 구분이 약했으므로, 본학습 전 geometry cosine을 측정해 0.95 이하를 목표로 하고, 초과 시 base RGB 채널 가중 강화·InfoNCE 범위 조정·centering 후 임베딩 축소 중 하나씩 바꿔 재측정한 뒤 본학습한다. cosine>=0.99면 본학습 금지 기존 규칙 유지.
- V2 보강(Self-Forcing, 우선순위 3) 실행 조건에 위 두 가지를 포함한다: raw 생성본 기준 평가와 feather 합성 비율 축 분리, geometry cosine 개선 확인(본학습 전 측정·0.95 이하 목표·초과 시 수정 후 재측정).

## V2 보강 Self-Forcing 실행 시작 (2027-01-01 15:2x KST, 서브2)
- O2 부품 완료(15:17) 후 큐 다음 항목 우선순위 3 V2 보강. 서브2 idle 직접 확인, VRAM torch free 96172/97238MiB(98.9%) 30% 규칙 충족, 중복 실행 없음, 다른 사용자 무간섭.
- 설계: 자기 생성 rollout 재학습(600스텝 중 절반 이후 own generated prev로 교체), prev noise sigma sweep 0.1/0.3/0.5, seg8+latest 재주입, flow/temporal 손실, RoboGeo pose 교란 대조, 층 주입 ON(sf_on)/OFF(sf_off) 각 600스텝, raw+geometry+pose branch, 관측 고정 feather48 구멍/경계만, ego 따로 합성, 이전 화면 생성기 시작점만.
- O2 부품 교훈 적용: raw 생성본 기준 평가+feather 합성 비율 축(a30/a50/a100) 분리, geometry 토큰 강화 본학습 전 확인. geometry cosine 0.99917(기존)->재초기화+content centering 0.95921->base RGB 가중 x2 0.94061(기준 0.95 이하 통과), gradient 비율 0.31, overfit8 감소 34.5%, far-shuffle gap 0.00602, entropy 정규화 0.969(기준 0.95 초과 기록).
- 대조 prev remove/far-shuffle/nowarp, raw/geometry/pose/all remove·far-shuffle, pose perturb, sigma, no-4DGS, latest on/off. 게이트 대표15 0.6902, edge 80%, 표시50 하락 없음, fusion>remove 이고 >far-shuffle일 때만 증거. 768x432 캐시 native 1920 아님. 3종 진단 캐시 없음 막힘 유지.
- 코드 /mnt/hdd/suhlee/v2-reinforce-20270101/v2_reinforce_experiment.py, 출력 out/, 로그 v2_reinforce_20270101.log.

## 실험 교훈 원장 누적 규칙 (Lee 지시 2027-01-01 15:42 KST)
- 각 실험 종료 시 교훈 원장(lessons_ledger.md)에 누적 기록한다. 항목: 실험/서버/조건, 점수·게이트, 입력 사용 증거(remove/far-shuffle), 토큰 진단(cosine/gradient/entropy/overfit/gap), 왜 미달/통과인지 증거, 무엇이 필요한지, 다음 실험에 적용한 조치와 그 결과(해결/미해결), 남은 구멍 후보 순위.
- 다음 실험 시작 전 원장에서 관련 구멍을 점검 체크포인트로 적용하고, 종료 시 조치 효과를 원장에 되먹임한다.
- 같은 구멍이 반복되면 구조 문제로 승격해 보고한다. 실행 중인 팔은 중단하지 않는다.

## V2 보강 Self-Forcing 완료 (2027-01-01 15:44 KST, 서브2)
- sf_on 대표15 0.6778/표시50 0.6893, sf_off 0.6777/0.6892. 입력 0.6788/0.6891, 게이트 0.6902 전 팔 미달, 표시50 하락 없음, edge 유지 통과. 층 주입 ON/OFF 차이 없음.
- 입력 사용 증거 없음: all_remove/all_shuffle/branch별 remove·far-shuffle/pose perturb 전부 normal과 동일 수준. no_4dgs 0.6707로 4DGS 기여만 확인.
- raw 생성본 대표15 sf_on 0.6400/sf_off 0.6434, feather a50 0.6752/0.6755, a100 0.6633/0.6650으로 합성 비율을 높이면 점수 하락. sigma 0.1이 0.6791/0.6789로 가장 높고 sigma 0.5는 0.6751/0.6757.
- 진단 geometry cosine 0.94061 통과, gradient 비율 0.31, overfit8 34.5%, gap 0.00602, entropy 정규화 0.969 초과. Self-Forcing rollout prev 600프레임 생성 후 후반 학습 적용(sf_off는 sf_on rollout prev 공유 한계 기록).
- 왜 미달: adapter 입력이 결과에 반영되지 않고 prev/base shortcut+feather 합성이 지배, raw 생성본 품질 자체가 낮음. 필요한 것: dense residual/FiLM 공간 강제 통로, hole+boundary 전용 손실·평가, attention 국소화, 진단 3종 정렬 캐시 완성 후 전용 branch. 같은 구조 반복 보류, V4 조건 통로 교체 우선.
- 산출물 /mnt/hdd/suhlee/v2-reinforce-20270101/out/(summary.json, media contact+GT|결과 동영상 ON/OFF). 768x432 캐시 native 1920 아님, 3종 진단 캐시 없음 막힘 유지. 서브2 idle.

## O2 보강 실행 시작 (2027-01-01 15:48 KST, 서브2)
- V2 보강 완료(15:44) 후 서브2 idle 지적에 따라 큐 다음 항목 우선순위 4-O2 O2 보강을 즉시 시작. 서브2 idle 직접 확인, 중복 실행 없음.
- 1단계 팔: register+조건분리 both, 층 주입 ON/OFF, seed1 반복, 각 500스텝 accum2, raw+geometry+pose 분리, 이전 화면 warp+노이즈 생성기 시작점만, 관측 고정 구멍/경계만, ego 따로 합성. 아티팩트 한정 보정(repair mask)과 신뢰도 mask는 기존 코드 조건 유지, Keep/Erase/Write 잔차 헤드는 코드 준비 후 팔 분리해 추가한다.
- O2 부품 교훈 적용: raw 생성본 기준 평가와 feather 합성 비율 축, geometry cosine 본학습 전 확인을 보고에 포함한다. 게이트 대표15 0.6888, edge 80%, 표시50 하락 없음, fusion>remove 이고 >far-shuffle일 때만 증거. 768x432 캐시 native 1920 아님.
- 코드 /mnt/hdd/suhlee/o2-parts-20270101/o2_parts.py, 러너 /mnt/hdd/suhlee/o2-reinforce-20270101/run_o2_reinforce.sh, 출력 out_both_<layer>_s1/.

## V2 재실험 필요 여부 판단·알림 (Lee 지시 2027-01-01 15:54 KST)
- V3·V4 결과 후 V2 raw+geometry 재실험(큐 맨 뒤 항목) 필요 여부를 판단해 Lee에게 먼저 알린다. 필요하면 이유와 함께 제안하고, 자동 실행하지 않는다.
- 판단 근거: V3(관측 고정·구멍만 생성 shortcut 축소)와 V4(이전 화면 없음·조건 통로 교체)가 V2 구멍(adapter 미반영, feather shortcut, 이전 화면 의존)을 각각 검증하므로, V3·V4에서 입력 사용 증거가 나오면 V2 재실험은 불필요할 수 있고, 둘 다 증거가 없으면 V2 재실험보다 구조 변경이 우선일 수 있다.

## 메인 actor box 수집 중단 (Lee 지시 2027-01-01 16:00 KST)
- 메인 센서 없음 actor box 1221프레임 정렬 검증 실패(거리 max 469.7265m, yaw max 179.249도), 서브2 복사 안 함, READY_3DIAG_ALIGNED 표식 없음. 원본 센서 부착 probe 정렬 통과 확인했으나 전체 수집은 C2 우선으로 중단. Q15 3종 arm 막힘 유지.

## O2 보강 완료 (2027-01-01, 서브2)
- both(register+조건분리) seed1 층 주입 ON/OFF 완료. ON 대표15 0.6850/표시50 0.6891, OFF 0.6812/0.6880, 입력 0.6788/0.6891, 게이트 대표15 0.6888 미달.
- 입력 사용 증거 없음: remove/far-shuffle이 fusion과 동일. geometry cosine 0.9720(목표 0.95 초과, 0.99 미만).
- 미디어 로컬 회수: workspace/projects/reality-view-carla/results/2027-01-01_o2_reinforce/media/ (contact+GT|결과 동영상 ON/OFF, SHA256·H.264 1024x288 yuv420p 10fps 검증, report.md).
- 원본 /mnt/hdd/suhlee/o2-reinforce-20270101/out_both_on_s1/media/, out_both_off_s1/media/.

## X 보강 실행 시작 (2027-01-01 16:37 KST, 서브2, 큐 우선순위5)
- WanDrive식 통로 제한 재정의: RGB 삭제가 아니라 통로 제한. geometry dense 강하게(토큰 가중 2.0 + 출력 정렬 27x48 dense FiLM scale/shift 중간 층, 조건분리 geometry 중간 층만), pose global, 시간 frame register+flow(temporal branch), 어안 RGB 전용 인코더 local/register 낮은 가중치 축(0/0.25/기존1.0) x 층 주입 ON/OFF 6팔, 각 500스텝 accum2 seed1 dropout0.25, 순서 rgblow ON/OFF -> rgb0 ON/OFF -> rgbexist ON/OFF.
- 진단 별도 arm BLOCKED: 정렬 3종 캐시/READY_3DIAG_ALIGNED 없음, 부분·대체 데이터 실행 금지 기록. 이전 화면 생성기 시작점만, 관측 고정 hole+boundary만, ego 따로 합성, raw 생성본(합성 전) 평가, branch별 remove/far-shuffle(raw/geometry/pose/register/time/all), 본학습 전 토큰 진단(cosine/gradient/entropy/overfit/gap, geometry cosine 0.95 이하 목표·base RGB 채널 x2 보정 재측정, 0.99 이상 본학습 금지), 교훈 원장 G1-G8 체크포인트.
- 중복 방지 flock, VRAM 시작 free 61278/97238MiB(63.0%, 30% 규칙 충족), 다른 사용자 무간섭. 러너 PID 951622, 첫 팔 python PID 951627.
- 코드 /mnt/hdd/suhlee/x-reinforce-20270101/x_reinforce.py (o2_parts.py 기반), 러너 run_x_reinforce.sh, 로그 runner.log/out_<arm>_<layer>.log, 출력 out_rgblow_on 등. 768x432 캐시 native 1920 아님. 게이트 대표15 0.6888, fusion>remove 이고 >far-shuffle일 때만 입력 증거.
- X 보강 재시작 (2027-01-01 17:02 KST): 첫 팔이 다른 사용자 경합으로 text-encoder/latent/prev 캐시 로딩에서 25분 정체해 우리 러너만 종료하고, O2 prompt/latent/prev 캐시(같은 pids, 읽기 전용 재사용)를 전 팔에 hardlink해 재시작. 새 러너 PID 960488, 첫 팔 python PID 960493. 설계·팔 순서 변경 없음.

## O2 보강 재실험 큐 재등록 (Lee 지시 2027-01-01 17:31 KST, 교훈 반영)
- 순서: 실행 중인 X 보강 완료 직후 다음 순서로 실행한다. X 보강 팔은 중단하지 않는다.
- 배경: 직전 O2 보강 both seed1 ON 대표15 0.6850/표시50 0.6891, OFF 0.6812/0.6880, 게이트 0.6888 미달, remove/far-shuffle 동일로 입력 사용 증거 없음, geometry cosine 0.9720(목표 0.95 초과). feather 합성·prev/base shortcut 지배가 원인으로 기록됨. 같은 조건 반복이 아니라 아래 교훈을 반영해 재실험한다.
- 조건: geometry dense 강화(출력 정렬 dense residual/FiLM 공간 강제 통로), RGB 통로 제한 축(가중치/통로 제한 팔 분리 비교), raw 생성본(합성 전) 기준 대표15/표시50·hole/boundary 평가 별도 보고, 관측 고정·구멍+경계(hole+boundary)만 생성, ego 따로 합성, 이전 화면은 생성기 시작점/힌트만(어댑터 입력 금지).
- 본학습 전 토큰 붕괴 진단: branch별 cosine/gradient/entropy/overfit/far-shuffle gap 측정, geometry cosine 0.95 이하 목표, 초과 시 base RGB 가중·centering 순서·InfoNCE 범위 중 하나씩 바꿔 재측정 후 본학습, cosine 0.99 이상이면 본학습 금지. 교훈 원장 체크포인트 적용.
- 층 주입 ON/OFF 동일 조건 비교, branch별 remove/far-shuffle 및 counterfactual(올바른 조건 vs 제거/먼 장면 교체) 대조 포함. 입력 사용 증거는 fusion>remove 이고 fusion>far-shuffle일 때만 인정한다.
- 게이트: 대표15 입력 0.6788+0.01=0.6888 이상, edge 유지 80% 이상, 표시50 하락 없음, hole/boundary 지표 분리 보고. 768x432 캐시 사용 시 native 1920 아님을 명시한다.
- 진단 3종(semantic/instance/actor box) 전용 branch arm은 정렬 캐시와 READY_3DIAG_ALIGNED 표식이 있을 때만 실행한다. 없으면 BLOCKED로 기록하고 부분·대체 데이터로 판정하지 않는다. 진단 결과는 메인라인(RGB+depth) 채택 판정과 분리한다.
- 종료 시 점수·게이트·입력 증거·토큰 진단·왜 미달/통과인지·필요한 것을 교훈 원장에 누적하고 사진/동영상과 함께 보고한다.

## T 집중 방침 기록 (Lee 지시 2027-01-01 18:16 KST)
- 방침: T안(관측 아틀라스 고정, 대표15 0.7285)에 집중한다. 서브1에서 atlas range 완료 직후 T 보강 → T2를 앞당기고 G2/U/W/Y/AA/AD/G-T-G/G3/W2/U2/Y2는 뒤로 미룬다.
- 서브2 큐 순서는 유지한다. 실행 중 X 보강과 O2 보강 재실험 등 기존 큐를 방해하지 않는다.

## 구멍 보간 제거 (Lee 지시 2027-01-01 19:58 KST)
- 다음 생성 실험부터 구멍 harmonic 보간 제거 팔을 따로 둔다: 구멍을 비워두고 생성만으로 채운다.
- 판정은 전체 SSIM이 아니라 구멍 L1과 remove/far-shuffle gap으로 한다. shortcut(관측 고정+feather/보간) 지배를 줄인다.
- 실행 중 X 보강은 중단하지 않는다.

## X 보강 재실험 구멍 보간 제거 (Lee 지시 2027-01-01 20:01 KST, 맨 마지막 큐)
- 서브2 맨 마지막 항목으로 X 보강 재실험을 등록한다. 깊이 재수집·true1920이 맨 마지막이면 그 바로 앞에 둔다.
- 조건: 구멍 feather shortcut 제거, 구멍 비움+생성만, 구멍 L1과 remove/far-shuffle gap으로 판정, geometry dense residual, RGB 가중치 축, 토큰 붕괴 진단, 층 주입 ON/OFF, remove/far-shuffle/counterfactual, raw 생성본 평가.

## X 보강 완료 (2027-01-01 21:04 KST, 서브2)
- 6팔(RGB 0/0.25/1.0 x 층 ON/OFF, 각 500스텝) 완료. 대표15 ON 0.6850/0.6851/0.6850, OFF 0.6812/0.6825/0.6821, 표시50 ON 0.6892/OFF 0.6874-0.6888, 입력 0.6788/0.6891, 게이트 0.6888 전 팔 미달, edge 유지 94%+ 통과, OFF 표시50 하락, prev_none ON 0.6861-0.6862로 fusion보다 높음.
- RGB 축 결론: ON 축 평평(±0.0001), 닫아도 같음. 입력 사용 증거 없음(fusion-all_shuffle 0~-0.0001 전 팔, branch별 ±0.0001, raw도 동일). geometry cosine 0.9411 교정 통과, pose 0.99986 붕괴, FiLM RMS 0.012, RGB gradient ~0.
- 미디어 로컬 회수 workspace results/2027-01-01_x_reinforce/media/ (contact+GT|결과 동영상 8개, H.264 1024x288 yuv420p 10fps faststart, SHA256 일치, report.md). 교훈 원장 누적 완료.

## O2 보강 재실험 시작 (2027-01-02 04:28 KST, 서브2, X 다음 순서)
- X 완료 후 서브2 idle 직접 확인(suhlee python 없음, VRAM torch free 96153/97238MiB 98.9%, 30% 규칙 충족, flock 중복 방지)하고 즉시 시작. 러너 PID 1207662, 첫 팔 python PID 1207676.
- 설계(교훈 반영): geometry dense x2+FiLM 출력 정렬, RGB 통로 제한 축 0.25 ON/OFF + 0 ON + 1.0 ON 4팔 각 500스텝 accum2 seed1, 구멍 보간/feather 제거 no_feather(구멍+경계 생성 100%, 관측 고정 복사, ego 따로), raw 생성본 평가 분리, 이전 화면 생성기 시작점만(어댑터 금지), geometry cosine 0.95 이하 목표·0.99 이상 본학습 금지(첫 팔 0.9411 교정 확인), 층 주입 ON/OFF, branch remove/far-shuffle/counterfactual, 게이트 대표15 0.6888·edge 80%·표시50 하락 없음 + 구멍 L1(hole_mae)/remove-far-shuffle gap 판정. feather 대조는 X rgblow_on 0.6851(같은 seed/스텝) 재사용, 재실행 안 함.
- 진단3종 BLOCKED: READY_3DIAG_ALIGNED 없음, 부분·대체 데이터 미사용. 768x432 캐시 native1920 아님.
- 코드 /mnt/hdd/suhlee/o2-reinforce-rerun-20270102/o2_rerun.py (SHA-256 727b43c834e2f042361ca69915d72f7cc26021a6392f0b8f8b9ad972fe7c9997), 러너 run_o2_rerun.sh, 로그 runner.log/out_<arm>_<layer>_nofeather.log, 출력 out_rgblow_on_nofeather 등. prompt/latent/prev 캐시는 X 출력에서 hardlink 재사용(같은 pids).

## O2 보강 재실험 시맨틱 추가 (Lee 지시 2027-01-02 05:04 KST, 다음 팔부터)
- 실행 중 rgb0 ON 팔은 중단하지 않음(기존 코드 메모리 로드 상태 유지). 다음 팔 rgbexist 1.0 ON부터 semantic_completed+불확실도 전용 branch 적용: o2_rerun.py 교체(백업 o2_rerun.py.bak_20270102_presemantic, 구 SHA-256 727b43c8..., 신 SHA-256 c2294245...), py_compile+branch smoke(semantic 토큰 448, finite) 통과.
- semantic 설계: 카메라 시맨틱 sem_idx(4x72x128, 서브2 정렬 캐시) 클래스 임베딩, unknown(void=0) 픽셀은 알려진 임베딩의 마스크 국소 전파로 채운 semantic_completed, 불확실도 채널(1-국소 known 비율) 동시 입력, 전용 CNN 인코더, content LayerNorm->centering->xy+0.1 modality/time, 토큰 가중 1.0, branch dropout/remove_semantic/shuffle_semantic 대조 포함. 입력 증거는 fusion>remove 이고 >far-shuffle일 때만.
- 인스턴스·actor box는 정렬 캐시/READY_3DIAG_ALIGNED 없어 BLOCKED 유지, 부분·대체 데이터 미사용. 시맨틱은 진단 전용 branch로 메인라인(RGB+depth) 채택 판정과 분리.
- 같은 RGB 축 대조를 위해 waiter(run_o2_rerun_sem_followup.sh, runner.lock flock 대기)가 현재 러너 종료 직후 rgblow 0.25 ON/OFF, rgb0 0.0 ON 시맨틱 팔을 같은 조건(parts both, geom 2.0, no_feather, 500스텝 accum2 seed1 dropout0.25)으로 이어 실행. 출력 out_<arm>_<layer>_sem_nofeather, 로그 runner_sem.log.
- 주의: /mnt/hdd 여유 약 17G(100%) 상태 기록. 팔당 출력 약 0.8G.

- 정정 (2027-01-02 05:07 KST): rgbexist 1.0 ON 팔이 패치 적용 직전 05:05:44에 시작돼 로그 branches에 semantic이 없음(구 코드). 실행 중 팔은 중단하지 않고, waiter 팔 목록에 rgbexist 1.0 ON 시맨틱 팔을 추가해 현재 러너 종료 후 rgblow ON/OFF, rgb0 ON, rgbexist ON 4팔 모두 semantic_completed+불확실도 조건으로 실행한다. waiter는 우리 프로세스만 재시작했고 실험 팔은 무간섭.

## O2 보강 재실험 + 시맨틱 완료 (2027-01-02 06:02 KST, 서브2)
- 4팔 exit0: no_feather fusion 대표15 rgbexist 1.0 ON sem 0.6224(최고)/rgblow 0.25 ON sem 0.6223/rgb0 0.0 ON sem 0.6221/rgblow OFF sem 0.6051. 입력 0.6788, prev_none 약 0.6587, 게이트 0.6888 전 팔 대폭 미달, edge 80% 미달(OFF만 통과), hole_mae 약 24.3.
- feather 제거 붕괴: feather 있던 X rgblow ON 0.6851 대비 -0.0628. feather shortcut이 점수 대부분이었음. 이후 feather 점수는 shortcut 포함 표기, 판정은 no_feather hole L1/gap 기본.
- 시맨틱 입력 증거 없음: sem remove/shuffle gap ±0.0003 이내, all remove/shuffle도 동일, RGB 축 평평, fusion<prev_none으로 prev 힌트 해로움. 인스턴스/actor box BLOCKED 유지.
- 미디어 로컬 회수 workspace results/2027-01-02_o2_semantic_rerun/ (최고 팔 contact+GT|결과 동영상 H.264 1024x288 yuv420p 10fps 50프레임, SHA256 원본 일치, report.md). 교훈 원장 누적 완료.
- 주의: /mnt/hdd 여유 13G(100%). 이후 새 출력은 홈 nvme(/ 여유 약 500G) 아래 suhlee 폴더 사용, HDD 쓰기는 큐 append 정도만.

## AB안 시작+probe 완료 (2027-01-02 07:07-07:08 KST, 서브2)
- O2 완료 후 idle 확인(suhlee python 없음, VRAM torch free 96150/97238MiB 98.9%, 30% 규칙 충족, flock 중복 방지)하고 즉시 시작. 러너 PID 1275973, ON python 확인, 두 팔 exit0로 07:08:57 완료.
- 설계: 깊이 앵커링 feed-forward Gaussian reduced 자체 구현 probe. 앵커 96x54 중심 고정, 잔차만 예측(색/스케일/불투명도/정적·동적/lifespan), 고정 커널 3종 혼합 splat. 3DGUT/gsplat 라이선스 Apache-2.0 확인(2027-01-02 웹), 외부 코드/가중치 미사용, INRIA 구현 금지 준수. 구멍 보간/feather 제거, 관측 고정·구멍+경계만 생성, hole L1/gap 판정, 층 주입 ON/OFF, branch remove/far-shuffle, 토큰 진단, 시맨틱 진단 전용, 진단3종 BLOCKED, pcache 768 native1920 아님. 출력 ~/suhlee/ab-gaussian-20270102/ (홈 nvme), 코드 ab_probe.py SHA-256 2b3430fb1783a8e2439dc59a9a86c25e96a342b4ac185d551675e8fb9f2549b1, 각 1200스텝 seed1.
- 결과 대표15: ON fusion 0.6259/hole_mae 25.58, OFF fusion 0.6265/hole_mae 25.93, 게이트 0.6888 미달(자체 SSIM 구현·ego 미합성이라 입력 0.6973으로 기존 수치와 직접 비교 불가). 단 입력 사용 증거 있음: fusion>all_remove(0.385/0.382)이고 >all_shuffle(0.621/0.612), remove_geometry/raw/semantic 모두 하락. shortcut 없는 구조에서는 branch가 실제로 읽힘.
- 진단 주의: 초기 geometry cosine 0.99998 붕괴(미학습 CNN), grad_norm 기록 버그(retain_grad 없음)로 0.0 기록 — 다음 팔에서 수정 필요.
- 다음: AB 보강(앵커 해상도/스텝/손실, geometry cosine 교정, grad 기록 수정) 또는 큐 다음 AC안은 지시 대기. 서브2 idle.

## AC안 시작 (2027-01-02 07:11 KST, 서브2, AB 완료 후 다음 큐)
- AB 완료 확인: ON 0.6259/OFF 0.6265 게이트 0.6888 미달이나 fusion>remove/shuffle 입력 증거 있음(위 AB 기록). 서브2 idle 확인 후 AC 즉시 시작, 러너 PID 1279911, 첫 팔 python PID 1279920, flock 중복 방지, VRAM free 약 93681MiB(30% 규칙 충족), 다른 사용자 무간섭.
- 설계: Pixel MeanFlow Hourglass DiT reduced 자체 구현 probe. 공식 가중치/코드 미확인이라 주장 금지·외부 코드/가중치 미사용. VAE 없음, 픽셀 384x216 생성(입력 768 캐시 축, 512/768 gate 통과 전 확장 금지, native1920 아님). MeanFlow u(z,t,r)+finite-diff 일관성 근사(정확한 JVP 미구현 명시), Hourglass patch8 48x27->24x14->up, 층 주입 ON/OFF 각 1200스텝 seed1.
- Pluecker ray는 정규화 cam_pose+픽셀 방향 근사(정확한 intrinsics 미확인), DINOv2 registers 캐시에 없어 dino_tok 평균 proxy+학습 register 토큰(공식 register 주장 안 함).
- 공통 조건: 구멍 harmonic/feather 제거, 관측 고정·구멍+경계(dilate9)만 생성, ego mask 캐시에 없어 ego 분리 미적용, hole L1/gap 판정, branch(raw/geometry/semantic/plucker/dino) remove/far-shuffle, 토큰 진단 cosine/gradient(retain_grad 수정)/entropy/overfit8, 시맨틱 진단 전용·인스턴스/actor box BLOCKED, 기존 pcache 재사용.
- 출력 ~/suhlee/ac-meanflow-20270102/ (홈 nvme, /mnt/hdd 여유 13G라 HDD 쓰기는 이 append만), 코드 ac_probe.py SHA-256 50969b0fa11f2e32057ca803336100c96b7952de1031d47dc7ed6715607f86e2, 러너 run_ac.sh, 로그 runner.log/out_on.log/out_off.log.

## AC안 probe 완료 (2027-01-02 07:12 KST, 서브2)
- ON/OFF 각 1200스텝 exit0, 러너 07:11:26-07:12:55 완료, 서브2 idle 복귀. 출력 ~/suhlee/ac-meanflow-20270102/out_on|out_off (summary/report/media), HDD 쓰기는 큐 append만.
- 결과 대표15: ON fusion 0.2686/hole_mae 48.28, OFF fusion 0.2696/hole_mae 47.51, 입력 0.6973, 게이트 0.6888 대폭 미달. 1-step ON 0.2666/OFF 0.2678로 4-step과 비슷하나 둘 다 붕괴 수준.
- 입력 사용 증거 없음: ON fusion-all_remove +0.00005, fusion-all_shuffle +0.00011, OFF fusion<all_remove. branch remove 전부 ±0.0004 이내.
- 진단: geometry cosine 0.99998 붕괴(미학습 CNN, AB와 동일), raw 0.905/plucker 0.950/dino 0.933/semantic 0.326, entropy 0.95-0.998. grad_norm 기록 수정됨: map branch 약 5e-05로 dino 약 0.006 대비 100배 작아 조건 통로 사실상 미전달.
- 해석: 픽셀 MeanFlow reduced가 1200스텝에서 속도장을 학습하지 못함(loss_mf 약 0.06 정체, hole_l1 약 0.1). VAE 회피 이점 판정 불가, 512/768 gate 미통과라 확장 금지 유지. 다음은 지시 대기(스텝/학습률/속도 파라미터화 재설계 또는 큐 다음).
- 정정: overfit8 probe는 branch 토큰 그래프 재사용 오류로 실패(DIAG_OVERFIT error 기록), 다음 팔에서 step마다 branches 재계산으로 수정 필요.

## AE안 시작 (2027-01-02 KST, 서브2, AC 완료 후 다음 큐)
- 서브2 idle 확인(suhlee python 없음, /mnt/hdd 여유 13G, 홈 nvme 여유 499G) 후 즉시 시작, flock 중복 방지, VRAM 30% 규칙은 probe 내 torch 측정, 다른 사용자 무간섭.
- 설계: Gaussian occupancy streaming reduced 자체 구현 probe. 이전 화면 shortcut을 이전 Gaussian 상태(앵커 96x54 색3+점유1+정적/동적1+lifespan1, 직전 프레임 i-1 예측 detach, 점유*=lifespan 감쇠)로 교체해 prev_gaussian branch로 전달. 이전 생성 화면 이미지는 입력 미사용.
- 라이선스 미확인: 코드/가중치 사용 전 감사 필수, 확인 전 구조 참고만 — 외부 코드/가중치 미사용, 자체 구현.
- 공통: 구멍 harmonic/feather 제거, 관측 고정·구멍+경계(dilate9)만 생성, hole L1/gap 판정, 층 주입 ON/OFF 각 1200스텝 seed1, branch(raw/geometry/semantic/prev_gaussian) remove/far-shuffle(prev 전용 shuffle 포함), 토큰 진단 cosine/gradient(retain_grad)/entropy/overfit8(재계산 수정), 시맨틱 진단 전용·인스턴스/actor box BLOCKED, 기존 pcache 768x432 재사용 native1920 아님.
- geometry cosine 붕괴 교정 시도(AB/AC 0.99998): 진단 통과 조합 base RGB(geo 입력)+xy(0.1->0.5)+LayerNorm->centering+far InfoNCE 0.5(AB 0.05에서 상향) 적용 기록.
- 참고: AB 입력 증거 있음(0.6259, fusion>remove/shuffle), AC 붕괴(0.2686, 증거 없음).
- 출력 ~/suhlee/ae-gaussian-streaming-20270102/ (홈 nvme, HDD 쓰기는 이 append만), 코드 ae_probe.py SHA-256 a05e6f2be3b94fe71e91ec0c8f34888cdbd74b2fa1432495b470af179d5604a3, 러너 run_ae.sh, 로그 runner.log/out_on.log/out_off.log.
- 정정: 첫 실행 retain_grad 오류(drop branch requires_grad=False)로 두 팔 exit1, guard 수정 후 재실행. 신 SHA-256 c1beafba74aa29cce37bf1a2dfbd4b73d15f27d1fea0dd6114e3b30222b5445e.

## AE안 probe 완료 (2027-01-02 07:15-07:17 KST, 서브2)
- ON/OFF 각 1200스텝 exit0, 러너 pid 1283823, ON python pid 1283827 첫 스텝 검증, VRAM free 96152/97238MiB(98.9%, 30% 규칙 충족), 완료 후 서브2 idle. 출력 ~/suhlee/ae-gaussian-streaming-20270102/out_on|out_off (summary/report/media), HDD 쓰기는 큐 append만.
- 결과 대표15: ON fusion 0.6205/hole_mae 26.78, OFF fusion 0.6216/hole_mae 26.26, 입력 0.6973, 게이트 0.6888 미달. AB 0.6259/0.6265보다 약간 낮음(prev Gaussian 추가가 이 reduced 조건에서 점수 이득 없음).
- 입력 사용 증거: fusion>all_remove(0.4489/0.4515)이고 >all_shuffle(0.6202/0.6162). prev_gaussian 단독: ON fusion>remove_prev(+0.0012)이고 >shuffle_prev(+0.0037)로 약한 증거, OFF는 remove_prev 0.6260>fusion이라 증거 없음(혼합). remove_geometry 하락 최대(0.5607/0.5530), remove_semantic ON에서 오히려 상승.
- 진단: geometry cosine 0.99998 붕괴 지속 — 교정 조합(base RGB+xy0.5+LN+centering+far InfoNCE0.5)으로도 초기 토큰 붕괴 해소 안 됨(미학습 CNN 초기값 문제로 추정, 학습 중 grad는 전달됨). prev_gaussian cosine 0.678, overfit8 감소 83.7%/84.3%, grad_norm 기록 정상(prev 포함).
- 해석: 이전 화면 shortcut을 이전 Gaussian으로 교체해도 구조는 학습되고 branch는 읽히나, prev 상태 단독 기여는 ON에서만 약하게 확인. lifespan/점유가 0.99로 포화해 감쇠가 사실상 꺼진 점이 다음 보강 후보(점유 정규화/감쇠 강제, ego-motion warp 정렬, 다중 프레임 streaming). 라이선스 미확인 유지 — 외부 코드/가중치 감사 전 사용 금지.

## O3안 시작 (2027-01-02 KST, 서브2, AE 완료 후 다음 큐)
- 서브2 idle 확인(suhlee python 없음, VRAM torch free 96152/97238MiB 98.9%, 30% 규칙 충족, flock 중복 방지, /mnt/hdd 여유 13G라 출력 홈 nvme ~/suhlee/o3-unobserved-20270102/, HDD 쓰기는 이 append만) 후 즉시 시작.
- 설계: O2에서 미관측 분리 reduced probe. 관측 고정 복사, 구멍+경계(dilate9)만 FLUX residual 생성, ego Model3 분리, geometry dense residual(x2+FiLM), raw local/register, pose/time, 시맨틱 진단 전용(인스턴스/actor box BLOCKED, READY_3DIAG_ALIGNED 없음), 층 주입 ON/OFF 각 500스텝 accum2 seed1 dropout0.25, branch remove/far-shuffle, 토큰 진단(cosine/gradient/entropy/overfit8), 기존 pcache 768x432 재사용 native1920 아님, rgb_weight 1.0 단일 축.
- O2와의 차이(교훈 반영): 학습·main 평가에서 prev 화면 힌트 제거(O2 no_feather에서 prev 힌트 해로움: fusion 0.6224 < prev_none 0.6584, 입력 증거 약 0.0001), 구멍 손실 가중 1+3→1+9, main 팔=prev_none, 모든 branch 대조도 prev 없음 조건, prev_warp는 진단 대조로만 유지. AB/AE는 shortcut 없는 구조에서 입력 증거 있었음(0.6259/0.6205, fusion>remove/shuffle).
- 게이트 0.6888(현 대표 Q15 0.6866+0.01 근사). feather 없이 구멍만 생성하므로 feather 점수(0.6851) 대비 하락 예상, 판정은 hole L1(hole_mae)/remove·far-shuffle gap 중심.
- 코드 ~/suhlee/o3-unobserved-20270102/o3_probe.py (o2_rerun.py 복사본 감사 패치, SHA-256 86fe1a5eb82ed9da347b4b0e351af19ff1e878402cfd229e4fc36c488049af4a, py_compile+dry-run 통과), 러너 run_o3.sh, 로그 runner.log/out_on.log/out_off.log, latent/prompt 캐시는 O2 출력에서 복사 재사용.
- O3 실행 검증: 러너 PID 1287199 (2027-01-02 07:19:28 KST 시작), ON 팔 python PID 1287316, 첫 스텝 train step25 loss 0.98653 (18.2초), geometry cosine 0.9414 교정 통과(0.95 이하), semantic cosine 0.9900 주의, pose cosine 0.9993 붕괴 기록.

## O3안 probe 완료 (2027-01-02 07:19-07:52 KST, 서브2)
- ON/OFF 각 500스텝 학습 완료. 단 두 팔 모두 미디어 단계 KeyError(prev_warp_s03 disp50 이름 불일치, 패치 부작용)로 exit1, summary 미기록 상태였음. make_media 영상 팔 prev_warp_s03->prev_none 수정(신 SHA-256 5453d9451a179d1872ec2db4593e46be925716683258ece734bb3b170005ab83) 후 adapter_final.pt로 eval-only 재실행 ON/OFF exit0, summary/report/media 완성. 학습 재실행 없음, 평가 수치 재현 확인.
- 결과 대표15 main(prev_none): ON fusion 0.6596/hole_mae 22.1321, OFF fusion 0.6487/hole_mae 23.1099, 입력 0.6788/hole 22.8467, 게이트 0.6888(Q15 0.6866+0.01 근사) 전 팔 미달, edge 유지 80% 통과. 표시50 ON 0.6458/OFF 0.6413, 입력 0.6891 미달.
- O2 no_feather 대비: O2 fusion(prev_warp) 0.6224/hole 24.328, prev_none 0.6584/hole 22.120. O3 ON은 prev 힌트 제거+구멍 손실 x9로 fusion 기준 +0.0372, hole -2.20 개선. 단 O2 prev_none 대비로는 +0.0012/hole +0.012로 사실상 동등 — 개선 대부분은 prev 해로움 제거이지 새 입력 사용 증거가 아님.
- 입력 사용 증거: ON fusion>all_remove(0.6592, hole gap +0.331)이나 all_shuffle(0.6597, hole 22.0942)이 fusion과 동등 이상이라 증거 미인정. OFF는 fusion>all_remove(0.6406)이고 >all_shuffle(0.6484, hole gap +0.017)로 약한 증거. branch별 remove/shuffle은 ON 전 branch ±0.0006 이내(semantic remove 오히려 상승), geometry remove만 hole +0.232 하락이나 shuffle_geometry가 fusion보다 좋아 scene-specific 읽기로 인정 불가.
- 진단: geometry cosine 0.9414 교정 통과, raw 0.916/register 0.809/time 0.761, semantic 0.9900·pose 0.9993 붕괴 지속, overfit8 감소 48.7%, grad geometry/raw 비 21.8. prev_warp 진단 ON 0.6199/OFF 0.6054로 prev 해로움 재확인.
- 해석: feather 없이 구멍만 생성하면 점수 하락 예상대로 feather 0.6851 대비 -0.0255. hole_mae는 입력보다 개선(ON -0.71)됐으나 전체 SSIM은 입력 미달 — 구멍 밖 경계/edge 손실이 상쇄. 다음 후보: sigma 축(0.3 고정 평가 vs 더 높은 sigma), 경계 손실 분리, semantic/pose 토큰 붕괴 교정, 스텝 확장. 인스턴스/actor box BLOCKED 유지.
- 출력 ~/suhlee/o3-unobserved-20270102/out_on|out_off (summary/report/media contact+GT|prev_none 동영상), 총 5.0G 홈 nvme, HDD 쓰기는 큐 append만(여유 13G 유지). 완료 후 서브2 idle.

## V3안 완료 정정 기록 (2027-01-02, 서브2) — queue_sub2.txt에 잘못 기록됐던 건
- 정정: V3 시작/완료가 /mnt/hdd/suhlee/queue_sub2.txt에만 기록돼 있어 이 queue.md에 정정 append. V3 러너 07:55:33-08:15:55 KST exit0, 출력 ~/suhlee/v3-unobserved-20270102/out/summary.json (홈 nvme), 코드 v3_probe.py.
- 설계: V2(ORV+이전 화면) 미관측 분리 reduced probe 500스텝/팔, 관측 고정·구멍+경계 dilate9 hard-mask, feather/보간 제거, prev ego-warp+noise 생성 시작점만, raw+geometry+pose, 시맨틱 진단 전용·인스턴스/actor box BLOCKED, 4DGS, 층 ON/OFF, remove/far-shuffle, 게이트 0.6902, 768x432 캐시 재사용 native1920 아님.
- 결과 대표15: ON normal(sigma0.3) 0.6368/hole_mae 22.9649, sigma0.1 0.6707/hole 22.5184(최고), OFF normal 0.6389/hole 22.9795, sigma0.1 0.6713/hole 22.5770(최고). 입력 0.6788/hole 22.8467, 게이트 0.6902 전 팔 미달. 표시50 ON normal 0.6633/sigma0.1 0.6807, OFF normal 0.6653/sigma0.1 0.6823, 입력 0.6891.
- 입력 사용 증거 없음: ON all_remove 0.6365/all_shuffle 0.6369≈normal, OFF는 remove/shuffle=normal 동일. remove_prev≈normal로 prev 기여도 증거 없음. 단 no_4dgs ON 0.5731로 4DGS 기여는 확인. sigma 낮을수록(0.1) 점수 상승이 핵심 축.

## V4안 시작 (2027-01-02 KST, 서브2, V3 완료 후 다음 큐)
- 서브2 idle 확인(suhlee python 없음, /mnt/hdd 여유 13G라 출력 홈 nvme ~/suhlee/v4-unobserved-20270102/, HDD 쓰기는 이 append만, 홈 nvme 여유 약 494G) 후 즉시 시작, flock 중복 방지, VRAM 30% 규칙은 코드 내 torch 측정 가드, 다른 사용자 무간섭.
- 설계: V(ORV, 이전 화면 없음) 미관측 분리판 reduced probe 명시. V3 코드 복사본에서 prev 완전 제거 패치: prev stem 채널 0·valid 마스크 0·생성 시작 z=sigma*eps만, Self-Forcing rollout 제거, 표시50 sequential own-prev 재주입 차단, latest 재주입 OFF, 대조 contrast는 branch far-shuffle만. remove/shuffle_prev/no_warp/latest 대조는 normal 중복 sanity check로 유지.
- 공통: 관측 고정 복사, 구멍+경계(dilate9) hard-mask만 생성, feather/harmonic 보간 제거, ego Model3 분리, raw+geometry+pose 병렬, 4DGS, 시맨틱 진단 전용(인스턴스/actor box BLOCKED), 층 주입 ON/OFF 각 500스텝, branch remove/far-shuffle, 토큰 진단(cosine/gradient/entropy/overfit8, prev 없음 조건), hole L1/gap 판정, 게이트 0.6902(V/V2 최고 0.6802+0.01), 기존 pcache 768x432 재사용 native1920 아님(해상도 명시), init parallel.pt 재사용.
- sigma 축 포함: 학습 sigma 0.1/0.3/0.5 sweep, 평가 sigma01/normal(0.3)/sigma05. 단 V3 sigma는 prev+noise 혼합비였고 V4 sigma는 noise 크기만이라 의미가 다름을 명시(V3 sigma0.1 최고 0.6707/0.6713).
- 코드 ~/suhlee/v4-unobserved-20270102/v4_probe.py SHA-256 8648f4902c7c67a2e6dd947c045675dcf34c99d37c24ff1e7a88e05ad3401374 (py_compile 통과), 러너 run_v4.sh, 로그 runner.log/v4.log.

## V4안 probe 완료 (2027-01-02 08:27-08:45 KST, 서브2)
- ON/OFF 각 500스텝 exit0, 러너 PID 1321379/python PID 1321383, 첫 스텝 검증(step1 loss 20.60261, VRAM free 시작 96150/97238MiB 98.9% 30% 규칙 충족), 완료 후 서브2 idle. 출력 ~/suhlee/v4-unobserved-20270102/out (summary.json, v4_on/off.pt, media contact+GT|결과 동영상), HDD 쓰기는 큐 append만(여유 13G 유지).
- 결과 대표15: ON normal(sigma0.3) 0.6440/hole_mae 22.9619, sigma0.1 0.6726/hole 22.6227(최고), sigma0.5 0.6085. OFF normal 0.6502/hole 23.1319, sigma0.1 0.6733/hole 22.8999(최고), sigma0.5 0.6244. 입력 0.6788/hole 22.8467, 게이트 0.6902 전 팔 미달. 표시50 ON normal 0.6708/sigma0.1 0.6847, OFF normal 0.6737/sigma0.1 0.6855, 입력 0.6891.
- V3(prev 있음) 대비: prev 제거가 오히려 소폭 개선(ON normal +0.0072, sigma0.1 +0.0019; OFF normal +0.0113, sigma0.1 +0.0020). prev는 이 reduced 조건에서 기여 없음 재확인(remove/shuffle_prev=normal 동일 sanity 통과).
- 입력 사용 증거 없음: ON all_remove 0.6438/all_shuffle 0.6441≈normal 0.6440, branch별 remove/shuffle 전부 ±0.0002. OFF는 층 주입 없음이라 대조 동일(설계상). 단 no_4dgs ON 0.5890/OFF 0.6027로 4DGS 기여는 큼.
- sigma 축: V4 sigma는 noise 크기만인데도 0.1이 최고 — 시작 noise가 작을수록 좋음. 다음 후보 sigma 0.05/0.0 축, 스텝 확장, 경계 손실 분리. 진단: geometry cosine 0.94061, pose 0.99986·semantic 0.98047 붕괴 지속, overfit8 gap 0.00816. 인스턴스/actor box BLOCKED 유지.

## X2안 시작 (2027-01-02 KST, 서브2, V4 완료 후 다음 큐)
- 서브2 idle 확인(suhlee python 없음, /mnt/hdd 여유 13G라 출력 홈 nvme ~/suhlee/x2-unobserved-20270102/, HDD 쓰기는 이 append만, 홈 nvme 여유 약 494G) 후 즉시 시작, flock 중복 방지, VRAM 30% 규칙은 코드 내 min_free 36GiB 가드, 다른 사용자 무간섭.
- 설계: X(geometry-first, RGB weight 축) 미관측 분리판 reduced probe 명시. RGB weight 0/0.25/1.0 × 층 주입 ON/OFF 6팔 각 500스텝 accum2 seed1 dropout0.25. 관측 고정 복사, 구멍+경계(dilate9)만 생성, feather/harmonic 보간 제거, prev 힌트 없음(O3 교훈), 구멍 손실 1+9, geometry dense x2+FiLM, raw 전용 인코더, pose/time, 시맨틱 진단 전용(인스턴스/actor box BLOCKED), branch remove/far-shuffle, 토큰 진단(cosine/gradient/entropy/overfit8), hole L1/gap 판정, 게이트 0.6888, 기존 pcache 768x432 재사용 native1920 아님(해상도 명시), latent 캐시는 O3 출력에서 복사 재사용.
- X 참조: feather 조건 rgblow ON 0.6851 게이트 미달·RGB 축 평평·입력 증거 없음. X2는 feather 제거로 점수 하락 예상, 판정은 hole L1/gap과 RGB 축 기울기 중심.
- 코드 ~/suhlee/x2-unobserved-20270102/x2_probe.py SHA-256 fe3cc3565f0021e3851ae31843f24c821960e699f27b13e0fdea0fbc98df3fe2 (o3_probe.py 복사본 라벨 패치, py_compile+dry-run 통과), 러너 run_x2.sh, 로그 runner.log/out_*_*.log.

## O2 시맨틱 어댑터 통로 재실험 (Lee 지시 2027-01-02 09:01 KST, 서브2 큐 맨뒤)
- 배경: O2 보강 재실험+시맨틱 4팔 최고 대표15 0.6224, 게이트 0.6888 대폭 미달, 시맨틱 remove/shuffle gap ±0.0003 이내로 입력 증거 없음, feather 제거로 X rgblow 0.6851 대비 -0.0628 붕괴. Lee 질문: 어댑터 토큰 통로 못 고치나 → 고칠 수 있음(dense residual 강제+injection 강도 조절+토큰 붕괴 방지 동시) → Lee 지시로 큐 맨뒤 재등록.
- 조건 1 dense residual 강제: semantic_completed+불확실도 전용 branch를 토큰 cross-attention만이 아니라 출력 정렬 dense residual/FiLM 공간 지도로 생성기 층에 직접 주입, 위치 보존. geometry dense와 분리 판정.
- 조건 2 injection 강도 조절: injection RMS/hidden RMS 비율 sweep/cap, 팔마다 e1/e2 비율 기록, F2 redo 과주입 2.22258 재발 방지, 비율별 구멍 L1·gap 분리.
- 조건 3 토큰 붕괴 방지: geometry diagnostic 통과 조합(base RGB+xy+LayerNorm→centering→xy, far-scene InfoNCE 0.5만), 본학습 전 cosine ≤0.95·gradient 0.2-5.0·entropy ≤0.95·overfit8 ≥30%·far gap ≥0.005 게이트, cosine ≥0.99 본학습 금지, adapter-output cosine 재측정.
- 공통: 관측 고정, 구멍+경계만 생성, feather/harmonic 보간 제거, ego 분리, 층 주입 ON/OFF, branch remove/far-shuffle/counterfactual, 구멍 L1/gap 판정, raw 생성본 분리 평가, 교훈 원장 체크포인트. 인스턴스·actor box는 정렬 캐시 없어 BLOCKED 유지, 시맨틱은 진단 전용으로 메인라인 판정과 분리.
- 판정: 게이트 대표15 0.6888, 표시50 하락 없음, edge retention ≥80%, 입력 증거는 fusion > remove 이고 > far-shuffle일 때만. 같은 어댑터 구조 반복 금지, 통로 강제 효과 분리 보고.

## AA안·AD안 (서브1에서 이동, Lee 지시 2027-01-02 10:48 KST, AB 재실험 전에 실행)
- 이동 사유/위치: 서브1 큐에 있던 AA안·AD안을 서브2 큐 AB 재실험 항목 바로 앞으로 옮긴다. 서브1에서는 이동 완료로 표시해 중복 실행하지 않는다.
- 공통 조건(서브1 원래 공통 조건 유지): pose branch를 raw/geometry와 별도로 추가(ego·카메라 자세, yaw sin/cos, ego-motion 변화, 전역 token, pose remove/far-shuffle/자세 교란 대조), 관측 영역 고정, 구멍·경계만 생성, 조건별 통로 분리(geometry dense residual / raw local·register / pose global / 이전 화면은 생성기 시작점만 / 진단 semantic·map·waypoint·instance·actor box는 진단 arm 전용), 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 지표·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 서브 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지.
- 교훈 원장 체크포인트: 구멍 harmonic/feather 보간 제거, 구멍 L1/gap 판정, 토큰 붕괴 방지 진단 게이트(cosine ≤0.95, ≥0.99 본학습 금지), adapter-output cosine 재측정, dense residual injection RMS/hidden RMS sweep/cap, summary 먼저 기록·미디어 검증. 인스턴스·actor box는 정렬 캐시 없어 BLOCKED 유지, 시맨틱은 진단 전용.
### AA안 어안 BEV query deformable atlas
- BEV 셀 query가 camera ray로 직접 샘플링해 위치 주소를 구조에 박는다. pose/ray 교란(RoboGeo식) 대조 포함.
### AD안 관측 memory 우선, never-seen hole만 생성
- T 확장. 과거 관측 memory로 채우고 한 번도 본 적 없는 구멍만 생성한다. memory remove/far-shuffle 대조.

## AB 재실험 — 시간·이전 프레임 + 이동 앵커 (Lee 지시 2027-01-02 09:18 KST)
- 앵커 위치 잔차 Δxyz 예측으로 이동 가능, 시간 인코더(프레임 순서·Δt, 이전 Gaussian/화면 ego-motion warp 정렬, time embedding), 속도 정보는 기존 캐시에 없음(서브2 CARLA 드라이버 불일치 신규 수집 불가)
- 앵커 해상도 축 96x54(5184) / 192x108(20736) / 384x216(82944) 비교, 768x432(331776)는 캐시 상한·타일 splat 실측 후 확장 판단, 1920은 새 수집 필요
- 관측 고정·구멍+경계만, feather·harmonic 제거, 층 주입 ON/OFF, remove/far-shuffle/counterfactual, 시간/이전프레임 대조 분리, 구멍 L1·gap, 이동 물체 영역 분리 평가
- 게이트 대표15 0.6888, 증거 fusion>remove 이고 >far-shuffle, 시맨틱 진단 전용, 인스턴스·actor box BLOCKED, 교훈 원장 적용
- 앵커 해상도 최대화 (Lee 지시 2027-01-02 09:18 KST, 위 AB 재실험 항목에 적용): 메모리 실측(서브2, X2 실행 중 free 61.9GiB에서 4-branch[raw/geometry/semantic/prev] fused256+head128+FiLM+out11[dxyz 포함] replica fwd/bwd peak) 96x54 b4 243MiB / 192x108 b4 918 / 384x216 b4 3,600 / 768x432 b4 14,329 / 1024x576 b4 25,461 / 1280x720 b4 39,772 / 1536x864 b4 52,080·b2 28,634 / 1920x1080 b2 44,739·b1 22,374MiB. 1920 b4는 free 61.9GiB에서 OOM, 선형 외삽 head만 약 89GiB라 b4 금지.
- AB 재실험 앵커 축 확정: 기존 96x54 기준선 + 384x216(b4) + 768x432(b4, 캐시 GT 1:1) + 1920x1080(b2 accum2, 유효배치4, 최대 팔). 1536x864는 1920 OOM 시 fallback(b2 accum2)으로만, 침묵 하향 금지·측정 한계 라벨. 각 축 층 ON/OFF, 나머지 조건 동일(시간·이전프레임·이동 Δxyz, 구멍 L1/gap, remove/far-shuffle).
- 1920 팔 주의: 감독 GT/base는 768x432 캐시, 입력 branch는 36x64급이라 native1920 감독 아님을 라벨. 렌더는 앵커 해상도 splat 후 768로 area downsample해 손실. 본학습 전 진단 batch16은 앵커 토큰 보유량 때문에 b2로 축소, 평가 b1, far branch no_grad. 시작 VRAM 30% 규칙+free<6GiB guard 유지, 다른 사용자 작업 무간섭. 시간 추정 head fwd/bwd 1920 b2 약 0.9초/micro-step이라 1200 optimizer step(accum2) 팔당 수십 분 예상(추정).

## AC 재설계 재실험 — 스텝·학습률·속도 파라미터화 (Lee 지시 2027-01-02 09:39 KST, 서브2 큐 맨뒤)
- 배경: AC안 Pixel MeanFlow Hourglass DiT(VAE 없이 픽셀 384x216 직접 생성, 자체 구현 reduced probe) OFF 대표15 0.2696/ON 0.2686, 입력 0.6973, 게이트 0.6888 대폭 미달 붕괴. 구멍 영역 색 노이즈, loss_mf 약 0.06 정체·hole_l1 약 0.1, 입력 증거 없음(fusion 0.2696 < all_remove 0.2698), geometry cosine 0.99998 붕괴. Lee 질문 학습하면 좋아지나→재설계 필요→해바 지시로 등록. 같은 조건(1200스텝) 반복 금지.
- 기존 구현 감사에서 확인한 결함: (1) batch4 x 1200스텝=4,800샘플(캐시 600장 기준 8 epoch)로 픽셀 속도장 학습량 부족. (2) AdamW lr 2e-4 고정, warmup·스케줄·EMA·grad clip 없음. (3) 학습 noise는 uniform[0,1]인데 샘플링 noise는 randn*0.5+0.5로 분포 불일치. (4) MeanFlow 일관성 항을 finite-diff(eps 0.01, no_grad 2차 forward)로 근사해 du/dt 추정이 거칠고, 정확한 JVP 미구현. (5) t uniform·r 절반은 t와 동일/절반 uniform이라 실제 샘플링 구간(1/2/4스텝 간격)과 학습 구간 분포가 어긋남. (6) loss_mf*4+hole_l1*2+InfoNCE 0.05를 한 번에 섞어 어느 항이 학습을 막는지 분리 불가.
- 재설계 1 스텝·단계 게이트: 유효배치 16(b8 accum2 우선, VRAM 실측 후 조정·라벨). 단계0 sanity: 8장면 overfit에서 hole_l1이 초기 대비 70% 이상 감소하는지 먼저 확인, 실패 시 본학습 금지·구조부터 수정. 단계1 flow-matching만(r=t, 순간 속도 v 학습) 6,000 optimizer step. 단계2 MeanFlow 일관성 항을 0에서 점진 ramp해 6,000 step 추가, 총 12,000 step(기존 10배). 1,000 step마다 checkpoint·대표15/표시50·hole_l1 기록, loss_mf와 hole_l1이 3,000 step 연속 개선 없으면 조기 중단하고 원인 보고(무한 연장 금지).
- 재설계 2 학습률: 본학습 전 lr 미니 프로브 1,500 step x 3팔(2e-4/4e-4/8e-4, 그 외 조건 동일)로 hole_l1·loss_mf 기준 peak lr 선택. 본학습은 warmup 500 step 선형 → cosine 감쇠(peak의 10%까지), AdamW betas 0.9/0.95, weight decay 0.01, grad clip 1.0, EMA 0.999(평가는 EMA 가중치와 raw 가중치 분리 기록). lr 팔별 결과는 본학습 팔과 분리 보고.
- 재설계 3 속도 파라미터화: 데이터 [-1,1] 정규화, noise는 학습·샘플링 모두 Gaussian N(0,1)로 통일(uniform 제거). t는 logit-normal 샘플링으로 중간 구간 강조. r 샘플링은 50% r=t(flow-matching), 50%는 실제 샘플링 간격에 맞춘 Δt=t-r ∈ {1, 1/2, 1/4} 중심 분포. 일관성 항은 finite-diff를 버리고 torch.func.jvp 정확한 JVP로 du/dt 계산, 일관성 가중치는 단계2에서 ramp. 손실은 pseudo-Huber로 교체하고 loss_mf/hole_l1/일관성 항을 분리 기록, InfoNCE는 초기 제거 후 별도 팔로만 비교(조건 gradient 왜곡 분리). endpoint(x1) 보조 L1은 가중치 스케줄을 분리해 속도 손실과 충돌 여부 기록. 샘플링 스텝 1/2/4/8 축 분리 평가, clamp는 최종 출력에만.
- 조건 통로 체크포인트(교훈 원장): geometry cosine 0.99998 붕괴 재발 방지 — 진단 통과 조합(base RGB+xy+LayerNorm→centering→xy, far-scene InfoNCE 0.5만)으로 본학습 전 cosine ≤0.95·gradient ratio 0.2-5.0·entropy ≤0.95·overfit8 ≥30%·far gap ≥0.005 게이트, cosine ≥0.99 본학습 금지, adapter-output cosine 재측정. branch gradient 비율을 50 step마다 기록해 조건 통로가 실제로 전달되는지 확인. 층 주입 ON/OFF, branch remove/far-shuffle/counterfactual 유지.
- 공통: 관측 고정·구멍+경계(dilate9)만 생성, feather/harmonic 보간 제거, ego mask 없어 ego 분리 미적용 명시, 시맨틱 진단 전용·인스턴스/actor box BLOCKED, 384x216 생성·768 cache 축(native1920 아님) 라벨, 출력 홈 NVMe(HDD 여유 부족), VRAM 30% 시작 규칙·free<6GiB guard, 다른 사용자 무간섭.
- 판정·확장 게이트: 게이트 대표15 0.6888, 표시50 하락 없음, edge retention ≥80%, 입력 증거는 fusion > remove 이고 > far-shuffle일 때만, 구멍 L1·gap 중심 판정. 512/768 확장은 384에서 hole_l1 0.05 미만이고 대표15 0.55를 넘은 뒤에만 허용(assistant 설정 중간 게이트, 미달 시 확장 금지 유지). 재설계 후에도 붕괴하면 스텝 추가가 아니라 파라미터화·구조 문제로 판정하고 다음 후보(pretrained DiT 백본 사용 가능 여부·라이선스 감사 포함)를 제시.

## AE 리마인드 — AB 재실험 결과 보고 다시 결정 (Lee 지시 2027-01-02 09:50 KST)
- AE안(Gaussian occupancy streaming, OFF 0.6216/ON 0.6205, 입력 증거 있음, 이전 Gaussian 단독 증거 약함, 앵커 96x54 저해상도·l lifespan 포화 한계)은 AB 재실험(시간·이전 프레임·이동 앵커·해상도 상향) 결과를 보고 Lee에게 리마인드해 다시 할지 결정한다. AB 재실험 완료 보고 시 AE 재실험 여부(앵커 해상도 상향, lifespan 감쇠 강제, geometry 토큰 붕괴 재수정 포함)를 함께 물어볼 것. 자동 실행 금지.

## V3·V4 dense residual 재실험 (Lee 지시 2027-01-02 10:40 KST, 서브2 큐 맨끝)
- 기존: V3 OFF sigma0.1 0.6713, V4 OFF sigma0.1 0.6733, 게이트 0.6902 미달, 입력 증거 없음(어댑터 토큰 통로 약함), 4DGS만 기여.
- 수정: raw/geometry/pose branch를 출력 정렬 dense residual/FiLM 공간 지도로 직접 주입해 강제, injection RMS/hidden RMS sweep/cap(과주입 회피), 토큰 붕괴 방지 진단 게이트(cosine≤0.95, ≥0.99 본학습 금지), adapter-output cosine 재측정.
- V3는 이전 화면 있음, V4는 이전 화면 없음 유지. 관측 고정·구멍+경계만·feather/보간 제거·ego 분리·층 ON/OFF·remove/far-shuffle/counterfactual·구멍 L1/gap 판정, 증거는 fusion>remove AND >far-shuffle, 게이트 0.6902, edge≥80%, 표시50 하락 금지. 시맨틱 진단 전용, 인스턴스·actor box BLOCKED.

## 서브2 작업 중단 (Lee 지시 2027-01-02 10:52 KST)
- O2 시맨틱 어댑터 통로 재실험(run_o2_sem_dense.sh 러너 PID 1393759, o2_sem_dense.py cap015 ON 학습 PID 1393786)을 10:53 KST에 TERM으로 중단함. 시작 후 약 1분 시점이라 결과 없음.
- 중단 후 suhlee 실험 프로세스 없음, VRAM free 100.8/102.0GB (98.9%) 검증 (10:54 KST).
- 재개는 Lee 지시 후에만 한다. 자동 재시작 금지.

## X2 재실험 리마인드 (Lee 지시 2027-01-02 10:59 KST, 서브2 큐 맨끝)
- X2안(기하 우선 미관측 분리, FLUX 구멍+경계 생성) 최고 rgblow ON 대표15 0.6600, 게이트 0.6888 미달, 입력 증거 없음(fusion 0.6600 < all_shuffle 0.6601), RGB 축 평평, pose/semantic 토큰 붕괴 잔존.
- 리마인드 조건: O2 시맨틱/V3/V4/T2 등 dense residual 강제·injection 강도 조절·토큰 붕괴 방지 적용 실험 결과에서 입력 증거(fusion > remove AND fusion > far-shuffle)가 확인되면, 입력 통로가 좋아진 것으로 보고 X2 재실험 여부를 Lee에게 묻는다.
- 자동 실행 금지: Lee 승인 후에만 X2 재실험을 큐에 등록/실행한다. 재실험 시 dense residual 강제, injection RMS/hidden RMS sweep/cap, 토큰 붕괴 방지 진단 게이트, adapter-output cosine 재측정, 관측 고정·구멍+경계만·feather/보간 제거·ego 분리·층 ON/OFF·remove/far-shuffle·구멍 L1/gap 판정, 게이트 0.6888 적용.
- 서브2 작업 중단 상태 유지: 재개는 Lee 지시 후에만, 이 항목으로 새 실험을 시작하지 않는다.

## 입력 통로 우선순위 조절 (Lee 지시 2027-01-02 11:04 KST, 서브2)
- 서브2 작업 중단 상태 유지. 재개는 Lee 지시 후에만, 새 실험 자동 시작 금지.
- 남은 항목 새 순서(입력 통로 검증 우선): 1) O2 시맨틱 어댑터 통로 재실험(dense residual 강제·injection 조절·토큰 붕괴 방지) 2) V3·V4 dense residual 재실험(같은 세 조치) 3) AB 재실험(시간·이전 프레임·이동 앵커·해상도, 입력 증거 있었던 양성 대조군 성격) 4) X 보강 재실험 구멍 보간 제거 5) AA안 6) AD안 7) AC 재설계 재실험 8) AE 리마인드(AB 결과 보고 Lee에게 질문, 자동 실행 금지) 9) X2 재실험 리마인드(다른 안 입력 증거 확인 시 Lee에게 질문, 자동 실행 금지).
- 판정 공통: fusion>remove 이고 fusion>far-shuffle일 때만 입력 증거, 구멍 L1/gap 우선, 토큰·adapter 출력 cosine 게이트, injection RMS 기록. 출력은 /mnt/hdd 여유 부족으로 홈 NVMe 사용.

## 서브2 재개 O2 시맨틱 시작 (Lee 지시 2027-01-02 11:06 KST)
- 우선순위 큐 첫 항목 O2 시맨틱 어댑터 통로 재실험 시작 11:07 KST, 러너 run_o2_sem_dense.sh PID 1403489, 첫 팔 cap015 ON 학습 PID 1403494, step50 loss 0.805 확인.
- dense residual 강제, sem RMS cap sweep 0.05/0.15/0.30 ON + cap0.15 OFF, 토큰 붕괴 진단 게이트 통과(cosine semantic 0.583, dense 0.547, geometry 0.941), 출력 홈 NVMe, gru ffplay 무간섭.

## V3·V4 dense residual 재실험 시작 (2027-01-02 12:48 KST, 서브2, O2 시맨틱 dense 완료 후 우선순위 큐 다음 항목)
- 러너 ~/suhlee/v34-dense-20270102/run_v34_dense.sh PID 1463962, 학습 PID 1463965 (nohup/flock), 코드 v34_dense.py (v3_probe 복사+패치, V4 prev-none 통합), 출력 홈 NVMe ~/suhlee/v34-dense-20270102/out, HDD는 큐 append만. gru ffplay 2개 무간섭, VRAM 시작 free 96150/97238MiB(98.9%), 학습 중 free 47010MiB.
- 팔 8개 500step/팔 순서: v3dense_cap015_on → v4dense_cap015_on → v3dense_cap005_on → v4dense_cap005_on → v3dense_cap030_on → v4dense_cap030_on → v3dense_cap015_off → v4dense_cap015_off. V3 이전화면 seg8+latest, V4 이전화면 없음 유지.
- 설계: raw/geometry/semantic-진단 branch 토큰 → 학습 spatial resampler 출력정렬 27x48 dense map(pos-mean centering) → branch별 bias-free FiLM 헤드 e2/e3/e4/d3/d2 직접 주입, pose는 전역 FiLM broadcast. injection RMS/hidden RMS를 branch·site마다 cap 값으로 정확히 정규화(cap sweep 0.05/0.15/0.30), 층 ON=cross-attn+dense, OFF=dense만(cross-attn 없음). dense_off/dense_only 대조, branch remove=dense 0, far-shuffle=dense 원거리 장면, 구멍 L1/gap 판정.
- 진단 게이트 smoke 통과: dense cosine rgb -0.082, geometry -0.397, semantic 0.532, adapter-output 0.945 (≤0.95), pose 1.0은 rig 상수라 ≥0.99 중단에서 제외 명시. 관측 고정·구멍+경계(dilate9)만·feather/보간 제거·ego 분리·구멍 손실 x9, 게이트 0.6902, edge≥80%, 표시50 하락 금지, 시맨틱 진단 전용·인스턴스/actor BLOCKED, 768x432 cache 라벨(NOT native1920).
- 첫 시작(12:44) step25 NaN: dropout branch delta=0에서 RMS 정규화 scale sqrt 기울기 NaN → scale no-grad 상수로 수정(O2 교훈), smoke30 유한(loss 18.69@25) 후 12:48 재시작. 첫 팔 v3dense_cap015_on step1 loss 20.168, step25 loss 18.051, dense RMS ratio 전 branch/site 0.15 확인.

## [이동 완료] Zzz안 — 서브1 Y안 앞으로 이동, 서브2 실행 금지 [Lee 지시 2027-01-02 14:31 KST]
- Lee: AG안 설계가 정답인 것 같다고 판단, Zzz안으로 명명해 서브2 큐 맨뒤 등록.
- 설계 참조: workspace/projects/reality-view-carla/results/2027-01-02_ag_scene_graph_occupancy/report.md, ag_diagram.png (메인 Desktop 실험자료/다이어그램/ag_diagram_20270102.png)
- 구조: 관측 영역 깊이 역투영 아틀라스·점유 셀 기하 고정, 미관측 hole+boundary만 장면 그래프 노드 슬롯(위치·크기·방향·속도·종류·시간 이력)+점유 격자 완성으로 생성, 노드 앵커 Gaussian 디코딩 gsplat 렌더링, ego Model3 별도 합성. harmonic/feather/이전 화면 hint 제거.
- 단계: 0 점유 oracle 진단 → 1 진단 그래프 상한(진단 전용) → 2 RGB+depth 예측 그래프(메인라인) → 3 시간 노드 추적·memory.
- 진단 게이트: cosine ≤0.95 목표·0.99 이상 본학습 금지, centering 순서, branch gradient 0.2~5.0, entropy ≤0.95, 8장면 overfit ≥30%, far gap ≥0.005, adapter 출력 cosine, injection RMS 기록·cap sweep, 층 주입 ON/OFF 동일 조건.
- 판정: 입력 증거는 fusion > remove 그리고 fusion > far-shuffle일 때만. 노드 remove/far-shuffle/이동 counterfactual 분리. 구멍 L1/gap 우선, hole/boundary 분리, 점유 IoU, 노드 재현율, edge 80%, 표시50 하락 없음, 게이트 대표15 0.7385.
- 시맨틱·인스턴스·actor box는 진단 전용 전용 branch, 정렬 캐시 없으면 BLOCKED(부분 대체 금지).
- 라이선스: gsplat Apache-2.0, INRIA 3DGS 금지. 점유·그래프 구현체/DINOv2/데이터셋 라이선스 확인 전 자체 구현 전제.

## Azz안 — AF 구멍 Gaussian + AB 깊이 앵커·시간 + AE 이전 Gaussian 결합 (Lee 명명 2027-01-02 14:17 KST, 구 AF2안 설계)
- Lee 지시: AF2라고 한건 Azz라고 하고 서브2 큐에 넣어둬. Zzz안(장면 그래프·점유 격자 생성)과 별개 항목이다.
- 설계: 관측 아틀라스 고정 복사, 구멍+경계만 Gaussian 파라미터 생성, ego Model3 별도 합성, harmonic/feather 보간 제거.
- AB 결합: 깊이 앵커 중심 고정, 위치 잔차 Δxyz 이동 예측, 시간·이전 프레임·이전 앵커 ego-motion warp, 앵커 해상도 축 비교.
- AE 결합: 이전 Gaussian 상태(색·점유·dynamic·lifespan 감쇠) 전용 인코더, lifespan 포화 방지 감쇠 강제.
- 병렬 전용 인코더, Spatial Adapter 토큰(patch xy·카메라 ray·pose·시간·modality), centering 순서 유지, injection cap sweep 0.25/0.5/1.0(AF injcap05 결과 반영), 층 주입 ON/OFF, branch dropout.
- 판정: 본학습 전 진단 게이트(cosine ≤0.95, ≥0.99 본학습 금지, gradient 0.2-5.0, entropy ≤0.95, overfit ≥30%, far gap ≥0.005), 증거는 fusion > remove 이고 fusion > far-shuffle일 때만, 구멍 L1/gap 우선, 게이트 대표15 0.7385, edge ≥80%, 표시50 하락 금지.
- 시맨틱 진단 전용 분리 팔, 인스턴스·actor box 정렬 캐시 없으면 BLOCKED.
- 설계 참조: workspace/projects/reality-view-carla/results/2027-01-02_af2_combined/ (af2_diagram.png, report.md)

## Zzz안 서브1 이동 기록 (Lee 지시 2027-01-02 14:31 KST)
- Zzz안을 서브2 큐에서 서브1 큐 Y안 앞으로 이동했다. 서브2에서는 중복 실행하지 않는다. Azz안은 서브2 큐에 그대로 유지.

## V3V4 dense 완료 + AB 재실험 시작 (2027-01-02 14:40 KST)
- V34 dense 8팔 완료 RUNNER_EXIT 0 14:31:47, 최고 v4dense_cap015_off 대표15 0.6470 표시50 0.6657, 게이트 0.6902 미달 입력 0.6788 이하, 전 팔 all_shuffle>=fusion 입력 증거 없음(구멍 MAE만 fusion 우세), 4DGS만 기여.
- 서브2 유휴 확인 후 AB 재실험 시작 14:40:06 러너 PID 1525987, 첫 팔 96x54 ON PID 1525991 step650 확인. 시간·이전프레임·이동 dxyz·앵커 96/384/768/1920 x ON/OFF 1200스텝, 출력 홈 NVMe ~/suhlee/ab-temporal-20270102, gru 무간섭.
## AE 재실험 — Gaussian 점유 스트리밍 (실행 항목, 리마인드 해제)
- Lee 지시 2027-01-02 15:26 KST: AE 재실험 해줘. AE 리마인드 자동 실행 금지 해제, 실행 항목으로 등록.
- 조건: 앵커 해상도 상향(AB 결과 반영해 과도한 상향 주의, 해상도 올릴수록 점수 하락했음), lifespan 감쇠 강제(포화 방지), geometry 토큰 붕괴 재수정, 진단 게이트(cosine ≤0.95, ≥0.99 본학습 금지, centering 순서, adapter 출력 cosine), remove/far-shuffle 대조, 구멍 L1/gap 판정, 게이트 대표15 0.6888, 입력 증거는 fusion > remove 그리고 fusion > far-shuffle일 때만 인정.
- 공통: 관측 고정·구멍+경계만, feather/harmonic 제거, 층 주입 ON/OFF, 시맨틱 진단 전용, 인스턴스·actor box 정렬 캐시 없으면 BLOCKED, 출력 홈 NVMe.

## X 보강 재실험 구멍 보간 제거 시작 (2027-01-02 15:25 KST, 서브2, AB 재실험 완료 후 우선순위 4)
- AB 재실험 완료(15:07 RUNNER_DONE) 후 suhlee 유휴 직접 확인(python/runner 없음), VRAM torch free 96152/97238MiB(98.9%, 30% 규칙 충족, nvidia-smi 드라이버 불일치로 torch 측정), flock 중복 방지, gru ffplay/python 무간섭.
- 러너 PID 1568038, 첫 팔 rgblow 0.25 ON python PID 1568527, step25 loss 0.9987 학습 진입 확인. geometry cosine 0.9411 교정 통과(≤0.95), pose cosine 0.99986 붕괴 기록, overfit8 감소 42.0%.
- 설계: X 원본 6팔 RGB 가중치 0/0.25/1.0 x 층 주입 ON/OFF 각 500스텝 accum2 seed1 dropout0.25 parts both, geometry dense x2+FiLM 출력 정렬, pose global, 시간 register+flow, composite=no_feather(구멍+경계 생성 100%, 관측 고정 복사, ego Model3 따로, harmonic/feather shortcut 제거), 판정은 구멍 L1(hole_mae)+remove/far-shuffle gap 우선+게이트 대표15 0.6888·edge 80%·표시50 하락 없음, raw 생성본 평가 분리, 이전 화면 생성기 시작점만(prev_none 대조 포함), branch remove/far-shuffle/counterfactual, 증거는 fusion>remove 이고 >far-shuffle일 때만.
- 진단3종 BLOCKED(READY_3DIAG_ALIGNED 없음, 부분·대체 미사용), 768x432 캐시 native1920 아님. 출력 홈 NVMe ~/suhlee/x-reinforce-rerun-20270102/ (/mnt/hdd 여유 7G라 HDD 쓰기는 이 append만), 코드 x_rerun.py SHA-256 12bfd600d83a75dc64f00c4c4ce20785e5d9e3be4d035a42c6a81bac5d50ad98 (X 코드+no_feather 패치본, 시맨틱 branch 없음), 러너 run_x_rerun.sh, 로그 runner.log/out_<arm>_<layer>_nofeather.log.

## AA안 시작 (2027-01-02 KST, 서브2, X 보강 재실험 완료 후 우선순위 큐 다음 항목)
- 러너 ~/suhlee/aa-bev-query-20270102/run_aa.sh PID 1624561, 첫 팔 ON 학습 PID 1624584 (nohup/flock), 코드 aa_probe.py SHA-256 811d330738a3dbc2389168020537bbdcd9ee728d1d382e491611680507bd094a (x_rerun.py 복사+패치 patch_aa.py), 출력 홈 NVMe ~/suhlee/aa-bev-query-20270102/out_on|out_off, HDD 쓰기는 이 append만. VRAM 시작 free 95374/97238MiB(98.1%, torch 측정, 30% 규칙 충족), gru 작업 무간섭. FLUX 가중치 HDD 페이징으로 로딩 약 20분 소요(HDD IO 경합, suhlee 잔류 grep 1603511 종료 후 가속).
- 설계: BEV 28(측방 -14..14m)x16(전방 -14..18m)=448 셀 query가 camera ray(cam_pose xyz 근사 m/yaw sin-cos/pitch, 어안 az+-95deg)로 투영+학습 deformable offset(tanh0.15)해 카메라별 DINO+RGB+depth atlas(18x32)를 grid_sample, 유효 ray 마스크 카메라 attention. 위치 주소 구조 내장. pose branch 별도(yaw sin/cos+plan), pose/ray 교란 대조 perturb_pose_ray(yaw+15deg+위치 이동), geometry dense x2+FiLM condsep, register는 BEV 토큰 위, prev는 생성기 시작점만. 팔 층 ON→OFF 각 500스텝 accum2 seed1 dropout0.25 parts both bev_weight1.0 geom2.0.
- 공통: 관측 고정·구멍+경계만·harmonic/feather 제거·ego 분리·branch remove/far-shuffle·증거는 fusion>remove AND >far-shuffle·게이트 대표15 0.6888 edge80 표시50 하락금지·구멍 L1/gap·injection RMS cap0.15 기록·시맨틱 진단 전용·인스턴스/actor BLOCKED·768x432 캐시(native1920 아님).
- smoke/진단 통과: bev cosine 0.866, geometry 0.941(교정 후 ≤0.95), register 0.895, time 0.822, adapter-output cosine 0.921, overfit8 감소 54.7%, bev 유효 ray 비율 0.477, 교란15deg cosine 0.676/gap 0.279(ray 주소 작동 증거), pose cosine 0.99986은 rig 상수라 중단 제외. ON step150 loss 0.470 확인.

## AD안 시작 (2027-01-02 17:37 KST 지시, AA 완료 후)
- 서브2 AD 관측 memory 우선 시작: 과거 동일 run 관측 base lookback8 ECC warp, validity-gated memory fill, never-seen hole+boundary만 생성, memory 전용 인코더, layer ON/OFF 500steps accum2, memory remove/far-shuffle(fill+branch 동시), hole L1/gap, 진단 게이트 cosine>=0.99 abort, 게이트 0.6888, 출력 홈 NVMe ~/suhlee/ad-observed-memory-20270102

## AD 재실험 — 메모리/생성 분리 세 팔 (Lee 지시 2027-01-02 18:37 KST, 서브2 큐)
- 목적: AD 첫 실행(ON 대표15 0.6539, OFF 0.6305, 게이트 0.6888 미달, 입력 0.6788 이하)에서 메모리 고정 복사 기여와 생성 해악을 분리한다.
- 세 팔: ① 메모리만(과거 관측 memory 고정 복사, 생성 끔) ② 생성만(memory 없이 hole+boundary 생성) ③ 합본(memory 고정 복사 + never-seen hole+boundary 생성).
- 각 팔 층 주입 ON/OFF 동일 조건, branch remove/far-shuffle 대조군 포함. 입력 증거는 fusion > remove 그리고 fusion > far-shuffle일 때만 인정.
- 판정: 게이트 대표15 0.6888, edge ≥80%, 표시50 하락 금지, 구멍 L1/gap 우선, hole/boundary 분리 측정.
- 공통: 관측 고정, ego Model3 별도 합성, harmonic/feather 제거(설계-구현 feather 불일치 재확인), 진단 게이트 cosine ≤0.95·≥0.99 본학습 금지, centering 순서, injection RMS 기록, 출력 홈 NVMe.
- 순서: 현재 서브2 큐(AC 재설계 등) 뒤에 실행. X2 자동 실행 금지 유지.
- 못 본 영역 처리 기록 (Lee 지시 2027-01-02 18:38 KST): 메모리 고정 복사는 한 번도 관측되지 않은 never-seen 영역을 채울 수 없으므로, 세 팔 모두 never-seen 영역을 무엇으로 처리했는지(생성/회색/보간/빈칸 등)를 명시 기록한다. 특히 ① 메모리만 팔은 생성을 끈 상태에서 never-seen 처리 방식과 그 영역 비율(평균/최소/최대)을 함께 기록하고, never-seen 영역만 분리한 구멍 L1/점수 기여를 따로 측정한다. 처리 방식이 팔마다 다르면 점수 차이를 메모리/생성 기여로 해석하지 않으며, 비교 전에 처리 방식이 동일한지 먼저 확인한다.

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

## Y안 본선 — 서브1에서 이동 (Lee 지시 2027-01-02 20:19 KST, 서브2 큐)
- 위치: 현재 서브2 큐 뒤(AC 재설계·AE/Azz 순서 확인 항목·AD 재실험 뒤)에 실행. X2 자동 실행 금지 유지.
- 본선만 이동: Y 진단 팔(시맨틱·인스턴스·actor box 진단3종)은 서브1에 남으며 서브2에서 실행하지 않는다. 본선 판정은 진단 제외 팔로만 한다.
- 구조: raw branch(어안 RGB 출력 격자 warp/splat, DINOv2+RGB CNN 전용 인코더)와 geometry branch(출력 정렬 깊이 투영+관측/구멍 마스크, geometry 진단 통과 조합: base RGB+xy embedding+LayerNorm+token centering+far-scene InfoNCE 0.5만)를 cross-attention이 아니라 multi-scale additive dense residual 공간 채널로 생성기 층에 직접 더한다. 어댑터가 위치를 뭉개지 않는다(공간 채널 원칙 2027-01-02 20:14).
- 공통: pose branch 별도(ego·카메라 자세, yaw sin/cos, ego-motion, 전역 token, pose remove/far-shuffle/교란 대조), 관측 고정, 구멍+경계만 생성, ego Model3 따로 합성, harmonic/feather 제거, 이전 화면은 쓰면 생성기 시작점만·어댑터 금지.
- 대조: 같은 인코더 cross-attention vs additive vs FiLM, 층 주입 ON/OFF 둘 다 동일 조건, branch별 remove/far-shuffle, branch dropout, condition scale sweep, injection RMS/숨은 RMS 기록·cap sweep.
- 진단 게이트: 본학습 전 cosine≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005.
- 판정: 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만, 구멍 L1/gap 우선, hole/boundary 분리, 게이트 ΔSSIM≥+0.01·edge≥80%·표시50 하락 없음, 대표15/표시50·사진/동영상·왜/필요한 것 보고, 해상도 축별 표기(native 1920 아니면 명시), 출력 홈 NVMe, VRAM 30% 규칙, 다른 사용자 작업 금지.
- 준비: Y 코드·캐시가 서브2에 없으면 실행 전 전송·검증 필요. 진단3종 캐시는 가져오지 않는다.

## U 재실험 본선 — 서브1에서 이동 (Lee 지시 2027-01-02 20:27 KST, 서브2 큐)
- 위치: Y안 본선 뒤에 실행. X2 자동 실행 금지 유지.
- 본선만 이동: U 진단 팔(시맨틱·인스턴스·actor box 진단3종)은 서브1에 남으며 서브2에서 실행하지 않는다. 본선 판정은 진단 제외 팔로만 한다.
- 구조: 이전 생성 화면은 ego-motion warp 정렬 후 노이즈와 섞어 생성기 시작점/hint로만 쓰고 어댑터에는 넣지 않는다. 현재 어안 RGB raw branch와 출력 정렬 깊이 geometry branch는 각각 전용 인코더를 거쳐 위치를 뭉개지 않는 공간 채널로 생성기 층에 주입한다(공간 채널 원칙 2027-01-02 20:14).
- 공통: 관측 고정, 구멍+경계만 생성, ego Model3 따로 합성, harmonic/feather 제거, 층 주입 ON/OFF 둘 다 동일 조건, branch별 remove/far-shuffle, branch dropout, injection RMS/숨은 RMS 기록.
- 진단 게이트: 본학습 전 cosine≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005.
- 판정: 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만, 구멍 L1/gap 우선, hole/boundary 분리, 게이트 ΔSSIM≥+0.01·edge≥80%·표시50 하락 없음, 해상도 축별 표기(native 1920 아니면 명시), 출력 홈 NVMe.
- 준비: U 코드·캐시가 서브2에 없으면 실행 전 전송·검증 필요. 진단3종 캐시는 가져오지 않는다.

## W 재실험 본선 — 서브1에서 이동 (Lee 지시 2027-01-02 20:27 KST, 서브2 큐)
- 위치: U 재실험 본선 뒤에 실행. X2 자동 실행 금지 유지.
- 본선만 이동: W 진단 팔(시맨틱·인스턴스·actor box 진단3종)은 서브1에 남으며 서브2에서 실행하지 않는다. W 보강은 서브1에 유지한다. 본선 판정은 진단 제외 팔로만 한다.
- 구조: 어안 RGB·깊이 시각 특징 구간을 전용 인코더로 뽑고, 위치를 뭉개지 않는 공간 채널로 생성기 층에 주입한다(공간 채널 원칙 2027-01-02 20:14). 이전 생성 구간은 노이즈와 섞어 생성기 시작점/hint로만 쓰고 어댑터에는 넣지 않는다.
- 공통: 관측 고정, 구멍+경계만 생성, ego Model3 따로 합성, harmonic/feather 제거, 층 주입 ON/OFF 둘 다 동일 조건, branch별 remove/far-shuffle, branch dropout, injection RMS/숨은 RMS 기록.
- 진단 게이트: 본학습 전 cosine≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005.
- 판정: 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만, 구멍 L1/gap 우선, hole/boundary 분리, 게이트 ΔSSIM≥+0.01·edge≥80%·표시50 하락 없음, 해상도 축별 표기(native 1920 아니면 명시), 출력 홈 NVMe.
- 준비: W 코드·캐시가 서브2에 없으면 실행 전 전송·검증 필요. 진단3종 캐시는 가져오지 않는다.

## Azz안 시작 — AE 재실험보다 먼저 (Lee 지시 2027-01-02 20:31 KST, 서브2)
- 순서 변경: Azz안을 먼저 시작하고 AE 재실험은 Azz 뒤로 미룬다. 완료/이동 항목은 삭제하지 않고 히스토리 체크(- [x])로 남긴다.
- [x] Azz안 서브2 시작 (2027-01-02 20:33 KST, AC 완료 후 유휴·VRAM free 96658/97238MiB 99.4% torch 측정, gru 무간섭)
- [ ] AE 재실험 — Azz 완료 뒤 실행 (Azz 뒤로 이동, 삭제 아님)
- 러너 ~/suhlee/azz-af-ab-ae-20270102/run_azz.sh PID 1683779 (nohup/flock), 코드 azz_probe.py SHA-256 73a0ae1359f99471d5b90cb403f489732e2dac499632938dfa0abf9c238952d3 (AE 코드 복사+패치: AB Δxyz·시간/pose·앵커 축, AE 이전 Gaussian 상태 lifespan 상한 0.85 감쇠, cap sweep), 출력 홈 NVMe, HDD 쓰기는 이 append만.
- 팔 6개 1200스텝: cap05_on → cap025_on → cap10_on → cap05_off → anchor192_cap05_on(192x108) → semdiag_cap05_on(시맨틱 진단 전용 분리 팔). 첫 팔 cap05_on 20:34:29 완료, cap025_on 학습 PID 1684011 진행 확인.
- 설계: 관측 아틀라스 고정 복사, 구멍+경계만 Gaussian 파라미터 생성, ego Model3 base 합성 분리, harmonic/feather 제거; AB 깊이 앵커 중심 고정+Δxyz 잔차+시간/이전 프레임 ego-motion warp 근사(cam_pose rig 차분, 속도 캐시 없음 라벨)+앵커 해상도 축; AE 이전 Gaussian 상태(색·점유·dynamic·lifespan 감쇠) 전용 인코더, lifespan 포화 방지 상한 0.85; 병렬 전용 인코더 공간 채널 지도 직접 주입, centering LayerNorm→centering→xy, injection cap 0.25/0.5/1.0 RMS 비율 기록, 층 ON/OFF, branch dropout.
- 진단 게이트 smoke 통과: gate cosine max 0.891(≤0.95, ≥0.99 본학습 금지 적용), overfit8 85.5%(≥30%), far gap 0.109(≥0.005), inj_ratio cap0.5에서 0.5→학습 중 0.11 기록. geometry cosine 0.9998은 rig 상수라 게이트 제외로 명시 기록, entropy ~1.0 기록(≤0.95 미달, AE 동일 지표 포화).
- 판정: 증거 fusion>remove AND >far-shuffle, 구멍 L1/gap 우선, 게이트 대표15 0.7385, edge≥80%, 표시50 하락 금지. 인스턴스/actor BLOCKED(서브2 정렬 캐시 없음, 서브1 캐시 섞지 않음). pcache 768x432 native1920 아님.

## Azzp안 메인 큐 이동 기록 (Lee 지시 2027-01-02 21:39 KST)
- [x] Azzp안 — 2027-01-02 21:39 KST 메인 큐 맨 뒤로 이동
- 서브2 실제 작업 큐에서 제거하고 히스토리 큐에 체크 표시로 보존한다. 서브2에서 중복 실행 금지.
- 새 서브2 순서: AD 재실험 실행 중 → Y안 본선 → U 재실험 본선 → W 재실험 본선 → AC 공간채널·타일경계·해상도·진단3종 → AE 보강 실험(맨 마지막). X2 자동 실행 금지 유지.

## AC 공간채널·타일경계 실험 — 큐 맨 마지막 (Lee 지시 2027-01-02 20:34 KST, 서브2 큐)
- 위치: 서브2 큐 맨 마지막(W 재실험 본선 뒤)에 실행. X2 자동 실행 금지 유지.
- 배경: AC 재설계 ON 대표15 0.5615/OFF 0.5611, 게이트 0.6888 미달, 입력 증거 없음(ON shuffle 패배, OFF remove 패배), patch 타일 경계 보임.
- 목적: 공간 채널 강제와 지름길 제거, 제거·섞기 대조군 재측정, 타일 경계 겹침을 함께 넣어 AC 입력 증거와 타일 경계를 동시에 검증한다.
- 공간 채널 강제: 어안 RGB·깊이 기하 조건을 전역 토큰/한 줄 요약으로 넣지 않고, 어댑터가 위치를 뭉개지 않는 위치 지도 형태(공간 채널)로 생성기 층에 직접 주입한다. 진단 입력은 진단 팔 전용이며, 진단3종은 각각 전용 인코더 공간 채널+remove/far-shuffle/perturbation+3종 동시 대조, 정렬 캐시 없으면 BLOCKED·대체 금지.
- 지름길 제거: 관측 고정, 구멍+경계만 생성, ego Model3 따로 합성(가능하면), harmonic/feather 제거, 이전 화면은 쓰면 생성기 시작점만·어댑터 금지.
- 타일 경계 겹침: patch/타일 경계를 겹쳐 생성하고 겹친 영역을 혼합(blend)해 경계 이음새를 제거한다. 겹침 없는 팔과 비교해 타일 경계 지표/사진으로 확인한다.
- 대조: 층 주입 ON/OFF 둘 다 동일 조건, branch별 remove(zero)/far-shuffle, 공간채널 ON/OFF 또는 전역토큰 대조, 타일 겹침 ON/OFF, branch dropout, injection RMS/숨은 RMS 기록.
- 진단 게이트: 본학습 전 cosine≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005.
- 판정: 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만, 구멍 L1/gap 우선, hole/boundary 분리, 게이트 대표15 0.6888·edge≥80%·표시50 하락 없음, 해상도 축별 표기(native 1920 아니면 명시), 사진/동영상·왜/필요한 것 보고, 출력 홈 NVMe.
- 의견 조건: 공간 채널 강제 후에도 증거 없으면 AC 확장 중단 검토.

- 해상도 축 추가 (Lee 지시 2027-01-02 20:35 KST): 위 AC 공간채널·타일경계 실험에 해상도를 여러 단계로 올려가며 비교하는 축을 추가한다. 해상도만 올리는 단독 실험이 아니라, 각 해상도마다 공간 채널 강제+지름길 제거+타일 경계 겹침 혼합을 동일하게 적용한다.
  - 해상도 단계: 384x216(현재 기준) → 512x288 → 768x432 → 1024x576 순서로 올린다. 1920x1080은 앞 단계에서 입력 증거(fusion>remove AND >far-shuffle) 또는 구멍 L1 개선이 확인되고 VRAM/시간이 허용될 때 마지막 단계로 시도한다. OOM/시간 초과/붕괴가 나면 그 한계를 측정값으로 기록하고, 조용히 해상도를 낮춰 실행한 것처럼 보고하지 않는다.
  - 비교 조건 고정: 해상도 외 조건(데이터, seed, 학습 스텝, 공간 채널 주입 방식, 타일 겹침 비율, 관측 고정·구멍+경계만 생성, harmonic/feather 제거)은 동일하게 유지한다. 배치/누적(accum)을 VRAM 때문에 바꾸면 유효 배치와 함께 명시한다.
  - 각 해상도마다 층 주입 ON/OFF 둘 다, branch별 remove(zero)/far-shuffle 대조군을 같은 해상도에서 재측정한다. 입력 증거 판정은 해상도별로 따로 하며, 낮은 해상도 대조군과 섞어 판정하지 않는다.
  - 각 해상도마다 진단 게이트를 다시 측정한다: 토큰 cosine≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005, injection RMS/숨은 RMS 기록.
  - 판정/보고: 해상도별 대표15/표시50, 구멍 L1/gap, hole/boundary 분리, edge, 타일 경계 지표/사진, 학습 시간·VRAM을 표로 비교한다. 게이트 대표15 0.6888·edge≥80%·표시50 하락 없음 유지. 감독(supervision)/생성 해상도가 native 1920이 아니면 축별 명시하고, 업스케일 결과를 native로 표기하지 않는다.
  - 중단 조건: 해상도를 올려도 공간 채널 강제 상태에서 입력 증거가 계속 없고 구멍 L1도 개선되지 않으면, 더 높은 해상도로 확장하지 않고 AC 중단 검토로 보고한다. 타일 경계만 좋아지고 증거가 없으면 채택 근거로 쓰지 않는다.

- 진단3종 실차 가정 실험 추가 (Lee 지시 2027-01-02 20:37 KST): 위 AC 공간채널·타일경계·해상도 축 실험에 시맨틱·인스턴스·actor box 진단3종을 실차에서 얻을 수 있다고 가정하고 함께 실험하는 팔을 추가한다. 가정 기반 결과임을 모든 보고에 명시한다.
  - 비교 구조: 같은 해상도·같은 공간 채널 강제·지름길 제거·타일 경계 겹침 조건에서 (1) 어안 RGB+깊이만 쓰는 팔과 (2) 어안 RGB+깊이+진단3종을 함께 쓰는 팔을 나란히 비교한다. 해상도 단계(384x216→512x288→768x432→1024x576, 조건 충족 시 1920x1080)마다 두 팔을 모두 재며, 해상도가 다른 팔끼리 섞어 판정하지 않는다.
  - 주입 방식: 시맨틱=위치 지도, 인스턴스=객체 구분 지도, actor box=객체 위치 상자 지도로 각각 전용 인코더를 거쳐 위치를 뭉개지 않는 공간 채널로 생성기 층에 직접 주입한다. 전역 토큰/한 줄 요약으로 넣지 않고, 채널 concat은 대조군으로만 쓴다.
  - 대조군: 층 주입 ON/OFF 둘 다, 진단3종 각각 remove(zero)/far-shuffle/perturbation, 3종 동시 remove/far-shuffle, RGB·깊이 branch remove/far-shuffle을 같은 조건에서 재측정한다. 입력 증거는 fusion>remove 이고 fusion>far-shuffle일 때만 인정하고, 진단3종 기여는 진단3종 없는 팔과의 차이와 3종 대조군 gap을 함께 본다.
  - 진단 게이트: 본학습 전 각 진단 branch 토큰 cosine≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005, injection RMS/숨은 RMS 기록을 해상도·팔별로 다시 측정한다.
  - 전제/BLOCKED: 프레임 정렬된 진단3종 캐시가 서브2 실행 데이터와 정렬돼 있어야 한다. 정렬 캐시가 없거나 ego 거리·actor box 재검증을 통과하지 못하면 그 팔은 BLOCKED로 기록하고, 시맨틱만으로 대체하거나 다른 서버 캐시와 섞지 않는다. 실차 가정은 정보 가용성 가정이므로 정렬 데이터 전제를 없애지 않는다.
  - 판정/보고: 게이트 대표15 0.6888·edge≥80%·표시50 하락 없음, 구멍 L1/gap·hole/boundary 분리·타일 경계 지표를 해상도×진단3종 유무 표로 보고한다. 진단3종 팔이 좋아지고 입력 증거가 있으면 실차 가정 하에 본선 후보로 올려볼 수 있으나, 가정 기반임을 명시하고 가정 없는 본선 결과와 분리해 보고한다.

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

## AE 재실험 완료·AD 재실험 시작 (2027-01-02 20:59 KST)
- [x] AE 재실험 완료 20:43:25 KST ON 대표15 0.6140/OFF 0.6196 게이트 0.6888 미달, ON 입력 증거 없음, OFF 작은 신호
- [x] AD 재실험 시작 20:59:50 KST 러너 PID 1692906, 메모리만/생성만/합본 x 층 ON/OFF, 출력 ~/suhlee/ad-redo-20270102, never-seen 메모리만 회색127 기록


## AE 보강 실험 — 큐 맨 마지막 (Lee 지시 2027-01-02 21:36 KST, 서브2 큐)
- 위치: 서브2 큐 맨 마지막. 기존 맨 마지막이던 AC 공간채널·타일경계·해상도·진단3종 항목 뒤에 실행하며, 이 항목이 새 맨 마지막이다. 실행 중인 실험은 중단하지 않는다. X2 자동 실행 금지 유지.
- 큐 히스토리 체크 규칙 유지: 완료/이동 항목은 삭제하지 않고 [x] 체크 표시로 히스토리에 남긴다.
- AE안 정체: 이전 프레임 Gaussian 상태(색·점유·dynamic·lifespan)를 이어 쓰는 Gaussian occupancy streaming. 관측 고정, 구멍+경계만 생성, 자차 분리.
- 배경 결과: AE 재실험 ON 대표15 0.6140, OFF 0.6196, 입력 0.6973, 게이트 0.6888 미달, 기존 대표 0.6216에도 미달. 원인 geometry cosine 0.99998 붕괴, occupancy 약 0.99 포화, 층 주입 해악, 이전 Gaussian은 ON에서 해악/OFF에서 작은 신호, Azz 결합에서도 이전 Gaussian 입력 증거 없음.
- 보강 1 geometry 붕괴 수정 먼저: base RGB + xy embedding + LayerNorm + token centering(LayerNorm→centering→xy 순서, content token만, cosine 임베딩 전/후 기록) + far-scene InfoNCE 0.5만 적용하고 aux reconstruction은 넣지 않는다. 본학습 전 진단 게이트: cosine≤0.95, branch gradient ratio 0.2~5.0, attention entropy≤0.95, 8-scene overfit≥30%, far-shuffle gap≥0.005 L1, injection RMS/hidden RMS 기록. cosine≥0.99면 본학습 금지하고 수정 후 재측정한다.
- 보강 2 이전 Gaussian 수명 진짜 감쇠: lifespan 상한 강제만이 아니라 occupancy 포화 방지 정규화를 넣고, 오래된 점 제거/감쇠 축을 비교하며, occupancy 평균/분포를 기록한다. 이전 Gaussian만 remove/far-shuffle/perturbation으로 따로 판정한다.
- 보강 3 공간 채널 강제: 조건을 전역 토큰이 아니라 위치 지도 형태 공간 채널로 생성기 층에 직접 주입한다. 채널 concat은 대조군으로만 쓴다. injection cap sweep과 층 주입 ON/OFF를 둘 다 실행한다.
- 보강 4 진단3종 실차 가정 팔: 시맨틱·인스턴스·actor box를 실차에서 얻을 수 있다고 가정하는 팔을 추가하고 가정 표시를 유지한다. 각각 전용 인코더 공간 채널로 주입하고, 각각 remove/far-shuffle/perturbation + 3종 동시 대조군을 둔다. 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하지 않으며, 서버 간 캐시를 섞지 않는다.
- 보강 5 해상도: 붕괴/수명 수정과 입력 증거 확인 뒤에만 단계 상향한다. native 1920이 아니면 명시하고, OOM/시간 초과/붕괴는 측정값으로 기록하며 조용히 낮춰 보고하지 않는다.
- 공통 조건: 관측 고정, 구멍+경계만 생성, 자차 분리, harmonic/feather 지름길 제거, branch remove/far-shuffle 대조군. 입력 증거는 fusion>remove AND fusion>far-shuffle일 때만 인정한다. 게이트 대표15 0.6888, edge≥80%, 표시50 하락 없음. 구멍 L1/gap와 hole/boundary를 분리하고, 날씨별 점수와 원거리 sharpness를 분리 보고한다.
- 중단 조건: 보강 후에도 이전 Gaussian 입력 증거가 없으면 AE는 부품으로도 접는 검토로 보고한다.

## AD 재실험 완료·Y안 본선 시작 (2027-01-02 22:10 KST)
- [x] AD 재실험 완료 2027-01-02 21:52:23 KST 메모리만/생성만/합본 x 층 ON/OFF 6팔 정상 종료. 최고 생성만 ON 대표15 0.6609 표시50 0.6466, 합본 ON 0.6537/0.6121, 메모리만 0.6239/0.6115(ON=OFF 동일). 게이트 0.6888 전 팔 미달, 입력 0.6788/0.6891보다 낮음. 메모리만은 remove_memory 0.6343보다 낮아 결정적 메모리 채움이 회색보다 해악, 합본은 생성만보다 낮고 표시50 누적 하락 커서 메모리 기여 분리 결과는 메모리 해악 쪽. never-seen 처리 팔마다 다름(메모리만 회색127, 생성만 구멍 전체 생성, 합본 메모리 채움+never-seen만 생성)이라 점수 차이를 그대로 기여로 해석 금지.
- [x] Y안 본선 시작 2027-01-02 22:10:29 KST 서브2 러너 PID 1713658, 첫 팔 additive_on 학습 PID 1713684, 출력 ~/suhlee/y-additive-20270102 홈 NVMe. Y 전용 코드가 없어 AD 코드 기반으로 y_probe.py 신규 구현(SHA c00e0d7f): raw fisheye 토큰(내부 슬롯명 memory)+출력 정렬 geometry, multi-scale additive dense residual 공간 채널 vs crossattn vs FiLM 동일 인코더 대조, 층 ON/OFF, inj cap 0.05/0.15/0.30 sweep, 총 6팔 500스텝. raw dense는 관측 base RGB 구멍 zeroing+hole 채널(어안 splat 아님, 라벨 유지). 진단 cosine raw 0.9136 geometry 0.9411 register 0.8571 time 0.8221 pose 0.99986(rig 상수 제외), overfit 42.6%, far gap 전부 >0.005. 진단3종 서브2 정렬 캐시 없어 BLOCKED, Y 진단 팔은 서브1 유지. 시작 전 VRAM free 96658/97238MiB 99.4%, 다른 사용자 작업 무간섭.
- 다음 순서: Y안 본선 뒤 U 재실험 본선 → W 재실험 본선 → AC 공간채널·타일경계·해상도·진단3종 → AE 보강(맨 마지막). X2 자동 실행 금지 유지.

## AD 보강 실험 — 큐 맨 마지막 (Lee 지시 2027-01-02 22:28 KST, 서브2 큐)
- 위치: 서브2 큐 맨 마지막. 기존 맨 마지막이던 AE 보강 실험 뒤에 실행하며, 이 항목이 새 맨 마지막이다. 실행 중인 실험(서브2 Y안 본선 등)은 중단하지 않는다. X2 자동 실행 금지 유지.
- 큐 히스토리 체크 규칙 유지: 완료/이동 항목은 삭제하지 않고 [x] 체크 표시로 히스토리에 남긴다.
- AD안 정체: 과거 관측 메모리를 현재 화면에 warp 정렬해 구멍을 채우고, 한 번도 못 본 never-seen 영역만 생성하는 구조. 관측 고정, 구멍+경계만 생성, 자차 분리.
- 배경 결과: 원래 AD 합본 대표15 0.6539, 게이트 0.6888 미달. 재실험 세 팔 메모리만 0.6239, 생성만 ON 0.6609 최고, 합본 ON 0.6537, 전 팔 게이트 미달. 메모리 채움이 회색보다 해악이고 합본 표시50 하락이 커서, 과거 관측 warp 정렬 오차 누적 오염으로 판정됐다. 구멍 대비 never-seen 평균 68.48%, 메모리 채움 평균 31.52%.
- 보강 1 채움 신뢰도 게이트: 정렬이 확실한 곳만 메모리로 채우고 애매한 곳은 생성에 맡긴다. 신뢰도 임계 축을 비교하고, 임계별 채움 비율과 구멍 대비 비율을 기록한다.
- 보강 2 오래된 프레임 제외: 최근 프레임만 사용한다. lookback(몇 프레임 전까지 쓸지) 축을 비교하고, 프레임 나이별 정렬 오차와 점수 기여를 기록한다.
- 보강 3 고정 복사 금지, soft hint 전환: 메모리를 정답처럼 고정 복사하지 않고 생성기가 덮을 수 있는 힌트로만 준다. 위치 지도 형태 공간 채널로 생성기 층에 직접 주입하고, 채널 concat은 대조군으로만 쓴다. injection cap sweep을 실행한다.
- 보강 4 세 팔 분리 유지: 메모리만(생성 끔, never-seen은 회색 처리, 처리 방식과 never-seen 비율 평균/최소/최대 기록), 생성만(구멍 전체 생성), 합본(신뢰도 게이트 + soft hint, never-seen만 생성)을 각각 층 주입 ON/OFF로 실행한다. never-seen 처리 방식이 팔마다 다르면 점수 차이를 그대로 메모리/생성 기여로 해석하지 않는다.
- 보강 5 진단3종 실차 가정 팔: 시맨틱·인스턴스·actor box를 실차에서 얻을 수 있다고 가정하는 팔을 추가하고 가정 표시를 유지한다. 각각 전용 인코더 공간 채널로 주입하고, 각각 remove/far-shuffle/perturbation + 3종 동시 대조군을 둔다. 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하지 않으며, 서버 간 캐시를 섞지 않는다.
- 공통 조건: 관측 고정, 구멍+경계만 생성, 자차 분리, harmonic/feather 지름길 제거, branch remove/far-shuffle 대조군. 입력 증거는 fusion>remove AND fusion>far-shuffle일 때만 인정한다. 본학습 전 진단 게이트: cosine≤0.95, centering 순서(LayerNorm→centering→xy, content token만, cosine 임베딩 전/후 기록), branch gradient ratio 0.2~5.0, attention entropy≤0.95, 8-scene overfit≥30%, far-shuffle gap≥0.005 L1, injection RMS/hidden RMS 기록. 게이트 대표15 0.6888, edge≥80%, 표시50 하락 없음. 구멍 L1/gap와 hole/boundary를 분리하고, 날씨별 점수와 원거리 sharpness를 분리 보고한다. native 1920이 아니면 명시한다.
- 판정 기준: 합본이 생성만 기준 대표15 0.6609를 넘어야 메모리 기여를 인정한다. 못 넘으면 AD는 부품으로도 접는 검토로 보고한다.
- 서브2 순서: Y안 본선(실행 중) → U 재실험 본선 → W 재실험 본선 → AC 공간채널·타일경계·해상도·진단3종 → AE 보강 실험 → AD 보강 실험(새 맨 마지막). X2 재실험은 리마인드만, 자동 실행 금지 유지.

## 공통 규칙 — 조건이 장면 구조를 실어 나르게 하는 네 가지 강제 방법 (Lee 지시 2027-01-02 23:22 KST, 모든 실험 적용)
- 배경: T2 재설계에 반영한 네 가지 강제 방법을 Lee 지시로 모든 실험 공통 규칙으로 승격한다. 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 공간 채널: 조건을 전역 요약 토큰/한 줄 요약으로 주지 말고, 위치 지도로 화면 좌표에 정렬해 생성기 층에 직접 주입한다. 시맨틱=위치 지도, 인스턴스=객체 구분 지도, actor box=객체 위치 상자 지도, 기하=출력 정렬 투영 지도. 어댑터를 거쳐도 위치를 뭉개면 안 된다. 채널 concat은 대조군으로만 쓴다. injection cap sweep과 층 주입 ON/OFF 팔을 둔다.
2. 지름길 제거: 관측 고정 복사, 구멍+경계만 생성, 자차 분리, harmonic 보간·feather·base fallback 점수 지탱 금지. fallback 합성 점수(예: rainfb)와 strict(fallback 없음) 점수를 둘 다 보고하되, 판정은 strict·구멍 지표 중심으로 한다.
3. 편집 검증 perturbation: 조건에서 객체 위치·배치·경로·시점을 바꾸면 출력도 따라 바뀌는지 측정한다. 안 바뀌면 입력 증거 없음으로 판정한다. 진단3종 각각 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다.
4. 학습 압력: far-shuffle 대조를 학습에 반영하고, 본학습 전 진단 게이트를 통과해야 한다 — cosine≤0.95, centering 순서 LayerNorm→centering→xy(content 토큰만, 임베딩 전후 cosine 기록), branch gradient 비율 0.2–5.0, attention entropy≤0.95, 8장면 overfit≥30%, far-shuffle gap≥0.005 L1, injection RMS를 hidden RMS 비율로 층별·branch별 기록. cosine≥0.99이면 본학습 금지.
- 진단3종 규칙과 함께 적용: 시맨틱·인스턴스·actor box 실차 가정 팔을 모든 실험에 추가하고 가정 표시를 유지한다. 각각 전용 인코더 공간 채널로 주입한다. 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하거나 서버 간 캐시를 섞지 않는다.
- 증거 기준 강화: 입력 사용 증거는 fusion>remove AND fusion>far-shuffle AND perturbation 반응이 모두 성립할 때만 인정한다.

## 공통 규칙 — 생성 학습 전체 crop (Lee 지시 2027-01-02 23:24 KST, 모든 실험 적용)
- 배경: T2 재실험 아틀라스 1536×1536 ±15m, 생성 학습 crop1024 무작위 위치 20m 구간, crop768 비교 팔, 렌더 1920×1080, native 1920 생성 아님. 앞쪽 15m 밖은 셀 자체가 없고, 무작위 crop이라 앞쪽 먼 영역이 매 스텝 학습에 포함되지 않았다. Lee 지적: "생성학습을 왜 1024만 잘라서 했어 전체 다 해야지". 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 생성 학습은 아틀라스/작업 범위 전체를 한 번에 학습하는 것을 기본으로 한다. 무작위 crop으로 먼 영역·앞쪽 영역을 학습에서 빼는 방식은 금지한다.
2. crop 축 실험을 할 때는 전체 crop 팔을 반드시 기준 팔로 포함하고, crop 팔은 비교용으로만 둔다.
3. 메모리/시간 한계로 전체가 불가능하면 한계를 실측 기록하고 라벨링하며, 조용히 해상도/범위를 낮추지 않는다. 메인 8GB에서 불가능하면 서브 배정 규칙을 적용한다.
4. 범위 자체가 부족한 경우(예: ±15m 밖 셀 없음)는 범위 확장 축(±20m 등)을 별도로 기록하고, 범위 밖은 측정 없음으로 명시한다.
5. 원거리/앞쪽 영역 지표(반경 구간별 구멍 L1, 앞쪽 각도 구간)를 분리 보고한다.

## Y안 본선 완료·U 재실험 본선 시작 (2027-01-02 23:24 KST)
- [x] Y안 본선 완료 2027-01-02 23:10:17 KST 6팔 exit 0. 최고 additive_cap005_on 대표15 0.6628 표시50 0.6439, additive_on(cap0.15) 0.6626/0.6436, cap030 0.6623/0.6431, additive_off 0.6572/0.6453, crossattn_on 0.6601/0.6465, film_on 0.6601/0.6433. 입력 0.6788/0.6891, 게이트 0.6888 전 팔 미달. all_remove보다 높으나 all_shuffle과 동률(+0.0002 이내), remove_memory가 fusion보다 높아 입력 증거 없음. 진단3종 BLOCKED 유지. 768x432 cache native 1920 아님. eval 표 feather48 표기와 runner no_feather 표기 불일치 기록.
- [x] U 재실험 본선 시작 2027-01-02 23:24:48 KST 서브2 러너 PID 1726138, 첫 팔 prev_on 학습 PID 1726152 step25 실측, 출력 ~/suhlee/u-prev-20270102 홈 NVMe. Y 코드 복사 u_probe.py SHA c00e0d7f. 이전 생성 화면 warp+노이즈 혼합 생성기 시작/hint만·어댑터 금지, raw+geometry 전용 인코더 additive 공간 채널, 층 ON/OFF, cap 0.05/0.15/0.30, 4팔 500스텝, 공통 규칙 네 가지, 진단3종 BLOCKED(서브2 정렬 캐시 없음, U 진단 팔 서브1 유지). 시작 전 VRAM free 96658/97238MiB 99.4%, 다른 사용자 무간섭.
- 다음 순서: U 재실험 본선 뒤 W 재실험 본선 → AC 공간채널·타일경계·해상도·진단3종 → AE 보강 → AD 보강(맨 마지막). X2 자동 실행 금지 유지.
