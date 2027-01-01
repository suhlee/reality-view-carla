# T 입력 융합 병렬 인코더 + Spatial Adapter 재실험 — 시작 검증 보고

- 지시: Lee 2027-01-01 09:42 KST, 서브1 큐 앞 항목(T 병렬 재실험) 실행. W 재실험은 큐 맨 뒤 유지(09:41 기록 확인, 시작 기록에도 명시). stage d 셔플은 뒤 항목이라 실행하지 않음.
- 상태: **실행 중 (시작 검증 완료, 결과 미완)**. 서브1 host `sub-server`, account `suhlee`, PID **3203432**, 시작 2027-01-01 09:51 KST.
- 로그: 서브1 `/mnt/data/suhlee/t-3d-space-20261230/logs/t_parallel_main.log`
- 출력: 서브1 `/mnt/data/suhlee/t-3d-space-20261230/out_t_parallel_fusion/` (요약 `summary_t_parallel.json`, 체크포인트 `par_on.pt`/`par_off.pt`, 완료 시 contact 사진·GT|결과 영상)
- 코드: 서브1 `code/t_parallel_fusion.py` SHA-256 `ef8e41b9cd739429c86830169ccd31bddeab553bf675cac99663986110e5d843`, 러너 `code/run_t_parallel.sh`. 로컬 사본은 이 폴더 `code/`.
- 큐 기록: 서브1 `queue_stage4_onward.md`에 시작 기록 추가, W 맨 뒤 유지 명시.

## 설계 (가장 작은 올바른 실행 경로)

기존 T 아틀라스 완성 UNet(atlas1536 ±15m, 목표 중앙값 아틀라스, 합성/평가 동일)을 재사용하고 입력 융합만 교체했다. 기존 memmap 캐시는 읽기 전용으로 base9 부분만 읽으며, 그 안에 있는 시맨틱 채널은 읽지 않는다. diagnostic(semantic/map/waypoint/instance/actor box) 입력은 본선에 넣지 않았다.

- 어댑터 branch는 raw+geometry 두 개만. diagnostic/temporal branch 제거.
  - raw: 원본 어안 RGB. 동결 DINOv2 ViT-S/14 토큰(카메라당 392×224 입력, 8×14로 풀링) + 학습형 RGB CNN 특징.
  - geometry: 아틀라스(T 출력) 정렬 깊이 투영 RGB latent 입력 — 조화 채움 RGB base + 관측/구멍 마스크 + log-count + 비 + 자차 마스크 + X/Y + 방사 거리, CNN stride16 토큰.
- geometry 통과 조합 적용: base RGB 포함 + xy 임베딩 + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5만. geometry aux 복원 손실 없음.
- 어댑터 전달 원칙: 토큰마다 patch xy, camera ray, 카메라 위치/자세(yaw sin/cos, pitch sin/cos), 시간(단일 프레임 t=0 라벨), modality 임베딩. geometry는 아틀라스 출력 격자에 정렬해 토큰화. branch dropout 0.2/branch. hidden 대비 주입 RMS 비율 사이트별 기록.
- UNet stem은 좌표/마스크(obs/ego/X/Y)만 받는다. geometry base가 stem으로 직접 들어가는 지름길을 끊어 어댑터 전달을 강제한다.
- 층 주입 ON/OFF 동일 조건 비교: 같은 구조·파라미터 9,833,303.
  - `par_on`: Spatial Adapter cross-attention 층 주입 enc2/enc3/bottleneck/dec2, 주입 RMS 비율 목표 0.15.
  - `par_off`: 층 주입 없음, 어댑터 맵을 stem에만 concat.
- 각 팔 1500스텝, bs4, crop768. 평가 대조(같은 학습 모델, branch dropout 학습 후): fusion / remove_raw / farshuffle_raw / remove_geom / farshuffle_geom / remove_all / farshuffle_all. 입력 사용 증거는 fusion > remove 이고 fusion > far-shuffle일 때만 branch별로 인정.
- 게이트: 대표15 base_atlas1536_rainfb 0.7285 대비 ΔSSIM ≥ +0.01, 엣지 유지 ≥80%, 표시50 하락 없음, 사진 확인.

## 해상도 축 (숨기지 않음)

- 카메라/깊이 수집: native 1920×1080.
- raw branch 입력: 카메라당 392×224 축소(라벨), 토큰 8×14/카메라.
- 아틀라스 1536×1536 ±15m, 학습 crop768.
- 렌더/감독 화면 1920×1080, GT는 1920으로 리사이즈한 GT1920up(기존 stage a–c와 동일 라벨).
- 생성은 아틀라스 완성이라 native 1920 생성이 아니다.
- flip-TTA 없음(기존 stage a–c와 다른 점, 라벨). 양 팔·대조군 동일 조건.

## smoke/진단에서 고친 것

1. 첫 smoke: pooled 표현이 상수 임베딩(xy/modality)에 지배돼 geometry cosine 0.99995, InfoNCE가 상수(ln4)였다. pooled를 centering 전 평균+표준편차(geometry)/설명자 추가 전 평균(raw) 내용 표현으로 고쳤다.
2. ON 팔 3.9초/스텝 → 큰 해상도 사이트 질의를 2×2 풀링 후 델타 업샘플로 바꿔 약 2.0초/스텝(step100 실측 sec 204.5).
3. head/stem-map/adapter-FFN 마지막 층 zero-init으로 시작점이 조화 채움 base가 되게 했다(양 팔 동일).

## 본학습 전 진단 (실제 T 조건에서 재측정)

| 항목 | 값 | 제안 기준 | 판정 |
|---|---|---|---|
| geometry correct vs far-shuffle cosine | 0.98944 | ≤0.95 | 미달 |
| raw correct vs far-shuffle cosine | 0.92621 | — | 기록 |
| branch gradient geometry/raw 비율 | 4.5048 | 0.2–5.0 | 통과(상한 근접) |
| attention entropy 정규화(bottleneck) | 0.9946 | ≤0.95 | 미달 |
| 8장면 overfit 손실 감소(60스텝) | 91.2% | ≥30% | 통과 |
| 주입 RMS 비율(enc2/enc3/bot/dec2) | 0.150 | 기록 | 기록됨 |

cosine/entropy 미달은 초기화 시점 측정이며, InfoNCE와 본학습이 이를 벌리는지, 최종 판정은 fusion>remove/far-shuffle로 한다. 미달을 숨기지 않고 큐·요약에 기록했다.

## 시작 검증 (실측)

- 시작 VRAM free 71,127/97,287MiB = 73.1% (30% 규칙 충족, torch `cuda.mem_get_info` 측정).
- 09:53 KST par_on step1 loss 0.75219, l1 0.04802, VRAM free 52,977MiB, 주입 비율 0.150.
- 09:56 KST par_on step100 loss 0.70038, l1 0.01841, sec 204.5, VRAM free 52,975MiB. PID 3203432 생존 확인.
- free<6GiB guard는 우리 작업만 중단, 다른 사용자 작업 무간섭, 삭제 없음, 기존 체크포인트/캐시 보존.

## 다음 확인 지점

1. par_on step500 holdout (로그 `par_on holdout` 줄, 약 17분 간격으로 step500/1000/1500).
2. par_off 완료 후 평가 65프레임 × 7대조 × 2팔, `VERDICT` 줄과 `summary_t_parallel.json`의 `verdict`.
3. 완료 시 대표15/표시50/엣지, branch별 입력 사용 증거, 게이트 미달 이유, contact 사진, GT|par_on·GT|par_off 영상(H.264 yuv420p 10fps faststart, 1024×288)을 보고한다.
4. 예상 소요(라벨: step100 실측 기반 추정): par_on 약 51분 + par_off + 평가. 중단/가드 발생 시 로그 마지막 줄이 근거다.

## 최종 결과 (2027-01-01 11:23 KST 완료, 11:54 KST 확인)

- 서브1에 우리 실험 프로세스 없음 확인. 로그 `T_PARALLEL_DONE`, 요약 `out_t_parallel_fusion/summary_t_parallel.json`, 미디어 `contact_t_parallel.jpg`, `gt_vs_par_on.mp4`, `gt_vs_par_off.mp4`. 로컬 복사본은 이 폴더 `media/`에 가져왔고 SHA-256이 서브1 원본과 일치함을 확인했다(2027-01-01 11:56 KST). 영상은 H.264 1024×288 yuv420p 10fps 50프레임, ON/OFF 파일이 서로 다름을 확인했다.
- par_on (층 주입 ON): 대표15 **0.7285** (base 0.7285 대비 delta 0.0), 표시50 **0.6719** (-0.0001), edge_ret 1.0007.
- par_off (층 주입 OFF): 대표15 **0.7285** (delta 0.0), 표시50 **0.6719** (-0.0001), edge_ret 1.0016.
- 대조: raw/geometry/all remove·far-shuffle 전부 대표15 0.7285로 fusion과 동일 → **입력 사용 증거 없음**.
- 게이트 대표15 +0.01 미달, 표시50 하락 없음도 -0.0001로 엄밀히 미달, edge 유지 통과. 전체 게이트 미통과, 채택 없음.
- 왜: 본학습 전 geometry cosine 0.98944, attention entropy 0.9946으로 토큰 구분·집중이 약했고, 관측 아틀라스 고정+조화 채움 base가 점수 대부분을 만들어 어댑터를 제거/섞어도 화면이 같다. 층 주입 ON/OFF 차이도 없다.
- 해상도: 렌더 1920×1080, GT1920up, 아틀라스 1536×1536 ±15m, raw 입력 카메라당 392×224 축소 라벨. native 1920 생성 아님.

## 다음 큐 stage d 시작 (2027-01-01 11:54 KST)

- 서브1 큐 다음 항목 stage d actor-box shuffle 시작. 체인 PID 3303884, 학습 PID 3303886, `STAGE=d ONLY_ARM=fusion_d_shuffle_box LOW_MEM=1 WORKERS=2` 1500스텝 후 `STAGE=d EVAL_ONLY=1` 자동 실행.
- 로그: 서브1 `/mnt/data/suhlee/t-3d-space-20261230/logs/fusion_stage_d_shuffle_resume_20270101.log`. 시작 VRAM free 71,110MiB (약 73%, 30% 규칙 충족), memmap/base/extra cache 264 로드, `fusion_d_shuffle_box mode shuffle cin 45 train 240 hold 24` 진입 확인 (11:55 KST).
- 이전 stage d는 step500에서 중단됐고 shuffle 체크포인트가 없어 이 팔은 처음부터 재실행이다. channel/fusion/remove 체크포인트는 보존.
- 큐 파일에 T 병렬 완료와 stage d 시작 기록 append 완료. 다른 사용자 작업 무간섭, 삭제 없음.
