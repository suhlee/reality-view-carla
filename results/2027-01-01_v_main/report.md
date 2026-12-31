# V 본실험 시작 + V2 어댑터/raw+geometry 큐 맨앞 (Lee 지시 2027-01-01 00:56 KST)

## V 본실험 시작 (서브2)

- 서버: 서브2 `<host>`, 계정 `suhlee`, PID 640466, 2027-01-01 01:02 KST경 시작, 01:03 KST 학습 진입 확인 (진단 완료, JVP 경로 진입).
- 시작 VRAM free 58,767/97,887MiB (60.0%)로 30% 규칙 충족. free<6GiB guard는 우리 작업만 대기, 다른 사용자 무간섭.
- 스크립트: 서브2 `/mnt/hdd/suhlee/v-orv-probe-20261231/v_main_experiment.py` (SHA-256 `2f7cd2ac7cd5b48f8c4263543bd18948f4f1cd7c527caf350e8982a862240281`, 로컬 복사본과 일치), 로그 `v_main.log`, 출력 `v_main/`, PID 파일 `v_main.pid`.
- 구조: ORV 구조 참고 (공식 코드/모델 coming soon, 구조 모방). 병렬 인코더 + Spatial Adapter -> 공유 장면 표현 -> MeanFlow 목적함수(평균속도 항등식 JVP, 공식 조건부 가중치 없음) 생성 헤드 + 진짜 4DGS(gsplat rasterization, 속도/시간 중심/너비) + Planner 헤드. 이전 생성 화면 없음 (V2와 구분).
- 어댑터 branch 두 개만: raw(어안 RGB DINOv2 토큰+RGB CNN), geometry(깊이 CNN + 출력 화면 정렬 기하 투영 RGB latent(base 렌더) + 관측/구멍/lod/dist 마스크). temporal/diagnostic branch 제거.
- 어댑터 전달 원칙: 토큰마다 patch xy, camera ray(어안 190도 근사), ego 좌표계로 회전한 카메라 위치, yaw sin/cos, 시간, modality 임베딩. geometry는 출력 화면 정렬 (atlas top-down 변환을 cross-attention에 맡기지 않음). branch dropout 0.25, far-shuffle(같은 run 60프레임 이상 거리) 대조 margin0.05 weight3, hidden 대비 주입 RMS 비율 층별 기록 + 0.15 cap, 위치 손실 1+18*edge, feather48_a30.
- 팔 2개 각 1200스텝 batch8: earlymid(e2/e3/e4 주입), all(e2/e3/e4/d3/d2 주입). init은 probe3 parallel 체크포인트 268텐서.
- 대조군: raw/geometry/all remove·far-shuffle, no-4DGS, alpha 0.1/0.5. fusion>remove 이고 >shuffle일 때만 입력 사용 증거.
- 게이트: 대표15 input 0.6788+0.01=0.6888 이상, 엣지 유지 80% 이상, 표시50 하락 없음, 사진 확인.
- 감독/렌더 768x432 캐시 연속성 (native 1920 아님, 라벨 명시).
- 스모크: `--diag-only` 통과 (165초). 본학습 전 진단(earlymid, 시작 전):
  - correct vs far-shuffle cosine: raw 0.888, geometry 0.9987, all 0.915. geometry 토큰은 먼 장면과도 거의 같아 구분이 약함.
  - branch gradient norm: raw 0.0207, geometry 0.00068, inject 0.0120. geometry gradient가 raw의 약 1/30.
  - attention entropy inject3 6.826 / 최대 7.077 (거의 균일).
  - 8장면 overfit probe: loss 0.1827 -> 0.1122 (150스텝), far-shuffle loss 0.1196, gap 0.0074.
  - 주입 RMS 비율(cap 전): e2 0.279, e3 0.220, e4 0.386 (cap 0.15로 제한됨).

## V2 큐 맨앞 기록 (서브2)

- 큐 파일 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 맨 앞에 새 절 추가, 머리말 읽어 검증.
- 순서: 1. 실행 중 V 본실험, 2. 큐 맨앞(다음) V2 어댑터 전달 원칙 + raw+geometry 두 branch 재실험, 3. O2 FLUX 병렬구조, 이후 기존 큐.
- V2 설계 기록: 이전 생성 구간 8프레임 ego-motion warp+노이즈는 생성기 시작점으로만(어댑터 금지), MeanFlow 목적함수, 4DGS, Planner 유지. 어댑터 branch raw+geometry 두 개만, temporal/diagnostic 제거. 토큰 xy/ray/ego 카메라 위치·자세/yaw sin·cos/시간/modality, 기하 투영 출력 정렬, branch dropout+far-shuffle, hidden 대비 주입 RMS 비율 기록, 본학습 전 진단 4종. 비교 1프레임 vs 8프레임 vs 8프레임+최신 층 주입, 초기/중간 vs 전체 층. 대조군 prev remove/shuffle(far), warp 유/무, 노이즈 비율, 최신 층 on/off, raw/geometry/all remove·far-shuffle, no-4DGS. 게이트/1920 라벨/VRAM 규칙 포함.

## 완료 시 보고

- V 팔마다 대표15/표시50, 게이트, remove/shuffle 입력 사용 증거, 사진/동영상을 따로 보고한다.
- V 결과 보고 후 큐 맨앞 V2 어댑터/raw+geometry 재실험을 시작한다.
