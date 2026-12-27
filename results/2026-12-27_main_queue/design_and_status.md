# (깊이센서) 메인 큐 정리 — 2026-12-27

Lee 지시 순서: **B 색 평가 → 유니온 평가 → 깊이 윤곽 → 의미 윤곽 → C 핀홀**

## 실측 상태 (2026-12-27 13:48 KST)

1. **B 색+윤곽 평가 — 완료** (13:38:53 종료)
   - 대표15 cond0.6 SSIM **0.4115** (윤곽만 B안 0.4283 대비 −0.0168,
     쌍 승리 2/15, 엣지 유지 92.3%), cond0.3 0.4212, 표시50 0.3552.
   - 게이트(0.4383) 미달로 기각 방향. 사진·영상은 메인
     `~/carla-work/b-color-media/{contact_sheet.jpg,gt_vs_b_color.mp4,agg.json}`.
   - 결과 보고·깊이 Space 로그·커밋은 별도 필요.
2. **유니온(ControlNet Union) 평가 — 실행 중**
   - `b-pin-union-eval2.sh` PID 1438623, 평가 자식 PID 1438641,
     13:44:56 시작, 대표15 → 표시50 → 미디어 순. GPU 50%, VRAM 1,264/8,192MiB.
   - 이전 실패 원인(장치 오류/OOM)은 동시 실행 겹침이었고, 이번엔 단독 실행.
3. **B 깊이 윤곽 — 큐 등록, 유니온 뒤 자동 시작**
4. **B 의미 윤곽 — 큐 등록, 깊이 윤곽 뒤 자동 시작**
5. **C 핀홀 — 일시정지 후 마지막 재개**
   - 원래 유니온과 병행해 prep(PID 1438080, pass1 350/581)이 돌고 있어
     Lee 순서대로 가려면 멈춰야 했다. bash PID 1438078 + prep 자식
     1438080에 SIGSTOP을 걸어 상태 T(정지)로 확인. 죽이지 않았으므로
     prep 진행분은 그대로 이어진다.
   - 오케스트레이터 `main-queue-20261227.sh` PID 1439384가 유니온 종료를
     기다렸다가 깊이 윤곽 → 의미 윤곽을 순차 실행하고, 끝나면
     SIGCONT로 C 핀홀을 재개한다. 로그 `~/carla-work/main-queue-20261227.log`.

## 깊이/의미 윤곽 설계 (단일 변수, B 색 실험과 같은 틀)

- 조건만 교체: 깊이 BEV canny 윤곽 → 아래 윤곽. 나머지 깊이 B안
  레시피 동일: train 303쌍, combos4×2epoch=2,424스텝, LoRA rank16
  lr2e-4 warmup100 seed0, 동결 ControlNet canny, 에고 Model3 기존 데이터.
- **깊이 윤곽**: BEV 셀 높이 차>0.4m 또는 log거리 차>0.3 경계 +
  관측 경계, 1셀 팽창. 입력은 깊이센서 투영 BEV(`/mnt/data/c-direct-prep`
  bev_extra)뿐.
- **의미 윤곽**: DINO 특징 kmeans8 의사라벨 경계, 1셀 팽창.
  시맨틱 GT 입력 없음(깊이센서 모드 규칙).
- 정의는 서브2 B안 보강(`sdxl_b_boost.py prep-conds`)과 동일하게 맞췄다.
  단 서브2는 전체학습, 메인은 LoRA라 점수 직접 비교는 불가, 각자
  자기 기준안(메인 윤곽 B안 0.4283) 대비로 판정한다.
- 평가: 대표15 cond0.6 주 판정(게이트 0.4383 이상, 엣지 유지 ≥80%),
  cond0.3 보조, 표시50 cond0.6. 완료 시 contact sheet
  (GT|조건|해당 윤곽|canny) + GT|결과 H.264 영상 + agg.json 자동 생성.
- 예상: 팔당 약 2시간(학습 약 50분+평가 약 66분+조건/캐시/미디어),
  두 팔 약 4시간. 유니온 평가(표시50 포함 약 1시간 추정) 뒤 시작이라
  C 핀홀 재개는 오늘 저녁 이후로 밀린다(추정).

## 코드 (로컬+메인 md5 일치 확인)

- `b_outline_cond.py`, `b_outline_media.py`, `b-outline-pipeline.sh`,
  `main-queue-20261227.sh`
- 로그: `~/carla-work/b-{depth,semantic}-outline-pipeline.log`,
  `~/carla-work/main-queue-20261227.log`

## 완료 후 필요

- 각 팔 결과 사진·영상·설명 보고, 깊이 Space 로그, 커밋(main-depth-camera).
- B 색 결과 보고·Space·커밋도 아직 남아 있다.
- C 핀홀이 재개됐는지 오케스트레이터 로그로 확인.
