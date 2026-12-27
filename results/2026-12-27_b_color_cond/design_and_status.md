# (깊이센서) 메인 B안 윤곽+색 조건 — 설계·큐 상태

2026-12-27 Lee 지시: B안 윤곽에 색을 넣어보자.
배경: 깊이 B안(윤곽만) 대표15 SSIM 0.4283, 색상 상관 0.482로
낮음. 원래(어안만) 색 조건은 0.377 vs 윤곽 0.416으로 실패
(results/2026-12-17_b_content_cond, 동결 canny ControlNet에 색
덩어리가 분포 밖이라는 가설). 깊이 조건 재실험 원칙(원래 결과는
목록 출처일 뿐, 깊이 조건에서 다시 판정)대로 깊이 투영 BEV 색으로
재실험한다.

## 큐 순서 (메인)

B안 Union 재실행(실행 중) → C안 보강(데이터 확장+인코더 사전학습,
대기 중) → **이 실험** → 이후 C핀홀/F/G는 이만큼 뒤로 밀림.
파이프라인은 앞 작업 프로세스(b_pin_components,
c-expand-pretrain-pipeline 등)가 사라지고 GPU 메모리가
2,000MiB 미만이 될 때까지 60초 간격 대기(최대 8시간).

## 설계 (단일 변수)

- 조건만 교체: 깊이 BEV 윤곽(canny) → 깊이 BEV 색(median blur
  k=5 + 채널별 4단계 양자화) 위에 흰 윤곽 오버레이.
  기존 `sdxl_lora_train.py condcolor`/`make_color_condition` 재사용,
  원래 색 조건과 같은 형태라 형태 차이는 깊이 BEV 자체뿐이다.
- 나머지 깊이 B안 레시피 동일: train 303쌍, combos4×2epoch=
  2,424스텝, LoRA rank16 lr2e-4 warmup100 seed0, SDXL+
  동결 ControlNet canny, 시맨틱 GT 입력 없음, 에고 Model3 기존
  데이터셋 그대로.
- 평가: 대표15쌍 ID 고정, cond0.6 주 판정(윤곽 B안 0.4283과
  best-vs-best), cond0.3 보조(조건×강도 상호작용, 원래 실험에서
  미검증이던 축), 표시50 cond0.6. seed0 20스텝 768×432.
- 게이트: ΔSSIM ≥ +0.01(0.4383 이상), 엣지 유지 ≥80%, 사진 확인.
  색상 상관 상승만으로는 채택하지 않는다(원래 실험에서 색상
  상관 +0.094에도 SSIM -0.039로 기각된 전례).
- 예상 소요: 조건 데이터셋 수분 + 캐시 약 1~5분 + 학습 약 50분
  + 평가15×2 약 25분 + 표시50 약 41분 ≈ 2시간.

## 산출물 (완료 후 필요)

- 서버: `b-depth-dataset-condcolor`, 캐시 `/mnt/data/b-color-cache`
  (약 8.6G, 재생성 가능), `b-color-train/lora-final`,
  `b-color-eval15-cond{0.6,0.3}`, `b-color-eval-disp50`,
  `b-color-media/{contact_sheet.jpg, gt_vs_b_color.mp4, agg.json}`
  (영상 GT|결과 2분할 H.264/yuv420p/faststart).
- 완료 시 사진·영상·설명 보고, 깊이 Space 로그, 커밋
  (main-depth-camera)은 결과 확정 후 기록.
- 코드: `b-color-pipeline.sh`, `b_color_media.py` (로컬+메인 동일).
