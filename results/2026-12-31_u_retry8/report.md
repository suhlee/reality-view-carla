# U 재실험 시작 보고 (서브1, 2026-12-31 21:14 KST)

## 이유 (Lee 21:07 강조)
재실험 이유는 3개 비교 자체가 아니라, 이전 U 결과가 너무 안 좋아서
(대표15 병렬 융합 0.3750/표시50 0.3115, warp 0.3785/0.4225,
remove/shuffle이 fusion 이상이라 입력 사용 증거 없음) U를 보강하기로
한 것이다. 3개 비교는 보강이 됐는지 가르는 증거다.

## 보강 설계
- 주입 강도 재설계: 어댑터 출력을 사이트별 RMS 정규화해 고정 목표
  (0.05 / 0.15 스윕)로 제한. 이전에는 학습 스케일 0.10~0.18에
  후기 단일 블록 hook RMS가 1~2까지 폭발해 평균 도로 잔차로
  FLUX 화면을 덮었다.
- 주입 위치 재설계: 초기/중간만(d0,d6,d12,s0,s12) vs 전체 8곳.
- 위치 손실 강화: GT Sobel+Canny 토큰 가중 1+18*edge(기존 1+2),
  x0 손실 가중 1.0(기존 0.5), 잠재 공간 기울기 손실 x2,
  구간 시간차 손실 x1, hard-negative 대조 margin 0.05 가중 3
  (기존 0.02/1), branch dropout 0.25(기존 0.15).
- 8프레임 구간 생성: 이전 생성 구간 8프레임을 각각 ego-motion
  warp로 다음 구간 대응 프레임에 정렬하고 노이즈(sigma0=0.5)를
  섞어 시작점으로 삼아 다음 8프레임을 한 배치로 함께 생성.
  테슬라는 8개를 하나씩 다시 넣는 게 아니라 이전 구간을 노이즈
  섞어 다음 8개를 한 번에 만든다.
- 3개 비교(같은 어댑터, 표시50): 구간8(이전 8개 입력) /
  1프레임(이전 1개 입력, 순차) / 구간8+층별 최신 특징 재주입
  (디노이징 스텝마다 현재 잠재 추정으로 어댑터 특징을 다시 계산해
  주입). 대조군 remove_all/shuffle_all/nowarp/sigma 0.3·0.7.
  입력 사용 증거는 fusion > remove 이고 fusion > shuffle일 때만.

## 팔 순서 (각 1500스텝, 구간8 배치, 프레임 12,000장 상당)
1. seg8_earlymid_rms005 (초기/중간, RMS 0.05)
2. seg8_earlymid_rms015 (초기/중간, RMS 0.15)
3. seg8_all_rms005 (전체 사이트, RMS 0.05)

## 시작 확인
- 서브1 sub-server, 21:14:00 KST 시작, 러너 PID 2547674
  (21:14:58 실측 실행 중), 시작 VRAM free 65,455MiB/97,287MiB
  (67%, 30% 규칙 충족), 다른 사용자 작업 무간섭.
- smoke 2스텝 통과: hook RMS d0/d6/d12/s0/s12 모두 정확히 0.05,
  스텝당 약 4.3초(smoke 기준, 경합 변동). 팔당 학습 약 1.8시간
  예상(예측) + 평가/대조군/미디어.
- 코드 서브1 `/mnt/data/suhlee/u-flux-20261231/code/u_flux_retry8.py`
  SHA-256 dacfc11a5edfd831fdea5dedc868fc11531efd607ce0f7f4de8953fd03d15f14
  (로컬 사본과 일치), 로그 `out_retry8/logs/retry8.log`,
  요약 `out_retry8/summary_retry8.json`.
- 생성/감독 512x288 캐시, 렌더 768x432 업스케일. native 1920
  아님, 기존 U/F2 대비 연속성 진단으로 라벨.
- 게이트: F2 대표15 0.6230/표시50 0.5883 대비 ΔSSIM +0.01,
  엣지 유지 80%, 표시50 하락 없음, 사진/영상 확인.

## 재개 기록 (2026-12-31 22:41 KST, Lee 지시)
- 첫 팔 seg8_earlymid_rms005 학습 1500스텝 완료 후 평가 중 VRAM guard(free 5,478MiB <6GB)로 중단됐던 것을 재개했다.
- 재개 시점 서브1 VRAM free 61,213MiB/97,887MiB(약 62%, 30% 규칙 충족), 다른 사용자 작업 무간섭.
- 기존 코드가 완성된 첫 팔 체크포인트(seg8_earlymid_rms005.pt)를 불러와 학습을 건너뛰고 평가부터 재개한다. 이어서 seg8_earlymid_rms015, seg8_all_rms005 팔을 각 1500스텝 학습+평가한다.
- 재개 러너 PID 2626779 (서브1), 로그 out_retry8/logs/retry8_resume_20261231_2241.log, 요약 out_retry8/summary_retry8.json.
- 완료 시 팔마다 대표15/표시50(구간8·1프레임·최신 층 주입), remove/shuffle 입력 사용 증거, 게이트, 사진/동영상을 따로 보고한다.

## Final result (checked 2027-01-01)
- All 3 arms done. Gate F2 eval15 0.6230+0.01, disp50 0.5883: all missed.
- seg8_earlymid_rms005: eval15 0.2860; disp50 seg8 0.3616, frame1 0.4046, layerwise 0.3617, remove 0.3598, shuffle 0.3621.
- seg8_earlymid_rms015: eval15 0.2800; disp50 seg8 0.2981, frame1 0.3679, layerwise 0.2982, remove 0.3023, shuffle 0.2992.
- seg8_all_rms005: eval15 0.3596; disp50 seg8 0.3783, frame1 0.4112, layerwise 0.3788, remove 0.3786, shuffle 0.3784.
- No input-use evidence; seg8 worse than frame1, layerwise ~no change. Media in media/ per arm (contact segment8 + gt_vs segment8/frame1/layerwise, H.264 1024x288 yuv420p 10fps 50f).
