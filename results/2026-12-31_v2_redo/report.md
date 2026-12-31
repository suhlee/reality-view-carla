# 서브2 V2 재실험 보강안 시작 (Lee 승인 2026-12-31 21:17 KST)

## 결론
- 시작 가능해 시작함. 서브2 `<host>`, 계정 `suhlee`, PID 580257, 로그 `/mnt/hdd/suhlee/v-orv-probe-20261231/v2_redo.log`, 출력 `/mnt/hdd/suhlee/v-orv-probe-20261231/v2_redo/`.
- 시작 VRAM free 52,969/97,887MiB(54.1%, 본실험 로그 기준; smoke 54,662MiB 55.8%)로 30% 규칙 충족. 학습 진입 확인, 우리 프로세스 VRAM 33,782MiB, 전체 free 20,763MiB(다른 사용자 사용 포함). free<6GiB guard는 우리 작업만 대기, 다른 사용자 무간섭.

## 설계 (8프레임+최신 층 주입만이 아님)
- 팔 3개 각 600스텝: `seg8_earlymid`(주입 e2/e3/e4), `seg8_all`(e2/e3/e4/d3/d2), `seg8_all_latest`(전체 + 디코더 d3/d2에 다음 엔트리 branch 토큰 = 생성 중 도착한 최신 특징 주입).
- 8프레임 구간: 이전 생성 구간 소스 idx-8 같은 run, ego-motion warp 정렬, 노이즈 alpha U(0.1,0.6) 구간 공유, 다음 8프레임 함께 생성, 구간 시간차 손실 추가. 유효 구간 시작 570개.
- 기하 화면 의존 축소: 합성 feather48_a30 -> feather24_a65. 생성 residual 책임 영역 확대.
- 어댑터 주입 RMS 제한: 층마다 주입 delta RMS를 특징 RMS의 0.15 비율로 제한(상한 4배 스케일).
- 위치 손실 강화: `1+18*edge`(GT residual Sobel), aux 가중 2->3.
- branch dropout 0.15->0.25, prev dropout 0.10, prev/branch hard-negative 대조 교대 margin0.05 weight3.
- 대조군: prev/branch all·개별 remove/shuffle, warp 유/무, 최신 층 주입 on/off, no-4DGS. fusion > remove 이고 > shuffle일 때만 입력 사용 증거.
- MeanFlow 목적함수·4DGS·병렬 인코더+Spatial Adapter는 V2 본실험 상속. 감독/렌더 768x432 캐시 연속성(native 1920 아님). 표시50은 이전 생성 구간(자기 출력 8프레임)을 warp해 순차 생성.

## smoke
- `seg8_all_latest` 2스텝 skip-eval 통과: loss 2.81589, mf 0.98747, aux 0.4775, gs 0.40758, temp 0.11968, contrast 0.15325, gap -0.00108. 실행 확인용이며 품질 판정 아님.

## 큐
- 서브2 큐 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 맨 앞을 보강안 실행 중으로 갱신. 다음은 V 본실험, 그 다음 O2 FLUX 병렬구조.

## 파일
- 코드: [v2_redo_experiment.py](sandbox://workspace/projects/reality-view-carla/results/2026-12-31_v2_redo/v2_redo_experiment.py), SHA-256 `1c5980d6f8901f228bce251c2822ba4b548c6d3cf7b0e74485e18886509ceefb` (서브2 사본 일치)
- 완료 시 팔마다 대표15/표시50, 게이트, remove/shuffle 입력 사용 증거, 사진/동영상을 따로 보고해야 함.

## 최종 결과 (2026-12-31 23:39 KST 완료, V2 REDO DONE)
- 서브2 우리 프로세스 없음 확인 23:56 KST. 감독/렌더 768x432 캐시 연속성, native 1920 아님. 공식 MeanFlow 가중치 없음, 평균속도 목적함수 축소 본실험.
- 게이트: 대표15 input 0.6788 + 0.01 = 0.6888 이상, 표시50 input 0.6891 하락 없음, edge 유지 80% 이상.

| 팔 | 대표15 normal | 표시50 normal | all_remove 대표15/표시50 | all_shuffle 대표15/표시50 | remove_prev 대표15/표시50 | 판정 |
|---|---:|---:|---:|---:|---:|---|
| seg8_earlymid | 0.6728 | 0.6869 | 0.6731/0.6872 | 0.6727/0.6869 | 0.6728/0.6878 | 게이트 미달, 입력 사용 증거 없음 |
| seg8_all | 0.6731 | 0.6873 | 0.6731/0.6875 | 0.6731/0.6873 | 0.6733/0.6879 | 게이트 미달, 입력 사용 증거 없음 |
| seg8_all_latest | 0.6732 | 0.6874 | 0.6731/0.6875 | 0.6731/0.6874 | 0.6732/0.6880 | 게이트 미달, 입력 사용 증거 없음 |

- edge_f1 대표15 0.5246~0.5247로 input 0.5237 대비 유지율은 통과 수준이나 SSIM이 input보다 낮음. 표시50 배경 움직임 0.8988~0.9008.
- 왜 미달: 기하 의존 축소(feather24_a65)로 생성 책임을 키웠지만 V2 본실험 0.6793/0.6898보다 낮아졌고, branch all remove/shuffle이 normal과 같거나 높아 어댑터 입력 사용 증거 없음. prev remove도 같거나 높아 이전 구간 사용 증거 없음. no_warp 대표15 0.6731/0.6735/0.6738로 warp 이득 없음. latest on/off 동일해 최신 층 주입 효과 없음.
- 4DGS는 기여 증거 있음: no_4dgs 대표15 0.6440/0.6479/0.6469, 표시50 0.6756/0.6763/0.6770으로 크게 하락.
- 사진: 원거리·차량 주변 흐림과 비 장면 줄무늬가 남고 normal/remove/shuffle 차이가 눈으로 거의 구분되지 않음.
- 의견: 보강안은 채택 근거 없음. 다음은 어댑터 전달 원칙(xy/ray, far-shuffle, hidden 대비 RMS, overfit probe)과 raw+geometry 두 branch 축소를 적용해야 함.
- 미디어: `media/contact_seg8_earlymid.jpg`, `media/contact_seg8_all.jpg`, `media/contact_seg8_all_latest.jpg`, `media/gt_vs_seg8_earlymid.mp4`, `media/gt_vs_seg8_all.mp4`, `media/gt_vs_seg8_all_latest.mp4`. 동영상 H.264 1024x288 yuv420p 10fps 50프레임, SHA-256 서브2 원본 일치. 요약 `summary.json`.
