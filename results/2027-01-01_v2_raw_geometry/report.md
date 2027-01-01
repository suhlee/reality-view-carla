# 서브2 V2 raw+geometry 재실험 시작 (2027-01-01 11:15 KST)

## 결론 (학습 진입 검증 완료, 실행 중)
- 서브2 `sub-server`, 계정 `suhlee`, PID **855264**, 2027-01-01 11:15 KST 시작. 메인 Desktop Commander(3d5280c4-1d28-4832-b826-fbf8738a180b) 경유 `ssh sub2`.
- 시작 전 우리 실험 프로세스 없음(idle) 직접 확인. 시작 VRAM torch 측정 free 96,172/97,238MiB(98.9%)로 30% 규칙 충족(NVML mismatch라 torch.cuda.mem_get_info 사용, 스크립트 내부 guard도 torch 측정으로 교체). free<6GiB guard는 우리 작업만 대기, 다른 사용자 무간섭.
- 학습 진입 직접 검증: frame1 step75 loss 3.06733, step100 loss 2.77094, step150 loss 2.53201, step200 loss 2.87468 (mf/aux/gs/temp/contrast/infonce 전부 유한, NaN 없음). 로그 `/mnt/hdd/suhlee/v-orv-probe-20261231/v2_raw_geometry.log`, 출력 `v2_raw_geometry/`, PID 파일 `v2_raw_geometry.pid`.
- 스크립트 서브2 `/mnt/hdd/suhlee/v-orv-probe-20261231/v2_raw_geometry_experiment.py`, 로컬 사본 `v2_raw_geometry_experiment.py`, SHA-256 `9d64777bd521f8b66d5381b6dc12599e9cfaeace2dca1fcae7113393366a406f` 일치 확인.
- 큐 파일 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md`에 시작 기록 append. 다음 순서 Q15, 깊이 재수집, true1920, Q14, V 재실험, O2 부품, 심층리서치, O3, V3/V4, X2.

## 중복 실행 흔적 주의
- 11:17 KST 같은 파일명 스크립트/로그에 다른 구현(prev1_on 팔, init v_main/earlymid, infonce05) 로그가 섞인 것을 발견. 해당 프로세스는 현재 없고, 실행 중인 것은 PID 855264(frame1,seg8,seg8_latest)뿐임을 ps로 확인. 디스크 스크립트를 본 버전(SHA 위)으로 복원하고 큐에 중복 재시작 금지 메모 append. 로그 앞부분 일부는 그 중복 실행 흔적이라 본실험 판정에는 frame1/seg8/seg8_latest 줄과 summary.json만 쓴다.

## 설계
- 구조: 병렬 인코더 + Spatial Adapter → 공유 장면 → MeanFlow 목적함수(reduced, 평균속도 항등식 JVP; 공식 MeanFlow 가중치 미확인이라 사용 주장 안 함) 생성 헤드 + 4DGS(gsplat만, INRIA 금지) + Planner.
- 이전 생성 화면: ego-motion warp + 노이즈 alpha U(0.1,0.6) 혼합을 생성기 시작점/힌트(stem prev/z 채널)로만, 어댑터 금지. temporal/diagnostic adapter branch 제거. 학습 prev 분포는 probe3_resid(이전 생성 residual) 재사용으로 기록.
- 팔 3개 각 600스텝 batch8, 주입 e2/e3/e4/d3/d2: `frame1`(이전 1프레임) vs `seg8`(이전 구간8, 소스 idx-8) vs `seg8_latest`(구간8 + 디코더 d3/d2 최신 토큰 주입). init probe3 parallel 체크포인트 266텐서.
- 어댑터 branch: raw(원본 어안 RGB DINOv2+CNN) + geometry(출력 정렬 깊이 투영 base RGB latent + 관측/구멍/lod/dist 마스크) + pose 별도 branch(ego·카메라 자세 yaw sin/cos 전역 token 5개). 조건 통로 분리.
- 어댑터 전달: 토큰 patch xy/camera ray/카메라 위치·자세/yaw sin·cos/시간/modality, geometry 출력 정렬, branch dropout 0.25, prev dropout 0.10, far-shuffle 대조(학습 같은 run 60프레임 초과, 평가 다른 장면; 인접 shuffle 금지) margin0.05 weight3 교대(prev/branch), hidden 대비 주입 RMS 비율 층별 기록 + cap0.15, 본학습 전 진단 4종(correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit) 팔마다 실행.
- geometry 진단 통과 조합만: base RGB 포함 + xy 임베딩 + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5(flip 양성, 먼 장면 음성). geometry aux 복원 손실 없음.
- 합성 feather48_a30: 관측 영역 고정, 구멍/경계 띠만 생성(residual 합성 구조 범위 기록). ego Model3는 apply_ego로 따로 합성.
- 대조: prev remove/far-shuffle/nowarp, raw/geometry/pose/all remove·far-shuffle, 최신 층 주입 ON/OFF 둘 다, no-4DGS. fusion>remove 이고 >far-shuffle일 때만 입력 사용 증거.
- 게이트: 대표15 SSIM ≥0.6902(V/V2 최고 0.6802+0.01; input 0.6788+0.01=0.6888 병기), edge retention ≥80%, 표시50 하락 없음, 구멍/경계 지표(hole_mae/boundary_mae), 사진/동영상. 감독/렌더 768x432 캐시 연속성(native 1920 아님 명시).

## 완료 시 보고 항목
- 팔마다 대표15/표시50 normal·input, 게이트 통과/미달과 왜, prev/branch(raw/geometry/pose) 입력 사용 증거(remove/far-shuffle 비교), 최신 층 ON/OFF, no-4DGS, edge/hole/boundary 지표, 진단 4종 수치, 사진(contact)/동영상(GT|결과) 경로와 로컬 복사, 최종 의견.

## 중복 실행 쪽 기록 (병렬 에이전트, 2027-01-01 11:19 KST)
- 중복 PID 855857(steps 1200, prev1_on/seg8_on/seg8_latest_on/prev1_off, init v_main/earlymid.pt, SHA-256 e27afec56ae9771b194ae0de9303aab3d9d71789d8cfca511022a21f7207344c)은 본실험 PID 855264와 출력/로그가 충돌해 step100(loss 2.14312) 확인 후 종료. 본실험은 중단하지 않음.
- 중복 팔 본학습 전 진단(참고): cosine rgb 0.85899/geometry 0.79176/pose 0.99991/all 0.82396, branch gradient raw 0.03554/geometry 0.00995/pose 0.00611/inject 0.03538, attention entropy 6.5463/7.08, overfit8 0.15514→0.10883 far-shuffle 0.11448. geometry cosine·gradient는 이전 V(0.99873/0.00068) 대비 개선됐으나 pose cosine 0.99991로 pose 구분은 사실상 없음.
- frame1 중간 결과(로그): 학습 600스텝 453.9s, step600 loss 2.20724. 대표15 input 0.6788, 대조군들 0.6776~0.6779로 게이트(0.6888/0.6902) 미달 방향, 표시50 input 0.6891 normal 0.6889 prev remove 0.6892/shuffle 0.6891. 최종 판정은 seg8/seg8_latest 완료 후 summary.json 기준.

## 완료 결과 (2027-01-01 11:42 KST, PID 855264, 3팔 각 600스텝)
| 팔 | 대표15 normal (input 0.6788) | prev remove/shuffle | all remove/shuffle | 표시50 normal (input 0.6891) | edge_f1 (input 0.5237) |
|---|---|---|---|---|---|
| frame1 | 0.6778 | 0.6778 / 0.6774 | 0.6776 / 0.6779 | 0.6889 | 0.5235 |
| seg8 | 0.6778 | 0.6775 / 0.6776 | 0.6777 / 0.6777 | 0.6891 | 0.5234 |
| seg8_latest | 0.6777 | 0.6775 / 0.6776 | 0.6777 / 0.6777 | 0.6892 | 0.5244 |

- 게이트 미달: 대표15 전부 입력 이하로 0.6888/0.6902 미달. edge 유지율 약 100% 통과. 표시50 frame1만 -0.0002 하락, seg8 동일, seg8_latest +0.0001.
- 입력 사용 증거 없음: prev/branch remove·far-shuffle이 normal과 같거나 ±0.0003 이내, 최신 층 ON=OFF(0.6777). no_4dgs 0.6708~0.6709로 4DGS 기여만 확인.
- 진단: cosine rgb 0.88742/geometry 0.99917/pose 0.99985, gradient raw 0.01453/geometry 0.00084/pose 0.00085, entropy 6.8554/7.0809, overfit8 gap 0.00857~0.00966. geometry 토큰 구분이 여전히 약해 입력 미사용의 원인으로 보임(중복 구현 진단 geometry cosine 0.79176/gradient 0.00995와 차이, centering 적용 순서/범위 확인 필요).
- 출력: 서브2 `/mnt/hdd/suhlee/v-orv-probe-20261231/v2_raw_geometry/summary.json`, `media/contact_{frame1,seg8,seg8_latest}.jpg`, `media/gt_vs_{frame1,seg8,seg8_latest}.mp4`. 큐 완료 기록 append, 서브2 idle 확인. 768x432 캐시, native 1920 아님.
- 의견: 이 조건(600스텝, probe3 init)에서는 V2 재실험 채택 근거 없음. 다음은 Q15 등 큐 순서대로 가되, geometry centering 구현 차이를 먼저 확인하는 것이 싸고 결정적이다.

## 최종 결과 (2027-01-01 11:42 KST 완료, V2 RAW+GEOMETRY DONE)
- 감독/렌더 768x432 캐시 연속성, native 1920 아님. 공식 MeanFlow 가중치 없음, 평균속도 목적함수 reduced.
- 게이트: 대표15 ≥0.6902(V/V2 최고 0.6802+0.01; input 0.6788+0.01=0.6888 병기), 표시50 input 0.6891 하락 없음, edge 유지 ≥80%.

| 팔 | 대표15 normal | 표시50 normal | all_remove 대표15/표시50 | all_shuffle 대표15/표시50 | remove_prev/shuffle_prev 대표15 | no_4dgs 대표15 | 판정 |
|---|---:|---:|---:|---:|---:|---:|---|
| frame1 | 0.6778 | 0.6889 | 0.6776/0.6888 | 0.6779/0.6888 | 0.6778/0.6774 | 0.6708 | 게이트 미달, 입력 사용 증거 없음 |
| seg8 | 0.6778 | 0.6891 | 0.6777/0.6892 | 0.6777/0.6892 | 0.6775/0.6776 | 0.6709 | 게이트 미달, 입력 사용 증거 없음 |
| seg8_latest | 0.6777 | 0.6892 | 0.6777/0.6892 | 0.6777/0.6892 | 0.6775/0.6776 | 0.6708 | 게이트 미달, 입력 사용 증거 없음 |

- edge_f1 대표15 0.5234~0.5244로 input 0.5237 대비 유지율 약 100% 통과 수준이나 SSIM이 input(0.6788)보다 낮음. hole_mae 22.46~22.62(input 22.85), boundary_mae 14.60~14.68(input 14.70)로 구멍/경계 평균오차는 소폭 개선됐지만 SSIM 게이트와는 별개. 표시50 배경 움직임 0.8686~0.8698.
- 왜 미달: (1) 어댑터 입력 사용 증거 없음 — raw/geometry/pose/all remove·far-shuffle이 전부 normal과 같거나(±0.0002) 오히려 높음. pose remove/shuffle은 소수점 4자리까지 동일. (2) prev 사용 증거 없음 — remove_prev/shuffle_prev가 normal과 같고 no_warp(0.6779)가 세 팔 모두 normal보다 높음. frame1 vs seg8 vs seg8_latest 차이도 없음(최신 층 ON/OFF 동일). (3) 본학습 전 진단이 이미 경고: geometry correct vs far-shuffle cosine 0.99917, pose 0.99985로 토큰 구분이 거의 없고, geometry/pose gradient 0.00084/0.00085로 raw 0.01453의 약 1/17, attention entropy 6.8554/최대 7.0809로 거의 균일. LayerNorm+centering+xy+InfoNCE 조합을 넣어도 probe3 init에서는 geometry 토큰이 먼 장면과 구분되지 않음. (4) feather48_a30 관측 고정이라 생성 책임 영역이 좁아 점수 대부분이 기하 base에서 오고, 생성 residual이 SSIM을 input 위로 못 올림.
- 4DGS는 기여 증거 있음: no_4dgs 대표15 0.6708~0.6709로 약 -0.007 하락(표시50도 -0.0014~0.0015).
- 사진: normal/all_remove/all_shuffle 차이가 눈으로 거의 구분되지 않고, 원거리·차량 주변 흐림과 비 장면 줄무늬가 input과 비슷하게 남음(contact_seg8_latest 확인).
- 의견: V2 raw+geometry(+pose) 재실험은 채택 근거 없음. 어댑터 전달 원칙+geometry 진단 조합+pose branch를 다 넣어도 입력 사용이 안 생기는 패턴이 V/V2/O2와 동일하게 반복됨. 다음 큐 Q15로 진행 가능, 서브2 idle 확인 필요.
- 미디어: `media/contact_frame1.jpg`, `media/contact_seg8.jpg`, `media/contact_seg8_latest.jpg`, `media/gt_vs_frame1.mp4`, `media/gt_vs_seg8.mp4`, `media/gt_vs_seg8_latest.mp4` (1024x288, 10fps, 50프레임 구성), `summary.json`. 로컬 복사본 SHA-256 서브2 원본 일치 확인.
