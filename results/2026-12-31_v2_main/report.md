# 서브2 V2 본실험 시작 (2026-12-31 19:35 KST Lee 지시)

## 설계
- V 병렬 인코더(rgb/depth_geom/temporal) + Spatial Adapter 유지, V2 probe 체크포인트에서 초기화.
- ego-motion warp: meta ego pose로 이전 생성 residual을 affine 정렬(scale 1+dx/10, lateral -dy*23px, rotation -dyaw, 중심 0.5W/0.62H), valid 마스크 채널 포함.
- 진짜 MeanFlow: 평균속도 u(z,r,t,cond), 항등식 u = v - (t-r)du/dt, dudt는 torch.func.jvp(no_grad). 시작점 z_a=(1-a)warp(prev)+a*eps, 1-step 예측 y_hat=z_a-a*u(z_a,0,a).
  - 측정된 한계: 로컬에 MeanFlow 가중치 없음(find 결과 없음, HF 캐시는 FLUX만), 공식 MeanFlow는 ImageNet class-conditional JAX로 surround 조건 슬롯이 없어 공식 가중치를 그대로 쓸 수 없음. 그래서 목적함수를 여기서 학습하는 축소 본실험.
- 진짜 4DGS: 54x96 BEV 격자 Gaussian(xyz/scale/quat/opacity/color/velocity/time centre/width), gsplat 1.5.3 rasterization으로 GT 시점(후방8m 상방5m pitch-25 fx230) 렌더, MeanFlow 예측과 gate 융합.
- 입력 사용 증거: prev remove/shuffle(eval shuffle 다른 장면으로 수정), branch all/개별 remove/shuffle, no-warp, no-4DGS, alpha 0.1/0.3/0.5. fusion > remove 이고 > shuffle일 때만 증거.
- 학습 4000 step batch8, branch dropout 0.15, prev dropout 0.10, prev shuffle hard-negative contrastive margin0.02 weight2.
- 감독/렌더 768x432 캐시 연속성(native 1920 아님), feather48_a30 + Model3 ego 합성.
- VRAM 30% 시작 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.

## 큐
- 서브2 큐 맨 앞: V2 본실험 → V 본실험(같은 조건, V2 결과 보고 후) → O2 FLUX 병렬구조(뒤로 밀림).
- 큐 파일: 서브2 /mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md 상단 갱신 확인.

## 파일
- 코드: v2_main_experiment.py (로컬 사본, 서브2 /mnt/hdd/suhlee/v-orv-probe-20261231/v2_main_experiment.py, SHA-256 일치 확인)
- 출력: 서브2 /mnt/hdd/suhlee/v-orv-probe-20261231/v2_main/, 로그 v2_main.log

## 실행 상태 (2026-12-31 20:12 KST 확인)
- smoke 20 step 통과(loss 0.5888, mf 0.2800, aux 0.1200, gs 0.1162, gap 0.0036), 50 step 타이밍 289.4s(약 5.8s/step, 다른 사용자 GPU 경합 포함)이라 본실험은 4000이 아닌 2000 step으로 시작. 예상 학습 약 3시간 이상(경합/guard 대기 포함, 예측).
- 본실험 PID 558802, 2026-12-31 20:11 KST 시작, 로그 /mnt/hdd/suhlee/v-orv-probe-20261231/v2_main.log, init 270 tensors 로드 확인, 학습 진입 확인.
- 시작 시점 VRAM free 54,466MiB(55.6%)로 30% 규칙 충족. 20:12 KST 다른 사용자 사용으로 free 16,941MiB, guard(free<6GiB) 대기 조건 유지.
- 코드 SHA-256 786b014aa5526a3cd645b806215bfb20a95150b6b56d4f3bef23114e38d8fda8 (로컬=서브2).

## 결과 (2026-12-31 21:12 KST 확인)
- 완료: V2 MAIN DONE, summary.json, media/contact_v2main.jpg, media/gt_vs_v2main.mp4
- 대표15: input 0.6788, v2main 0.6793, remove_prev 0.6791, shuffle_prev 0.6790, no_warp 0.6793, no_4dgs 0.6786, all_remove 0.6793, all_shuffle 0.6793
- 표시50: input 0.6891, v2main 0.6898, remove_prev 0.6896, shuffle_prev 0.6896, no_warp 0.6898, no_4dgs 0.6899, all_remove 0.6898, all_shuffle 0.6898
- 게이트: 대표15 ΔSSIM +0.01 미달 (+0.0005), 표시50 하락 없음, edge 유지 약 99.9%
- 입력 사용 증거: prev는 remove/shuffle보다 높지만 branch all_remove/all_shuffle이 같아 branch 입력 사용 증거 없음. no_4dgs 표시50이 더 높아 4DGS 기여도 증거 없음.
- 사진: media/contact_v2main.jpg 1792x720 SHA-256 55b8b74767ac9176cd51ed6d11d867702fa8079efd5dbf431f33e7aedfad39dd
- 동영상: media/gt_vs_v2main.mp4 H.264 1024x288 yuv420p 10fps 50프레임 SHA-256 6988d2544f9abaca244e512b616b8a297a1692204b936d80a084900fd64a473f
