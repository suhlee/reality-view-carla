# W 탐침 시작 (서브1, Lee 지시 2027-01-01 08:02 KST)

- W안 UVE식 시각 특징 생성 탐침을 서브1에서 시작했다. 팔 `w_probe_seg8_earlymid_ratio005`, 600스텝, 구간8 생성.
- geometry 진단 통과 조합 적용: geometry base RGB 포함(cond 0:9) + xy 임베딩 + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5만. geometry aux 복원 손실 없음.
- raw+geometry 두 branch만 사용한다. raw는 원본 어안 RGB DINOv2 토큰 + RGB CNN, geometry는 base RGB 포함 기하 채널이다. diagnostic/temporal adapter branch는 제거했다.
- 이전 생성 구간8은 ego warp + 노이즈로 생성기 시작점에만 넣고 어댑터로 보내지 않는다.
- 어댑터 전달 원칙: patch xy, nominal camera yaw sin/cos + camera index, 시간/modality 임베딩, branch dropout 0.25, far-shuffle(다른 run) 대조, hidden 대비 주입 RMS 비율 정확히 0.05 기록, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단.
- 위치 손실 `1+18*edge`, hard-negative margin 0.05 weight 3, 주입 sites d0/d6/d12/s0/s12.
- 시작 VRAM free 71,127/97,287MiB = 73.1%로 30% 규칙 충족. free<6GiB guard 적용, 다른 사용자 작업 무간섭.
- 캐시 한계: cond는 atlas 유래 384 base 채널로 출력 정렬 깊이 투영이 아니고 native 1920이 아니다. exact camera ray/pose가 캐시에 없어 nominal yaw/camera-index는 placeholder다. 생성/감독 512x288, 렌더/평가 768x432 업스케일, FLUX schnell 4스텝(MeanFlow 공식 가중치 미확인).
- 게이트: 대표15 F2 0.6230+0.01, 엣지 유지 80%, 표시50 하락 없음. 입력 사용 증거는 fusion > remove 이고 fusion > far-shuffle일 때만 인정하며 all/raw/geometry 각각 판정한다.
- 코드: `w_probe.py` SHA-256 `e81c9b33b730bf6eb6a266663bff5e93042cd3d4870e084d13393613d41ac90a` (로컬/서브1 일치). 서브1 코드 `/mnt/data/suhlee/w-probe-20270101/w_probe.py`, 로그 `logs/w_probe5.log`, 출력 `/mnt/data/suhlee/u-flux-20261231/out_w_probe/`.
- 서브1 큐 파일에 시작 기록을 추가했다. 완료 시 대표15/표시50 구간8·1프레임, raw/geometry/all remove·far-shuffle, prev remove/nowarp, 사진/동영상, 게이트 미달 이유를 따로 보고해야 한다.
- 재시작 기록: 첫 실행 hook torch import 누락, 두 번째 실행 gradient checkpointing 재계산 불일치로 중단. 주입 비율이 초기화 시 0.00007–0.00287로 너무 작아 hidden 대비 RMS 비율 정확히 0.05로 정규화하고 gradient checkpointing을 끈 뒤 `logs/w_probe5.log`로 재시작했다. 두 번째 실행 본학습 전 진단: geometry cosine 0.802, raw 0.73249, adapter 출력 0.92763, entropy 정규화 0.9966, geometry/raw gradient 비율 0.3342, overfit 감소 62.8%, geometry shuffle gap 0.04611, remove gap 0.04299.
- 세 번째 실행은 gradient checkpointing을 끈 탓에 step50 VRAM guard(free 931MiB<6GiB)로 중단됐다. 주입 scale을 detach 상수로 분리해 checkpoint 재계산과 맞추고 gradient checkpointing을 되살려 `logs/w_probe5.log`로 재시작했다. 세 번째 실행 진단: geometry cosine 0.89008, raw 0.72843, adapter 출력 0.94278, entropy 정규화 0.9952, geometry/raw gradient 비율 0.3119, 주입 비율 전 sites 0.05, overfit 감소 64.7%, geometry shuffle gap 0.04716, remove gap 0.07549.
- 네 번째 실행도 checkpoint 재계산 불일치로 중단됐다. 주입 scale 계산 전체를 no_grad float 상수로 바꿔 `logs/w_probe5.log`로 재시작했다. 네 번째 실행 진단: geometry cosine 0.87439, gradient 비율 0.3378, entropy 정규화 0.9955, overfit 감소 64.8%, shuffle gap 0.03858.
- 최종 실행 확인: PID 3136755, 본학습 전 진단 geometry cosine 0.84136, raw 0.71445, adapter 출력 0.94606, entropy 정규화 0.9959, geometry/raw gradient 비율 0.5604, 주입 비율 전 sites 0.05, overfit 감소 52.55%, geometry shuffle gap 0.0195, remove gap 0.05289. step50 loss 3.28466, loss_c 0.65889, far negative 0.67388, gap 0.01499, InfoNCE 0.52782, free 38,927MiB, 학습 161.3초. 체크포인트 저장 확인.

## 최종 결과 (2027-01-01 09:12 KST 완료 확인)

- 대표15 SSIM 0.3543, 표시50 구간8 0.3872, 표시50 1프레임 0.3904. 게이트 대표15 0.6330, 표시50 0.5883 기준 크게 미달.
- 대조군 표시50: raw_only 0.3869, geometry_only 0.3863, remove_raw 0.3863, remove_geometry 0.3869, remove_all 0.0186, shuffle_raw 0.3870, shuffle_geometry 0.3868, shuffle_all 0.3869, prev_remove 0.2987, nowarp 0.3038.
- 판정: fusion 0.3872가 shuffle_raw 0.3870보다 낮고 remove/shuffle이 사실상 같아 raw/geometry branch 입력 사용 증거 없음. 단 remove_all 0.0186 붕괴와 prev_remove 0.2987 하락으로 어댑터 전체와 이전 구간 경로는 출력에 영향을 준다. 구간8이 1프레임보다 낮다.
- 왜: 본학습 전 adapter 출력 cosine 0.94606, attention entropy 정규화 0.9959로 주의가 거의 균일했고, 학습 후반 correct vs far gap이 음수(-0.00895 step600)로 대조 압력이 유지되지 않았다. geometry cosine 0.84136과 gradient 비율 0.5604는 개선됐지만 생성 화면 자체가 무너져 게이트와 거리가 크다. 캐시 한계(atlas 유래 cond, nominal yaw, 512 생성)도 그대로다.
- 미디어: `media/contact_w_probe_seg8_earlymid_ratio005_segment8.jpg`, `media/gt_vs_w_probe_seg8_earlymid_ratio005_segment8.mp4`, `media/gt_vs_w_probe_seg8_earlymid_ratio005_frame1.mp4`. 동영상 H.264 1024x288 yuv420p 10fps 50프레임 검증, SHA-256은 summary와 일치.
