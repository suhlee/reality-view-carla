# 서브2 O2 FLUX 병렬 raw+geometry 시작 (2027-01-01)

- Lee 지시 2027-01-01 07:59 KST로 서브2에서 O2 FLUX 병렬 실험을 시작하고 O2 설계 그림을 준비했다.
- 실행: 서브2 `sub-server`, 계정 `suhlee`, PID 792359, steps 500, accum 2.
- 스크립트: 서브2 `/mnt/hdd/suhlee/o2-flux-parallel-raw-geometry-20270101/o2_flux_parallel_raw_geometry.py`, SHA-256 `2c875d7f781ede4de594cfad0b8d08d4bad6d56b5de6498b179b3af7f8ca0fbd`, 로컬 복사본과 일치.
- 로그: `/mnt/hdd/suhlee/o2-flux-parallel-raw-geometry-20270101/o2_flux_parallel_raw_geometry.log`; 출력: 같은 폴더 `out/`.
- 설계: O 기하 화면을 FLUX.1 schnell이 마지막 2D 픽셀 단계에서 보정하고 Model3 ego는 따로 합성한다. 어댑터 branch는 raw(원본 어안 RGB DINOv2 토큰+RGB CNN, 448토큰)와 geometry(어안 깊이 CNN+출력 화면 정렬 기하 투영 base RGB/관측·구멍 마스크, 736토큰) 두 개만 남기고 temporal/diagnostic branch를 제거했다.
- 어댑터 전달 원칙: 토큰마다 patch xy, camera ray, ego 카메라 위치/자세 yaw sin/cos, 시간, modality 임베딩; geometry는 출력 화면에 정렬; branch dropout 0.25; far-shuffle 대조; hidden 대비 주입 RMS 비율 층별 기록+cap 0.15; 본학습 전 correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe.
- VRAM: 시작 free 77,591/97,238MiB(79.8%)로 30% 규칙 충족. `nvidia-smi`는 NVML driver/library mismatch로 실패해 `torch.cuda.mem_get_info`로 측정했다. free<6GiB guard는 우리 작업만 대기한다.
- 조건 라벨: 감독/렌더 768x432 캐시 연속성, native 1920 아님. 게이트 대표15 input+0.01, 엣지 유지 80%, 표시50 하락 없음. fusion이 remove와 far-shuffle보다 모두 높을 때만 입력 사용 증거로 인정한다.
- 설계 그림: `o2_design_diagram.png`.
- 완료 시 대표15/표시50, 게이트, remove/far-shuffle 입력 사용 증거, 사진/동영상을 따로 보고해야 한다.

## 중단 확인 (2027-01-01 09:30 KST 확인)

- 서브2에 우리 O2 프로세스가 없고, `out/finals`와 `out/media`가 비어 있어 점수·사진·동영상이 없다.
- 로그 마지막: latent cache 완료 후 본학습 첫 transformer 호출에서 `single_hook`이 tuple 결과에 `.shape`를 읽어 AttributeError로 중단됐다. gradient checkpointing 재계산 경로에서 single block hook 결과 형식이 달라진 것이 원인이다.
- 본학습 전 진단: cosine_raw 0.9876, cosine_geometry 0.99983으로 토큰 구분이 매우 약했고, grad_raw 2.31e-05, grad_geometry 6.91e-04, overfit8 loss 0.4024→0.1237. geometry 진단 통과 조합이 이 O2 코드에는 반영되지 않은 상태였다.
- 따라서 O2 FLUX 병렬은 결과 미달이 아니라 실행 실패이며, hook tuple 처리 수정과 geometry 통과 조합 반영 후 재실행이 필요하다. latent cache(`latent_base.npy`, `latent_gt.npy`, `LATENT_DONE.json`)는 남아 있어 재실행 시 재사용 가능하다.

## 수정·재개 (2027-01-01 09:41 KST Lee 지시)

- hook tuple 오류 수정: single block hook이 tuple/list 출력을 받으면 첫 3D tensor(hidden_states)를 꺼내 수정한 뒤 같은 타입으로 되돌린다. double block hook도 tuple/list/tensor를 모두 처리한다.
- geometry 진단 통과 조합 반영: geometry 입력 base RGB 포함(weak 5ch + base_small RGB 3ch, 기존에도 포함돼 있었음) + xy 임베딩(LayerNorm·centering 뒤 전체 geometry 토큰 xy 재추가) + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5만(다양한 8장면 배치, temperature 0.1, geometry CNN feature 전역 임베딩). geometry aux 복원 손실은 넣지 않았다.
- 층 주입 ON/OFF: 대표15와 표시50 모두 fusion(ON) vs flux_no_adapter(OFF) 팔을 둔다(표시50에 OFF 팔 추가).
- 수정 스크립트 SHA-256 `1756fd7e60bb8952468a0fd8c388c3c1a99318d67d39b72153717b77bd69bb41`, 로컬/서브2 일치, 서브2 py_compile와 dry-run 통과. 기존 스크립트는 서브2에 `.bak-20270101-0941`로 백업했다.
- 재개: 서브2 PID 822634, steps 500 accum 2, 출력 `out/` 재사용(latent/prompt cache 재사용), 새 로그 `o2_flux_parallel_raw_geometry_resume_20270101_0941.log`. 시작 VRAM free 61,012/97,238MiB(62.7%)로 30% 규칙 충족.
- 확인 시점(09:52 KST) 프로세스는 FLUX 로딩 중(Dl 상태)이며, 이전 중단 지점인 본학습 첫 transformer 호출 통과는 아직 확인되지 않았다. 완료 시 대표15/표시50, 게이트, remove/far-shuffle, 층 주입 ON/OFF, 사진/동영상을 따로 보고해야 한다. 감독/렌더 768x432 캐시 연속성, native 1920 아님.

## txt_len 중단 수정·재개 + NaN 수정 (2027-01-01 09:53 KST Lee 확인 이후)

- 09:41 재개본(PID 822634)은 본학습 첫 transformer 호출에서 `RuntimeError: adapter hook: txt_len not set or seq 256 <= txt 256`로 중단됐다. 원인: diffusers `FluxSingleTransformerBlock`은 `(encoder_hidden_states, hidden_states)` 튜플을 반환하는데(텍스트 256토큰 먼저, 이미지 1296토큰 다음), 09:41 tuple 수정이 첫 3D 텐서(텍스트)를 골랐다. U/W 스크립트의 기존 처리와 대조해 확인했다.
- 수정 1 (txt_len): single hook이 이미지 텐서를 길이로 고른다(img_len 정확 일치 우선, 다음 txt+img 연결 텐서, 다음 텍스트 길이가 아닌 마지막 3D 텐서). 이미 분리된 이미지 텐서는 전체를, 연결 텐서는 텍스트 뒤쪽만 수정한다. 서브2 venv 가짜 블록 단위 테스트 tuple/concat/imgonly 전부 통과. 백업 `.bak-20270101-txtlen`.
- 재개 1 (PID 828143, 09:55 KST, VRAM free 58,495/97,238MiB 60.2%): txt_len 지점을 통과했지만 step25/50 loss·InfoNCE·RMS ratio·attention entropy가 전부 NaN이었다. NaN 런은 중단했다(우리 프로세스만 kill).
- 원인 2 (NaN): CrossInject RMS cap scale이 detach되지 않았다. 출력층 zero-init이라 step0 delta=0인데 `sqrt(mean(delta^2))`의 0에서의 미분이 NaN이라 첫 backward에서 어댑터/branch 파라미터가 전부 오염됐다. W 탐침이 쓴 no-grad 상수 scale 방식과 같다.
- 수정 2 (NaN): RMS ratio와 cap scale을 `torch.no_grad()` 상수로 계산한다. 작은 차원 단위 테스트 3스텝 delta/loss/gradient 전부 유한(`NAN_RMS_FIX_OK`). 백업 `.bak-20270101-nanrms`.
- 최종 스크립트 SHA-256 `ab4d85bd21a88c92b4b130c18647f202ad2e4f5f57c12385ed9e3d4b14f21078`, 로컬/서브2 일치, py_compile 통과.
- 재개 2: 서브2 PID 835196, 10:22 KST 시작, steps 500 accum 2, 출력 `out/` 재사용(latent/prompt cache 재사용), 로그 `o2_flux_parallel_raw_geometry_resume_20270101_txtlen_nanfix.log`. 시작 VRAM free 61,232/97,238MiB(63.0%)로 30% 규칙 충족.
- 학습 진입 확인(10:33 KST): step25 loss 0.98444, InfoNCE 1.56648, RMS ratio 사이트별 0.00021~0.00036; step50 loss 0.96831, InfoNCE 0.93742, RMS ratio 0.00392~0.00817, attention entropy 6.29~6.88. 전부 유한하다. 본학습 전 진단은 이전과 동일(cosine_raw 0.9874, cosine_geometry 1.0, grad_raw 2.40e-05, grad_geometry 1.64e-04, overfit8 0.2256→0.1206)이라 geometry 토큰 구분 약함은 그대로 주의해야 한다.
- 감독/렌더 768x432 캐시 연속성, native 1920 아님. 완료 시 대표15/표시50, 게이트(input+0.01, 엣지 유지 80%, 표시50 하락 없음), remove/far-shuffle 입력 사용 증거, 층 주입 ON/OFF, 사진/동영상을 따로 보고해야 한다.

## 최종 결과 (2027-01-01 10:48 KST 확인, 완료 10:45 KST 미디어 기준)

- 서브2 우리 프로세스 없음, 완료 확인. 대표15 fusion 0.6855 (input 0.6788, +0.0067), flux_no_adapter 대비 +0.0023. 표시50 fusion 0.6892 (input 0.6891), flux_no_adapter 0.6884, all_remove/all_shuffle 0.6892.
- 대조 대표15: remove_raw/shuffle_raw/remove_geometry/shuffle_geometry/all_remove/all_shuffle 전부 fusion과 동일(Δ0.0, 0.6855). 입력 사용 증거 없음.
- 게이트: ΔSSIM≥+0.01 미달(False), edge retention≥80% 통과, 표시50 하락 없음 통과, fusion>remove/shuffle 미달. 전체 게이트 미통과, 채택 없음.
- 왜: geometry cosine 1.0으로 토큰 구분이 없고, 기하 화면+feather 합성이 점수를 지배해 어댑터 branch를 제거/섞어도 화면이 같다. 층 주입 ON(fusion)이 OFF(flux_no_adapter)보다 대표15 +0.0023, 표시50 +0.0008로 작다.
- 조건: 감독/렌더 768x432 캐시, native 1920 아님. FLUX.1 schnell frozen, steps500 accum2, train 693.2s.
- 미디어(서브2): /mnt/hdd/suhlee/o2-flux-parallel-raw-geometry-20270101/out/media/contact_o2_flux_parallel.jpg, gt_vs_fusion.mp4, gt_vs_all_remove.mp4, gt_vs_all_shuffle.mp4. 로컬 복사본은 아직 없음.
- 다음 큐: O2 이전 생성 화면 재투입 실행으로 이동.
