# E2 시작 보고 (2026-12-31 22:27 KST Lee 지시)

메인 큐 다음 실험인 E2를 시작했습니다. E 병렬 실험 종료 후 메인에는 우리 실험 프로세스가 없었고, 큐 순서상 E2가 다음이었습니다.

## 적용한 조건

- 어댑터 branch는 raw와 geometry 두 개만 사용합니다. temporal/diagnostic adapter branch는 제거했습니다.
- raw: 원본 어안 RGB DINOv2 토큰 + RGB CNN 특징.
- geometry: 출력 화면에 맞춘 projected RGB VAE latent + 관측/구멍 마스크 + BEV feature/height/range.
- 어댑터 전달 원칙 적용: 토큰마다 patch xy, camera ray sin/cos, pitch sin/cos, camera offset, camera yaw sin/cos, ego pose sin/cos 임베딩을 붙였습니다. rear yaw는 sin/cos로 표현합니다.
- far-shuffle 대조: 같은 map/weather의 먼 장면 또는 다른 run을 negative로 씁니다. 인접 프레임 shuffle만 쓰지 않습니다.
- hidden 대비 주입 RMS 비율 기록: residual RMS / noisy latent RMS proxy와 context RMS / text hidden RMS를 학습 로그에 기록합니다.
- 본학습 전 진단: correct vs far-shuffle cosine, branch gradient norm, attention entropy, 8장면 overfit probe를 실행했습니다.
- 이전 생성 화면은 어댑터로 보내지 않고 ego-motion warp 정렬 후 노이즈를 섞어 생성기 시작점/힌트로만 넣습니다. 학습에서는 이전 GT latent를 proxy로 쓰고, 표시50 평가에서는 자기 생성 이전/구간 latent를 씁니다.
- 3개 비교: 1프레임 prev, 8프레임 구간, 8프레임 구간+최신 층 주입. 대조군은 raw/geometry/all remove+far-shuffle, prev remove/shuffle/nowarp입니다.

## 시작 상태

- 메인 `main-server`, 계정 `suhyung`.
- 코드: 메인 `~/carla-work/e2_experiment.py`, SHA-256 `cb2a7f44f6541ae0cefac23a243a45570d86b53cbbfc87f6dd177e2766a68c7a`.
- 러너: 메인 `~/carla-work/run_e2_20261231.sh`, 출력 `/mnt/data/e2-20261231/`.
- 생성 768 smoke는 CUDA OOM으로 측정 실패했습니다. 그래서 규칙대로 512 fallback으로 낮췄고, 이는 메인 8GB 제한 라벨이며 1920이 아닙니다.
- 512 smoke train/eval 통과 후 train512 2424스텝이 2026-12-31 22:33:22 KST에 시작됐습니다. 확인 시점 PID 2829579, GPU 30%, VRAM 7,573MiB 사용 / 266MiB free였습니다.
- 첫 train512 시도는 본학습 전 진단에서 OOM이 났습니다. 진단을 UNet/ControlNet 로딩 전으로 옮기고 메모리 사용을 줄인 뒤 재시작했습니다.

## 본학습 전 진단 결과

- correct vs far-shuffle cosine: raw 0.9980, geometry 0.9999, all 0.9973.
- attention entropy: 8.2976.
- branch gradient norms: raw_dino 0.0, raw_cnn 0.0, geometry_lat 0.0, geometry_map 0.000004, pos_proj 0.0으로 기록됐습니다. 반올림 기준 매우 작습니다.
- 8장면 overfit probe gap: 0.001384 -> 0.137676.

해석: 시작 전 어댑터 출력은 correct와 far-shuffle이 거의 같아 입력 구분이 약합니다. 다만 overfit probe에서는 gap이 커져 학습으로 분리될 여지는 있습니다. 최종 판정은 fusion이 remove와 shuffle보다 모두 높은지로 해야 합니다.

## 다음 순서

학습 후 대표15/표시50에서 1프레임, seg8, seg8+latest를 비교하고, raw/geometry/all remove+far-shuffle과 prev remove/shuffle/nowarp 대조군을 평가합니다. 완료 시 팔마다 점수, 게이트, 미달 이유, 사진, 동영상, 의견을 따로 보고해야 합니다.

## Final result (checked 2027-01-01)
- Done 2027-01-01 00:57 KST, generation 512 fallback (768 OOM measured), not 1920.
- Eval15: 1frame seed0 0.5662, seed1 0.5650, seg8 0.5650, seg8+latest 0.5661. Disp50: 1frame 0.5914, seg8 0.5916, seg8+latest 0.5914.
- Controls eval15: remove_all 0.5701, shuffle_all 0.5662, prev_remove 0.5674, prev_shuffle 0.5661, prev_nowarp 0.5665. No branch/prev input-use evidence; gate missed vs E 0.5646+0.01.
- Media: media/contact_e2.jpg, media/gt_vs_e2.mp4 (H.264 1024x288 yuv420p 10fps 50f).
