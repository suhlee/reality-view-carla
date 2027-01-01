# B 병렬 재실험 — 메인 서버 실행 기록 (2027-01-01)

## 상태: 실행 중 (미완료)
- 서버: main-server (계정 suhyung, RTX 3070 Ti 8GB), 시작 전 idle 확인 GPU 0% VRAM 321MiB used/7518MiB free
- 러너 PID 3061512 (`sh run_b_parallel_20270101.sh`), 시작 2027-01-01T10:49:58+09:00
- 현재 팔: 층 주입 ON 본학습 PID 3062044, `train --width 768 --layer-inject on --steps 2424`
- 출력: `/mnt/data/b-parallel-20270101/` (큐 로그 `queue_b_parallel.log`, 항목 로그 `logs/*.log`, 미디어 `media-on/`, `media-off/`)
- 큐 파일 `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md`에 시작 기록 append 완료

## 설계 (지시 반영)
- branch 3개 분리: raw(원본 어안 RGB DINOv2+CNN) + geometry(출력 정렬 base RGB latent + 관측/구멍 마스크) + pose 별도(전역 token 5개: ego yaw sin/cos·속도·ego-motion rel pose + 카메라 4개 위치/yaw sin/cos; pose remove/far-shuffle/자세교란 yaw+30° 대조)
- Spatial Adapter, 토큰마다 patch xy/camera ray/카메라 위치·yaw sin/cos/시간/modality 임베딩
- geometry 진단 통과 조합만: base RGB + xy + LayerNorm + centering + far-scene InfoNCE 0.5 (aux 복원 손실 없음; 기존 geo_map 67ch 경로는 제거)
- 관측 고정·구멍/경계만 생성 (hole+boundary 게이트, 관측 alpha 합성), 조건별 통로 분리 (pose 임베딩을 raw/geometry 토큰에 섞지 않음)
- ego Model3 따로 합성, 주변만 생성 (ego 영역 loss weight 0)
- 층 주입 ON/OFF 둘 다 (ON 팔 완료 후 OFF 팔: residual 0, context만)
- branch dropout 0.25, far-shuffle 대조, hidden 대비 주입 RMS 비율 기록, 본학습 전 cosine/branch gradient/attention entropy/8장면 overfit 진단
- 생성 768 먼저 (1920 아님, main 8GB labelled limit 명시), 측정 실패 시에만 512 fallback 라벨
- 코드: `~/carla-work/b_parallel_experiment.py` sha256 bd8598df6736c38fd9b61bae0893e7941aaa0294e7dafd6e784a3af887adab09 (C `c_posloss_ego_experiment.py` 최소 수정, 패치 `patch_b_parallel.py`)
- 러너: `~/carla-work/run_b_parallel_20270101.sh` sha256 40528295c2843520648851d493a47d0ca37cefb85da382b6c360feba03680c63
- 게이트: 대표15 ΔSSIM ≥ +0.01 (기준 0.4995 → 0.5095), edge ≥ 80% (0.3032의 80% = 0.2426), 표시50 하락 없음 (≥0.3752), fusion>remove 이고 fusion>far-shuffle일 때만 입력 증거

## 검증된 진입 증거
- smoke768 ON train 2 step 통과 (peak 5651MiB), smoke eval 3장 SSIM 0.4719 (2-step 모델이라 점수 의미 없음, 붕괴 없음 확인용)
- 본학습 전 진단 (ON): correct vs far-shuffle cosine raw 0.9989 / geometry 0.9993 / pose 1.0000 / all 0.9973, attention entropy 8.369, branch gradient raw_dino 0.009688 / raw_cnn 0.007473 / geometry_lat 0.009286 / pose_branch 0.000011 / pos_proj 0.00182, 8장면 overfit gap 0.002783 → 2.721241
  - 주의: pose cosine 1.0, pose gradient ~1/900 수준 — pose branch가 어댑터 출력에 거의 영향을 못 주는 신호. 본학습 후 pose remove/shuffle/perturb 대조로 판정 필요.
- step 0/2424 corr100 0.0724, step 50/2424 branch=pose corr100 0.1511, gap100 -0.0000, hinge100 1.00, residual RMS ratio 0.036–0.074, context RMS ratio 0.0095, peak 5652MiB, 120s 시점. 2027-01-01 10:54:28 KST GPU 15% VRAM 6259MiB used/1580MiB free, 러너/학습 프로세스 생존 확인.

## 다음 확인 지점
1. train768_on 완료 (~2424 step, C 기준 약 85분) → eval768_on fusion s0/s1, disp50, remove/shuffle(raw/geometry/pose/all), perturb_pose, media-on 사진/동영상
2. 이어서 층 주입 OFF 팔 smoke→train→같은 평가 세트, media-off
3. 게이트 판정: 대표15/표시50/edge, branch별 fusion>remove·>far-shuffle, pose perturb 하락 여부
4. 768 실패 시에만 512 fallback (라벨 명시), 그 외 실패는 중단 보고
