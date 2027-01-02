# T2 재실험 결과 (서브1, 2027-01-02 15:26~22:09 KST)

- 설계: 관측 아틀라스 고정, 구멍 harmonic 제거, 구멍+경계만 생성, geometry dense residual 3x3+gate, raw local/register, pose/time proxy, ego 분리, crop1024 주축 vs 768, injection cap 0.5/1.0/1.5, 층 ON/OFF, remove/far-shuffle 학습 대조군+counterfactual, 8팔×2000스텝. 본선 시맨틱 없음. t2r_semdiag_on은 semantic_completed+불확실도 시맨틱 단독 진단 팔이며 인스턴스·actor box는 이번 T2에 없었음(진단3종 판정 아님).
- 대표15 rainfb(비 프레임 base fallback 합성, 기존 T/T2 비교 기준): injcap05_on 0.7220, injcap15_on 0.7220, crop768_on 0.7216, main_off 0.7206, main_on 0.7201, semdiag_on 0.7197, remove 0.7190, farshuffle 0.7221. base T 0.7285, 게이트 0.7385 전 팔 미달. 기존 T2 대표 0.7220과 동률이라 대표 교체 없음.
- 대표15 strict fixed(rain fallback 없음): injcap15_on 0.7017, crop768_on 0.6993, injcap05_on 0.6995, semdiag_on 0.6987, farshuffle 0.6978, main_on 0.6959, main_off 0.6957, remove 0.6919.
- 표시50: main_off 0.6687, remove 0.6672, farshuffle 0.6667, injcap15_on 0.6648, injcap05_on 0.6644, crop768_on 0.6631, main_on 0.6611, semdiag_on 0.6602. base 0.6720, 전 팔 하락.
- holdout hole+boundary L1: farshuffle 0.02375, injcap15_on 0.02395, injcap05_on 0.02398, main_on 0.02445, crop768_on 0.02446, remove 0.02456, main_off 0.02483, semdiag_on 0.02576.
- 입력 증거: 없음. main_on counterfactual gap은 far +0.04024/remove +0.01323로 반응은 있으나, 따로 학습한 farshuffle 팔이 rainfb 0.7221·holdout L1 0.02375로 fusion보다 좋고, counterfactual remove 0.7211도 main_on 0.7201보다 높음. fusion>remove AND >farshuffle 불성립.
- 진단: cosine max 0.5354, gradient geo 1.44/raw 0.30, entropy 0.9231, overfit 48.4% 통과. far gap 0.00022로 기준 0.005 미달. injection pre-ratio bot 3.39→cap 적용.
- 왜 미달: harmonic 제거 후 구멍 생성이 base fallback을 못 넘고, 비 구간 hole_frac 0.897에서 strict fixed 0.65대로 붕괴 수준이며 rainfb가 점수를 지탱. 조건 반응은 있으나 정확도 이득으로 이어지지 않음.
- 미디어: media/contact_t2r.jpg (GT+전 팔, SHA256 cecd077b… 원본 일치), media/gt_vs_t2r_main_on.mp4 (GT|t2r_main_on, H.264 1024×288 yuv420p 10fps 50프레임 검증, SHA256 44d9ded6… 원본 일치). 영상은 최고 팔(injcap15_on)이 아니라 main_on 팔임에 주의.
- 원본: 서브1 /mnt/data/suhlee/t-3d-space-20261230/out_t2_rerun_20270102/summary_t2r.json
