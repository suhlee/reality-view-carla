# 조건 토큰 붕괴 방지 공통 규칙 큐 기록

- Lee 지시: 2027-01-01 11:53 KST "이거 고려해서 앞으로 모든 실험해줘"
  (조건 토큰 붕괴는 geometry 진단 조합과 centering으로 막는다는 설명 직후)
- 기록 완료: 메인·서브1·서브2 큐 파일 맨 뒤에 append하고 grep으로 검증했다.
  실행 중인 팔은 중단하지 않았고, 다음 팔부터 적용으로 명시했다.

## 큐 위치 (grep 검증)

- 메인 `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md` 356행 (총 371행)
- 서브1 `/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md` 270행 (총 285행)
- 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 640행 (총 655행)

## 기록한 규칙 요지

배경: O2 FLUX 병렬 geometry cosine 1.0, V2 raw+geometry geometry cosine 0.99917·pose 0.99985·
geometry/pose gradient raw의 약 1/17로 토큰 구분이 붕괴해 remove/far-shuffle = fusion,
입력 사용 증거가 없었다. 보강 반영 실험에서도 발생했으므로 구현이 실제로 토큰 구분을
살리는지 본학습 전에 확인한다.

1. geometry 진단 통과 조합 그대로: base RGB 포함 + xy embedding + LayerNorm +
   token centering + far-scene InfoNCE 0.5만, aux 재구성 손실 제외.
2. centering 적용 순서·범위를 구현에서 직접 확인 (V2 중복 구현 cosine 0.79176 사례).
   순서가 다르면 통과 조합 순서로 맞추고 재측정.
3. 본학습 전 진단 전 branch 측정·기록: correct vs far-shuffle cosine, branch gradient
   비율(주손실), attention entropy, 8장면 overfit, far-shuffle gap.
   통과 기준(진단 기준): cosine ≤ 0.95, gradient 비율 0.2~5.0, entropy 정규화 ≤ 0.95,
   overfit 감소 ≥ 30%, far-shuffle gap ≥ 0.005 L1.
   cosine ≥ 0.99이거나 gradient 기준 밖이면 그대로 본학습 진입 금지 — 고쳐서 재측정하고,
   그래도 안 되면 명시 후 진행 여부 판단.
4. 모든 토큰에 patch xy·camera ray·카메라 위치/자세·yaw sin/cos·시간·modality,
   geometry 출력 정렬 투영.
5. branch dropout + far-shuffle hard-negative 유지, 주입 RMS/hidden RMS 층별 기록,
   InfoNCE 가중치 상향 시 branch gradient 계속 기록.
6. 판정 불변: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거.
   게이트 대표15 ΔSSIM ≥ +0.01, 엣지 유지 80%, 표시50 하락 없음.
7. base RGB 없음/저비중(X/X2 등)·출력 정렬 조건 변경 안은 진단 재측정.

## 파일

- `append_queues.py` — 메인에서 실행한 append 스크립트 (멱등: 마커 존재 시 skip)
- Space/Git 동기화는 아직 하지 않았다.
