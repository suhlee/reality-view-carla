# V 재실험 교훈 큐 적용 (2027-01-01 13:52 KST Lee 지시)

- 기록 위치: 서브2 큐 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 808행 제목, 총 814행. append 후 grep/tail 검증 완료. 실행 중인 팔 중단 없음.
- 적용 대상: [우선순위 3] V2 보강 Self-Forcing(543행), V3안(586행), V4안(594행), V2 raw+geometry 재실험 토큰붕괴 방지(670행, 큐 맨 뒤). 다른 어댑터 실험에도 같은 점검 적용.
- 교훈: geometry cosine 0.99913 붕괴 원인은 학습된 geometry 인코더 장면 구분 상실 + base RGB conv zero-init 무시. 해법은 geometry/depth 인코더 재초기화 + centering 순서 수정으로 cosine 0.68902/gradient 0.26. 그러나 entropy 0.967, overfit8 22.6%, far-shuffle gap 0.00116 기준 미달이면 점수로 이어지지 않음.
- 결과 근거: v_on 0.6700/v_off 0.6702 게이트 0.6902 미달, all_remove 0.6712 우세로 입력 사용 증거 없음, 4DGS만 기여(no_4dgs 0.6345).
- 필요한 것: dense residual/FiLM 공간 강제 통로(V4 우선, 같은 구조 반복 보류), hole+boundary 전용 손실·평가, geometry 인코더 사전학습 또는 학습량 축 분리, attention 국소화·온도, 진단 3종 캐시 정렬 후 완성.
