# Space 기록 스펙 (메인 트랙, SAM 마스크 헤드 특징)

이 서브에이전트 도구셋에 artifact.edit/invoke가 없어 직접
기록하지 못함. 부모 에이전트가 addExperiment +
attachExperimentMedia로 반영할 것.
Space: '리얼리티뷰 CARLA 프로젝트'
(slug rieolritibyu-carla-peurojegteu)
stage는 직전 로그와 같은 값 사용.

## 로그: SAM 마스크 헤드 입력 특징 재학습
- title: "2026-12-24 SAM 마스크 헤드 입력 특징 (메인): 정답 마스크 상한조차 동률, 이 용도 종료"
- setup: "메인 단독(06:52~07:46, 스모크 포함). 로그 153/155 미실험 항목. 같은 수집 데이터·같은 예산(580장/2400스텝/시드 1234) 3팔: zero_flag(차원 대조)/sam_flag/oracle_flag(상한). 깊이 base_best 고정, town10_day 50프레임. SAM pin_multi 펼친 뷰 12장, 점 배정 중심 뷰 기준."
- result: "zero 0.6054(기존 대조군 0.6053 재현), sam 0.6050(-0.0004), oracle 0.6046(-0.0008) 전부 동률, 게이트 +0.01 미달. 엣지 유지 85%대·커버리지 0.904 통과. SAM-정답 플래그 일치율 99.32%로 마스크 품질 문제가 아님. DINO 특징에 이미 차량 신호가 있고 이진 신호는 위치 오류를 못 가른다. 옆 SUV 연기 잔존. SAM은 교차 뷰 일관성 용도로만 유지."
- metrics: "플래그 비율 학습 구간 SAM 1.15%/정답 1.47%. 옆 SUV 오차 zero 25.49/sam 25.81/oracle 25.77. SAM 뷰당 94.4ms, 키프레임당 약 +1.1초."
- nextStep: "교차 뷰 일관성으로 틀린 점 가려내기(로그 155 추천). 깊이/위치 보정이 본체."
- media: results/2026-12-24_sam_mask_head/compare_frame25.jpg,
  gt_vs_sam_flag.mp4

첨부 후 getState로 미디어 존재 검증할 것.
보고서: results/2026-12-24_sam_mask_head/report.md
