# Space 기록 스펙 (메인 트랙, 스냅+양방향 조합)

이 서브에이전트 도구셋에 artifact.edit/invoke가 없어 직접
기록하지 못함. 부모 에이전트가 addExperiment +
attachExperimentMedia로 반영할 것.
Space: '리얼리티뷰 CARLA 프로젝트'
(slug rieolritibyu-carla-peurojegteu)
stage는 직전 로그와 같은 값 사용.

## 로그: 먼 쪽 스냅+양방향 조합 분리 검증
- title: "2026-12-24 먼 쪽 스냅+양방향 조합 (메인): 동률, 스냅→양방향이 지표 균형 최고, 게이트 미달"
- setup: "메인 단독 직렬(누적/융합 종료 후 05:42 시작, Cosmos와 무관). 로그 164 nextStep. 조합 파라미터는 단독과 동일, 순서 2종만 변수. 추론 5종+깊이 진단(town15 13프레임) 후 조합 2종 헤드 재학습(580장/2400스텝/시드 1234, 단독·대조군과 같은 예산). town10_day 50프레임, 자차 분리, 현재 프레임만."
- result: "깊이 진단 스냅→양방향 전체 오차 최저 0.1532, 양방향→스냅은 경계 오차 0.3246으로 순서 손해 확인. 추론 조합 0.6038/0.6041 동률, 엣지·옆차 장점 합쳐짐. 재학습 스냅→양방향 0.6058(대조군 0.6053 대비 +0.0005, 스냅 단독 0.6061과 동률, 엣지 0.1576·커버리지 0.9049·옆차 24.95로 균형 최고), 양방향→스냅 0.6052. 게이트 +0.01 미달, 엣지 유지 88%·커버리지 0.904 통과. 옆 SUV 연기 전 변형 잔존. 경계 혼합 제거 계열 소진, 본선 유지."
- metrics: "기준 재현 0.6041 정확. 재학습: 대조군 0.6053, 스냅 0.6061, 양방향 0.6052, 스냅→양방향 0.6058, 양방향→스냅 0.6052. 깊이 오차 전체/경계/차량: 기준 0.1593/0.3363/0.4166, 스냅→양방향 0.1532/0.3209/0.4288."
- nextStep: "SAM 마스크 헤드 입력 특징 재학습(로그 153/155 미실험 항목). 후처리는 다음 깊이/헤드 교체 때 스냅→양방향을 기본 후보로 재검증."
- media: results/2026-12-24_snap_bilateral_combo/infer/compare_frame25.jpg,
  retrain/compare_frame25.jpg,
  infer/gt_vs_post_bilateral_snap.mp4,
  retrain/gt_vs_post_snap_bilateral.mp4,
  retrain/gt_vs_post_bilateral_snap.mp4

첨부 후 getState로 미디어 존재 검증할 것.
보고서: results/2026-12-24_snap_bilateral_combo/report.md
