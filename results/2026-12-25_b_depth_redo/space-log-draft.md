# Space 로그 원고 (깊이센서) — B안 + A안 직접 삽입
# 이 세션에서는 Space 직접 추가 도구가 없어 부모 에이전트가
# slug rieolritibyu-gipisenseo-jaesilheom 에 로그 2건으로 추가 필요.
# 사진/영상 파일은 각 결과 폴더에 있음.

## 로그: (깊이센서) B안 재실험 — 깊이 투영 조건 채택
- 메인, 어안4+깊이센서, 시맨틱 GT 입력 미사용.
- 같은 303쌍·같은 프로토콜 쌍 비교: 깊이 조건 SSIM 0.428
  vs 기존 IPM 0.416 (Δ+0.012, 게이트 통과), 엣지 F1
  0.353 vs 0.324, Town15 미학습 맵 Δ+0.025.
- Town10 표시 50프레임 SSIM 0.372, 장당 48.7초.
- 사진 contact_sheet.jpg, 영상 gt_vs_b_depth.mp4 첨부.
- 보고서 results/2026-12-25_b_depth_redo/report.md

## 로그: (깊이센서) A안 어안 직접 삽입 — 기각
- 메인, busy13 9프레임, 기존 A안과 같은 분모.
- 어안 격자 판정 IoU 0.822이나 BEV IoU 최고 0.350
  (기존 A안 0.536). BEV 평균은 변환 손실이 아니라
  오탐 억제 풀링이었다. oracle 상한 0.644.
- 사진 compare_frame70.jpg, 영상 gt_vs_a_direct.mp4 첨부.
- 보고서 results/2026-12-25_a_fisheye_direct/report.md
