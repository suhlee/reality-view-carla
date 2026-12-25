# Space 로그 원고 (깊이센서) — C안
# 이 세션에는 artifact.invoke_action 도구가 없어 부모 에이전트가
# slug rieolritibyu-gipisenseo-jaesilheom 에 addexperiment +
# attachexperimentmedia(사진 contact_sheet.jpg, 영상
# gt_vs_c_depth.mp4)로 추가 필요. 파일은 이 결과 폴더에 있음.

## 로그: (깊이센서) C안 재실험 — 학습된 조건 인코더, 기각
- 메인, 어안4+깊이센서, 시맨틱 GT 입력 미사용.
- 조건 68채널: 센서 한 점+채움 DINOv2 특징 BEV(PCA64)
  + 높이 + log깊이 + 커버리지 + 깊이 BEV canny.
- B안과 같은 303쌍·2,424스텝·대표 15쌍: C안 SSIM 0.400
  (cond0.6) vs B안 깊이 0.428, Δ-0.028 게이트 미달,
  쌍별 1/15 승. 엣지 0.334 vs 0.353, PSNR 16.21 vs 15.63.
- 진단: cond-scale 0(조건 끔)도 SSIM 0.402 — 인코더가
  조건을 소비하지 못함. 303쌍 규모에서 처음부터 학습하는
  인코더가 병목. E안(B+C) 설계 근거.
- 표시 50프레임 SSIM 0.349(B안 0.372), 장당 4.2초(B안 48.7초).
- 사진 contact_sheet.jpg, 영상 gt_vs_c_depth.mp4 첨부.
- 보고서 results/2026-12-25_c_depth_redo/report.md
