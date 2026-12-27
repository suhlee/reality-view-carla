# 깊이 Space 로그 원고 — 서브2 B안 SDXL 전체학습 궁합 맞추기

제목안: [서브2/B안] SDXL 전체학습 궁합 — guidance 2에서 SSIM 0.4458 게이트 통과, 단 씨앗 흔들림·엣지 하락 단서

본문:
- plain 해석: 학습 설정보다 추론 guidance(프롬프트를
  따르는 세기)를 7→2로 낮춘 효과가 가장 컸다.
  fresh-lowunet(본체 학습률 절반 신선 학습) ck800
  cond0.3 guidance2 SSIM 0.4458로 기준 0.4283
  +0.0175, 게이트선 0.4383 +0.0075 통과.
- 단서: cond0 대조 0.4360이라 조건 기여 +0.0098뿐,
  seed1에서 0.4315(guidance3)로 흔들림 약 0.01,
  엣지F1 0.3636→0.3264 하락(뭉개짐으로 얻은 점수
  일부). 사진에서도 노란 격자 교차로 미재현.
- 팔별(guidance7): fresh-lowunet 0.4240,
  fresh-condonly 0.3854, cont-low 0.4319,
  cont-condrand 0.4157, cont-freezeunet 0.4226.
- 최종 의견: 채택 확정 아님. seed 평균 + 기준 B안
  guidance 재스윕 후 판정. C 후속은 Lee 확인 대기.
- 첨부: compare_b_tune.jpg,
  gt_vs_b_tune_best_disp50.mp4
  (결과 폴더 2026-12-27_sub2_b_sdxl_tune/,
  Space 첨부는 parent 도구 필요)
