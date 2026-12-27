# 깊이 Space 로그 원고 — 서브2 NuRec 핀홀 직접 수집

제목안: [서브2/NuRec] 핀홀 직접 수집 5대 SSIM 0.3584 — 어안 0.5019에 크게 못 미쳐 기각

본문:
- plain 해석: 정류 손실 제거보다 사전학습 분포(FTheta
  등거리 f≈252)와의 어긋남(핀홀 tan, f≈145)이 지배적.
  엣지·커버리지는 높지만 SSIM 0.3584로 격차 0.14.
- 표: report.md 결과표 그대로.
- 최종 의견: 어안 정류 경로 유지. 0.52 기준선 미달로
  NuRec 노선 접는 판단 재료 완성(확장 0.5150이 최고).
- 첨부: compare_val01_frame14_pinhole.jpg,
  gt_vs_pinhole_best_val01.mp4
  (서브2 /mnt/hdd/suhlee/nurec-pinhole/media/,
  메인 /tmp 복사본 있음 — Space 첨부는 parent 도구 필요)
