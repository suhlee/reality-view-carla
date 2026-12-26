# 깊이 Space 로그 원고 — 서브2 NuRec 데이터 확장 train200/800step

제목안: [서브2/NuRec] 데이터 확장 train200·800step — 최고 0.5150(상한0.08m·200step), 400step 이후 후퇴

본문:
- plain 해석: 데이터 100→200클립 확장은 효과가 있었으나
  최고 지점은 초반 200step(SSIM 0.5150, 기존 최고 0.5019
  대비 +0.0131, 게이트 3개 통과). 800step까지 학습하면
  0.4853~0.4918로 후퇴 — 과적합/스케줄 문제. 캡스윕 때
  세운 0.52 기준선에는 미달.
- 표: report.md 결과표 그대로.
- 하늘 마스크+bg0.5 5대 항목은 이 실험 자체가 그 조건이라
  기존 B팔 쌍비교로 충족, 별도 재실행 없음.
- 최종 의견: 남은 카드는 핀홀 직접 수집 하나, 거기서도
  0.52 못 넘으면 NuRec 접는 쪽.
- 첨부: compare_val01_frame14_expand200.jpg,
  gt_vs_expand200_best_val01.mp4
  (서브2 /mnt/hdd/suhlee/nurec-expand200/media/,
  메인 /tmp 복사본 있음 — Space 첨부는 parent 도구 필요)
