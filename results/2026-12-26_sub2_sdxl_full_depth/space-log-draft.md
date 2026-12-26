# 깊이 Space 로그 원고 — 서브2 SDXL 전체학습 깊이 조건

제목안: [서브2/SDXL] 전체학습 깊이 조건 C-full 0.4307·B-full 0.4207 — 게이트 실패, 조건 기여 작음

본문:
- plain 해석: C-full 0.4307로 깊이 B안 0.4283을 +0.0024
  넘었으나 게이트선 0.4383 미달. cond0 대조 0.4273이라
  조건 기여는 +0.0034뿐 — 점수 대부분이 분포 암기.
  B-full 최고 0.4207(cond0.3)로 기준값 이하. 두 팔 기각.
- 표: report.md 결과표 그대로.
- 최종 의견: SDXL 전체학습 노선 종료. 생성 계열 재검토는
  조건 전달 구조 변경(F안류)이 전제. FLUX/SD3 궁합 비교는
  큐 맨 뒤 기록 항목.
- 첨부: compare_sdxl_full_depth.jpg,
  gt_vs_sdxl_cfull_disp50.mp4
  (서브2 /mnt/hdd/suhlee/sdxl-full-depth/media/,
  메인 /tmp 복사본 있음 — Space 첨부는 parent 도구 필요)
