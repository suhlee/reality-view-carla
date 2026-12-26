# Space 로그 원고 (깊이센서 Space, addExperiment용)

- slug: rieolritibyu-gipisenseo-jaesilheom
- action: addExperiment
- 서버/대안: 서브2, NuRec 서브1 조건 맞추기 사다리 (A bg0.5 → B +하늘 → C +자차 → D +pp240)
- 제목 후보: 서브2 NuRec 조건 맞추기 최종 — 최고 B팔 0.4801, 서브1 0.4879에 -0.0078, pp240 기각·자차 no-op

## 본문
서브1 최고 조건(bg0.5+추론 크기 상한 0.04m, SSIM 0.4879)을 서브2
5대 리그(train100/val4, stage2 400step, 병합 상한 800만, 후방 GT
뒤8m 위5m)에 순차로 맞췄다. cap0.04 SSIM: A bg05 최고 0.4689,
B +하늘 마스크 최고 0.4801(엣지 0.2141, 커버리지 0.8166),
C +자차 마스크는 전 카메라/클립 frac=0이라 no-op 스킵,
D +후방 pp240 최고 0.4650으로 -0.0151 해로움.
상한 없는 팔은 SSIM이 높으나(A 0.5412) 엣지 붕괴로 채택 불가.

판정: 서브1 최고에 -0.0078까지 접근, 엣지 동률(0.2141 vs 0.2147),
커버리지 0.8166<0.85 게이트 미달. 남은 차이는 조건이 아니라
리그 차이(5대 vs 3대, 검증 장면 비쌍)이며 pp240 기각·자차
마스크 no-op 확정으로 조건 맞추기는 종료. 서브2 NuRec 최고
기록 B팔 0.4801.

실행: 2026-12-26 13:30~19:39 KST 서브2 PIPELINE_DONE.
학습은 Lee 지시로 GPU 사용률 규칙을 VRAM 여유 기준(m/t≤0.5)으로
완화해 재시작, 최대 VRAM 약 89.5GB/97.9GB OOM 없음.
nvdiffrast 산출물 연구격리.
미디어: compare_val01_frame14_match5.jpg,
gt_vs_match5_best_val01.mp4 (GT|결과 2분할, h264/yuv420p) —
서브2 /mnt/hdd/suhlee/nurec-match5/media/ 및 메인 /tmp/ 복사본,
Space 첨부 필요. 보고서 results/2026-12-26_sub2_nurec_match5/report.md
