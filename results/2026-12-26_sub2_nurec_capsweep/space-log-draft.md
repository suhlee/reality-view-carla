# Space 로그 원고 (깊이센서 Space, addExperiment용)

- slug: rieolritibyu-gipisenseo-jaesilheom
- action: addExperiment
- 서버/대안: 서브2, NuRec 5대 B팔(bg0.5+하늘 400step) 추론 크기 상한 스윕
- 제목 후보: 서브2 NuRec 커버리지 개선 — 상한 0.06m에서 SSIM 0.5019/커버리지 0.9026 게이트 전부 통과

## 본문
조건 맞추기 최고 B팔(SSIM 0.4801/엣지 0.2140/커버리지 0.8166)의
커버리지 게이트 미달을 학습 없이 추론 크기 상한만 풀어 해결했다.
같은 검증4x18, 병합상한 800만, 후방 GT:
0.04m 0.4801/12.91dB/0.2140/0.8166,
0.05m 0.4942/13.40/0.2012/0.8728,
0.06m 0.5019/13.71/0.1921/0.9026 (운용점 확정),
0.08m 0.5089/14.04/0.1813/0.9266 (엣지 유지 80.4% 경계).
게이트(ΔSSIM+0.01/엣지80%/커버리지0.85)는 0.05m부터 전부 통과.
서브1 3대 최적 0.04m가 5대 리그에는 너무 조였던 것이 병목.
다음 train200/stage2 800 평가 기본 상한은 0.06m.
그 단계에서도 엣지를 지키며 SSIM이 의미 있게 오르지 않으면
NuRec 노선 종료 판단 재료로 삼는다.
실행 2026-12-26 20:05~20:25 KST 서브2 추론만.
nvdiffrast 연구격리.
미디어: compare_val01_frame14_capsweep.jpg,
gt_vs_capsweep_best_val01.mp4 (GT|결과 h264/yuv420p) —
서브2 /mnt/hdd/suhlee/nurec-capsweep/media/, 메인 /tmp 복사본,
Space 첨부 필요.
