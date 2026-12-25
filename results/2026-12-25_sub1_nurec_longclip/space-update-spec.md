# Space 기록 요청 (부모 에이전트 실행용)
Space slug: rieolritibyu-gipisenseo-jaesilheom
서브에이전트에는 artifact invoke 도구가 없어(artifact.restore만 노출) 직접 기록하지 못함.

## 추가할 실험 로그
제목: 서브1 NuRec 긴 클립 천장 — 긴 클립 이득 없음, 기본 병합 상한 200만이 천장을 깎고 있었다

본문 요약:
- 계약: pa-front/pa-multiview 모두 18프레임/청크 고정. 긴 클립은 청크 분할 후 병합이 공식 경로(청크 최대 13.5초, 기본 최대 8청크≈108초).
- 신규 수집 72프레임(0.5초 간격, Town10HD_Opt ClearNoon 동일 조건), 평가는 기존 18프레임 구간 쌍 비교.
- 전방 입력 시점 SSIM(병합 상한 800만 기준): 18f 0.5458 / 36f 0.5054 / 72f 0.4870 — 긴 클립이 해롭다.
- 5대 후방 GT 시점 SSIM(상한 800만): 18f 0.4460 / 36f 0.4569 / 72f 0.4499 — 36f만 +0.011, 엣지는 하락.
- 핵심: 기본 병합 상한 200만 개가 기존 수치를 왜곡. 상한 800만이면 전방 천장 0.5035→0.5458, 후방 커버리지 0.841→0.991. 그래도 메인라인 0.6061 미달, zero-shot 기각 유지.
- 다음: 파인튜닝 평가도 상한 800만 기준으로 비교. 긴 클립 방향은 종료 권고.
- 커밋: sub1-depth-camera ab1fdc1 (공식 렌더러 76c1950 포함, push는 자격증명 승인 필요로 미완료, ahead 4)

첨부 미디어 (로컬 결과 폴더):
- compare_front_longclip_frame14.jpg (GT|18f|36f|72f 전방)
- compare_rear_longclip_frame14.jpg (GT|18f|36f|72f 후방)
- gt_vs_front36_8m.mp4, gt_vs_multi36_8m.mp4 (GT|결과 2분할)
- report.md 전문
