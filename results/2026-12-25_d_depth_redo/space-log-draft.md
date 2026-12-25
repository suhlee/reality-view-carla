# Space 로그 원고 (깊이센서) — D안
# 부모 에이전트가 slug rieolritibyu-gipisenseo-jaesilheom 에
# addexperiment + attachexperimentmedia(사진 contact_sheet.jpg,
# 영상 gt_vs_d_depth.mp4)로 추가 필요. 파일은 이 결과 폴더에 있음.

## 로그: (깊이센서) D안 재실험 — GT 시맨틱 천장, B안 아래 (진단 전용)
- 메인, 어안4+깊이센서. 시맨틱 GT는 D안 천장 측정 예외로만 사용,
  본선 후보 승격 금지.
- 조건 68채널: GT 시맨틱 코드64(센서 깊이 투영 투표+최근접 채움,
  커버리지 38.7%→77.5%) + 높이 + log깊이 + 커버리지 +
  GT 시맨틱 윤곽 canny. C안과 인코더·학습 동일(303쌍·2,424스텝).
- 대표 15쌍: D안 SSIM 0.414(cond0.6) vs B안 깊이 0.428,
  C안 0.400. 공통 14쌍 D 0.414 vs B 0.431 vs C 0.403.
  쌍별 B안 상대 3/15승, C안 상대 11/15승.
- 진단: cond-scale 0(조건 끔)도 0.414, 0~1.4 평탄(0.414~0.418)
  — 정답 지도를 줘도 인코더가 조건을 소비하지 못함. 병목은
  조건 정보가 아니라 인코더 학습 구조/규모. E안(B+C) 근거 강화.
- 표시 50프레임 SSIM 0.363(B안 0.372, C안 0.349), 장당 4.1초.
- 데이터 주의: 재수집 궤적은 평가·표시 구간 B안과 정확 일치,
  학습 sunset/cloudy는 어긋나 학습 303쌍은 새 수집 GT로 구성.
  대표 15쌍 중 cloudy train 1쌍만 GT 장면 상이(공통 14쌍 병기).
- 사진 contact_sheet.jpg, 영상 gt_vs_d_depth.mp4 첨부.
- 보고서 results/2026-12-25_d_depth_redo/report.md
