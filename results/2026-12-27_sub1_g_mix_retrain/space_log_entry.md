# Space 로그 원고 (깊이센서 Space rieolritibyu-gipisenseo-jaesilheom)

이 서브에이전트 세션에는 artifact 액션 호출 도구가 없어
(artifact.restore만 로드됨) 직접 등록하지 못했다. parent가
addExperiment → attachExperimentMedia 순서로 등록할 것.
stage는 8(서브 8GB 불가 항목·시간 누적 트랙, G안 1차와 동일).
로그 번호는 등록 시점 최신 번호 다음으로 붙으므로 parent가
getState로 확인해 확정할 것(G안 1차가 #62였으므로 후보는
그 이후 번호).

title: [서브1/G안 2차] 혼합 밀도 누적 재학습+비 조건부 누적 — 비 조건부만 게이트 통과(오라클), 본체 유지
stage: 8
setup: G안 1차에서 살아남은 시간 누적+피드포워드 재학습 축을 서브1에서 확장. (1) 혼합 밀도 재학습: 과거 장수 0/1/2/4/8을 무작위로 섞어 처음부터 3000스텝(1500 체크포인트 포함)과 본체 가중치 미세조정 2000스텝, 학습 풀 531장(서브1에 없던 town10_cloudy·town12_rain_tr 전송해 채움). (2) 비 조건부 누적: 비 프레임만 과거8 지면 누적(불투명도 0.3배), 그 외 본체/과거4. 어안4+깊이센서(깊이만), 시맨틱 GT 미사용, ego CARLA Model3, 대표15+검증29+표시50, GT 뒤8m 위5m. 본체 0.6240·accum8 0.6322·retrain4 0.6250 재현으로 조건 동일성 확인.
result: plain 해석 — 혼합 학습이 첫 프레임 붕괴를 지웠다(-0.0192→미세조정 -0.0030). 대표15는 미세조정+과거8 +0.0056까지 올랐지만 게이트(+0.01) 미달. 길게 학습(3000스텝)은 1500 체크포인트보다 표시50에서 나빴다(+0.0064 대 +0.0150). 비 조건부 누적(본체 헤드)은 대표15 0.6341(+0.0101, 엣지 유지 96%, 커버리지 0.9321)로 게이트 통과했으나 날씨 라벨을 쓴 오라클 진단이라 비 감지 실측이 필요하다. 재학습 헤드는 비 이득을 희석해(+0.0255→+0.0204) 조건부로 써도 본체 헤드보다 낮다. 판정: 상시 화면 본체 0.6240 유지, 비 조건부만 감지기 검증 후보.
metrics: body 0.6240 / accum8_body 0.6322(+0.0082) / retrain4_prev 0.6250(+0.0010, 표시50 +0.0119) / mix_scratch1500_4 0.6273(+0.0033, 검증29 +0.0097, 표시50 +0.0150) / mix_scratch4 0.6275(+0.0035) / mix_ft8 0.6296(+0.0056) / rain_cond_body 0.6341(+0.0101, 게이트 통과, 오라클) / rain_cond_ft 0.6300(+0.0060)
nextStep: 비 감지 기준 설계와 오탐/미탐 비용 실측으로 rain_cond_body를 실전 팔로 전환. 재학습은 조기 종료(1000~1500스텝)+미세조정만 후보로 남기고 길게 학습은 종료. 결정론적 지면은 G안 1차에서 이미 종료.
media (results/2026-12-27_sub1_g_mix_retrain/):
- contact_sheet_rain_cond_body.jpg (image/jpeg) caption: GT|본체|비 조건부 누적 대표 프레임(비 행에서 누적, 맑음 행은 본체와 동일)
- contact_sheet_mix_ft4.jpg (image/jpeg) caption: GT|본체|혼합 밀도 미세조정+과거4
- contact_sheet_rain_cond_ft.jpg (image/jpeg) caption: GT|본체|비 조건부 미세조정
- gt_vs_rain_cond_body.mp4 (video/mp4) caption: GT|비 조건부 누적 2분할 (표시50 맑음이라 본체와 동일)
- gt_vs_mix_ft4.mp4 (video/mp4) caption: GT|혼합 밀도 미세조정+과거4 2분할 (표시50)
- gt_vs_rain_cond_ft.mp4 (video/mp4) caption: GT|비 조건부 미세조정 2분할 (표시50)
