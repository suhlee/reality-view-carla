# Space 로그 원고 (깊이센서) 서브2 L안 GoForward 깊이 결합 가우시안 — 자유 오프셋 못 이김, 기각

대상 Space slug: rieolritibyu-gipisenseo-jaesilheom.
이 서브에이전트에는 artifact 액션 호출 도구가 없어
(artifact.restore만 로드됨) 직접 등록하지 못했다.
parent가 addExperiment → attachExperimentMedia 순서로
등록하고, 개요/로드맵/체크리스트/대안 표에서 L안을
"실행 완료·기각"으로, F안은 종료 상태 그대로 동기화할 것.
stage는 L안 트랙(H–N 대안)으로 맞출 것.

title: [서브2/L안] 깊이 결합 가우시안 실행 — 접선만 구속 대표15 0.6260, 자유 오프셋 0.6273 못 이겨 기각
setup: 서브2, 어안4+깊이센서(깊이만, 시맨틱 GT 없음), 에고 CARLA Model3(로컬 개인연구용), GT 뒤8m·위5m, 1280×720(깊이 640×360). 헤드 오프셋을 광선/접선 성분으로 나눠 구속: g_ctrl(자유) / l_tan(접선만) / l_ray(광선만) / l_anchor(완전 앵커) / l_tight(0.25배) / fixso 2팔(크기·투명도 고정). 전 팔 동일 맑음 풀 251장(G 스윕 pool_clear 구성; 서브1 big/more 확장 런이 서브2에 없어 1,301장 풀 재현 불가), 동일 레시피(edge8+특징36+증강+lr 1e-3→1e-4, 본체 초기화, 800스텝), 씨앗 0/1/2. 같은 평가 프레임 대표15·맑음9·비6·표시50·검증29. 본체 재현 대표15 0.6222(서브2 F 본체와 일치, 서브1 G 본체 0.6240과 -0.0018).
result: plain 해석 — 깊이 점에 묶을 이탈이 애초에 적다(학습 오프셋 평균 0.041m). l_tan 대표15 0.6260(본체 대비 +0.0038), 맑음9 0.6488(+0.0046), 표시50 0.6048(+0.0155)로 G 대조 0.6273/0.6490/0.6058보다 일관되게 -0.0013 낮다. l_tight +0.0025, l_ray -0.0034, l_anchor -0.0041, l_tan_fixso -0.0042, l_anchor_fixso -0.0166으로 구속이 강할수록 단조 악화. 게이트(Δ+0.01/엣지80%/커버리지0.85)는 대표15·맑음9·비6·검증29 전 팔 실패(엣지·커버리지는 통과), 표시50만 g_ctrl/l_tan 통과. 추론 시점에만 접선 구속하면 +0.0048로 학습 구속보다 낫고 비6 +0.0068 최고지만 자유 오프셋 대비 이득 없음. 원경 띠 맑음9 본체 0.4577/g_ctrl 0.4585/l_tan 0.4578로 L은 원경을 살리지 못하고 scale08(0.4658)이 더 큼. 최종 의견: L안 기각·종료, G 본선(데이터 확장+1080+scale08) 복귀. F안 종료 상태 유지.
metrics: 본체 대표15 0.6222 맑음9 0.6442 비6 0.5892 표시50 0.5893 검증29 0.6645 엣지F1 0.1990 커버리지 0.9212 / g_ctrl 씨앗평균 0.6273 Δ+0.0051 표시50 Δ+0.0165 / l_tan 0.6260 Δ+0.0038 맑음9 Δ+0.0046 비6 Δ+0.0028 표시50 Δ+0.0155 검증29 Δ+0.0045 엣지유지 1.083 커버리지 0.9439 / l_anchor Δ-0.0041 / l_tan_fixso Δ-0.0042 / 오프셋 평균 g_ctrl 0.041m l_tan 0.040m / 병합 233ms 헤드 39ms 렌더 28ms 점 694,078개 / 학습 VRAM 0.85GB 평가 0.54GB
nextStep: 없음(L안 종료). 비 전용 추론 접선 구속은 Δ가 작아 단독 실험 보류. G 본선으로 복귀.
media:
- contact_sheet_gt_body_g_l.jpg (image/jpeg) caption: GT|본체|g_ctrl(자유)|l_tan(접선만) (대표 6장)
- gt_vs_l_tan_s0.mp4 (video/mp4) caption: GT|l_tan 2분할 (표시50)
- gt_vs_g_ctrl_s0.mp4 (video/mp4) caption: GT|g_ctrl 대조 2분할 (표시50)
상세: results/2026-12-28_sub2_l_bound/report.md, summary.json
코드: geo_depth_l_bound.py, run_l_bound.sh, run_l_bound_stage2.sh
커밋: (parent 확인 후 기입, sub2-depth-camera)
