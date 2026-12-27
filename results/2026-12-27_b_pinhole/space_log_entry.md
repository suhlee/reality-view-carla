# Space 등록 원고 (깊이센서 Space rieolritibyu-gipisenseo-jaesilheom)

이 서브에이전트에는 artifact 액션 호출 도구가 없어(artifact.restore만
로드됨) 직접 등록하지 못했다. parent가 addExperiment →
attachExperimentMedia 순서로 등록할 것. stage=5 (B/C/E 생성안).
미디어는 이 폴더(results/2026-12-27_b_pinhole/)에 실재한다.

title: [메인/B안 핀홀] 윤곽 부품 비교 — ControlNet 0.4291 > T2I-Adapter 0.4087, ControlNet-Union은 배선 오류로 미실행 (2026-12-27, 메인)
stage: 5
setup: B안(윤곽선만 조건으로 SDXL 생성) 입력을 핀홀 수집으로 교체하고 윤곽 읽는 부품 3종 비교. 신규 수집 7런 쌍 581개(train 342, eval Town15 76+비 53, 표시 110), 깊이 투영 평면 방식 채택(정합 평면 0.9697 vs 광선 0.4094, 커버리지 0.4132), 시맨틱 GT 없음. 공통 학습 LoRA rank16 lr2e-4 warmup100 2epoch 2,736스텝 512×288 seed0, 평가 대표15(Town15 6+비 6+train 3)·표시50 cond0.6 20스텝. 파이프라인 05:28–09:12 KST, 종료 후 GPU 0%/563MiB 유휴 확인.
result: plain 해석 — 완료된 2종 중 기존 ControlNet이 대표15 SSIM 0.4291로 T2I-Adapter 0.4087보다 +0.0204, 표시50도 0.3779 vs 0.3606으로 우세해 부품 교체 근거가 없다. ControlNet-Union은 09:11 캐시에서 control_mode 인자 TypeError로 실행 자체가 안 됐고 train/eval이 연쇄 실패했다 — 성능 판정이 아니라 배선 오류라 판정 보류, 수정 후 Union 팔만 재실행해야 비교가 완성된다. 어안 B안 0.4283과는 train·평가 프레임이 달라 직접 순위 비교 불가(진단 참고값), 핀홀 입력 자체의 이득은 아직 증명 안 됐다. 최종 의견: ControlNet 유지, Adapter 기각, Union 재실행 후 C안 핀홀 큐로.
metrics: ControlNet 대표15 SSIM 0.4291 PSNR 16.21 엣지F1 0.3253 색상상관 0.7298 표시50 0.3779 / Adapter 0.4087 PSNR 15.60 엣지 0.2983 색상 0.5836 표시50 0.3606 / Union 미실행(control_mode TypeError) / 참고 어안 B안 0.4283(평가셋 다름)
nextStep: Union 배선(diffusers 버전의 control_mode 전달 방식) 수정 후 동일 예산 재실행(약 1.5시간) → C안 핀홀 → F안 마무리 → G안. C안 조건 강화(c_rich: BEV RGB3+의사라벨8+높이기울기1=rich 12채널 추가, 총 80채널)는 코드만 작성되고 미실행(2026-12-27 09:16 확인, prep 산출물·로그 없음)이라 큐 위치 확정 필요.
media:
- contact_sheet.jpg (image/jpeg) caption: GT|BEV윤곽입력|ControlNet 0.4291|T2I-Adapter 0.4087 (대표15 중 6행)
- gt_vs_bpin_controlnet.mp4 (video/mp4) caption: GT|ControlNet 2분할 표시50
- gt_vs_bpin_adapter.mp4 (video/mp4) caption: GT|T2I-Adapter 2분할 표시50

체크리스트 갱신 대상: alt-b-pinhole(부분 완료 — Union 재실행 남음),
alt-c-conditions(C안 여러 조건=외우기 방지 4조건 완료로), 로드맵
stage5 statusNote와 최근 로그 문구.
