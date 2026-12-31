# 감독·렌더 해상도 1920 지시 적용 기록

- Lee 지시: 2026-12-31 08:36 KST 감독 해상도를 지금부터 모든 실험에서 1920으로, 08:37 KST 렌더도 모든 실험에서 1920으로.
- 해석: 16:9 화면 감독·렌더는 1920x1080. 실행 중 팔은 중단·변경하지 않고 다음 팔부터 적용.
- 실측 2026-12-31 08:37 KST: 메인 item 1 C 채널 대조 실행 중(GPU 16%, VRAM 7544/8192MiB), 서브1 T stage d 액터 박스 실행 중(GPU 52%, VRAM 43343MiB, 이미 렌더 1920x1080·아틀라스 1536x1536), 서브2 target_sharp.py 실행 중(GPU 100%, VRAM 36692MiB) + Q15 대기 러너.
- 기록 위치: 메인 `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md`와 `supervision_1920_order_20261231.md`, 서브1 `/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md`와 `supervision_1920_order_20261231.md`, 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md`와 `supervision_1920_order_20261231.md`. 각 파일에 감독 1920·렌더 1920 항목 존재를 grep으로 확인(각 1건).
- 적용 범위: 메인 items 2-11(C 전용, E 채널/전용, F/F2 어댑터 대조, F2/B 사다리, C/E 세 축, F2 생성 해상도 11a-11d), 서브1 다음 T/G/G2 팔(아틀라스 범위, 동적 마스킹·데이터 확대·드롭아웃·근거리 합성, 목표지도 개선 뒤 시맨틱 재실행, G2), 서브2 다음 Q14/Q15/O/O2/H 팔과 카메라·깊이·생성 1920 실험.
- 분리 원칙: 감독·렌더·생성·아틀라스·카메라·깊이는 별도 축으로 점수 옆에 기록. T 아틀라스 지도 손실은 화면 감독이 아니므로 아틀라스 크기/범위/셀을 따로 기록하고 '감독 1920'이라 부르지 않음. 1920 렌더/감독 점수와 768 축소 연속성 점수를 함께 보고, GT가 네이티브 1920 수집인지 1280x720 업스케일인지 표시. 기존 768 렌더/감독 기준선·게이트와 직접 비교하지 않으며, 채택 판정은 1920 감독·렌더 matched 기준선 재실행 전까지 진단용으로 표시.
- 불가능한 경우: 메인 8GB 등에서 OOM/시간 문제가 측정되면 기록하고 크롭/순차/CPU 손실 등 라벨 붙인 우회를 쓰며, 조용히 해상도를 낮춰 1920이라 부르지 않음.

## 2026-12-31 08:38 KST semantic/instance 1920
Lee order: semantic and instance resolution also 1920x1080 from next arm, together with supervision/render/generation 1920. Recorded on main, sub1, sub2 supervision_1920_order_20261231.md and queue docs. If limited, record measured OOM/time/collapse/sensor-bundle limit and use labelled workaround; do not silently lower.

- 2026-12-31 08:39 KST Lee 지시: 깊이도 1920x1080. 감독·렌더·생성·시맨틱·인스턴스 1920과 함께 다음 팔부터 적용, 실행 중 팔 중단 없음.
