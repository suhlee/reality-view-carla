# 입력 사용 강제 실험 큐 반영

Lee 승인 2026-12-31 13:15 KST. 메인·서브1·서브2 큐 문서에 반영했고 grep으로 확인했다.

- 메인: /mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md:109
- 서브1: /mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md:70
- 서브2: /mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md:392

적용 내용: hard negative 대조, 초기·중간층 반복 주입, 인코더 dropout/bottleneck, 목표 지도 선명화, long-tail 데이터. fusion이 remove와 shuffle보다 모두 높을 때만 입력 사용 증거로 인정한다. 실행 중 팔은 중단하지 않았고 다음 팔부터 적용한다. 큐 문서 기록이며 이미 떠 있는 러너 스크립트 자체를 수정한 것은 아니므로 다음 팔 시작 시 조건 줄로 실제 적용 여부를 확인해야 한다.
