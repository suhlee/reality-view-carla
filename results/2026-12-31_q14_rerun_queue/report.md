# Q14 재실행 큐 추가 (2026-12-31 13:45 KST Lee 지시)

서브2 큐 맨 마지막에 Q14 재실행을 추가했다.

- 기록 위치: 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 399행, tail로 확인.
- 실행 중 팔 중단 없음: 추가 시점과 확인 시점 모두 Q15 stage a (`q15_encoder_fusion.py --stage a`) 실행 중.
- 설계: hard negative 대조, 초기·중간층 반복 주입, 인코더 dropout/bottleneck, 목표 지도 선명화, long-tail 데이터.
- 대조군: channel, fusion, fusion_remove, fusion_shuffle(hard negative 포함). fusion이 remove와 shuffle보다 모두 높을 때만 카메라 시맨틱 사용 증거로 인정.
- 주의: 큐 문서 기록이며 이미 떠 있는 러너 스크립트 자체 수정이 아니다. 시작 시 조건 줄로 실제 적용 여부 확인 필요.
