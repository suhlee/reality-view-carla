# 서브2 깊이 재수집 큐 맨 마지막 이동

- Lee 지시: 2027-01-01 12:22 KST, 서브2 깊이 재수집을 큐 맨 마지막으로 넣을 것.
- 실제 기록: 서브2 큐 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 732행 제목, 총 736행, tail/grep 검증 완료.
- 내용: 깊이1920 본수집(eval 6런 + train 2런, q14_depth1920_nosem)을 현재 위치에서 실행하지 않고 큐 맨 마지막으로 이동. 앞쪽 순서 기록과 12:16~12:21 막힘 기록은 이 항목으로 대체.
- 이유: 서브2 CARLA 드라이버 불일치(NVML driver/library version mismatch, Vulkan ICD vkCreateInstance 실패)로 기동 불가. 재부팅/드라이버 재로드는 공유 서버라 별도 Lee 결정 전 금지.
- 다음 큐: 깊이 재수집을 건너뛰고 기존 뒤 순서 진행. true1920은 깊이 재수집 의존 여부를 먼저 확인해 의존하면 함께 뒤로 미루고, Q14 재실험 등 CARLA 불필요 항목을 진행. 실행 중인 팔 중단 없음.
- 맨 마지막 도달 시: 재부팅/드라이버 복구 후 CARLA/Vulkan 확인, VRAM 30% 규칙, probe 보존, RGB1920·깊이1920·시맨틱 없는 본선 조건 유지.
- Space/Git 동기화는 하지 않음.
