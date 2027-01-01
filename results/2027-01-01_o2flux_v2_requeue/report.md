# O2 FLUX·V2 서브2 큐 맨 뒤 재투입 (2027-01-01 11:53 KST)

Lee 지시로 O2 FLUX 병렬 재실험과 V2 raw+geometry 재실험을 실행 서버인 서브2 큐(`/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md`) 맨 뒤에 O2 FLUX → V2 순서로 append했다. 조건 토큰 붕괴 방지 공통 규칙 뒤에 위치한다.

- O2 FLUX 이전: 대표15 0.6855, 표시50 0.6892, 게이트 미달, remove/shuffle 동일, geometry cosine 1.0.
- V2 이전: 대표15 0.6778/0.6778/0.6777, 표시50 0.6889~0.6892, 게이트 미달, 입력 사용 증거 없음, geometry cosine 0.99917·pose 0.99985.
- 공통: geometry 진단 통과 조합, centering 순서(내용 토큰 LayerNorm→centering→xy), 임베딩 전/후 cosine 분리, 본학습 전 진단 게이트(cosine ≤0.95 등, ≥0.99이면 본학습 금지·수정 후 재측정), pose branch, 관측 고정·구멍/경계만 생성, 층 주입 ON/OFF, remove/far-shuffle 판정, 게이트 ΔSSIM≥+0.01·edge≥80%·표시50 하락 없음.
- 기존 항목 중단·순서 변경 없음. 실험 시작은 큐 순서 도달 시.
