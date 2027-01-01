# C2안 메인 큐 맨 앞 이동 (Lee 지시 2027-01-01 11:18 KST)

- 메인 큐 파일 `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md` 350행에 이동 항목을 append하고 grep으로 검증했다.
- 실행 중인 B 병렬 재실험(PID 3062044, `b_parallel_experiment.py train --width 768 --layer-inject on --steps 2424`)은 중단하지 않았고, append 후에도 계속 실행 중임을 확인했다.
- B 병렬이 끝나면 대기 큐에서 C2안(C + 미관측 분리 · 정보 많이 입력)이 가장 먼저 실행된다.
- C2 설계·공통 조건은 기존 B2·C2·E3 추가 절 그대로 유지한다: 관측 고정 복사, 구멍+경계 띠만 생성, ego Model3 따로 합성·주변만 생성, geometry dense residual, raw 어안 전용 인코더, 시맨틱 진단 전용 인코더는 진단 arm 전용, 시간·pose 전역 token 별도 branch, 층 주입 ON/OFF 둘 다, branch별 remove·far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 C 대표15 0.5489+0.01·edge retention ≥ 80%·표시50 하락 없음, 생성 768 먼저·측정 실패 시에만 512 fallback 표기.
- C2 이후 순서: F2 adapter → F2 redo → B redo → C three-axis → E three-axis → F2 generation resolution → F2 부품 재실험 → F2 보강 → Z안 → B/C/E 보강 → F3안 → B2안 → E3안. 기존 항목 삭제 없음.
