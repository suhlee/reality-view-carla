# 메인 큐 15·16번 등록 결과

- 등록 시각: 2026-12-29 17:36 KST
- 순서: 13번 예측 시맨틱 완료 → 14번 ViewNeXt 게이트 종료 →
  15번 D안 재점검 → 16번 시맨틱 GT 주는 실험
- 15·16번 모두 진단 전용. 채택·기본값 교체·본선 승격 금지.
- 삭제 없음.

## 실측 상태

- 13번: done. 대표15 0.4881, 조건 이득 +0.0191, 표시50 0.4117.
- 14번: failed / `blocked_pending_checks`.
  라이선스, 어안·깊이 입력 자리, 외부 코드 승인 확인이 남아 있다.
- 15번 D안 재점검: done.
  - D안 대표15 cond0 0.4144, cond0.6 0.4143
  - 조건 이득 -0.0001로 사실상 0
  - 기존 D안 라벨은 현재 cam1920 쌍과 정렬되지 않음
  - 메인 산출물: `~/carla-work/d-recheck-20261229/summary.json`,
    `~/carla-work/d-recheck-20261229/report.md`
- 16번 시맨틱 GT 주는 실험: 큐에 등록됐고 정렬 게이트에서
  `blocked_pending_aligned_semantic_collection`으로 정지.
  - 설계: cam1920 68채널 + 시맨틱 GT 8그룹 = 76채널,
    13번 예측 시맨틱의 GT 대응 진단 실험
  - 현재 cam1920 530쌍과 정렬된 시맨틱 GT 수집이 없어 학습을
    시작하지 않았다. 기존 D안 라벨을 붙이면 장면이 어긋난다.
  - 재개 조건: `/mnt/data/c-gtsem1920-data`에 같은 run/frame의
    시맨틱 4대와 meta가 있고 자차 위치 차이 최대 0.1m,
    yaw 차이 최대 0.1도일 것. 그 뒤 감시자를 다시 실행하면
    15번은 건너뛰고 16번부터 이어진다.

## 메인 파일

- `~/carla-work/c_queue_ext15_16.py`
- `~/carla-work/d_recheck_pipeline.py`
- `~/carla-work/c_gtsem_prep.py`
- `~/carla-work/c_gtsem_pipeline.py`
- 상태: `~/carla-work/c-reinforce-queue-status.json`
- 백업: `~/carla-work/c-reinforce-queue-status.json.bak-20261229-1732-d-semanticgt-queue`
- 로그: `~/carla-work/c-queue-ext15-16.log`

## 동기화 갱신 (2026-12-29 17:45 KST, Lee 요청)

- 13번 예측 시맨틱: 대표15 0.4881(기준선 0.4898, -0.0017), 조건 이득
  +0.0191, 표시50 0.4117. 게이트 미달·채택 없음. 깊이 Space 로그 #133,
  영상 media #372.
- 14번 ViewNeXt: 위 `blocked_pending_checks`는 이후 판정으로 대체됐다.
  본체 MiniMax-H3 라이선스 한국 제외·어안/깊이 입력 자리 없음·74GiB로
  실행 불가 종료. Space 로그 #132, 커밋
  6a8488eef37af2a18069fdb23a16bb4f3c1acf63.
- 15번 D안 재점검: 대표15 0.4143, 조건 이득 -0.0001. Space 로그 #134,
  영상 media #373. 진단 전용.
- 16번 시맨틱 GT 진단: 정렬 수집 Lee 승인(17:42 KST) 후 진행 중.
  진단 전용, 채택·본선 승격 금지.
