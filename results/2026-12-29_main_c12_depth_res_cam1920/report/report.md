# 메인 C안 12번 깊이 해상도 검증 카메라1920 조건 재검증 — 큐 등록 보고

- 결정: Lee 2026-12-29 20:00 KST. 등록 완료 2026-12-29 20:03 KST 실측.
- 등록 항목: **17번 "12번 깊이 해상도 검증 카메라1920 조건 재검증
  (640 vs 960 vs 1920)"**, 16번 뒤 마지막. 상태 `pending`,
  대기 사유 `waiting_16_blocked_pending_aligned_semantic_collection`.
- 감시자: 메인 `c_queue_ext17.py` PID 1907629 실행 중
  (로그 `~/carla-work/c-queue-ext17.log`, 락 `c-queue-ext17.lock`).
  두 번째 실행은 락으로 즉시 종료, 17번 항목 1개만 존재(멱등 확인).
- 상태 파일 백업:
  `c-reinforce-queue-status.json.bak-20261229-2000-c12-depthres-rerun-queue`.
  16번 항목 해시 등록 전후 동일
  (sha256 e5dbc5ff232acd68c0bd5a24b9056be440f36a62130d9fd242a0bd95f467df82),
  상위 상태 `stopped_on_blocker`/current 16 유지.
- 16번 실측: 큐 상태는 blocked이나 정렬 수집이 실제로 진행 중
  (CARLA + `c_gtsem_collect.py` town10_sunset_post20_a1 등,
  GPU 6518/8192MiB). 감시자는 16번 done + 수집/CARLA 프로세스 없음 +
  GPU 1500MiB 미만일 때만 17번을 시작한다. 16번 failed면 17번 held.
  주의: 16번 수집 완료 뒤 파이프라인 자동 연결은 미확인이라, 큐 16번이
  done으로 갱신되지 않으면 17번은 계속 대기한다(안전측).

## 설계 요지

카메라1920·DINO 756x560 고정, 깊이만 640/960/1920 단일 변수,
640 팔은 cam1920 기준선 재사용(0.4898/+0.0260/엣지0.2914/표시50 0.4194,
68채널, 303쌍/2424스텝/seed0), 교차 640학습+1920조건 /
1920학습+640조건, 대표15·표시50·배경움직임·엣지·PSNR,
게이트 ΔSSIM>=+0.01·엣지유지80%·표시50 하락 없음.
기존 12번(RGB1280 조건, 0.4893/0.4929/0.4909) 산출물은 삭제·덮어쓰기
없이 rerun 이름으로 분리. 상세: design/design.md.

## 파일

메인 `~/carla-work/`:
- `c_queue_ext17.py` (감시자)
- `c_depthres_cam1920_rerun_pipeline.py` (파이프라인, 문법 검사 통과,
  워크스페이스 사본과 sha256 일치)
- `c_depthres_cam1920_rerun_prep.py` (기존 prep 사본, 삭제 코드 제거)
- `c-depthres-cam1920-rerun-design.md`
- 완료 시 산출: `c-depthres-cam1920-rerun-status.json`,
  `c-depthres-cam1920-rerun-summary.json`,
  `c-depthres-cam1920-rerun-cond-diff.json`,
  `c-depthres-cam1920-rerun-media/`(사진·영상),
  `c-depthres-cam1920-rerun-opinion.md`(의견 초안)

## 완료 후 산출 연결

- 자동(파이프라인): 사진 GT|기준선|최선팔 + 보조 GT|640|960|1920,
  영상 GT|최선팔 H.264 1024x288 yuv420p 10fps faststart(ffprobe 검증),
  의견 초안 md, 요약 JSON 체크리스트.
- 수동 후속(요약·큐 항목에 pending_manual로 기록): 의견 보고,
  깊이 Space '리얼리티뷰 깊이센서 재실험' 로그,
  GitHub main-depth-camera 커밋(해시 보고).
