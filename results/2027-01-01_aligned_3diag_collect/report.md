# 서브1 3종 정렬 수집 → 서브2 복사 (Lee 지시 2027-01-01 13:47 KST)

## 상태
- 큐 대기 중. 서브1 stage d shuffle 팔(PID 3303886, 13:49 기준 step 1000/1500, 경과 1시간 54분)과 그 뒤 EVAL_ONLY 체인이 끝나야 수집 시작. 실행 중인 팔은 중단하지 않음.
- 수집 스펙 확정, 스크립트 배치·문법 검사 완료. 수집·정렬 검증·복사는 아직 실행 전.

## 큐 기록 (append + grep 검증)
- 서브1 큐 `/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md` 318행 (총 325행): stage d 체인 뒤, 다음 큐 항목보다 먼저 실행.
- 서브2 큐 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 786행 (총 789행): Q15 보강+Q14 결합(761행 설계)의 3종 전제, 복사 위치와 READY 표식 조건.

## 수집 스펙 (서브2 profile.json + sem_collect.sh 직접 확인)
- 8런 총 저장 1221프레임: town15_clear 80, town10_rain 80, town10_clear 97, town12_clear 97, town12_cloudy 97, town10_disp 110, o2best_town15_s500 330, o2best_town12_s3000 330.
- map/weather/spawn/traffic/seed/frames/stride/skip은 spec.json에 확정. traffic-radius 150, pedestrians 0.
- fisheye10 surface 190도, RGB/GT 1920x1080 face768, 인스턴스 960x540 face768, 깊이 960x540 face384. 인스턴스·시맨틱·깊이는 native 1920 아님으로 라벨.
- 시맨틱: 서브2 캐시에 이미 정렬 존재(front_semantic 1221/1221). 인스턴스 수집 런과 분리해 기존 정렬 방식(tick 구조 동일, ego pose 거리 0 실적)의 tick 구조를 유지.
- 수집기: 서브1 기존 `code/collect_instance_box.py`, --sensor-on-demand --save-indices로 서브2 저장 인덱스만 저장, meta.json에 actor_boxes 기록. 동기 모드 fixed_delta 0.05, traffic seed 고정이라 결정적 재현 전제.

## 준비물 (서브1 배치 완료)
- `/mnt/data/suhlee/aligned-3diag-20270101/spec.json`
- `run_collect_aligned_3diag.sh` (bash -n 통과): stage d 실행 중이면 시작 거부, VRAM 30% 규칙, CARLA 포트 2000 점유 시 중단, free<6144MiB guard는 우리 수집기+CARLA 트리만 중단.
- `validate_alignment.py` (py_compile 통과): 전 프레임 ego 거리/yaw 대조, 기준 거리 max<=0.05m, yaw max<=0.1deg, 누락 0.

## 다음 실행 조건과 순서
1. stage d shuffle + EVAL_ONLY 체인 종료 확인 (step 1000/1500, 같은 속도면 학습 약 53분 + 평가 체인).
2. VRAM 30% 이상 확인 후 run_collect_aligned_3diag.sh 실행.
3. validate_alignment.py로 서브2 캐시와 정렬 검증. 기준 초과 시 복사 금지, 막힘 보고.
4. 메인 경유 복사(서브1에서 sub2 이름 해석 불가 확인) → 서브2 `q15_3diag_aligned/instance_box_data/`, 파일 수·크기·체크섬 매니페스트 검증 후 `READY_3DIAG_ALIGNED` 표식.
5. 표식 이후 Q15 보강+Q14 결합 3종 arm 실행 가능. 표식 전에는 막힘 유지.

## 한계
- 수집·복사 미실행이라 Q15 보강 3종 arm은 아직 실행 불가.
- 인스턴스·시맨틱·깊이 센서 960x540으로 native 1920 아님.
- 정렬은 결정적 재현 전제이며, 실제 ego pose 대조로 검증하기 전에는 확정 아님.
