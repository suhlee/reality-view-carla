# G안 30초 영상 세트 재제작 — 전부 ClearNoon, 서로 다른 6구역 (2026-12-30 Lee 지시 02:59 KST)

## 결론

- 영상 6개 완성. 전부 **ClearNoon(맑음)**, GT|G안(feat_view) 2분할,
  H.264 1024×288 yuv420p 10fps 300프레임 30.0초 faststart.
- **서로 다른 맵 6개는 물리적으로 불가**했다. 서브1 CARLA 1.0
  `get_available_maps()` 실측 = `Town10HD_Opt / Town12 / Town15 / EmptyMap`
  뿐이라 Town01~05가 없다. 대신 맵당 서로 멀리 떨어진 구역 2곳씩,
  spawn 좌표 실측 후 골라 **전혀 다른 6구역/시나리오**로 구성했다.
  같은 spawn 반복 없음, 비/흐림 없음.
- 조건: 어안4 RGB1920×1080 + 깊이1920×1080, 깊이만, 시맨틱 GT 금지,
  CARLA Model3 에고, GT 후방8m·상방5m, feat_view_s1 피드포워드(재학습 없음),
  과거4프레임 병합 cap300k, scale0.8. 수집 stride3·skip10, 런당 330장 저장,
  10번째 저장 프레임부터 300프레임 사용.

## 영상 6개

| # | 파일 | 맵 | spawn(좌표) | 날씨 | 교통/시드 | 크기 | 첫-마지막 MAE |
|---|---|---|---|---|---|---:|---:|
| 1 | 01_clear6_town15_s0_gt_feat_view_30s.mp4 | Town15 | 0 (-721,232) | ClearNoon | 15/42 | 8,275,114 | 29.70 |
| 2 | 02_clear6_town15_s500_gt_feat_view_30s.mp4 | Town15 | 500 (464,568) | ClearNoon | 15/43 | 7,902,577 | 42.85 |
| 3 | 03_clear6_town12_s100_gt_feat_view_30s.mp4 | Town12 | 100 (-820,3203) | ClearNoon | 15/44 | 7,978,688 | 34.64 |
| 4 | 04_clear6_town12_s3000_gt_feat_view_30s.mp4 | Town12 | 3000 (1056,3103) | ClearNoon | 15/48 | 7,615,041 | 13.87 |
| 5 | 05_clear6_town10_s14_gt_feat_view_30s.mp4 | Town10HD_Opt | 14 (-113,-26) | ClearNoon | 12/46 | 6,182,847 | 26.90 |
| 6 | 06_clear6_town10_s44_gt_feat_view_30s.mp4 | Town10HD_Opt | 44 (110,90) | ClearNoon | 12/47 | 6,482,459 | 34.11 |

- 구역 간 거리: Town15 두 구역 약 1.23km, Town12 두 구역 약 1.88km,
  Town10 두 구역 약 251m(Town10 자체가 작은 맵, spawn 155개 중
  최원거리 쌍 251m에 근접).
- 규격 검증(워크스페이스 ffprobe): 6개 전부 h264 1024×288 yuv420p
  10/1fps duration 30.000000 nb_frames 300.
- 움직임 검증: 첫-중간/중간-마지막 MAE도 전부 두 자릿수
  (summary.json). SHA-256 서브1 원본과 일치(청크 전송 시 대조).

## 실행 기록

- 수집 03:06–03:41 KST 순차 6런(런마다 CARLA 재시작, 수집·렌더 병렬 없음),
  렌더 03:49–05:31(캐시 8워커 + 행 렌더 3+3 병렬).
  캐시가 느려(워커당 약 8–12초/프레임) 4워커에서 8워커로 재시작했다
  (기존 캐시 skip 재사용, 우리 프로세스만 종료).
- 04번 1차(Town12 spawn1000)는 교차로에서 에고가 멈춰 후반 정지
  (첫-마지막 MAE 6.74, 중간-마지막 2.1, 1.2MB)라 폐기하고
  spawn3000으로 재수집·재렌더했다(05:34–06:00, MAE 13.87).
  폐기본은 logs/rejected_04_town12_s1000_stuck.mp4, 서브1 원본도 유지.
- 서브1 규칙: 시작 VRAM 8,584/97,887MiB(8.8% ≤50%), 각 수집/렌더 시작 전
  VRAM 50% 이하 + RAM 가용 20GB 이상 + CARLA 잔류 없음 확인 후 시작,
  여유 6GB 미만 감시자(watcher) 상시. data_weather_prop 학습, G2 일시정지,
  T안 stage2 등 다른 작업 무간섭, 삭제 없음.
- 서브1에 ffprobe가 없어 렌더 스크립트 요약 단계는 실패(rc=1)했고
  영상 자체는 정상 생성됐다. 검증은 워크스페이스에서 수행(기존 선례 동일).

## 경로

- 워크스페이스: media/ 영상 6개, summary.json, code/(run_clear6.sh,
  run_clear6_fix4.sh, make_feat_view_clear6_videos.py, pull_videos.py),
  logs/(sub1_run_excerpt.txt, 폐기본).
- 서브1 원본 영상: /mnt/data/suhlee/g-plan-20261227/out_g_headfeat_data/clear6_videos_feat_view/
- 서브1 수집 데이터: /mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920/clear6_*
  (town15_s0, town15_s500, town12_s100, town12_s1000[폐기], town12_s3000,
  town10_s14, town10_s44)
- Space 로그/GitHub 커밋은 지시대로 하지 않음(부모 처리).
