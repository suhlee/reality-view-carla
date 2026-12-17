# A안 기본 설정 확정 (2026-12-17, Lee 승인 추천 순서 1번)

## plain한 해석 먼저

- 이제 A안 BEV 파이프라인을 돌리면 아무 옵션을 주지 않아도
  **어안4 본선 + DINOv2 ViT-S/14 + 깊이 분포 폭 σ=0.10 + 빈 셀
  1칸(0.25m) 이웃 평균 채움(특징과 SAM 게이트 점수 둘 다) +
  SAM 게이팅 임계값 0.05**가 기본으로 적용된다. 설정은
  `dinov2_lss.A_PATH_DEFAULTS` 한곳에 있고, 실험 스크립트들은
  숫자를 각자 다시 적지 않고 이 값을 참조한다.
- busy13 frame 30/70/110 세 프레임으로 재현 확인: BEV 커버리지
  채움 없음 51.0% → 기본값 92.9%, 전체 분모(라벨 차량 칸 전부)
  게이팅 후 차량 IoU 0.306 → 0.408, 재현율 0.504 → 0.831,
  precision 0.437 → 0.445. 9프레임 실험(51.4%→92.7%,
  IoU 0.310→0.414)과 같은 방향·비슷한 크기다.
- 아직 증명 못 하는 것: 채움은 이웃 복사라 새 관측이 아니고,
  1칸보다 넓은 빈 영역은 여전히 빈다. 다른 맵·날씨 일반화와
  실물 어안 사양은 기존과 같이 미검증이다.

## 바꾼 것

- `dinov2_lss.py`: `A_PATH_DEFAULTS`와 개별 상수
  (DEFAULT_ENCODER/DEFAULT_DEPTH_MODE/DEFAULT_FILL_EMPTY_CELLS/
  FILL_RADIUS_CELLS/DEFAULT_SAM_GATE_THRESHOLD/DEFAULT_CAMERA_RIG)
  추가. `fill_empty`를 실험 스크립트에서 이곳으로 이동(기존
  import 경로 재수출 유지). `build_bev_modes`는 기본으로 본선
  모드 da3_gauss와 RGB 대조군에 채움을 적용하고, 깊이 소스
  비교용 대조 모드는 채우지 않는다. `build_gate_score_map` 신규
  (기본 채움 켜짐). rgb/gt 깊이가 없는 기록에서도 본선 모드가
  동작하게 했다(검증 중 발견한 결합 문제 수정).
- `bev_depth_empty.py`: 기본 후보 `DEFAULT_CANDIDATE =
  "sigma010_fill"` 명시, 임계값·σ를 기본 설정 참조로 교체.
- `sam2_busy13.py`/`a_bev_render.py`/`vitb_bev.py`/
  `pinhole_bev.py`: SAM 임계값을 기본 설정 참조로 통일하고,
  게이트 점수 맵에 기본 채움 적용.
- 수집 기본값 확인: `collect.py` 기본 fisheye10(어안4 190°
  1280×720 풀프레임)+surface rig+async 저장으로 이미 본선과
  일치. 인코더 기본값 ViT-S 확인.
- CARLA 0.9.16 설치본 삭제(2026-12-17 Lee 승인, 약 19GB,
  디스크 여유 57G→76G)를 README/notes/rig.yaml/collect.py에
  반영. `--camera-mode legacy0916` 코드는 남지만 설치본은 없다.

## 검증

- 단위 테스트: `tests/test_a_path_defaults.py` 12/12 (기본값,
  전 모듈 임계값 일치, 채움 기본 켜짐, 합성 기록 커버 증가),
  기존 `test_bev_depth_empty.py` 9/9, `test_dinov2_lss.py`
  17/17, `test_sam2_busy13.py` 4/4 유지.
- 서버 재현: busy13 기존 데이터 frame 30/70/110, CARLA 미실행,
  107.1초, VRAM 피크 3,805MiB, 종료 후 GPU 492MiB 복귀.
  서버 CPU load 약 22–25 고부하라 시간은 상한이다.
  수치: `metrics.json`.

## 다음 순서

2번 시간 누적 결합(어안4 BEV에 시간 누적 붙이기), 그다음
3번 B안 내용 정합.
