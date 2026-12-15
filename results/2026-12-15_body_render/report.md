# surface rig 기본값 전환 + BEV 차체 렌더링 (2026-12-15)

Lee 승인으로 surface rig를 기본값으로 전환하고, BEV 합성 결과에 ego
차체(Model3)를 그려 넣는 단계를 실제 수집 프레임으로 검증했다.

## 1. surface rig 기본값 전환

- `collect.py --rig` 기본값: `current` → **`surface`**
  (front (2.40,0,0.75), rear (-2.40,0,0.85), left/right 기존 유지).
  기존 rig는 `--rig current` 옵션으로 보존.
- `bev.py --rig-section` 기본값: `cameras` → **`cameras_surface`**.
  기존 rig는 `--rig-section cameras` 옵션으로 보존.
  `load_rig()` 기본 섹션도 cameras_surface.
- rig.yaml에 기본값 전환 사실 기록.
- 테스트: bev 단위 **34/34**(기본 surface/기존 옵션/좌표 일치/차체
  렌더링 검사 포함), collect mock **10/10**(meta rig=surface,
  front 위치 (12.4,20,1.25) 확인).

## 2. CARLA Model3 모델 활용 가능 여부

- ego 차량 자체는 CARLA `vehicle.tesla.model3` 블루프린트로 스폰해
  쓰는 중이고, GT 카메라 화면에도 실제 모델이 보인다.
- 다만 **차량 메시(3D 모델 파일) 자체를 Python API로 내보내는 기능은
  없다.** API가 주는 것은 `bounding_box`(location/extent)와 블루프린트
  속성뿐이다 (CARLA 공식 문서 bounding box 튜토리얼 확인).
  패키지 안 UE 에셋(.uasset)을 추출하는 것은 별도 도구·라이선스
  검토가 필요해 이번 단계에서는 하지 않았다.
- 따라서 BEV 차체는 **실측 치수 기반 탑다운 렌더링**으로 그린다:
  bbox extent x=2.347 실측(2026-12-15 rig_surface 수집 시),
  폭 1.85m. `bev.py`의 `EGO_BODY`/`draw_ego_body()`.
- 대안(미구현): CARLA 안에서 ego 위에 탑다운 카메라를 달아 실제
  모델 실루엣/텍스처를 캡처해 BEV에 합성하는 방식. 메시 추출 없이
  실제 모델 모습을 쓸 수 있다.

## 3. 차체 렌더링 검증 (실제 수집 프레임)

입력: `results/2026-12-15_rig_surface/frames/jpg-surface/`
(surface rig 실제 수집 4어안, JPEG). 서버 CARLA는 새로 실행하지 않았다.

- `bev_body.png`: 반경 15m BEV + 차체 렌더링
- `bev_body_near.png`: 반경 6m, 0.02m/px 근거리 BEV + 차체 렌더링
- `bev_body_compare.jpg`: 기존 footprint 회색 마스크 vs 차체 렌더링 비교

차체(흰색 바디, 유리 캐빈, 바퀴, 헤드/테일라이트, 미러)가 footprint
영역을 덮고, 주변 노면·차선 합성은 그대로 유지된다. 차체 자체는
알려진 모델이라 렌더링으로 대체하는 것이고(테슬라 산타 교체와 같은
원리), 차 밑/바로 옆 지면 추정은 시간 누적(2단계)과 생성 모델
(최종 목표)에서 다룬다.

부수 수정:
- `bev.py --frame-dir`가 png 외 jpg/jpeg 프레임도 읽는다.
- `--extent/--res/--no-body-render` 옵션 추가.
- 마커 검출이 차체 렌더링 색(테일라이트)에 오염되지 않도록
  footprint 영역을 검출에서 제외.

## 미검증

- 실제 Model3 메시 실루엣과의 형상 일치 (치수 기반 근사 그림이다.
  캐빈/바퀴 위치는 탑다운 관례값)
- 탑다운 캡처 방식의 실제 모델 텍스처 합성 (대안으로만 기록)
- 주행 중 프레임에서의 차체 렌더링 정합 (정지 프레임 1장으로 검증)
- 실물 어안 사양 반영, pitch 최적화 (기존 항목 유지)
- 다음 단계 후보: 시간 누적(2단계)
