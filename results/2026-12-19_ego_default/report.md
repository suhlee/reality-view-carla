# 추출 Model3 v2 로컬 기본 ego 전환 (2026-12-19)

Lee 결정: 추출 Model3 v2를 로컬 기본 ego로 사용.

## 무엇이 바뀌었나
- 추출 렌더러를 실험 스크립트(results/2026-12-19_model3_texture/render_extracted2.py)에서
  정식 모듈 `geo_ego_extracted.py`로 승격 (코드만, 에셋 없음).
- `geo_ego.draw_ego_default(img, zbuf)`가 기본 진입점:
  - auto(기본): 추출 Model3 v2 시도 → 에셋/CUDA 없으면 절차적 메시(그림자 없음) 폴백
  - `EGO_RENDERER=extracted|procedural|box` 또는 인자로 강제 가능 (명시 시 실패는 예외)
  - `ego_renderer_status()`로 선택/실제 사용 렌더러 확인 가능
- 최신 파이프라인 `geo_nosem.render()`가 기본 렌더러를 사용하도록 전환.
  과거 실험 스크립트(geo_reproject/geo_da3/geo_splat 등)의 박스 ego는
  재현성 때문에 그대로 두고, 명시 선택으로만 남김.
- 절차적 메시는 폴백으로 유지 (삭제 안 함).

## 라이선스 경계
- Tesla 형상이라 상용 클린 본선과 충돌 — 로컬 개인 연구용으로만 사용.
- 추출 에셋(GLB/텍스처/재질)과 렌더 이미지는 GitHub에 올리지 않음.
  GitHub에는 코드·문서만 커밋.
- 에셋 위치: 메인 서버 로컬 `~/carla-work/model3-extract`
  (환경변수 `MODEL3_EXTRACT_DIR`로 변경 가능).

## 검증
- 단위 테스트: 기존 test_geo_ego 4/4 + 신규 test_geo_ego_default 5/5
  (폴백/명시 선택/상태 보고/잘못된 이름 예외/에셋 없음 판정).
  로컬(에셋 없음)에서는 auto가 procedural로 폴백함을 확인.
- 서버 실제 렌더 1장: town15_clear frame_000010, 무시맨틱 geo_both +
  DA3 추정 깊이 + soft r2 배경에 기본 렌더러 적용.
  - status: will_use=extracted, last_used=extracted (폴백 아님)
  - 전체 SSIM 0.5441, ego 크롭 SSIM 0.6527, edge F1 0.2812, 커버리지 0.985
  - 참고: 같은 7쌍 평균 크롭 SSIM은 추출 v2 0.6207 / 절차적 0.5116 / 박스 0.4802
  - 이미지: verify_sheet.jpg (위 GT, 아래 기본 렌더, 로컬만 보관)
  - 서버 md5 로컬과 일치, 종료 후 GPU 295MiB 복귀, CARLA 미실행, 디스크 여유 13G

## 주의
- geo_nosem.render() 재실행 수치는 이제 추출 ego 기준이라
  2026-12-19 시맨틱 제거 실험 수치(박스 ego)와 직접 비교하면 안 됨.
- 미검증: 측면/전면 시점, 야간, 다른 색상, pose 오차 (기존과 동일).
