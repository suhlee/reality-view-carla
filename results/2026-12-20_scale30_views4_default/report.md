# scale30_tol15 + views4_down 기본 확정 (2026-12-20, Lee 결정)

## 용어

- **scale30_tol15**: 스플랫(점구름을 화면 픽셀에 가우시안
  가중으로 번지게 찍는 렌더 단계) 반경 배율 3.0 +
  깊이 허용오차(depth_tol) 1.5m인 균형 렌더 표현이다.
- **views4_down**: 어안 카메라당 가상 핀홀 뷰를
  center/left/right/down 4개로 펼치는 수집 방식이다.
  down은 아래쪽 근거리 지면을 본다.
- **SSIM**: 정답 화면(GT)과의 전체 유사도 0~1, 높을수록
  좋다. **커버리지**: 관측으로 채워진 화면 비율이다.
  **엣지 F1**: 윤곽선 일치도, 높을수록 좋다.

## 한 일

- 로그 93(렌더 표현 개선) 커밋을 먼저 올렸다:
  `fbb68999` (코드·문서·지표 7개, 에셋·이미지·영상 제외,
  호스트명 마스킹 확인, 원격 헤드 검증).
- `geo_nosem.DEFAULT_RENDER_EXPR="scale30_tol15"`,
  `DEFAULT_SPLAT_MODE="scale30_tol15"`,
  반경 배율 3.0, 깊이 허용오차 1.5m가 단일 출처다.
  사전 집계 mean+반경 상한 cap4+Triton 커널
  (없으면 expand_group 폴백)은 그대로다.
  `splat_mode="triton_fused"` 명시 시 기존 반경
  2.0·허용오차 0.75m를 비교용으로 쓴다.
- `DEFAULT_DA3_VIEW_MODE="views4_down"`,
  `DEFAULT_DA3_VIEWS=(center,left,right,down)`이 단일
  출처다. `Da3DepthMode` 기본값이라 어안 4대 합계
  16뷰를 한 묶음으로 추론한다. views 명시 시 기존
  3뷰 등 비교 조건을 쓸 수 있다.
- `geo_video.py` summary에 da3_view_mode/da3_views와
  render_expr/반경 배율/허용오차 기본값을 기록한다.
- 깊이 정확도 실험 스크립트(geo_depth_acc)는 확정 전
  조건 재현을 위해 뷰 미지정 변형에 기존 3뷰와 기존
  렌더(triton_fused)를 명시했다.

## 근거

- views4_down: 같은 7쌍 SSIM 0.5095 -> 0.5119,
  커버리지 0.9855 -> 0.9899, 영상 SSIM 0.5532 ->
  0.5586. 대가는 추론 92.4 -> 121.9ms, 합성
  79.5 -> 110.0ms로 고유 프레임당 약 60ms 증가다.
- scale30_tol15: views4_down 같은 7쌍 SSIM
  0.5119 -> 0.5403, 영상 0.5586 -> 0.5790,
  엣지 F1 0.2075 -> 0.1468, 렌더 16.1 -> 16.3ms로
  사실상 동일하다. SSIM 최대 후보 scale40_tol30
  (0.5526)은 건물·먼 차량 윤곽 뭉개짐이 더 커서
  Lee가 균형 후보를 골랐다.

## 검증

- 로컬 test_geo_nosem 19개, test_geo_video 4개 통과.
  서버 md5 일치, test_geo_render_expr+
  test_geo_depth_acc 4개 OK, test_geo_nosem 19개,
  test_geo_video 4개 통과.
- 서버 실제 기본 경로 town15_clear frame260:
  views=[center,left,right,down], 추론 120.9ms/프레임,
  수집 2.073초(5프레임 누적), scale30_tol15
  SSIM 0.5846·커버리지 0.9935·렌더 중앙값 17.0ms로
  로그 93 같은 쌍 수치를 정확히 재현했다. 기존
  triton_fused 렌더는 SSIM 0.556·커버리지 0.9924·
  17.1ms였다. 피크 VRAM 1841MiB.
- 서버 CARLA 미실행, 종료 후 GPU 0%/295MiB,
  디스크 여유 51G, 삭제 없음.

## 아직 증명 못 하는 것

- 야간·비·고속·급회전 전이는 미검증이다. 엣지 F1
  하락에는 얼룩 가짜 윤곽 제거도 섞여 있어 지표만으로
  품질 하락이라 단정할 수 없다.
- 추출 ego 에셋·이미지·영상은 GitHub에 올리지 않는다.

## 다음 후보

1. 시간 방향 깊이 일관성 실험 (Lee 포함 지시)
2. 겹침 영역 스테레오 활용 실험 (Lee 포함 지시)
3. 다른 맵·날씨·야간 전이 검증
