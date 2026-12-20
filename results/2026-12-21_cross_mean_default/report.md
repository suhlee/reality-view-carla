# cross_mean 기본 확정 (2026-12-21, Lee 결정)

## 용어

- **cross_mean(교차 평균)**: 어안 카메라마다 자기 깊이와
  인접 2대 카메라 깊이 점을 이 카메라로 옮겨(워핑) 같은
  픽셀에서 log 평균을 내는 겹침 영역 깊이 보정이다.
  독립적인 깊이 추정치 3개가 합쳐져 노이즈가 준다.
- **SSIM**: 정답 화면(GT)과의 전체 유사도 0~1, 높을수록
  좋다. **커버리지**: 관측으로 채워진 화면 비율이다.
  **엣지 F1**: 윤곽선 일치도, 높을수록 좋다.

## 한 일

- `geo_nosem.DEFAULT_DEPTH_CORRECTION="cross_mean"`이 단일
  출처다. `Da3DepthMode(depth_correction=...)` 기본값이라
  기본 수집 경로(frame_points_mode → collect_variant →
  PointCache/geo_video)가 깊이 합성 직후, 점구름을 만들기
  전에 카메라 4대 깊이를 한꺼번에 보정한다. 누적 과거
  프레임에도 같은 보정이 적용된다.
- 교차 깊이 함수(warp_neighbor_depth, log 평균/중앙값,
  cross_correct_depths)를 실험 스크립트에서 geo_nosem으로
  옮겨 기본 경로와 로그 96 실험이 같은 코드를 쓴다.
  geo_stereo_overlap은 그 함수를 가져다 쓴다.
- `depth_correction="none"` 명시 시 보정 없는 기존 경로,
  `"cross_median"` 명시 시 중앙값 변형을 비교용으로 쓴다.
  geo_video에는 `--depth-correction` 옵션과 summary 기록을
  추가했다. CUDA가 없으면 원본 깊이로 폴백하고
  `depth_correction_status()`에 사유를 기록한다.

## 근거

- 로그 96 겹침 영역 스테레오 실험 같은 7쌍: base
  SSIM 0.5403·영상 0.5790·커버리지 0.9908,
  cross_mean SSIM 0.5454·영상 0.5871(최고)·엣지 F1
  0.1501·커버리지 0.9903, 보정 약 40~50ms/프레임.
- cross_median은 SSIM 0.5485로 더 높지만 커버리지가
  0.9823으로 떨어져 Lee가 균형 쪽인 cross_mean을 골랐다.

## 검증

- 로컬·서버 test_geo_nosem 20개 함수, test_geo_stereo_overlap
  5/5 통과, 서버 md5 일치.
- 서버 실제 기본 경로 town15_clear frame260: cross_mean
  SSIM 0.5941·커버리지 0.9931로 로그 96 같은 쌍 수치를
  정확히 재현했다. 보정 중앙값 31.1ms/프레임(카메라 4대
  합계, 누적 5프레임), 보정 픽셀 비율 0.3241, 렌더
  17.2ms, 추론 121.3ms/프레임, 피크 VRAM 1841MiB.
- `depth_correction="none"`이면 SSIM 0.5846·커버리지
  0.9935로 기존 base 수치를 정확히 재현한다.
- 서버 CARLA 미실행, 종료 후 GPU 0%/295MiB, 디스크
  여유 51G, 삭제 없음.

## 아직 증명 못 하는 것

- 고속·급회전·야간·비 구간 전이는 미검증이다. 보정
  약 31~50ms/프레임이 키프레임 시간에 더해져 아직
  실시간은 아니다.
- 추출 ego 에셋·이미지·영상은 GitHub에 올리지 않는다.

## 다음 후보

1. 다른 맵·날씨·야간 전이 검증
2. 어안 전용 깊이 모델 학습 검토
3. 어안 본선을 끝낸 뒤 어안+라이다/핀홀 대안 재논의
