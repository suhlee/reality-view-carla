# both+구성 GPU 기본 확정 (2026-12-20, Lee 결정)

## 결정

어안 본선을 최대한 끝까지 진행한다는 Lee 지시에 따라,
렌더·구성 기본 경로를 **both+구성 GPU로 확정**한다.

용어를 풀면 다음과 같다.

- **both**: 스플랫(점구름의 각 점을 화면 픽셀에 가우시안
  가중으로 번지게 찍는 렌더 단계)을 GPU 투영+오프셋 순회
  누적으로 수행하고, ego(자기 차량) 고정 래스터 합성도
  GPU float32로 수행하는 렌더다.
- **구성 GPU**: 프레임별 점구름을 GPU 텐서 캐시에 두고,
  과거 프레임 점을 현재 자세로 옮기는 자세 변환, ego 상자
  제외, 움직인 물체의 과거 점을 지우는 동적 제외까지 GPU에서
  수행해 렌더에 바로 넘기는 구성이다.
- **SSIM**: 정답 화면(GT)과의 전체 유사도 0~1, 높을수록 좋다.
- **커버리지**: 관측으로 채워진 화면 비율이다.
- **키프레임**: 실제로 수집·렌더하는 프레임이다. 표시는
  SLERP(구면 선형 보간) 중간 프레임으로 채운다.

근거는 구성 나머지·렌더 최적화 실험이다. 같은 7쌍에서
base(기존 스플랫+CPU ego 합성)와 both 모두 SSIM 0.5035·
커버리지 0.9859로 품질이 같았고, 렌더는 키프레임당
385.6ms에서 139.4ms로 줄었다. 구성은 영상 25키프레임에서
현행 재구성 406.1ms/키프레임, 점구름 캐시+구성 GPU
cold 28.3ms/warm 5.8ms/키프레임이었고 영상 SSIM은
0.5480으로 동일했다.

## 코드 반영

- `geo_nosem.DEFAULT_RENDER_MODE = "both"`와
  `DEFAULT_CONSTRUCTION_MODE = "gpu_cache"`가 기본값의
  단일 출처다. `geo_nosem.render()` 기본값이 both라 기존
  호출부는 수정 없이 both 렌더를 탄다.
- 본체(`splat_gpu_offset`, `EgoGpu`, `PointCache`,
  `PointCacheGpu`)를 실험 스크립트 `geo_render_opt.py`에서
  기본 경로 `geo_nosem.py`로 옮겼다. 실험 스크립트는
  별칭으로 재사용한다.
- `geo_video.py`는 기본으로 `PointCacheGpu`를 구간마다
  만들고 `collect_gpu()`로 구성한 GPU 점구름을 both 렌더에
  바로 넘긴다. summary와 구간 기록에 `render_mode`,
  `construction_mode`, `point_cache` 통계를 남긴다.
- 비교용으로 `--render-mode base/ego_gpu/splat_gpu`와
  `--construction-mode cpu`를 명시할 수 있다.
  `render_mode="base"` 등도 같은 선택지를 받는다.
- 추출 ego 에셋이 없으면 ego 합성만 절차적 메시 폴백으로
  내려가고 스플랫 GPU는 유지한다. CUDA가 없으면 기존
  CPU 렌더로 간다. 야간 ego 밝기는 밝기별 EgoGpu 캐시로
  같은 경로를 탄다.

## 점구름 캐시 수명 관리

- `PointCache.prune_to_window()`가 누적 구간 밖 프레임을
  폐기한다. short 기본 오프셋은 0/-2/-4/-6/-8이라 현재
  키프레임 기준 과거 8프레임까지만 남고, 캐시는 최대
  5프레임이다. 다른 run의 프레임도 함께 버린다.
- 폐기할 때 DA3(Depth Anything 3, 깊이 추정 모델)의
  해당 프레임 깊이·RGB 캐시도 `evict_frame()`으로 함께
  비워, 깊이 캐시가 영상 길이에 비례해 자라지 않게 한다.
- GPU 캐시는 GPU 복사본만 남기고 CPU 복사본을 버려
  중복 보관을 없앤다. 구간이 끝나면 `clear()`로 전부
  비운다.
- 실험 스크립트의 warm 캐시 비교 재현을 위해
  `prune_window=False`를 명시할 수 있다. 기본 경로는
  항상 구간 폐기를 수행한다.

## 검증

- 로컬 단위 테스트 test_geo_nosem 16/16, test_geo_video
  4/4 통과. 메인 서버 동기화 후 md5 일치, 서버 테스트
  test_geo_nosem 16/16, test_geo_render_opt 3/3,
  test_geo_video 4/4 통과.
- 메인 서버 실제 기본 경로 실행(town15 맑음 표시
  50프레임, 키프레임 26장, slerp2+ema05 표시):
  render_mode=both, construction_mode=gpu_cache 확인,
  SSIM 평균 0.542, 구간 52.5초, 키프레임 소요 중앙값
  0.83초, 피크 VRAM 1762MiB였다.
- 같은 구간을 `--render-mode base --construction-mode cpu`로
  대조 실행하면 SSIM 평균 0.542로 동일했고, 구간 70.2초,
  키프레임 소요 중앙값 1.55초, 피크 VRAM 2017MiB였다.
  기본 경로가 품질 동일에 구간 약 17.7초, 키프레임
  중앙값 약 0.72초 빠르다.
- 점구름 캐시 통계: 최대 5프레임, miss 54, 구간 밖
  폐기 49, 종료 전 5프레임 17,139,795바이트(약 16.3MiB),
  구간 종료 시 5프레임 전부 폐기해 0프레임이 됐다.
- 대표 이미지 representative_gt_vs_result.png(GT|결과
  2분할)와 영상 town15_clear_gt_vs_both_default.mp4
  (GT|결과 2분할)를 기본 경로 실행에서 가져왔다.
- 종료 후 GPU 4%/295MiB, CARLA 미실행, 디스크 여유
  51G, 삭제 없음. 추출 에셋·이미지·영상은 GitHub에
  올리지 않는다.

## 아직 증명 안 된 것

- 아직 실시간은 아니다. 키프레임 소요 중앙값 0.83초에는
  새 프레임 DA3 수집이 포함되며, 남은 병목은 DA3 수집과
  스플랫 128ms다.
- 야간 톤 매핑·ego 야간 밝기 0.5배에서 both 렌더를
  별도 측정하지 않았다. 밝기 인자는 EgoGpu 캐시 키에
  포함돼 같은 경로를 타지만 수치 검증은 없다.
- 절차적 ego 폴백은 CPU 합성 그대로다. 추출 에셋이 있는
  현재 기본 환경에서는 EgoGpu를 쓴다.
- 절대 시간은 서버 부하에 따라 달라질 수 있어, 비교는
  이번 실행 안의 기본/대조 차이로 읽어야 한다.

## 다음 후보

1. 스플랫 추가 최적화(점 사전 집계·반경 상한) 또는
   DA3 수집 추가 최적화
2. 아틀라스 표현 정밀도 실험
3. 다른 맵·날씨 전이 검증
