# batch_base336 기본 확정 (2026-12-20, Lee 결정)

## 결정

DA3(Depth Anything 3, 카메라 영상에서 거리(깊이)를 추정하는
모델) 수집 기본 경로를 **batch_base336으로 확정**한다.
DA3-BASE 모델, process_res 336(DA3 내부 처리 해상도 상한),
어안 4대 x 가상 핀홀 3뷰 = 12뷰를 B 차원(서로 영향 없는
독립 샘플 묶음) 배치로 한 번에 추론한다.

근거 (DA3 수집 실시간화 실험, 같은 7쌍 short 0.4초 누적 +
soft r2 + harmonic_fast 구멍 채움): batch_base336은 뷰별
추론 base336과 SSIM(정답 화면과의 전체 유사도 0~1, 높을수록
좋음) 0.5040 동일, 커버리지(관측으로 채워진 화면 비율)
0.9843 동일, 고유 프레임당 수집 1.337초 -> 1.044초,
추론 42.2ms/뷰 -> 10.3ms/뷰였다. 깊이 상대 차이 최대
0.26%로 사실상 동일했다.

주의: inference()에 리스트로 넣는 N 차원(같은 장면 다중 뷰)
입력은 깊이가 섞여 이전에 기각됐다. 이번 기본값은 각 뷰를
독립 샘플로 전처리해 B 차원으로 쌓는 방식만 쓴다.
DA3-SMALL 배치는 SSIM -0.0064 대가라 기본값이 아니다.

## 코드 반영

- `geo_nosem.DEFAULT_DA3_COLLECTION = "batch_base336"`,
  `DEFAULT_DA3_BATCH = True`가 기본값의 단일 출처다.
  `Da3DepthMode(..., batch=DEFAULT_DA3_BATCH)`가 기본이라
  기존 호출부(geo_video 등)는 수정 없이 배치 경로를 탄다.
- `preload_frame`이 카메라 4대 디코딩 후 12뷰를 한 번에
  B 차원 배치 추론하고, 카메라·뷰 순서대로 보관한다.
  preload 없이 직접 호출되면 그 카메라 3뷰만 배치 추론한다.
  사용한 배치 예측은 fused_depth 후 버려 메모리 누적을 막는다.
- `batch=False`를 명시하면 기존 뷰별 추론을 비교용으로 쓸
  수 있다. `geo_da3_rt.py`의 비배치 변형은 batch=False를
  명시해 실험 당시 기준선을 재현하고, BatchDa3는 기본 경로
  별칭으로 남겼다.
- `geo_video.py` summary에 `da3_collection`/`da3_batch`/
  `da3_batch_default`를 기록한다.

## 검증

- 로컬 단위 테스트 test_geo_nosem 11/11(기본값 검사 추가),
  test_geo_video 4/4 통과.
- 메인 서버 동기화: 변경 4개 파일 md5 일치, 서버
  test_geo_nosem 11/11 통과.
- 메인 서버 실제 실행(기본값 그대로 DA3-BASE 로드,
  town15_clear frame 260, short 누적 5장): batch=True,
  process_res=336 확인, 추론 60뷰(5장 x 12뷰) 중앙값
  10.3ms/뷰로 실험 수치 재현, 단일 쌍 SSIM 0.5476,
  커버리지 0.9898, 배치 예측 잔여 0.
- 종료 후 GPU 0%/295MiB, CARLA 미실행, 디스크 여유 51G,
  삭제 없음. 추출 에셋·이미지·영상은 GitHub에 올리지 않는다.

## 아직 증명 안 된 것

- 아직 실시간은 아니다. 남은 병목은 전처리(프레임당 약
  78ms)·전개·정렬·합성·점구름 구성·렌더다.
- 배치 경로의 야간 톤 매핑 적용은 코드에 반영돼 있으나
  야간 데이터로 재검증하지 않았다.

## 다음 후보

1. 전처리 GPU화 + 구성·렌더 프로파일 재측정 (추천)
2. 아틀라스 표현 정밀도(텍셀 해상도·alpha, 높이 층 대표값)
3. 다른 맵/날씨 전이 검증
