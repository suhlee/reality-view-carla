# gpu_area 기본 확정 (2026-12-20, Lee 결정)

## 결정

DA3(Depth Anything 3, 카메라 영상에서 거리(깊이)를 추정하는
모델) 수집 전처리 기본 경로를 **gpu_area로 확정**한다.
전처리란 가상 핀홀 뷰 640x480을 336x252로 축소하고
ImageNet 평균·표준편차로 정규화하는 단계다. 어안 4대 x
가상 핀홀 3뷰 = 12뷰를 한 텐서로 GPU에 올려 area 축소 +
정규화를 한 번에 한다.

근거 (전처리 GPU화 실험, 같은 7쌍 short 0.4초 누적 +
soft r2 + harmonic_fast 구멍 채움): cpu_batch(뷰별 CPU
전처리) SSIM(정답 화면과의 전체 유사도 0~1, 높을수록 좋음)
0.5040·커버리지(관측으로 채워진 화면 비율) 0.9843·
고유 프레임당 0.920초·전처리 76.6ms/프레임,
gpu_area SSIM 0.5034(-0.0006)·커버리지 0.9859·0.843초·
전처리 3.9ms/프레임이었다. 프레임당 약 73ms 절감 대가로
품질 -0.0006이다.

주의: CPU 전처리와 깊이가 완전 동일하진 않다. 같은
프레임에서 깊이 평균 상대 차이 1.70%(p99 6.07%)로,
cv2 INTER_AREA와 torch area 축소의 경계 가중이 달라서다.
gpu_bilinear는 SSIM 0.5031로 gpu_area보다 낮아 기본값이
아니다.

## 코드 반영

- `geo_nosem.DEFAULT_DA3_PREPROCESS = "gpu_area"`가
  기본값의 단일 출처다. `Da3DepthMode(...,
  preprocess=DEFAULT_DA3_PREPROCESS)`가 기본이라 기존
  호출부(geo_video 등)는 수정 없이 GPU 전처리 경로를
  탄다. batch_base336(B 차원 배치 추론) 위에 얹힌다.
- 전처리 본체(`da3_target_size`, `gpu_preprocess`)를
  실험 스크립트 geo_preprocess_gpu.py에서 기본 경로
  geo_nosem.py로 옮겼다. geo_preprocess_gpu.py는 별칭으로
  재사용하고 ProfileDa3가 preprocess를 기본 경로에
  전달해 실험 조건(cpu_batch/gpu_area/gpu_bilinear)을
  그대로 재현한다.
- `preprocess="cpu_batch"`를 명시하면 기존 뷰별 CPU
  전처리를 비교용으로 쓸 수 있다. `gpu_bilinear`도
  비교용이다. 그 외 값은 ValueError로 막는다.
- `geo_video.py` summary에 `da3_preprocess`/
  `da3_preprocess_default`를 기록한다.

## 검증

- 로컬 단위 테스트 test_geo_nosem 12/12(기본값 검사
  추가), test_geo_preprocess_gpu 3/3, test_geo_video 4/4
  통과.
- 메인 서버 동기화: 변경 4개 파일(geo_nosem.py,
  geo_preprocess_gpu.py, geo_video.py,
  tests/test_geo_nosem.py) md5 일치, 서버 테스트
  12/12·3/3·4/4 통과.
- 메인 서버 실제 실행(기본값 그대로 DA3-BASE 로드,
  town15_clear frame 260, short 누적 5장):
  preprocess=gpu_area, batch=True, process_res=336 확인,
  추론 60뷰(5장 x 12뷰) 중앙값 10.2ms/뷰, 단일 쌍
  SSIM 0.5478, 커버리지 0.9900, 배치 예측 잔여 0.
  (cpu_batch 기본 시절 같은 쌍 SSIM 0.5476·커버리지
  0.9898.)
- 종료 후 GPU 0%/295MiB, CARLA 미실행, 디스크 여유 51G,
  삭제 없음. 추출 에셋·이미지·영상은 GitHub에 올리지
  않는다. 대표 이미지·영상은 전처리 GPU화 실험
  산출물(results/2026-12-20_geo_preprocess_gpu/)을
  재사용한다.

## 아직 증명 안 된 것

- 아직 실시간은 아니다. 남은 병목은 깊이 합성
  (fused) 프레임당 약 416ms로 전체의 절반이고, 그다음
  추론·구성 나머지·렌더다.
- 야간 톤 매핑 경로에서 GPU 전처리 재검증은 안 했다
  (코드는 같은 _batch_predict 경로를 타지만 측정 없음).

## 다음 후보

1. 깊이 합성(fused 416ms) GPU화/부분표본화 (추천)
2. 아틀라스 표현 정밀도(텍셀 해상도·alpha, 높이 층 대표값)
3. 다른 맵/날씨 전이 검증
