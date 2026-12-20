# gpu 깊이 합성 기본 확정 (2026-12-20, Lee 결정)

## 결정

어안 본선을 최대한 끝까지 진행한다는 Lee 지시에 따라,
DA3(Depth Anything 3, 카메라 영상에서 거리(깊이)를 추정하는
모델) 깊이 합성 기본 경로를 **gpu로 확정**한다.

깊이 합성(fused)이란 어안 4대를 가상 핀홀 3뷰씩 펼친
12뷰의 DA3 깊이를 카메라마다 한 장의 어안 깊이 지도로
합치는 단계다. 안에서는 지면 앵커(깊이 크기 맞춤에 쓸
지면 픽셀 고르기), 뷰별 독립 정렬(scale+shift, 깊이에
곱하고 더하는 보정), 뷰 간 공동 정렬(겹치는 영역에서
뷰끼리 깊이가 어긋나지 않게 함께 맞추기), log 가중
합성(깊이 로그값의 가중평균), 색상 축소본 만들기를 한다.
gpu 방식은 깊이 텐서를 GPU에 둔 채 이 전부를 GPU 텐서
연산으로 수행한다. 겹침 대응 쌍은 리그 기하 고정이라
카메라별로 한 번만 미리 계산해 재사용하고, 지면 샘플은
무작위 대신 결정적 간격 표본을 쓴다.

근거 (깊이 합성 GPU화 실험, 같은 7쌍 short 0.4초 누적 +
soft r2 + harmonic_fast 구멍 채움, batch_base336+gpu_area
위): cpu(기존 기본) SSIM(정답 화면과의 전체 유사도 0~1,
높을수록 좋음) 0.5034·커버리지(관측으로 채워진 화면
비율) 0.9859·고유 프레임당 0.841초·합성 417.3ms,
gpu SSIM 0.5035(+0.0001)·커버리지 0.9859·0.470초·
합성 93.8ms였다. 같은 프레임 합성 깊이 상대 차이는
평균 0.092%(p99 0.221%)로 사실상 동일하다. 품질 손실
없이 프레임당 약 0.37초 절감이다. cpu_sub2(2픽셀 간격
부분표본)는 SSIM 0.5021(-0.0013)·깊이 차이 p99 3.56%로
기각돼 기본값이 아니다.

## 코드 반영

- `geo_nosem.DEFAULT_DA3_FUSED = "gpu"`가 기본값의 단일
  출처다. `Da3DepthMode(..., fused=DEFAULT_DA3_FUSED)`가
  기본이라 기존 호출부(geo_video 등)는 수정 없이 GPU
  합성 경로를 탄다. batch_base336(B 차원 배치 추론)과
  gpu_area(GPU 전처리) 위에 얹힌다.
- GPU 합성 본체(`stride_step`, `overlap_pairs`, 앵커·
  독립/공동 정렬·합성 메서드)를 실험 스크립트
  geo_fused_gpu.py에서 기본 경로 geo_nosem.py로 옮겼다.
  geo_fused_gpu.py는 별칭으로 재사용하고, FusedDa3가
  fused_mode를 기본 경로에 전달해 실험 조건
  (cpu/gpu/cpu_sub2)을 그대로 재현한다.
- `fused="cpu"`를 명시하면 기존 CPU 합성을 비교용으로
  쓸 수 있다. 그 외 값은 ValueError로 막는다.
- GPU 합성은 기하 지면 앵커(`anchor_mode="geo"`) 전용이다.
  시맨틱 앵커 비교는 `fused="cpu"`를 명시해야 하며,
  geo_nosem.py 본체 비교 실행도 그렇게 명시했다.
  geo+gpu에서 `eval_gt=True`면 정답 깊이 대조 통계도
  기존처럼 계산한다.
- `geo_video.py` summary에 `da3_fused`/
  `da3_fused_default`를 기록한다.

## 검증

- 로컬 단위 테스트 test_geo_nosem 13/13(기본값 검사
  추가), test_geo_fused_gpu 3/3, test_geo_video 4/4 통과.
- 메인 서버 동기화: 변경 4개 파일(geo_nosem.py,
  geo_fused_gpu.py, geo_video.py,
  tests/test_geo_nosem.py) md5 일치, 서버 테스트
  13/13·3/3·4/4 통과.
- 메인 서버 실제 실행(기본값 그대로 DA3-BASE 로드,
  town15_clear frame 100 워밍업 후 frame 260, short
  누적 5장): fused=gpu, preprocess=gpu_area, batch=True,
  process_res=336 확인, 추론 60뷰(5장 x 12뷰) 중앙값
  10.3ms/뷰, 수집 1.960초, 렌더 0.362초, 단일 쌍
  SSIM 0.5476, 커버리지 0.9900, GPU 예측 잔여 0.
  (깊이 합성 GPU화 실험 gpu 변형 같은 쌍 SSIM 0.5476·
  커버리지 0.990·수집 1.940초와 재현 일치.
  cpu 합성 시절 같은 쌍은 SSIM 0.5478이었다.)
- 종료 후 GPU 0%/295MiB, CARLA 미실행, 디스크 여유 51G,
  삭제 없음. 추출 에셋·이미지·영상은 GitHub에 올리지
  않는다. 대표 이미지·영상은 깊이 합성 GPU화 실험
  산출물(results/2026-12-20_geo_fused_gpu/)을 재사용한다.

## 아직 증명 안 된 것

- 아직 실시간은 아니다. 남은 병목은 추론 123.2ms,
  합성 93.8ms, 구성 나머지 86.1ms, PNG 디코딩
  73.2ms(실차에는 없음), 렌더 키프레임당 스플랫
  약 188ms·ego 약 176ms다(고유 프레임당 ms 기준,
  렌더는 키프레임당).
- 야간 톤 매핑 경로에서 GPU 합성 재검증은 안 했다
  (코드는 같은 경로를 타지만 측정 없음).

## 다음 후보

1. 구성 나머지·렌더 프로파일/최적화 (추천)
2. 아틀라스 표현 정밀도 실험
3. 다른 맵/날씨 전이 검증
