# short 시간 누적 기본값 확정 (2026-12-20, Lee 결정)

## 결정

시간 누적(현재 점구름에 과거 점구름을 합쳐 차체에 가려진
지면과 구멍을 메우는 것) 기본 구간을 **1.0초에서 0.4초
(short)로 확정**한다. 현재 + 과거 4장, 간격 2프레임(0.1초),
오프셋 0/-2/-4/-6/-8이다.

근거 (고속 시간 누적 간격 조정 실험, 같은 고속·급회전 3구간
각 50장, ema05 적용 SSIM = 이미지 유사도, 높을수록 좋음):

| 구간 | short 0.4초 | 기존 기본 1.0초 |
|---|---:|---:|
| 고속 84.1km/h | **0.5033** | 0.4902 |
| 급회전 town15 | **0.5083** | 0.5057 |
| 급회전 town10 | **0.5393** | 0.5385 |

급회전에서도 short가 소폭 우세라 속도별 적응형 전환은
불필요하다. 1초 전 점은 고속에서 약 23m 뒤처진 낡은
관측이라 화면을 흐렸던 것이다.

## 코드 반영

- `geo_nosem.DEFAULT_ACCUMULATION = "short"`,
  `DEFAULT_TEMPORAL_OFFSETS = (0, -2, -4, -6, -8)`가
  기본값의 단일 출처다.
- `geo_nosem.collect_variant`의 `temporal_offsets` 기본값이
  이를 참조한다. 영상 파이프라인(`geo_video.py`)을 비롯해
  기본값으로 수집하는 모든 경로가 short를 쓴다.
  `geo_video.py` summary에 `temporal_accumulation`과
  `temporal_offsets`가 기록된다.
- 기존 1.0초 구간은
  `collect_variant(temporal_offsets=(0,-5,-10,-15,-20))`로
  명시하면 비교용으로 쓸 수 있다. 과거 실험 스크립트
  (geo_reproject/geo_da3/geo_splat 등)의 명시 오프셋은
  재현성을 위해 그대로 둔다.
- 주의: `geo_highspeed.py`/`geo_warp.py`를 기본값으로
  재실행하면 이제 short 기준 수치가 나온다. 당시 수치
  (accum1s)는 보고서에 기록된 값을 쓴다.

## 검증

- 단위 테스트: test_geo_nosem 5/5(기본값 short 검사 추가),
  test_geo_accum 2/2(short = 코드 기본값 검사 추가),
  test_geo_video 4/4. 로컬 실행, pytest 픽스처가 필요한
  test_geo_flicker 2건은 이번 변경과 무관해 제외했다.
- 서버 동기화: 변경 5개 파일 md5 일치, 서버에서
  `DEFAULT_ACCUMULATION=short`,
  오프셋 (0,-2,-4,-6,-8), collect_variant 기본값 동일 확인.
- 재렌더 검증은 하지 않았다. short 렌더 자체는 누적 간격
  실험에서 같은 구간으로 이미 측정됐고, 이번 변경은 그
  구간을 기본 경로에 연결한 것이다.

## 미검증

- 0.4초보다 짧은 구간(예: 0.2초)
- 저속 직진·정지 구간 차체 아래 지면 메우기
- 비·야간 고속 구간
