# harmonic_fast 기본 채움 확정 (2026-12-20, Lee 결정)

## 결정

구멍 채움 기본값을 **nearest에서 harmonic_fast로 확정**한다.
구멍은 렌더 후 관측 못 한 픽셀로 화면의 약 1.6%다.
nearest는 가장 가까운 관측 색을 복사해 평평한 색 덩어리·
줄무늬가 남고, harmonic_fast는 구멍 안 색이 주변과 매끄럽게
이어지도록 라플라스 방정식을 희소 선형방정식으로 직접 푼다.
생성 모델이 아니라 수학 계산이라 없는 물체를 만들지 않는다.

근거 (구멍 인페인팅 비교 실험, 같은 7쌍, 무시맨틱+DA3
process_res 336+short 0.4초 누적+soft r2+추출 ego, 렌더 1회
후 채움만 교체, 커버리지 평균 0.9843):

| 방식 | SSIM | 구멍 MAE | 채움 시간 |
|---|---:|---:|---:|
| nearest (기존 기본) | 0.5023 | 45.70 | 46.2ms |
| **harmonic_fast (새 기본)** | **0.5040** | **35.11** | **9.8ms** |

SSIM(이미지 유사도, 정답 화면과의 전체 유사도 0~1, 높을수록
좋음)은 소폭 오르고, 구멍 MAE(구멍 픽셀만 정답과 비교한 평균
절대 오차 0~255 단계, 낮을수록 좋음)는 약 23% 줄며, 채움
시간은 약 5배 빠르다. 전체 SSIM이 조금만 움직이는 것은 구멍이
전체의 약 1.6%뿐이기 때문이다.

## 코드 반영

- `geo_inpaint.DEFAULT_HOLE_FILL = "harmonic_fast"`가 기본값의
  단일 출처다. `geo_inpaint.fill_holes(img, hole, method=...)`가
  기본 채움 진입점이다.
- 최신 파이프라인 `geo_nosem.render()`의 `hole_fill` 기본값이
  이를 참조하므로 soft_r2/soft_r3/median5 렌더와 영상
  파이프라인(`geo_video.py`, summary에 `hole_fill` 기록)이 모두
  harmonic_fast를 쓴다.
- 기존 nearest는 `hole_fill="nearest"` 또는
  `fill_holes(..., method="nearest")`로 명시하면 비교용으로
  쓸 수 있다. 과거 실험 스크립트가 명시적으로
  `fill_holes_nearest`를 부르는 곳은 재현성을 위해 그대로 뒀다.
  단, `geo_nosem.render()`를 기본값으로 재실행하는 과거 실험은
  이제 harmonic_fast 기준 수치가 나온다.

## 검증

- 단위 테스트: test_geo_nosem 9/9(기본값 harmonic_fast 검사
  추가), test_geo_inpaint 6/6, test_geo_video 4/4. 로컬과
  메인 서버(venv-da3) 모두 통과.
- 서버 동기화: 변경 6개 파일 md5 일치, 서버에서
  `DEFAULT_HOLE_FILL=harmonic_fast`와 `render()` 기본값 확인.
  CARLA 미실행, GPU 0%/295MiB, 디스크 여유 64G, 삭제 없음.
- 재렌더 검증은 하지 않았다. harmonic_fast 렌더 자체는 구멍
  인페인팅 비교 실험에서 같은 7쌍으로 이미 측정됐고, 이번
  변경은 그 방식을 기본 경로에 연결한 것이다.

## 미검증

- 영상 시간 일관성 (구멍 채움이 프레임마다 흔들리는지)
- 구멍이 훨씬 큰 야간·보행자 장면에서의 우열
- 실시간 도달 여부 (정상상태 추정 약 1.7초/장 수준, 아직 아님)

## 다음 후보

1. 실시간화 (DA3 수집이 최대 병목)
2. 야간·보행자 장면 일반화
