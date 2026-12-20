# preagg_mean_cap4 기본 확정 (2026-12-20, Lee 결정)

## 결정

어안 본선을 최대한 끝까지 진행한다는 Lee 지시에 따라,
스플랫 기본 경로를 **preagg_mean_cap4로 확정**한다.

- **스플랫(splat)**: 점구름의 각 점을 화면 픽셀에 가우시안
  가중으로 번지게 찍어 이미지를 만드는 렌더 단계다.
- **점 사전 집계(preagg)**: 같은 중심 픽셀·같은 반경의 점들을
  스플랫 전에 하나로 합치는 것이다. mean은 색 평균+최근접
  깊이를 쓴다.
- **반경 상한(cap4)**: 가까운 점이 번지는 최대 반경을
  4픽셀로 제한해 오프셋 순회를 13x13=169회에서
  9x9=81회로 줄인다.
- **SSIM**: 정답 화면(GT)과의 전체 유사도 0~1, 높을수록 좋다.
- **커버리지**: 관측으로 채워진 화면 비율이다.

근거 (스플랫 추가 최적화 실험, 같은 7쌍 short 0.4초 누적 +
harmonic_fast 구멍 채움, both+구성 GPU 위): both_cap6
SSIM 0.5035·커버리지 0.9859·스플랫 130.2ms·렌더 합
141.5ms, preagg_mean_cap4 SSIM 0.5091(+0.0056)·커버리지
0.9858·스플랫 66.7ms(약 절반)·렌더 합 78.0ms였다.
영상 SSIM도 0.5527로 기존 both 영상 0.5480보다 높았다.
사전 집계만으로는 점이 519k->223k로 줄어도 순회 시간이
같았고(오프셋 횟수·동기화 오버헤드 지배), 반경 상한
축소가 속도 레버이며, 색 평균이 노이즈를 줄여 품질을
올린 조합이다.

## 코드 반영

- `geo_nosem.DEFAULT_SPLAT_MODE = "preagg_mean_cap4"`,
  `DEFAULT_SPLAT_CAP = 4`, `DEFAULT_SPLAT_PREAGG = "mean"`이
  기본값의 단일 출처다. `splat_gpu_offset` 기본 인자와
  `render(..., splat_mode=DEFAULT_SPLAT_MODE)`가 기본이라
  기존 호출부(geo_video 등)는 수정 없이 새 경로를 탄다.
  both(스플랫 GPU+ego GPU)·구성 GPU 기본 위에 얹힌다.
- 사전 집계 본체(`preaggregate_points`)를 실험 스크립트
  geo_splat_opt.py에서 기본 경로 geo_nosem.py로 옮겼다.
  geo_splat_opt.py는 별칭으로 재사용해 변형 비교 조건을
  그대로 재현한다.
- `splat_mode="both_cap6"`(render/geo_video `--splat-mode`)를
  명시하면 기존 cap6·사전 집계 없음 경로를 비교용으로 쓸 수
  있다. geo_render_opt.py의 both 변형도 기존 조건을 명시해
  재현한다. 그 외 값은 ValueError로 막는다.
- soft_r3 비교 모드는 기존 cap6·사전 집계 없음으로 유지한다
  (근거 실험은 soft_r2 기준이다).
- `geo_video.py` summary에 `splat_mode`/`splat_mode_default`/
  `splat_cap_default`/`splat_preagg_default`를 기록한다.

## 검증

- 로컬 단위 테스트 test_geo_nosem 17/17(기본값 검사 추가),
  test_geo_video 4/4 통과. CUDA 테스트는 로컬에서 건너뜀.
- 메인 서버 동기화: 변경 7개 파일(geo_nosem.py, geo_video.py,
  geo_splat_opt.py, geo_render_opt.py,
  tests/test_geo_nosem.py, tests/test_geo_splat_opt.py,
  tests/test_geo_render_opt.py) md5 일치, 서버 테스트
  test_geo_splat_opt 4/4·test_geo_render_opt 3/3·
  test_geo_nosem 17/17·test_geo_video 4/4 통과.
- 메인 서버 실제 실행(기본값 그대로 DA3-BASE 로드,
  town15_clear frame 100 워밍업 후 frame 260, short 누적
  5장, 점 939,330개): splat_mode=preagg_mean_cap4·cap=4·
  preagg=mean, render_mode=both, batch_base336+gpu_area+
  gpu 합성 확인. 같은 점구름 렌더 5회 중앙값:
  preagg_mean_cap4 SSIM 0.5510·커버리지 0.9900·77.2ms,
  both_cap6 SSIM 0.5476·커버리지 0.9900·105.7ms.
  피크 VRAM 1731MiB.
- 종료 후 GPU 0%/295MiB, CARLA 미실행, 디스크 여유 51G,
  삭제 없음. 추출 에셋·이미지·영상은 GitHub에 올리지
  않는다. 대표 이미지·영상은 스플랫 추가 최적화 실험
  산출물(results/2026-12-20_geo_splat_opt/)을 재사용한다.

## 아직 증명 안 된 것

- preagg_mean은 깊이와 무관하게 같은 픽셀 색을 평균하고
  깊이는 최근접을 쓴다. 전경·배경이 같은 픽셀에 겹치는
  경계에서는 색이 섞일 수 있어 픽셀 차이 최대 170단계인
  곳이 있었다. 야간·비·고속 전이는 미검증이다.
- 아직 실시간은 아니다. 남은 병목은 DA3 추론 123.2ms,
  깊이 합성 95.6ms, 스플랫 66.7ms, 구성 변환 약 55.7ms,
  PNG 디코딩 54.8ms(실차에는 없음)다(고유 프레임당 ms,
  구성·스플랫은 키프레임당).

## 다음 후보

1. 오프셋 순회 커널 합치기·동기화 제거 (추천)
2. DA3 추론·합성 추가 최적화
3. 아틀라스 표현 정밀도 / 다른 맵·날씨 전이 검증
