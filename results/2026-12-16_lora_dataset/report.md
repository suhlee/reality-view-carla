# B안 SDXL 시점 변환 LoRA 학습용 대규모 데이터 수집 (2026-12-16)

## 한 줄 결론

(BEV 조건, canny, GT 목표) 쌍 **615개(train 451 / eval 164)**를
만들었다. 학습 맵 Town10HD_Opt·Town12, 평가 맵 Town15(미학습 맵)와
Town10 비(MidRainyNoon, 미학습 날씨)로 마을·날씨 단위 분리를 지켰다.
원본 수집은 6런 4,200프레임(5센서)이며, 정체 구간은 이동 거리
필터로 자동 제외됐다.

## 설계 근거

- **규모**: LoRA 시점 변환은 스타일 학습(수십 장)보다 어렵고
  ControlNet급 조건 학습은 보통 수천 쌍을 쓰지만, 1단계 목표는
  "학습이 시점 변환을 배우는가"를 검증할 수백 쌍이다. train 451쌍이면
  batch 1 기준 10 epoch = 4,510 step으로 첫 학습에 충분하고, 부족하면
  같은 파이프라인으로 런을 추가해 확장할 수 있다.
- **프레임 상관 제거**: 시뮬레이션 20Hz에서 ego 주행 속도는 약
  8.25m/s(30km/h)라 인접 프레임 간격은 0.41m로 거의 같은 장면이다.
  stride 5(0.25초, 약 2.06m 간격)로 후보를 뽑고, 직전 선택에서
  1.0m 이상 이동했거나 yaw가 10도 이상 변한 경우만 선택했다.
  선택 쌍 간격 중앙값은 런별 1.7~2.77m다.
- **교통 포함**: 교통 12~15대를 ego 반경 150m 안에 스폰했다.
  다른 차량이 있는 장면이 학습에 필요하지만, 정체로 ego가 멈추면
  다양성이 떨어진다(busy13 교훈). 이동 거리 필터가 정지 구간의
  중복 프레임을 탈락시키므로, 정체 런도 이동 구간만 쌍이 된다.
- **분리(split)**: 무작위 분리 금지 원칙대로 런 단위로 나눴다.
  train = Town10 맑은 낮/흐린 노을 + Town12 맑은 낮/흐린 낮,
  eval = Town15 맑은 낮(미학습 맵) + Town10 비(미학습 날씨).
  두 일반화 축을 따로 측정할 수 있다.
- **조건/목표**: 조건은 IPM BEV(±15m, 0.05m/셀, 차체 렌더링 포함)
  768×432와 그 canny 엣지, 목표는 GT 관전 시점(뒤 8m/높이 5m)
  768×432. 프롬프트는 날씨별로 다르게 기록했다(맑은 낮/흐린 낮/
  노을/비). 학습 해상도 512×288 축소는 학습 단계에서 한다.
- **센서**: 시맨틱/깊이는 필요 없어 5센서(어안 4 + GT)만 수집했다.

## 실제 수집 결과

| 런 | split | 맵 | 날씨 | spawn | 교통 | 프레임 | 실효 fps | 이동 거리 | 정지 비율 | 선택 쌍 |
|---|---|---|---|---|---|---|---|---|---|---|
| town10_clear | train | Town10HD_Opt | ClearNoon | 0/155 | 12/12 | 800 | 1.008 | 97.8m | 53.1% | 58 |
| town10_sunset | train | Town10HD_Opt | CloudySunset | 77/155 | 12/12 | 800 | 2.259 | 299.8m | 0% | 158 |
| town12_clear | train | Town12 | ClearNoon | 100/10422 | 15/15 | 800 | 2.525 | 323.2m | 0% | 158 |
| town12_cloudy | train | Town12 | CloudyNoon | 5000/10422 | 15/15 | 800 | 2.133 | 181.7m | 50.5% | 77 |
| town15_clear | eval | Town15 | ClearNoon | 0/1039 | 15/15 | 500 | 0.950 | 184.3m | 2.0% | 94 |
| town10_rain | eval | Town10HD_Opt | MidRainyNoon | 120/155 | 12/12 | 500 | 0.982 | 135.1m | 23.0% | 70 |

- 전 런 종료 코드 0, 프레임 일치 assert 전 구간 통과
  (PNG 21,000장 = 4,200프레임 × 5센서, meta 4,200개).
- 정체 구간: town10_clear는 frame 173–597(425프레임, 21.2초 시뮬레이션)
  정지 후 재출발했고 선택 쌍은 frame 10–795에 분포한다.
  town12_cloudy는 frame 396부터 끝까지 정지해 유효 구간이
  frame 10–395뿐이다(선택 77쌍 전부 이 구간).
  town10_rain은 frame 160–274 정지 구간이 있다.
- fps 차이: 세션 첫 런/맵 로드 직후 런은 약 1.0fps, 같은 세션의
  두 번째 런과 Town12 런은 2.1~2.5fps였다(텍스처/셰이더 워밍업 추정).
- 서버 원본: `~/carla-work/lora-data/<런>/` 30G.
  수집 전 디스크 여유 132G, 수집+쌍 생성 후 101G.
- 수집 후 CARLA 종료 확인, GPU 0% / 383MiB 복귀.
  수집 중 VRAM 샘플 최대 7,839MiB(스폰 스파이크, 상한 도달).

## 맵 로드 OOM과 해결 (중요한 운영 교훈)

- 기존 기동 옵션 `r.Streaming.PoolSize=1000`에서 `load_world`로
  맵을 바꾸면(Town10 재로드, Town12 직접 로드 모두) Vulkan OOM
  (128MiB 할당 실패)으로 서버가 크래시했다. PoolSize 700/500/300으로
  줄여도 Town12 직접 로드는 재현됐다(성공 1회/실패 3회).
- **해결: EmptyMap을 거쳐 로드한다.** 현재 맵 텍스처가 상주한 채
  다른 맵을 올리는 것이 원인으로 보이며, EmptyMap 로드(4초)로
  비운 뒤 Town12를 로드하면 36초에 성공했다.
  `collect.py --map`이 이제 자동으로 EmptyMap 경유 로드를 하고,
  이미 목표 맵이면 로드를 생략한다. 로드 중 클라이언트 타임아웃은
  300초로 늘린다(Town12 로드가 60초를 넘는 경우 확인).
- Town15는 spawn 200에서 prewarm 중 OOM(256MiB 할당)이
  pool 500/300, face_size 384 모두 재현됐고, spawn 0으로 바꾸자
  성공했다. 위치별 장면 밀도가 원인으로 추정되며 미확정이다.
- 텍스처 풀 크기: town10 2런은 PoolSize=700, 나머지는 500으로
  수집됐다(위 OOM 대응 과정). 대표 이미지에서 질감 품질 차이는
  눈에 띄지 않았으나 정량 비교는 하지 않았다.

## 쌍 생성 파이프라인

- 새 스크립트 `lora_dataset.py`: 런 목록 JSON을 받아 stride/이동
  거리 선택 → BEV 합성 → canny → GT와 함께 저장하고
  `manifest.json`(쌍별 맵/날씨/spawn/교통/원본 프레임/stride/split/
  프롬프트/ego 위치)과 `summary.json`(런별 통계)을 남긴다.
- BEV 기하(투영 uv/가중치)는 rig 고정이라 한 번만 계산해 재사용한다.
  `bev.make_bev`와 픽셀 단위 동등성을 단위 테스트로 검증했다.
  615쌍 생성 83.6초(워커 8개).
- 출력: 서버 `~/carla-work/lora-dataset/` 472M,
  `{train,eval}/{bev,canny,gt}/<런>_frame_XXXXXX.png` 1,845장,
  전부 768×432, manifest 누락 파일 0개 확인.
- 대표 쌍: `contact_sheet.jpg` (train Town12 / eval Town15 /
  eval Town10 비, 각 BEV 조건 | canny | GT 목표).

## 코드 변경

- `collect.py`: `--map`(EmptyMap 경유 로드, 동일 맵 생략),
  `--weather`(프리셋 검증), `--spawn-index`(모듈로 순환),
  `--traffic-radius` 추가. meta/profile에 맵/날씨/spawn 기록.
  기본 동작(현재 월드/날씨, spawn 0, 교통 제한 없음)은 유지.
  dummy prewarm은 그대로다.
- `lora_dataset.py` 신규, `tests/test_lora_dataset.py` 신규.
- 테스트: mock 수집 17/17(기존 15 + 맵/날씨/spawn/반경 2),
  lora_dataset 단위 6/6, sdxl_prep 단위 3/3.
  서버 사본 md5 일치 확인(collect.py, lora_dataset.py).

## 미검증 / 다음 단계에서 볼 것

- LoRA 학습 자체는 다음 단계다. train 451쌍으로 시점 변환이
  학습되는지, eval 두 축(미학습 맵/미학습 날씨)에서 얼마나
  무너지는지가 핵심 질문이다.
- 조건이 IPM BEV라 가장자리 늘어짐(smear)이 크다. 모델이 일관된
  늘어짐을 되돌리는 법을 배우는지, 시간 누적 BEV나 시맨틱 조건이
  필요한지는 학습 결과로 판단한다.
- 정체 런 2개(town10_clear, town12_cloudy)는 유효 쌍이 적다.
  확장 수집 시 교통 밀도를 낮추거나 spawn을 바꿔 정체를 피하는
  편이 효율적이다.
- PoolSize 700/500 혼합과 Town15 spawn 위치 의존 OOM은 원인
  미확정이다. 다음 수집부터는 EmptyMap 경유 + PoolSize=500을
  기본으로 쓰는 것이 안전하다.
- 밤 날씨, 보행자, 후진/주차 장면은 포함되지 않았다.
