# combo 기본 확정 (2026-12-20, Lee 결정)

## 용어 먼저

- **DA3(Depth Anything 3)**: 카메라 영상에서 거리(깊이)를
  추정하는 모델이에요. 어안 4대를 가상 핀홀 3뷰씩 펼친
  12뷰를 한 묶음으로 추론해요.
- **combo**: torch.compile 추론 + fused_fast 깊이 합성
  조합이에요.
- **torch.compile**: 모델 그래프를 미리 컴파일해 GPU 커널
  실행을 합치는 방식이에요. 첫 실행에 컴파일 시간이 들고,
  이후 추론이 빨라져요.
- **깊이 합성(fused)**: 12뷰 깊이를 카메라마다 한 장의
  어안 깊이 지도로 합치는 단계예요. 지면 앵커, 뷰별 독립
  정렬, 뷰 간 공동 정렬, log 가중 합성을 포함해요.
- **fused_fast**: 합성을 float32로 풀고 표본을 줄인
  방식이에요(앵커 ::4, 독립 정렬 상한 4000, 공동 지면
  상한 1500/뷰, 겹침 상한 4000/쌍, IRLS 반복 재가중
  최소제곱 4회->2회).
- **SSIM**: 정답 화면(GT)과의 전체 유사도 0~1, 높을수록
  좋아요. **커버리지**: 관측으로 채워진 화면 비율이에요.

## 한 일

- `geo_nosem.DEFAULT_DA3_OPT="combo"`,
  `DEFAULT_DA3_COMPILE=True`,
  `DEFAULT_DA3_FUSED_FAST=True`가 단일 출처예요.
  `Da3DepthMode` 기본값이라 기존 호출부는 수정 없이
  batch_base336+gpu_area+gpu 합성 위에 combo를 타요.
- fused_fast 본체를 실험 스크립트 `geo_da3_fused_opt.py`에서
  `geo_nosem.py`로 옮겼고, 실험 스크립트는
  compile_model/fused_fast 명시로 변형 조건을 재현해요
  (base는 둘 다 끔). 옛 합성/전처리/수집 실험 스크립트도
  combo 확정 전 조건 재현을 위해 둘 다 끔을 명시했어요.
- **워밍업**: `warmup_compile()`이 더미 12뷰 배치로 첫
  컴파일을 흡수해요(3회 실행, 1회차 컴파일·3회차 steady
  기록). `geo_video.py` 기본 경로가 DA3 로딩 직후 호출하고
  summary에 da3_opt/compile/fused_fast/warmup을 기록해요.
- **폴백**: compile 래핑이나 첫 실행이 실패하면 원본
  모델로 내려가고 `da3_opt_status()`에 사유를 기록해요.
  뷰별 inference() 경로와 cpu_batch 전처리 헬퍼는 원본
  모델을 써서 compile과 충돌하지 않아요.
- compile_model=False/fused_fast=False 명시 시 기존 경로를
  비교용으로 쓸 수 있어요. DA3-SMALL+compile은 SSIM
  -0.0042 품질 교환이라 기본값이 아니에요.

## 근거·검증

- 로그 89 같은 7쌍: base SSIM 0.5091·커버리지 0.9858·
  추론 122.9ms·합성 97.8ms/고유 프레임·7쌍 14.2초,
  combo SSIM 0.5095·커버리지 0.9855·추론 92.5ms·합성
  81.0ms·7쌍 12.3초, 영상 SSIM 0.5532(기존 0.5527 동급).
- 로컬 test_geo_nosem 18/18·test_geo_video 4/4·unittest
  test_geo_da3_fused_opt 2/2, 서버 md5 일치·같은 테스트+
  test_geo_fused_gpu 3/3·test_geo_preprocess_gpu 3/3 통과.
- 실제 기본 경로 town15 frame260: combo SSIM 0.5505·
  커버리지 0.9897·추론 92.4ms/프레임·수집 1.666초 vs
  기존 경로 명시 SSIM 0.5510·커버리지 0.9900·추론
  123.0ms·수집 1.939초, 픽셀 차이 평균 3.07·최대 133.
  상세는 validation.json.
- 워밍업 첫 실행 18.8초(프로세스 시작마다 컴파일),
  steady 91.8ms. geo_video 짧은 구간에서도 warmup
  18.1초·steady 92.4ms·summary 기록 확인.
- 폴백 강제 검증 2종(래핑 실패, 첫 실행 실패) 모두
  used=false·사유 기록·원본 모델로 정상 추론(steady
  약 122.8ms) 확인.
- 아직 실시간은 아니에요. 남은 병목은 추론 약 92ms,
  합성 약 81ms, 구성 변환 약 55.7ms예요. 야간·고속
  전이는 미검증이에요(비 쌍은 7쌍에 포함돼 동급 확인).

## 기록

- 대표 이미지·영상은 로그 89 산출물이에요:
  `results/2026-12-20_geo_da3_fused_opt/contact_sheet.jpg`
  (GT|base|combo|compile_small),
  `town15_clear_gt_vs_combo.mp4` (GT|결과 2분할).
- 서버 CARLA 미실행, GPU 0%/295MiB 복귀, 디스크 여유
  51G, 삭제 없음. 추출 에셋·이미지·영상은 GitHub 제외.
