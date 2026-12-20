# triton_fused 기본 확정 (2026-12-20)

## 용어 먼저

- **스플랫(splat)**: 점구름의 각 점을 화면 픽셀에 가우시안
  가중으로 번지게 찍어 이미지를 만드는 렌더 단계예요.
- **triton_fused**: Triton(GPU 커널 작성 도구) 커널 1개가
  점마다 오프셋 81회(9x9)를 커널 안에서 순회하며 원자적
  덧셈으로 누적하는 방식이에요. 커널 실행 1회, 동기화 0회예요.
- **expand_group(폴백)**: 반경 그룹별로 점x오프셋을 한 번에
  펼쳐 누적하는 방식이에요. Triton이 없거나 실행이 실패하면
  이쪽으로 내려가요.
- **SSIM**: 정답 화면(GT)과의 전체 유사도 0~1, 높을수록
  좋아요. **커버리지**: 관측으로 채워진 화면 비율이에요.

## 한 일

- 로그 87(오프셋 순회 커널 합치기) 커밋을 먼저 올렸어요:
  `1bdca095` (코드·문서·지표 5개, 에셋·이미지·영상 제외,
  호스트명 마스킹 확인, 원격 main 헤드 검증).
- `geo_nosem.DEFAULT_SPLAT_MODE="triton_fused"`,
  `DEFAULT_SPLAT_KERNEL="triton_fused"`,
  `DEFAULT_SPLAT_FALLBACK="expand_group"`가 단일 출처예요.
  사전 집계(mean)+반경 상한 cap4 위에 얹혔어요.
- 커널 본체(base_loop/expand_group/triton_fused)를
  `geo_nosem.py`로 옮겼고, `splat_gpu_offset(kernel=...)`와
  `render(splat_mode=...)` 기본값이 새 경로를 타요.
  `splat_mode="preagg_mean_cap4"`(기존 오프셋 루프) 또는
  `"both_cap6"` 명시 시 비교용으로 쓸 수 있어요.
  soft_r3 비교 모드는 cap6·사전 집계 없음·기존 루프 유지예요.
- **폴백**: Triton import/컴파일/실행 실패 시 expand_group으로
  내려가고, 실제 사용 상태는 `splat_kernel_status()`에
  요청/사용/폴백 이유로 기록돼요.
- **워밍업**: `warmup_splat_kernel()`이 작은 더미 점으로
  첫 실행 커널 컴파일을 흡수해요. `geo_video.py` 기본 경로가
  시작 시 호출하고 summary에 `splat_warmup`과 커널 기본값을
  기록해요.

## 근거·검증

- 로그 87 같은 7쌍: base_loop SSIM 0.5091·커버리지 0.9858·
  스플랫 70.1ms, triton_fused SSIM·커버리지 동일·스플랫
  7.2ms(약 10배)·렌더 합 81.7->18.6ms, 영상 SSIM 0.5527
  동일·키프레임 중앙값 0.394->0.330초.
- 로컬 test_geo_nosem 17/17·test_geo_video 4/4, 서버 md5
  일치·같은 테스트 통과, 서버 unittest
  test_geo_splat_kernel 2/2·test_geo_splat_opt 4/4·
  test_geo_render_opt 3/3 OK.
- 실제 기본 경로 town15 frame260: SSIM 0.5510·커버리지
  0.9900·렌더 중앙값 18.8ms vs preagg_mean_cap4
  0.5510·0.9900·79.6ms, 픽셀 차이 평균 0.0014,
  커널 상태 requested/used 모두 triton_fused, 피크 VRAM
  1731MiB. 상세는 validation.json.
- 워밍업 첫 실행(컴파일 포함) 10580.1ms, 캐시된 두 번째
  실행 1807.6ms. 폴백 강제 검증에서 used=expand_group으로
  기록되고 정상 이미지가 나왔어요.
- 아직 실시간은 아니에요. 남은 병목은 DA3 추론 123.2ms·
  깊이 합성 95.6ms·구성 변환 약 55.7ms예요. 야간·비·고속
  전이는 미검증이에요.

## 기록

- 대표 이미지·영상은 로그 87 산출물이에요:
  `results/2026-12-20_geo_splat_kernel/contact_sheet.jpg`
  (GT|base_loop|triton_fused),
  `town15_clear_gt_vs_triton_fused.mp4` (GT|결과 2분할).
- 서버 CARLA 미실행, GPU 295MiB 복귀, 디스크 여유 51G,
  삭제 없음.
