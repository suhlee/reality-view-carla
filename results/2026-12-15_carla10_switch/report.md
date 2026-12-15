# CARLA 1.0 공식 어안 전환 (2026-12-15, 메인 서버)

Lee 결정(2026-12-15)으로 프로젝트를 CARLA 1.0 공식 어안 기준으로 전환했다.
기존 0.9.16 설치(`~/carla-0.9.16`)는 삭제하지 않았다.

## 전환 내용

- `collect.py`: 기본 모드를 `--camera-mode fisheye10`으로 변경.
  입력 4카메라는 `sensor.camera.rgb_fisheye`
  (camera_model=equidistant, fov=190, face_size=512, 1280×720 풀프레임),
  GT는 `sensor.camera.rgb` 핀홀 fov 90. 클라이언트는 CARLA 1.0 wheel
  (`~/carla-work/venv10`) 사용. meta.json에 `camera_mode` 기록,
  tick 시간 중앙값/평균/p90 출력, warmup tick(기본 10) 추가.
  0.9.16 방식(핀홀 fov 190 + 렌즈 왜곡 근사)은
  `--camera-mode legacy0916` 옵션으로 남겼다.
- `rig.yaml`: 풀프레임 어안 기준 갱신 (frame_type: full_frame,
  blueprint/camera_model/face_size, CARLA 1.0 기동 옵션 명시).
  이전 원형(높이 내접) 가정은 폐기. 단 `bev.py`의 fisheye_f는 아직
  원 높이 내접 가정을 쓰므로 풀프레임 수집 이미지에 그대로 적용하면
  안 된다 (bev 풀프레임 대응은 후속/미검증).
- `tests/test_collect_mock.py`: 공식 어안 블루프린트/속성, prewarm 더미,
  rig 풀프레임 항목 기준으로 갱신. mock 검증 10/10 통과.

## OOM 재현과 해결 (중요)

전환 직후 수집 실행에서 Vulkan OOM 크래시가 재현됐다
(`VulkanMemory.cpp Out Of Memory`, 256MB 할당 실패). PoolSize 제한
옵션을 넣은 상태에서도 발생했다.

원인 파악 과정:
- 첫 어안 센서 tick에서 VRAM이 상한 약 7,839MiB까지 차오른다.
- 그 상태에서 센서를 추가 스폰하고 tick하면 OOM 크래시
  (순차 스폰+tick 방식도 동일하게 실패, PoolSize 300도 동일).
- 반면 검증 스크립트(verify_carla10_steady) 방식 — 더미 센서로
  워밍업한 뒤 destroy하고, 본 센서를 한 번에 스폰 — 은 안정적이었다.

해결: `collect.py` fisheye10 모드에 prewarm 단계를 넣었다.
더미 GT 15 tick → destroy → 더미 front 어안 15 tick → destroy →
본 센서 5개(어안 4 + GT) 한 번에 스폰 → warmup 10 tick → 수집.

## 실행 검증 (Town10HD_Opt, Model3 autopilot, Low, 동기 모드)

서버 기동 옵션:
`DISPLAY=:0 ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low
-carla-rpc-port=2000 -nosound
'-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000'`

- collect.py 실제 실행: **300프레임 수집 성공** (exit 0),
  프레임마다 어안 4 + GT PNG + meta.json, 프레임 일치 assert 통과.
  수집 위치: 서버 `~/carla-work/collect10-switch/` (2.2G).
  ego는 autopilot으로 약 65.5m 이동 (정지 상태 아님).
- 이미지: `contact_sheet.jpg` (frame_000150, front/left/right/rear/gt).
  풀프레임 어안으로 지평선이 올바르게 휘고 후드·근거리·측면이 포함됨.
- tick 시간: 중앙값 893.8ms, 평균 896.0ms, p90 925.0ms (약 1.1 FPS).
  단, 서버에서 Chromium 빌드가 돌아 load average가 26~65 수준으로
  매우 높았던 조건이다. 부하가 낮았던 이전 검증에서는 어안 4대
  약 3.1 FPS(327ms)였으므로, 이번 수치는 속도 하한으로 봐야 한다.
- VRAM (2초 간격 샘플 297개): 초기 스파이크 최대 7,839MiB,
  수집 안정 구간(11:55 이후) 5,919~6,182MiB, 중앙값 약 6,048MiB.
  300프레임(약 10분 벽시계) 동안 VRAM이 다시 치솟거나 크래시하지 않았다.
- 종료 확인: CARLA 프로세스 없음, GPU 286MiB/0% 복귀.

## 미검증

- 부하가 낮은 상태에서의 수집 속도 재측정 (이전 검증 3.1 FPS와 비교)
- 수천 프레임 이상 장시간 수집, 교통량 많은 장면, 다른 맵(Town12/15)
- bev.py 풀프레임 어안 대응 (현재 원 높이 내접 가정)
- 실물 어안 형태/FOV/왜곡 계수/해상도, 카메라 4대 vs 8대 (Lee 결정 대기)
- rt_lens는 8GiB에서 불가 (이전 검증, 변경 없음)
