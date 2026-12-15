# CARLA 1.0 설치·어안 검증 (2026-12-15, 메인 서버)

Lee 승인으로 CARLA 1.0(UE5.8, 공식 fisheye 지원)을 기존 0.9.16과 별도로
설치하고, RTX 3070 Ti 8GiB에서 어안 카메라와 VRAM을 검증했다.
기존 `~/carla-0.9.16`은 건드리지 않았다.

## 설치

- 출처: 공식 릴리스 https://github.com/carla-simulator/carla/releases/tag/1.0
  → https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz (14,097,432,298 bytes)
- 위치: 서버 `~/carla-1.0/Carla-1.0-Linux-Shipping` (15G), tarball은
  `~/carla-work/carla10/` (14G) 보관
- 클라이언트: 패키지 동봉 wheel `carla-1.0-cp312`를 `~/carla-work/venv10`
  (Python 3.12)에 설치. client/server version 모두 `1.0` 확인
- 디스크: 설치 전 여유 209G → 다운로드 후 196G → 설치 완료 후 **181G**
  (468G 중 264G 사용, 60%)
- 공식 요구사항은 VRAM 16GB·디스크 225GB·Ubuntu 22.04/24.04라, 이 서버
  (VRAM 8GiB, Ubuntu 26.04)는 공식 사양 미만이다. 그래도 실행은 됐다.

## 실행 검증 (Town10HD_Opt, Model3 정지, Low 품질, 동기 모드)

서버 기동 약 40초, 맵 로드·Model3 스폰 정상. 사용 가능 맵은
Town10HD_Opt, EmptyMap, Town12, Town15 (AdditionalMaps 미설치).

센서 블루프린트에 `sensor.camera.rgb_fisheye`(depth/semantic/instance 변형 포함)와
`sensor.camera.rt_lens` 계열이 실제로 존재함을 확인했다.

### 공식 어안 `sensor.camera.rgb_fisheye` (equidistant 190°, 1280×720)

이미지: `contact_sheet.jpg` (front/left/right/rear). 지평선이 올바르게 휘고
후드·근거리 노면·측면 건물이 들어오는 정상 어안이다. 원형이 아닌 풀프레임이다.

| 구성 | tick 중앙값 | 환산 | GPU 메모리 |
|---|---|---|---|
| GT rgb 1대 | 32.5ms | 약 31 FPS | (아래 참조) |
| 어안 1대 (face_size 512) | 89.4ms | 약 11 FPS | |
| 어안 4대 720p 1회차 | 739.7ms | 약 1.4 FPS | 6,583MiB |
| 어안 4대 720p 2회차(정상상태) | **326.8ms** | **약 3.1 FPS** | **6,393MiB** |
| 어안 4대 480p | 318.9ms | 약 3.1 FPS | 6,444MiB |
| rgb 4대 720p (비교) | 80.2ms | 약 12 FPS | 6,353MiB |

- warmup 10 + 30 tick 측정, 프레임 일치 검사 통과.
- 해상도를 480p로 낮춰도 속도가 거의 안 오르는 것으로 보아 병목은
  출력 해상도가 아니라 큐브면 렌더(4대×6면) 자체다.
- 첫 실행(face_size 기본값 1280)에서는 어안 4대 1,419ms, +GT 1,769ms였고
  VRAM이 7,839MiB까지 차올랐다. `face_size=512`가 중요하다.

### VRAM 주의: 기본 설정에서는 OOM 크래시가 난다

- 기본 설정으로 어안 4대를 바로 스폰하면 Vulkan OOM
  (`VulkanMemory.cpp Out Of Memory`, 128~256MB 할당 실패)으로 서버가
  세그폴트했다. 2회 재현.
- 기동 옵션에 텍스처 스트리밍 풀 제한을 넣으면 안정됐다:
  `-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000`
  이 조건에서 어안 4대 VRAM 약 6.4GiB/8GiB. 단, 초기 단계에서 일시적으로
  7,839MiB까지 차오른 적이 있어 여유는 크지 않다.
- 즉 8GiB에서 쓸 수는 있지만 기본값 그대로는 불안정하고, 위 옵션이 사실상 필수다.

### ray-traced lens `sensor.camera.rt_lens`

- kannala_brandt 190°, 1280×720, samples_per_pixel 8, **1대**에서
  Vulkan OOM으로 서버 크래시. 스트리밍 풀 제한 후에도 동일하게 OOM.
- 이 GPU(8GiB)에서는 rt_lens를 쓸 수 없다고 판단한다. 더 낮은 해상도/
  샘플 수는 시도하지 않았다(미검증).

## 0.9.16 + 큐브맵 재투영과의 비교 (판단 재료)

| | 0.9.16 큐브맵 재투영 | 1.0 공식 어안 |
|---|---|---|
| 어안 4대 수집 속도 | 약 4 FPS (249ms, 재투영 별도 약 240ms/장) | 약 3.1 FPS (327ms, 재투영 불필요) |
| VRAM | 5,753MiB | 약 6,400MiB (풀 제한 시), 기본값 OOM |
| 이미지 | 등거리 원형 가정, 55.8% 검은 영역 | 풀프레임 어안, 검은 영역 없음 |
| 렌더 품질 | UE4 Low | UE5.8 Low (Lumen 등) |
| 안정성 | 검증 완료, 크래시 없음 | 풀 제한 옵션 필수, rt_lens 불가 |

속도는 비슷하고, 1.0은 공식 어안이라 재투영 코드와 매핑 캐시 작업이
필요 없어지며 이미지가 풀프레임이다. 대신 VRAM 여유가 줄고 UE5 전환
비용(collect.py 등 클라이언트 1.0 대응)이 생긴다. 최종 선택은 Lee 결정.

## 미검증

- 움직이는 차량·교통 상황에서의 수집 안정성, 장시간 수집 시 VRAM 추이
- rt_lens 저해상도/저샘플 동작 여부
- Town12/Town15 등 다른 맵, Epic 품질
- collect.py의 1.0 클라이언트 대응 (API 차이 확인 필요)

## 종료 확인

검증 후 CARLA 프로세스 없음, GPU 532MiB/0% 복귀 확인.
스크립트: 프로젝트 `verify_carla10.py` (서버 `~/carla-work/verify_carla10*.py`).
