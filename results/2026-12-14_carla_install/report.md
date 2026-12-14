# CARLA 0.9.16 메인 서버 설치·실행 검증 (2026-12-14)

## 결론

Lee의 메인 서버 `main-server`에 CARLA 0.9.16을 설치했고, 실제 서버 실행과 클라이언트 접속, 차량 스폰, 카메라 프레임 수신, 프로젝트 `collect.py` 5프레임 수집까지 검증했다. GPU 임대는 필요하지 않다. 검증 후 CARLA 서버 프로세스는 종료했다.

## 서버 환경

- Ubuntu 26.04.1 LTS (CARLA 공식 지원 20.04/22.04 밖이지만 네이티브 바이너리가 그대로 실행됨)
- Intel Xeon E5-2687W v4 24스레드, RAM 184GiB, 디스크 여유 설치 전 237G → 설치 후 210G
- NVIDIA RTX 3070 Ti 8GiB, 드라이버 580.196.07
- 검증 당시 서버 load average 약 13 (다른 빌드 작업 병행 중이었음)

## 설치 위치와 구성

- CARLA 본체: `~/carla-0.9.16` (약 19G, VERSION 0.9.16 확인)
- 작업 폴더: `~/carla-work` (약 8.1G, 다운로드 tar.gz 8,346,095,504바이트 포함)
  - Python 환경: `~/carla-work/.venv` — uv로 만든 Python 3.12.13, `carla==0.9.16`, `numpy==2.5.5`
  - `verify.py`, `collect.py`(프로젝트 복사본), `run_verify.sh`, `verify.log`, `carla-server.log`
  - 수집 결과: `~/carla-work/collect-test/frame_000000` ~ `frame_000004`
- 다운로드: 공식 배포 미러 `https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.16.tar.gz` (8.3GB). `downloads.carlasim.com`은 속도가 약 1MB/s로 느려 미러로 전환했고, 4분할 병렬 다운로드 후 최종 크기가 공식 content-length와 정확히 일치함을 확인했다. 추가 맵 패키지는 받지 않았다.
- sudo·시스템 패키지 설치 없이 사용자 홈 범위에서 완료했다.

## 실행 명령

```bash
cd ~/carla-0.9.16
DISPLAY=:0 ./CarlaUE4.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound
```

클라이언트:

```bash
cd ~/carla-work
.venv/bin/python verify.py
.venv/bin/python collect.py --frames 5 --out ~/carla-work/collect-test
```

## 검증 결과

- `ldd` 부족 라이브러리 없음 (Ubuntu 26.04에서 추가 조치 불필요)
- CARLA 서버 포트 2000 오픈까지 약 10초
- 클라이언트/서버 버전 모두 0.9.16, 기본 맵 `Carla/Maps/Town10HD_Opt`
- `vehicle.tesla.model3` 스폰 성공, RGB 카메라 640×360 프레임 수신 성공 (`verify_frame.png` 549K)
- `collect.py` 실제 CARLA 실행 성공: 어안 근사 4카메라(FOV 190 + 렌즈 왜곡 속성) + GT 카메라, 1280×720, 동기 모드 20FPS로 5프레임 수집. 프레임마다 front/rear/left/right/gt PNG(약 1.5~2.1M)와 meta.json 생성, 프레임 일치 assert 통과
- 수집 중 GPU 메모리 사용 약 6,128MiB / 8,192MiB (Low 품질, 카메라 5대 1280×720)
- 검증 후 CARLA 프로세스 종료 확인 (`pgrep CarlaUE4` 없음, GPU 메모리 약 1,160MiB로 복귀)

## 남은 문제·주의

- 어안 근사(FOV 190 + lens_k 등)가 실제 어안을 얼마나 재현하는지는 이미지 육안/정량 평가가 아직 필요하다. 수집된 PNG를 확인하는 것이 다음 단계다.
- Low 품질 기준 검증이다. Epic 품질이나 해상도를 올리면 VRAM 8GiB가 빠듯할 수 있다.
- 서버에서 다른 빌드가 돌 때는 load가 높아 remote agent 응답이 수 분씩 지연됐다. 대용량 다운로드 중에는 에이전트 heartbeat가 끊겼다 회복됐다. CARLA 수집 작업은 서버 부하가 낮을 때 돌리는 편이 좋다.
- `~/carla-work/CARLA_0.9.16.tar.gz`(8.3G)는 재설치용으로 남겨 뒀다. 디스크가 필요하면 지워도 된다.
