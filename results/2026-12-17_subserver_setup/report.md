# 서브 서버 CARLA 셋업 — 설치만 완료, GPU 검증 대기 (2026-12-17)

Lee 결정으로 서브 서버(호스트명 마스킹, 계정 suhlee)에 설치만 먼저 하고,
GPU 검증은 GPU가 비면 나중에 한다. 설치 중 다른 사용자가 GPU를
100% 사용 중이었고(학습 프로세스 2개, VRAM 56,758MiB/73,415MiB),
우리 작업은 GPU 프로세스를 만들지 않았다. 종료 시점에도 같은
프로세스 2개만 그대로였다.

## 서브 사양 (12:05 확인)

- GPU: NVIDIA RTX PRO 5000 72GB Blackwell (메인 8GiB 대비 훨씬 큼)
- CPU: AMD Ryzen 9 9950X3D 16코어/32스레드, 설치 중 load 약 2.0–3.6
- RAM 59GiB, 디스크 여유 설치 전 약 1,008G → 설치 후 약 980G
- OS Ubuntu 26.10, 시스템 Python 3.14.8

## 설치 완료

- CARLA 1.0 공식 tarball 다운로드 완료
  (https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz,
  14,097,432,298 bytes로 메인 설치 기록과 정확히 일치),
  `~/carla-work/carla10/` 보관, `~/carla-1.0/Carla-1.0-Linux-Shipping`
  압축 해제 완료 (15G). nice/ionice 낮은 우선순위로 진행.
- Python 3.12: 시스템에 없어 uv를 사용자 영역(~/.local/bin)에 설치하고
  CPython 3.12.16을 받아 `~/carla-work/venv10` 생성. sudo 미사용.
- 동봉 wheel `carla-1.0-cp312` + numpy/pillow/pyyaml 설치,
  `import carla` 확인, `collect.py --help` 동작 확인.
- 프로젝트 코드: GitHub private 저장소 suhlee/reality-view-carla에서
  직접 clone 성공 (`~/carla-work/reality-view-carla`, HEAD 99f6c70).

## 남은 검증 (GPU 빌 때)

1. 다른 사용자 없음 + CPU/GPU 둘 다 여유 확인 (Lee 규칙).
2. CARLA 1.0 기동 (72GB라 PoolSize 제한 없이도 가능할 것으로 보이나
   미검증; rt_lens도 시도 가능).
3. collect.py 짧은 수집 + 프레임 일치 확인.
4. CARLA 종료 + GPU 복귀 확인.
5. 모델 가중치(DINOv2/DA3/SAM2.1/SDXL)는 아직 없음 — 필요 시 별도 결정.
