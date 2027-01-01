#!/usr/bin/env python3
"""Append short-term goal record to main/sub1/sub2 queues. Run on main server."""
import subprocess, sys

TEXT = """
---
## 단기 목표: 관측/미관측 분리 + 미관측은 시맨틱·인스턴스·actor box로 생성 (Lee 지시 2027-01-01 12:18 KST)

- 단기 목표는 보이는 곳(관측 영역)과 안 보이는 곳(미관측 영역)을 분리하는 것이다.
- 보이는 곳은 카메라+깊이로 실제로 본 영역이므로 고정 복사하고, 생성기가 건드리지 않는다. ego Model3는 따로 렌더링해 합성한다.
- 안 보이는 곳(hole+boundary 띠)만 생성한다. 미관측 생성에는 진단 입력 중 필수 3종을 모두 쓴다: ① 시맨틱(픽셀마다 종류·위치: 도로/차선/차량/보행자/구조물/식생/하늘 등), ② 인스턴스(개별 물체 ID·경계, 붙은 물체 구분), ③ actor box(개체별 3D 상자 위치·크기·방향·속도).
- 세 입력은 한 채널로 섞어 붙이지 않고 각각 전용 인코더/branch로 분리해 조건 채널을 나눈다. raw/geometry/pose 등 기존 branch와도 채널을 분리한다.
- 판정: 조건별 remove/far-shuffle/perturbation 대조와 세 조건 동시 제거/섞기 대조를 두고, fusion이 remove와 far-shuffle을 모두 이길 때만 해당 입력 사용 증거로 인정한다. 전체 대표15/표시50과 별도로 hole/boundary SSIM·엣지를 보고한다.
- 경계: 시맨틱·인스턴스·actor box는 CARLA 진단 정보이므로 진단 arm 전용이며 본선 채택 근거로 쓰지 않는다. 본선 RGB+깊이 판정은 진단 제외 팔과 분리해 보고한다. 캐시가 없으면 부분·대체 데이터로 실행하지 말고 막힘으로 기록한다.
- 기존 공통 원칙 유지: 생성 있으면 층 주입 ON/OFF 둘 다, 토큰 붕괴 방지 본학습 전 진단(cosine/gradient/entropy/overfit/far-shuffle gap), 게이트 ΔSSIM ≥ +0.01·엣지 유지 ≥80%·표시50 하락 없음, 결과가 안 좋으면 왜 안 됐는지와 무엇이 필요한지(예: 시맨틱·진단 입력을 어디에 추가하면 좋아질 수 있는지) 함께 보고.
- 실행 중인 팔은 중단하지 않고, 다음 팔/다음 항목부터 적용한다.
"""

TARGETS = [
    ("MAIN", None, "/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md"),
    ("SUB1", "sub1", "/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md"),
    ("SUB2", "sub2", "/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md"),
]

MARKER = "단기 목표: 관측/미관측 분리"

for name, host, path in TARGETS:
    if host is None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(TEXT)
        out = subprocess.run(["grep", "-n", MARKER, path], capture_output=True, text=True)
        total = subprocess.run(["wc", "-l", path], capture_output=True, text=True)
        print(name, out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "NOT FOUND", total.stdout.strip())
    else:
        # append via ssh stdin, then grep + wc
        cmd = f"cat >> {path} && grep -n '{MARKER}' {path} | tail -n 1 && wc -l {path}"
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
                           input=TEXT, capture_output=True, text=True)
        print(name, r.stdout.strip().replace("\n", " | "), r.stderr.strip())
        if r.returncode != 0:
            sys.exit(f"{name} append failed rc={r.returncode}")
print("DONE")
