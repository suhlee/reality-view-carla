#!/usr/bin/env python3
"""bev.py 단위 테스트 (CARLA 불필요). 실행: python3 tests/test_bev.py"""

import os
import re
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bev  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


cams = bev.load_rig(os.path.join(ROOT, "rig.yaml"))  # 기본 surface

# 0. 기본 rig는 surface (2026-12-15 Lee 승인), 기존 rig는 옵션 보존
check("기본 rig surface front", np.allclose(cams["front"]["pos"], [2.40, 0, 0.75]),
      str(cams["front"]["pos"]))
legacy = bev.load_rig(os.path.join(ROOT, "rig.yaml"), "cameras")
check("기존 rig 옵션 보존", np.allclose(legacy["front"]["pos"], [2.0, 0, 1.5]),
      str(legacy["front"]["pos"]))

# 1. rig.yaml cameras_surface ↔ collect.py RIGS["surface"] 좌표 일치
#    (collect.py는 carla import라 텍스트 파싱: surface 블록에서 찾는다)
src = open(os.path.join(ROOT, "collect.py")).read()
surface_src = src.split('"surface": {', 1)[1]
for name in bev.CAMERA_NAMES:
    m = re.search(rf'"{name}": \(([\d., -]+)\)', surface_src)
    vals = [float(v) for v in m.group(1).split(",")]
    cam = cams[name]
    mine = [*cam["pos"], cam["pitch"], cam["yaw"], cam["roll"]]
    check(f"surface rig↔collect {name}", np.allclose(vals, mine), f"{vals} vs {mine}")
check("collect 기본 rig surface", 'default="surface"' in src, "")

# 2. 광축 위 점은 이미지 중심에 투영
for name in bev.CAMERA_NAMES:
    cam = cams[name]
    f, _r, _u = bev.camera_axes(cam["pitch"], cam["yaw"], cam["roll"])
    uv, depth, valid = bev.project((cam["pos"] + 10 * f)[None, :], cam)
    check(f"{name} 광축 중심 투영",
          valid[0] and abs(uv[0, 0] - 640) < 1e-6 and abs(uv[0, 1] - 360) < 1e-6,
          f"uv={uv[0]} depth={depth[0]:.2f}")

# 3. pitch=-90 카메라는 수직 하방 (CARLA 관례)
f, _r, _u = bev.camera_axes(-90, 0, 0)
check("pitch=-90 수직 하방", np.allclose(f, [0, 0, -1], atol=1e-9), f"f={f}")

# 4. 뒤쪽 점은 invalid
uv, depth, valid = bev.project(np.array([[-5.0, 0.0, 0.0]]), cams["front"])
check("전방 카메라 뒤쪽 점 invalid", not valid[0], f"depth={depth[0]:.2f}")

# 4b. 어안: 카메라 바로 아래 바닥(theta=80도)도 valid (핀홀이면 invalid)
uv, depth, valid = bev.project(np.array([[2.4, 0.0, 0.0]]), cams["front"])
check("어안 근거리(전방 카메라 아래쪽 바닥) valid", valid[0], f"uv={uv[0]}")
check("rig 모델 어안 190도", cams["front"].get("model") == "fisheye_equidistant"
      and cams["front"]["fov_deg"] == 190, str(cams["front"].get("model")))

# 4c. 풀프레임 f: 렌즈 원 지름=이미지 높이, f=(360)/(95도 rad).
# 실제 수집 프레임 BEV로 확인된 해석 (가로 span 해석은 차선이 어긋남).
import math as _math
check("풀프레임 frame_type", cams["front"].get("frame_type") == "full_frame",
      str(cams["front"].get("frame_type")))
check("풀프레임 fisheye_f", abs(bev.fisheye_f(cams["front"])
      - 360.0 / _math.radians(95.0)) < 1e-9, f"f={bev.fisheye_f(cams['front']):.2f}px")
# 광축에서 수평 95도 방향 점: u=640+f*rad(95)=1000, full_frame에서는 valid
_f, _r, _u = bev.camera_axes(cams["front"]["pitch"], cams["front"]["yaw"], 0)
_dir = _math.cos(_math.radians(95)) * _f + _math.sin(_math.radians(95)) * _r
uv, _d, valid = bev.project((cams["front"]["pos"] + 10 * _dir)[None, :], cams["front"])
check("수평 95도 -> u=1000 valid", valid[0] and abs(uv[0, 0] - 1000) < 1.0
      and abs(uv[0, 1] - 360) < 1e-6, f"uv={uv[0]}")
# theta=120도 점도 full_frame 프레임 안이면 valid, circular에서는 invalid
_dir120 = _math.cos(_math.radians(120)) * _f + _math.sin(_math.radians(120)) * _r
uv, _d, valid = bev.project((cams["front"]["pos"] + 10 * _dir120)[None, :], cams["front"])
check("full_frame theta=120도 valid", valid[0], f"uv={uv[0]}")
_circ = {**cams["front"], "frame_type": "circular"}
check("circular fisheye_f 동일", bev.fisheye_f(_circ) == bev.fisheye_f(cams["front"]),
      f"f={bev.fisheye_f(_circ):.2f}px")
uv, _d, valid = bev.project((cams["front"]["pos"] + 10 * _dir120)[None, :], _circ)
check("circular theta=120도 invalid", not valid[0], f"uv={uv[0]}")

# 4d. ego 차체 렌더링 (Model3 치수): footprint가 회색 마스크가 아니라
#     차체 색으로 덮이고, footprint 밖은 건드리지 않는다
_blank = np.full((600, 600, 3), 100, dtype=np.uint8)
_drawn = bev.draw_ego_body(_blank, extent=15.0, res=0.05)
check("차체 렌더링 중심(루프) 색", tuple(_drawn[300, 300]) != (100, 100, 100)
      and tuple(_drawn[300, 300]) != (60, 60, 70), str(_drawn[300, 300]))
# 전방 끝(x=2.2) 픽셀은 차체, 차체 밖(x=3.5)은 원본 유지
_row = lambda x: int((15.0 - x) / 0.05)
check("차체 전방부 렌더링", tuple(_drawn[_row(2.2), 300]) != (100, 100, 100),
      str(_drawn[_row(2.2), 300]))
check("차체 밖 미변경", tuple(_drawn[_row(3.5), 300]) == (100, 100, 100),
      str(_drawn[_row(3.5), 300]))
check("footprint 치수 Model3 bbox", abs(bev.FOOTPRINT["x_max"] - 2.347) < 1e-9
      and abs(bev.FOOTPRINT["y_max"] - 0.925) < 1e-9, str(bev.FOOTPRINT))

# 5. 합성 검증 전체 실행: 마커 오차·커버리지
with tempfile.TemporaryDirectory() as tmp:
    report = bev.run_synthetic(os.path.join(ROOT, "rig.yaml"), tmp)
    check("합성 검증 checks 전부 통과", report["passed"] == report["total"],
          f"{report['passed']}/{report['total']}")
    errs = [m["error_m"] for m in report["markers"] if m["found"]]
    check("마커 최대 오차 < 0.20m", max(errs) < 0.20, f"max={max(errs)}m")
    for fname in ("bev.png", "coverage.png", "report.json",
                  "synth_front.png", "synth_rear.png", "synth_left.png", "synth_right.png"):
        check(f"산출물 {fname}", os.path.exists(os.path.join(tmp, fname)))

passed = sum(ok for _n, ok, _d in checks)
print(f"\n{passed}/{len(checks)} passed")
sys.exit(0 if passed == len(checks) else 1)
