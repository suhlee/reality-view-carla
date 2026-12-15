#!/usr/bin/env python3
"""temporal.py 단위 테스트 (CARLA 불필요). 실행: python3 tests/test_temporal.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bev  # noqa: E402
import temporal  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


cams = bev.load_rig(os.path.join(ROOT, "rig.yaml"))  # surface 기본
seen, footprint, xx, yy = temporal.seen_mask(cams)

# 1. surface rig: 차체 밖 지면은 거의 전부 보임, footprint는 관측 아님
radius = np.hypot(xx, yy)
check("footprint 미관측", not seen[footprint].any())
near = ~footprint & (radius < 3)
check("0-3m seen > 95%", seen[near].mean() > 0.95, f"{seen[near].mean():.3f}")

# 2. 기존 rig는 앞뒤 가림 띠만큼 seen이 surface보다 적음
legacy = bev.load_rig(os.path.join(ROOT, "rig.yaml"), "cameras")
seen_legacy, _fp, _x, _y = temporal.seen_mask(legacy)
check("기존 rig seen < surface seen", seen_legacy.sum() < seen.sum(),
      f"{seen_legacy.sum()} < {seen.sum()}")

# 3. 자세 유도: 카메라 월드 위치에서 전방/오른쪽 복원 (yaw 30도 가정)
pos0, basis0 = temporal.pose_from_yaw(10.0, 20.0, 30.0)
rig_xy = {"front": (2.4, 0.0), "rear": (-2.4, 0.0),
          "left": (0.0, -1.0), "right": (0.0, 1.0)}
meta = {"ego_location": {"x": 10.0, "y": 20.0, "z": 0.0},
        "cameras": {n: {"location": {"x": float((pos0 + basis0 @ np.array(p))[0]),
                                     "y": float((pos0 + basis0 @ np.array(p))[1]),
                                     "z": 1.0}}
                    for n, p in rig_xy.items()}}
pos1, basis1 = temporal.pose_from_meta(meta)
check("자세 유도 위치", np.allclose(pos0, pos1))
check("자세 유도 basis", np.allclose(basis0, basis1, atol=1e-9))

# 4. warp 항등: 같은 자세면 이미지 그대로
img = (np.random.default_rng(0).random((600, 600, 3)) * 255).astype(np.uint8)
warped, valid = temporal.warp_to_current(img, pos0, basis0, pos0, basis0)
check("warp 항등", valid.all() and np.abs(warped - img).max() < 1.0)

# 5. 전진 5m warp: 마커가 BEV에서 뒤로 5m(100px) 이동
marker = np.zeros((600, 600, 3), dtype=np.uint8)
marker[200, 300] = (255, 0, 0)  # x=(300-200)*0.05... 행200 -> x=5.025m
pos_fwd, basis_fwd = temporal.pose_from_yaw(15.0, 20.0, 30.0)
# 같은 방향으로 전방 5m 이동한 자세 (월드 변위 = 5*fwd)
pos_fwd = pos0 + 5.0 * basis0[:, 0]
warped, valid = temporal.warp_to_current(marker, pos0, basis0, pos_fwd, basis0)
peak = np.unravel_index(np.argmax(warped[:, :, 0]), warped.shape[:2])
check("전진 warp 마커 이동 100px", abs(peak[0] - 300) <= 1 and abs(peak[1] - 300) <= 1,
      f"peak={peak}")

# 6. 누적 채움: 합성 BEV로 전진하며 차 밑(footprint)이 과거 관측으로 채워짐
images = {n: bev.render_synthetic(cams[n]) for n in bev.CAMERA_NAMES}
bev_img, _cov, _x, _y, _fp = bev.make_bev(images, cams, body_render=False)
acc = temporal.TemporalAccumulator(decay=0.9)
pos, basis = temporal.pose_from_yaw(0.0, 0.0, 0.0)
m0 = acc.update(bev_img, seen, pos, basis)
check("첫 프레임 footprint 미관측", not acc.observed[footprint].any())
for step in range(1, 21):  # 0.5m씩 10m 전진 (같은 합성 장면 재사용)
    pos, basis = temporal.pose_from_yaw(step * 0.5, 0.0, 0.0)
    m = acc.update(bev_img, seen, pos, basis)
zones = temporal.zone_metrics(seen, acc.observed, footprint, xx, yy)
check("전진 후 footprint 누적 관측 > 80%",
      zones["footprint_under_body"]["accumulated_seen_pct"] > 80,
      str(zones["footprint_under_body"]))
check("채움 셀 존재", m["filled_cells"] > 0, str(m["filled_cells"]))
check("정합 오차 계산됨", m["overlap_mae"] is not None, str(m["overlap_mae"]))

# 7. 회전 warp: 90도 회전 시 마커 위치 변환
pos_r, basis_r = temporal.pose_from_yaw(10.0, 20.0, 120.0)
warped, valid = temporal.warp_to_current(marker, pos0, basis0, pos_r, basis_r)
check("회전 warp 유효 영역 존재", valid.mean() > 0.3, f"{valid.mean():.2f}")

passed = sum(ok for _n, ok in checks)
print(f"\n{passed}/{len(checks)} passed")
sys.exit(0 if passed == len(checks) else 1)
