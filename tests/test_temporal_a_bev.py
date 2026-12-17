#!/usr/bin/env python3
"""temporal_a_bev 단위 테스트 (CARLA/GPU 불필요).

실행: python3 tests/test_temporal_a_bev.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import temporal  # noqa: E402
import temporal_a_bev as tab  # noqa: E402

checks = []


def check(name, ok, detail=""):
    checks.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


N = tab.BEV_N
pos0, basis0 = temporal.pose_from_yaw(0.0, 0.0, 0.0)

# 1. warp_float 항등
rng = np.random.default_rng(0)
arr = rng.random((N, N, 4))
warped, valid = tab.warp_float(arr, pos0, basis0, pos0, basis0)
check("warp 항등", valid.all() and np.abs(warped - arr).max() < 1e-9)

# 2. 전진 2.5m warp: 마커가 뒤로 10셀 이동
marker = np.zeros((N, N))
marker[40, 60] = 1.0     # x = 15-(40.5)*0.25 = 4.875m 전방
pos_fwd, _ = temporal.pose_from_yaw(2.5, 0.0, 0.0)
warped, _v = tab.warp_float(marker, pos0, basis0, pos_fwd, basis0)
peak = np.unravel_index(np.argmax(warped), warped.shape)
check("전진 warp 마커 10셀 이동", peak == (50, 60), f"peak={peak}")


def make_frame(feat_val, weight, dynamic=None):
    feat = np.full((N, N, 3), feat_val, dtype=float)
    gate = np.full((N, N), 0.1)
    gate_w = weight.copy()
    rgb = np.full((N, N, 3), 100.0)
    if dynamic is None:
        dynamic = np.zeros((N, N), dtype=bool)
    return feat, weight, gate, gate_w, rgb, dynamic


# 3. 현재 못 보는 셀(footprint 가정)이 과거 관측으로 채워진다
_xx, _yy, footprint = tab.cell_grid()
w_full = np.ones((N, N))
w_hole = w_full.copy()
w_hole[footprint] = 0.0
acc = tab.FeatureTemporalAccumulator(mask_dynamic=True)
out, filled, m = acc.update(*make_frame(1.0, w_full), pos0, basis0)
check("첫 프레임 채움 없음", filled.sum() == 0)
# 1m 전진, 현재 footprint는 미관측
pos1, _ = temporal.pose_from_yaw(1.0, 0.0, 0.0)
out, filled, m = acc.update(*make_frame(2.0, w_hole), pos1, basis0)
check("footprint 과거 관측으로 채움",
      filled[footprint].mean() > 0.9, f"{filled[footprint].mean():.2f}")
check("채워진 셀 특징은 과거 값", np.allclose(out["feat"][filled], 1.0))
check("현재 관측 셀은 현재 값",
      np.allclose(out["feat"][w_hole > 0], 2.0))
check("채움 나이 기록", m["filled_age_mean"] is not None)

# 4. 동적 마스킹: 떠난 차량 특징이 잔상으로 되살아나지 않는다
#    프레임1: 셀 A에 차량(동적, 특징 9), 프레임2: 같은 월드 위치가
#    미관측이 되면 마스킹 변형은 채우지 않고, 무마스킹은 잔상 채움.
dyn = np.zeros((N, N), dtype=bool)
dyn[50, 60] = True
feat1, w1, g1, gw1, rgb1, _ = make_frame(1.0, w_full)
feat1[50, 60] = 9.0
w2 = w_full.copy()
w2[54, 60] = 0.0        # 1m 전진 후 같은 월드 셀은 행 54
for mask_dyn, expect_ghost in ((True, 0), (False, 1)):
    acc = tab.FeatureTemporalAccumulator(mask_dynamic=mask_dyn)
    acc.update(feat1, w1, g1, gw1, rgb1, dyn, pos0, basis0)
    out, filled, m = acc.update(*make_frame(2.0, w2), pos1, basis0)
    check(f"잔상 셀 mask={mask_dyn}",
          m["ghost_cells"] == expect_ghost, f"ghost={m['ghost_cells']}")
    if mask_dyn:
        check("마스킹 시 차량 특징 미채움",
              not filled[54, 60] or out["feat"][54, 60, 0] != 9.0)
    else:
        check("무마스킹 시 차량 특징 잔상 채움",
              filled[54, 60] and out["feat"][54, 60, 0] == 9.0)

# 5. 현재 동적 셀은 출력에 그대로 유지 (차량 탐지 보존)
acc = tab.FeatureTemporalAccumulator(mask_dynamic=True)
acc.update(*make_frame(1.0, w_full), pos0, basis0)
feat2, _w, _g, _gw, _rgb, _d = make_frame(2.0, w_full)
feat2[50, 60] = 9.0
out, _f, _m = acc.update(feat2, w_full, g1, gw1, rgb1, dyn, pos0, basis0)
check("현재 차량 셀 출력 유지", out["feat"][50, 60, 0] == 9.0)
check("저장에는 차량 셀 제외", not acc.observed[50, 60]
      or acc.stored["feat"][50, 60, 0] != 9.0)

# 6. zone_coverage 기본 동작
cov = tab.zone_coverage(w_hole)
check("footprint 커버리지 0", cov["footprint_under_body"] == 0.0)
cov = tab.zone_coverage(w_full)
check("전체 커버리지 100", cov["radius_0-15m"] == 100.0)

passed = sum(checks)
print(f"\n{passed}/{len(checks)} passed")
sys.exit(0 if passed == len(checks) else 1)
