#!/usr/bin/env python3
"""geo_pose 단위 테스트 (순수 함수만, 서버/모델 불필요)."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_pose import VARIANTS, apply_pose_error, ego_box_keep


def test_zero_error_identity():
    pts = np.array([[1.0, 2.0, 0.5], [-3.0, 0.0, 1.0]])
    assert np.allclose(apply_pose_error(pts, 20, 0.0, 0.0), pts)
    assert np.allclose(apply_pose_error(pts, 0, 2.0, 1.0), pts)


def test_yaw_rotation():
    pts = np.array([[10.0, 0.0, 0.0]])
    out = apply_pose_error(pts, 20, 90.0, 0.0)
    assert np.allclose(out[0], [0.0, 10.0, 0.0], atol=1e-9)
    # lag 절반이면 각도 절반
    out = apply_pose_error(pts, 10, 90.0, 0.0)
    assert np.allclose(out[0], [10 / math.sqrt(2), 10 / math.sqrt(2), 0.0])


def test_lat_scaling():
    pts = np.array([[5.0, 1.0, 0.0]])
    assert np.allclose(apply_pose_error(pts, 20, 0.0, 0.3)[0],
                       [5.0, 1.3, 0.0])
    assert np.allclose(apply_pose_error(pts, 5, 0.0, 0.3)[0],
                       [5.0, 1.075, 0.0])


def test_input_not_mutated():
    pts = np.array([[1.0, 2.0, 0.0]])
    apply_pose_error(pts, 20, 1.0, 0.3)
    assert np.allclose(pts, [[1.0, 2.0, 0.0]])


def test_ego_box_keep():
    pts = np.array([[0.0, 0.0, 0.5],   # 차체 안 -> 제외
                    [10.0, 0.0, 0.5],  # 밖 -> 유지
                    [0.0, 0.0, 2.0]])  # 차체 위 -> 유지
    assert list(ego_box_keep(pts)) == [False, True, True]


def test_variants_monotonic():
    assert VARIANTS["base"] == (0.0, 0.0)
    assert VARIANTS["yaw05"][0] < VARIANTS["yaw1"][0] < VARIANTS["yaw2"][0]
    assert VARIANTS["lat01"][1] < VARIANTS["lat03"][1] < VARIANTS["lat10"][1]
    assert VARIANTS["combo_good"] == (0.5, 0.1)
    assert VARIANTS["combo_bad"] == (2.0, 1.0)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "ok")
    print("all ok")
