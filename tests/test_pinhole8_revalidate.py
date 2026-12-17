"""pinhole8_revalidate 프레임 선택 단위 테스트."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinhole8_revalidate import ego_movement, select_frames


def test_select_by_distance():
    log = [{"frame": i, "x": float(i), "y": 0.0, "yaw": 0.0}
           for i in range(200)]
    assert select_frames(log) == [20, 24, 28, 32, 36, 40, 44, 48, 52]


def test_select_by_yaw():
    log = [{"frame": i, "x": 0.0, "y": 0.0, "yaw": float(i * 2)}
           for i in range(200)]
    assert select_frames(log) == [20, 28, 36, 44, 52, 60, 68, 76, 84]


def test_stuck_ego_few_frames():
    log = [{"frame": i, "x": 0.0, "y": 0.0, "yaw": 0.0}
           for i in range(200)]
    assert select_frames(log) == [20]


def test_ego_movement():
    log = [{"frame": i, "x": float(i), "y": 0.0, "yaw": 0.0}
           for i in range(10)]
    assert ego_movement(log) == 9.0
