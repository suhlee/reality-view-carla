#!/usr/bin/env python3
"""geo_night_ped 순수 함수 단위 테스트."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from geo_night_ped import scene_summary, select_indices


def test_select_indices_gap_and_range():
    scores = {10: 9999, 50: 100, 55: 90, 120: 80, 200: 70,
              300: 9999}
    # 범위 밖(10, 300) 제외, 50과 55는 간격 50 미만이라 하나만.
    assert select_indices(scores) == [50, 120, 200]


def test_select_indices_fewer_than_count():
    assert select_indices({100: 5}) == [100]
    assert select_indices({}) == []


def test_scene_summary_means():
    rows = [{"ssim": 0.5, "coverage": 0.98},
            {"ssim": 0.6, "coverage": 1.0}]
    s = scene_summary(rows)
    assert s["ssim"] == 0.55
    assert s["coverage"] == 0.99
    assert scene_summary([]) == {}


if __name__ == "__main__":
    test_select_indices_gap_and_range()
    test_select_indices_fewer_than_count()
    test_scene_summary_means()
    print("test_geo_night_ped 3/3")
