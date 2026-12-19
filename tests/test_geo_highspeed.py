#!/usr/bin/env python3
"""geo_highspeed 단위 테스트 (CARLA/GPU 없이 실행)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo_highspeed import (moving_region_mae, sharpness, speed_kmh,
                           variant_metrics, yaw_rate_deg_s)


class TestGeoHighspeed(unittest.TestCase):
    def test_speed_kmh(self):
        meta = {"ego_velocity": {"x": 10.0, "y": 0.0, "z": 0.0}}
        self.assertAlmostEqual(speed_kmh(meta), 36.0)

    def test_yaw_rate_wrap(self):
        a = {"ego_rotation": {"yaw": 179.0}}
        b = {"ego_rotation": {"yaw": -179.0}}
        self.assertAlmostEqual(yaw_rate_deg_s(a, b, dt=0.1), 20.0)

    def test_moving_region_mae(self):
        prev = np.zeros((4, 4, 3), dtype=np.uint8)
        gt = prev.copy()
        gt[:, :2] = 100  # 왼쪽 절반만 크게 변함
        render = gt.copy()
        render[:, :2] = 80  # 움직임 영역 오차 20
        render[:, 2:] = 50  # 정지 영역 오차는 세지 않음
        mae, frac = moving_region_mae(render, gt, prev)
        self.assertAlmostEqual(mae, 20.0)
        self.assertAlmostEqual(frac, 0.5)

    def test_moving_region_empty(self):
        img = np.zeros((4, 4, 3), dtype=np.uint8)
        mae, frac = moving_region_mae(img, img, img)
        self.assertTrue(np.isnan(mae))
        self.assertEqual(frac, 0.0)

    def test_variant_metrics_lag(self):
        # 렌더가 GT보다 한 프레임 뒤처진 경우 lag1 SSIM이 더 높아야 함
        rng = np.random.default_rng(0)
        gts = [(rng.random((64, 64, 3)) * 255).astype(np.uint8)
               for _ in range(6)]
        renders = [gts[0]] + gts[:-1]
        m = variant_metrics(renders, gts)
        self.assertGreater(m["ssim_vs_gt_lag1"],
                           m["ssim_current_same_frames"])

    def test_sharpness_flat_zero(self):
        img = np.full((8, 8, 3), 128, dtype=np.uint8)
        self.assertEqual(sharpness(img), 0.0)


if __name__ == "__main__":
    unittest.main()
