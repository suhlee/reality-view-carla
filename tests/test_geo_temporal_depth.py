import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_temporal_depth import (VARIANTS, blend_depth, median_depth,
                                outlier_depth)


class TestTemporalDepth(unittest.TestCase):
    def test_variants_include_base(self):
        self.assertEqual(VARIANTS[0], "base")
        self.assertIn("median3", VARIANTS)

    def test_blend_gate_only_consistent(self):
        cur = np.array([[10.0, 10.0]], dtype=np.float32)
        warped = np.array([[10.0, 20.0]], dtype=np.float32)
        out, frac = blend_depth(cur, warped, 0.5)
        self.assertAlmostEqual(float(out[0, 0]), 10.0, places=4)
        # 비율 0.5는 gate 밖이라 현재 깊이 유지.
        self.assertAlmostEqual(float(out[0, 1]), 10.0, places=4)
        self.assertAlmostEqual(frac, 0.5)

    def test_blend_all_log_mean(self):
        cur = np.array([[4.0]], dtype=np.float32)
        warped = np.array([[16.0]], dtype=np.float32)
        out, frac = blend_depth(cur, warped, 0.5, gate=None)
        self.assertAlmostEqual(float(out[0, 0]), 8.0, places=3)
        self.assertAlmostEqual(frac, 1.0)

    def test_median3(self):
        cur = np.array([[10.0, 10.0]], dtype=np.float32)
        w1 = np.array([[12.0, np.nan]], dtype=np.float32)
        w2 = np.array([[30.0, np.nan]], dtype=np.float32)
        out, _ = median_depth(cur, [w1, w2])
        self.assertAlmostEqual(float(out[0, 0]), 12.0, places=3)
        self.assertAlmostEqual(float(out[0, 1]), 10.0, places=4)

    def test_outlier_replace(self):
        cur = np.array([[10.0, 30.0]], dtype=np.float32)
        warped = np.array([[11.0, 12.0]], dtype=np.float32)
        out, frac = outlier_depth(cur, warped)
        self.assertAlmostEqual(float(out[0, 0]), 10.0, places=4)
        self.assertAlmostEqual(float(out[0, 1]), 12.0, places=4)
        self.assertAlmostEqual(frac, 0.5)


if __name__ == "__main__":
    unittest.main()
