import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_stereo_overlap import (LOG_SCALES, NEIGHBORS,
                                log_median_depth, pick_best_scale)


class TestStereoOverlap(unittest.TestCase):
    def test_neighbors_adjacent(self):
        self.assertEqual(NEIGHBORS["front"], ("left", "right"))
        self.assertEqual(NEIGHBORS["left"], ("front", "rear"))

    def test_log_scales_include_one(self):
        self.assertLess(np.min(np.abs(LOG_SCALES)), 1e-6)
        self.assertAlmostEqual(float(LOG_SCALES[0]), -0.35, places=5)
        self.assertAlmostEqual(float(LOG_SCALES[-1]), 0.35, places=5)

    def test_pick_best_scale_prior(self):
        # 색상 비용이 평평하면 사전값(배율 1)이 이긴다.
        costs = np.zeros((1, len(LOG_SCALES)))
        best = pick_best_scale(costs, LOG_SCALES, lam=0.03)
        self.assertAlmostEqual(float(LOG_SCALES[best[0]]), 0.0,
                               places=5)

    def test_pick_best_scale_color_wins(self):
        # 색상 비용이 log 배율 0.2에서 크게 낮으면 그쪽을 고른다.
        costs = 0.05 + 2.0 * (LOG_SCALES - 0.2) ** 2
        best = pick_best_scale(costs[None], LOG_SCALES, lam=0.01)
        self.assertGreater(float(LOG_SCALES[best[0]]), 0.1)

    def test_log_median_depth(self):
        a = np.array([[4.0, np.nan]], dtype=np.float32)
        b = np.array([[9.0, 2.0]], dtype=np.float32)
        c = np.array([[np.nan, 8.0]], dtype=np.float32)
        out = log_median_depth([a, b, c])
        self.assertAlmostEqual(float(out[0, 0]), 6.0, places=4)
        self.assertAlmostEqual(float(out[0, 1]), 4.0, places=4)


if __name__ == "__main__":
    unittest.main()
