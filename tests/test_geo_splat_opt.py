import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),
                     "CUDA 필요")
class TestSplatVariant(unittest.TestCase):
    def _points(self):
        rng = np.random.default_rng(0)
        n = 20000
        points = np.stack([
            rng.uniform(-5, 25, n),
            rng.uniform(-12, 12, n),
            rng.uniform(0, 4, n)], axis=1).astype(np.float32)
        colors = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        return points, colors

    def test_cap6_matches_explicit_both_cap6_splat(self):
        # 기본은 triton_fused라 기존 both_cap6 비교는 명시한다.
        from geo_nosem import splat_gpu_offset
        from geo_splat_opt import splat_variant
        points, colors = self._points()
        img0, hole0, _z0 = splat_gpu_offset(
            points, colors, 2.0, cap=6, preagg=None)
        img1, hole1, _z1, stats = splat_variant(points, colors, 6, None)
        self.assertLess(np.abs(img0.astype(int)
                               - img1.astype(int)).mean(), 0.15)
        self.assertGreater((hole0 == hole1).mean(), 0.999)
        self.assertEqual(stats["n_aggregated"], stats["n_projected"])

    def test_default_splat_matches_preagg_mean_cap4_variant(self):
        import geo_nosem
        import geo_splat_opt
        from geo_nosem import splat_gpu_offset
        from geo_splat_opt import splat_variant
        self.assertIs(geo_splat_opt._preaggregate,
                      geo_nosem.preaggregate_points)
        points, colors = self._points()
        img0, hole0, _z0 = splat_gpu_offset(points, colors, 2.0)
        img1, hole1, _z1, stats = splat_variant(
            points, colors, 4, "mean")
        self.assertLess(np.abs(img0.astype(int)
                               - img1.astype(int)).mean(), 0.15)
        self.assertGreater((hole0 == hole1).mean(), 0.999)
        self.assertLessEqual(stats["n_aggregated"],
                             stats["n_projected"])

    def test_preagg_reduces_points(self):
        from geo_splat_opt import splat_variant
        points, colors = self._points()
        for mode in ("mean", "near", "bin"):
            img, hole, _z, stats = splat_variant(
                points, colors, 6, mode)
            self.assertEqual(img.shape, (432, 768, 3))
            self.assertLessEqual(stats["n_aggregated"],
                                 stats["n_projected"])
            self.assertFalse(hole.all())

    def test_pick_winner_prefers_fast_within_tolerance(self):
        from geo_splat_opt import pick_winner
        summaries = {
            "both_cap6": {"ssim_mean": 0.5035,
                          "coverage_mean": 0.9859,
                          "splat_ms_median": 128.0},
            "cap4": {"ssim_mean": 0.5030,
                     "coverage_mean": 0.9845,
                     "splat_ms_median": 90.0},
            "cap3": {"ssim_mean": 0.5000,
                     "coverage_mean": 0.9800,
                     "splat_ms_median": 60.0},
        }
        self.assertEqual(pick_winner(summaries), "cap4")


if __name__ == "__main__":
    unittest.main()
