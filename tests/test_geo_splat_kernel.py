import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),
                     "CUDA 필요")
class TestSplatKernelVariant(unittest.TestCase):
    def _points(self):
        rng = np.random.default_rng(0)
        n = 20000
        points = np.stack([
            rng.uniform(-5, 25, n),
            rng.uniform(-12, 12, n),
            rng.uniform(0, 4, n)], axis=1).astype(np.float32)
        colors = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        return points, colors

    def test_variants_match_base_loop(self):
        from geo_splat_kernel import splat_kernel_variant
        points, colors = self._points()
        img0, hole0, _z0, stats0 = splat_kernel_variant(
            points, colors, "base_loop")
        for name in ("nosync_loop", "expand_group", "triton_fused"):
            img1, hole1, _z1, stats1 = splat_kernel_variant(
                points, colors, name)
            self.assertEqual(img1.shape, (432, 768, 3), name)
            self.assertLess(
                np.abs(img0.astype(int) - img1.astype(int)).mean(),
                0.15, name)
            self.assertGreater((hole0 == hole1).mean(), 0.999, name)
            self.assertEqual(stats1["n_aggregated"],
                             stats0["n_aggregated"], name)

    def test_pick_winner_prefers_fast_within_tolerance(self):
        from geo_splat_kernel import pick_winner
        summaries = {
            "base_loop": {"ssim_mean": 0.5091,
                          "coverage_mean": 0.9858,
                          "splat_ms_median": 66.7},
            "nosync_loop": {"ssim_mean": 0.5091,
                            "coverage_mean": 0.9858,
                            "splat_ms_median": 30.0},
            "triton_fused": {"ssim_mean": 0.5050,
                             "coverage_mean": 0.9858,
                             "splat_ms_median": 10.0},
        }
        self.assertEqual(pick_winner(summaries), "nosync_loop")


if __name__ == "__main__":
    unittest.main()
