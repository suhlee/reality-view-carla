import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),
                     "CUDA 필요")
class TestSplatGpuOffset(unittest.TestCase):
    def test_matches_existing_soft_splat(self):
        from geo_render_opt import splat_gpu_offset
        from geo_splat import splat_soft
        rng = np.random.default_rng(0)
        n = 20000
        points = np.stack([
            rng.uniform(-5, 25, n),
            rng.uniform(-12, 12, n),
            rng.uniform(0, 4, n)], axis=1).astype(np.float32)
        colors = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        img0, hole0, z0 = splat_soft(points, colors, 2.0)
        # 기본은 preagg_mean_cap4라 기존 soft 스플랫 대조는
        # both_cap6(cap=6, 사전 집계 없음)을 명시한다.
        img1, hole1, z1 = splat_gpu_offset(
            points, colors, 2.0, cap=6, preagg=None)
        self.assertEqual(img0.shape, img1.shape)
        self.assertLess(np.abs(img0.astype(int)
                               - img1.astype(int)).mean(), 0.15)
        self.assertGreater((hole0 == hole1).mean(), 0.999)
        both = np.isfinite(z0) & np.isfinite(z1)
        self.assertLess(np.abs(z0[both] - z1[both]).max(), 0.01)

    def test_experiment_alias_is_default_path(self):
        # both+구성 GPU 기본 확정으로 본체는 geo_nosem에 있고
        # 실험 스크립트는 같은 객체를 별칭으로 재사용한다.
        import geo_nosem
        import geo_render_opt
        self.assertIs(geo_render_opt.splat_gpu_offset,
                      geo_nosem.splat_gpu_offset)
        self.assertIs(geo_render_opt.EgoGpu, geo_nosem.EgoGpu)
        self.assertIs(geo_render_opt.PointCacheGpu,
                      geo_nosem.PointCacheGpu)

    def test_accepts_gpu_tensors(self):
        from geo_render_opt import splat_gpu_offset
        points = torch.tensor([[5.0, 0.0, 0.0], [6.0, 1.0, 0.0]],
                              device="cuda")
        colors = torch.tensor([[255, 0, 0], [0, 255, 0]],
                              dtype=torch.uint8, device="cuda")
        img, hole, zbuf = splat_gpu_offset(points, colors, 2.0)
        self.assertEqual(img.shape, (432, 768, 3))
        self.assertFalse(hole.all())


if __name__ == "__main__":
    unittest.main()
