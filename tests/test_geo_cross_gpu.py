import inspect
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch
except ImportError:
    import pytest
    torch = pytest.importorskip("torch")

from geo_nosem import (CAMERAS, Da3DepthMode,
                       cross_correct_depths,
                       cross_correct_depths_gpu,
                       points_from_depths_gpu)


def test_cross_gpu_is_default():
    # 교차 보정·점구름 구성 GPU 잔류 기본값 (2026-12-21 Lee 결정).
    sig = inspect.signature(Da3DepthMode.__init__)
    assert sig.parameters["cross_gpu"].default is True


def _synthetic_depths(h=90, w=160):
    rng = np.random.default_rng(0)
    depths = {}
    for i, name in enumerate(CAMERAS):
        d = 4.0 + i + rng.random((h, w), dtype=np.float32) * 8.0
        d[rng.random((h, w)) < 0.1] = np.nan
        depths[name] = d.astype(np.float32)
    return depths


def test_cross_gpu_matches_cpu_roundtrip():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip("CUDA 없음")
    depths = _synthetic_depths()
    expected, frac = cross_correct_depths(depths, "cross_mean")
    depth_t = torch.stack([
        torch.from_numpy(depths[name]) for name in CAMERAS]).cuda()
    out, frac_t = cross_correct_depths_gpu(depth_t, "cross_mean")
    out_np = out.cpu().numpy()
    for i, name in enumerate(CAMERAS):
        np.testing.assert_allclose(
            out_np[i], expected[name], rtol=1e-5, atol=1e-5,
            equal_nan=True)
    assert abs(float(frac_t) - frac) < 1e-6


def test_points_gpu_order_and_ego_exclusion():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip("CUDA 없음")
    h, w = 36, 64
    depth_t = torch.full((4, h, w), 5.0, device="cuda")
    rgb_t = torch.arange(4 * h * w * 3, device="cuda",
                         dtype=torch.int64).reshape(
                             4, h, w, 3).remainder(251).to(
                                 torch.uint8)
    pts, cols = points_from_depths_gpu(depth_t, rgb_t)
    assert pts.shape[1] == 3 and cols.shape[1] == 3
    assert len(pts) == len(cols) and len(pts) > 0
    # ego 상자 안 점은 없어야 한다.
    inside = ((pts[:, 0].abs() < 2.347 + 0.25)
              & (pts[:, 1].abs() < 0.925 + 0.25)
              & (pts[:, 2] < 1.55))
    assert not bool(inside.any())
