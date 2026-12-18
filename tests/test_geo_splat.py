import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_splat import downsample, edge_f1, splat_param, splat_soft  # noqa: E402


def _points(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pts = np.stack([rng.uniform(-5, 25, n), rng.uniform(-12, 12, n),
                    rng.uniform(0, 4, n)], axis=1)
    cols = rng.integers(0, 255, (n, 3)).astype(np.uint8)
    return pts, cols


def test_radius_scale_increases_coverage():
    pts, cols = _points()
    _, hole1, _ = splat_param(pts, cols, 1.0, 1, cap=2)
    _, hole3, _ = splat_param(pts, cols, 3.0, 1)
    assert hole3.mean() < hole1.mean()


def test_supersample_shape_and_downsample():
    pts, cols = _points()
    img, hole, _ = splat_param(pts, cols, 1.0, 2)
    assert img.shape == (864, 1536, 3)
    out, out_hole = downsample(img, hole, 2)
    assert out.shape == (432, 768, 3)
    assert out_hole.shape == (432, 768)


def test_soft_splat_output():
    pts, cols = _points()
    img, hole, zbuf = splat_soft(pts, cols, 2.0)
    assert img.shape == (432, 768, 3)
    assert hole.dtype == bool
    assert np.isfinite(zbuf[~hole]).all()


def test_edge_f1_identical_is_one():
    img = np.zeros((432, 768, 3), dtype=np.uint8)
    img[:, 384:] = 255
    assert edge_f1(img, img) > 0.99


if __name__ == "__main__":
    test_radius_scale_increases_coverage()
    test_supersample_shape_and_downsample()
    test_soft_splat_output()
    test_edge_f1_identical_is_one()
    print("4/4 passed")
