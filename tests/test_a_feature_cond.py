"""a_feature_cond 순수 함수 단위 테스트."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from a_feature_cond import (geometry_align_mask, pca_basis_from_cov,
                            render_feature_condition)


def test_pca_basis_recovers_dominant_axis():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5000, 4))
    x[:, 0] *= 10.0
    mean = x.mean(axis=0)
    cov = np.cov((x - mean).T)
    m, comps, vals = pca_basis_from_cov(cov, mean, 2)
    assert comps.shape == (2, 4)
    assert abs(comps[0, 0]) > 0.99
    assert comps[0, 0] > 0  # 부호 규약
    assert vals[0] > vals[1] > 0
    assert np.allclose(m, mean)


def test_geometry_align_mask():
    gt = np.array([1.0, 2.0, 10.0, 25.0, 30.0, np.inf, np.nan])
    mask = geometry_align_mask(gt)
    assert mask.tolist() == [False, False, True, False, False, False, False]


def test_render_shape_and_overlay():
    rng = np.random.default_rng(1)
    feat = rng.normal(size=(120, 120, 64)).astype(np.float32)
    weight = np.ones((120, 120), dtype=np.float32)
    weight[:10, :10] = 0.0
    mean3 = np.zeros(64)
    comps3 = np.eye(3, 64)
    lo = np.array([-2.0, -2.0, -2.0])
    hi = np.array([2.0, 2.0, 2.0])
    canny = np.zeros((432, 768, 3), dtype=np.uint8)
    canny[100, 100] = 255
    img = render_feature_condition(feat, weight, mean3, comps3, lo, hi,
                                   canny)
    assert img.shape == (432, 768, 3)
    assert img.dtype == np.uint8
    assert (img[100, 100] == 255).all()  # canny 흰색 오버레이
    # 미관측 모서리는 검정 (ego 차체와 겹치지 않는 영역)
    assert img[2, 2].max() < 40


def test_render_deterministic():
    rng = np.random.default_rng(2)
    feat = rng.normal(size=(120, 120, 8)).astype(np.float32)
    weight = np.ones((120, 120), dtype=np.float32)
    args = (feat, weight, np.zeros(8), np.eye(3, 8),
            np.array([-1.0] * 3), np.array([1.0] * 3), None)
    a = render_feature_condition(*args)
    b = render_feature_condition(*args)
    assert np.array_equal(a, b)


if __name__ == "__main__":
    test_pca_basis_recovers_dominant_axis()
    test_geometry_align_mask()
    test_render_shape_and_overlay()
    test_render_deterministic()
    print("4/4 passed")
