"""geo_inpaint 단위 테스트: 채움 방식이 관측 픽셀을 건드리지 않고,
그라데이션 구멍에서는 매끄러운 채움이 최근접 복사보다 정답에 가깝다."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_inpaint import (fill_harmonic, fill_harmonic_fast,  # noqa: E402
                         hole_stats)
from geo_reproject import fill_holes_nearest  # noqa: E402


def gradient_with_hole():
    h, w = 60, 120
    xs = np.linspace(0, 255, w, dtype=np.float32)
    img = np.repeat(xs[None, :, None], h, axis=0)
    img = np.repeat(img, 3, axis=2).astype(np.uint8)
    hole = np.zeros((h, w), dtype=bool)
    hole[15:45, 45:75] = True
    holed = img.copy()
    holed[hole] = 0
    return img, holed, hole


def test_harmonic_beats_nearest_on_gradient():
    gt, holed, hole = gradient_with_hole()
    near = fill_holes_nearest(holed, hole)
    harm = fill_harmonic(holed, hole)
    mae = lambda a: np.abs(a[hole].astype(float)
                           - gt[hole].astype(float)).mean()
    assert mae(harm) < mae(near) / 3, (mae(harm), mae(near))


def test_observed_pixels_untouched():
    _, holed, hole = gradient_with_hole()
    for filled in (fill_holes_nearest(holed, hole),
                   fill_harmonic(holed, hole)):
        assert (filled[~hole] == holed[~hole]).all()


def test_no_hole_is_identity():
    img, _, _ = gradient_with_hole()
    hole = np.zeros(img.shape[:2], dtype=bool)
    assert (fill_harmonic(img, hole) == img).all()


def test_hole_stats():
    _, _, hole = gradient_with_hole()
    s = hole_stats(hole)
    assert s["hole_px"] == 30 * 30
    assert abs(s["hole_frac"] - 900 / 7200) < 1e-4


def test_telea_if_cv2_available():
    try:
        import cv2  # noqa: F401
    except ImportError:
        return
    from geo_inpaint import fill_ns, fill_telea
    gt, holed, hole = gradient_with_hole()
    # 우열은 실험으로 잰다. 합성 그라데이션에서는 Telea가 최근접
    # 복사보다 못할 수 있어(2026-12-20 서버 확인) 여기서는 관측
    # 픽셀 보존과 구멍이 실제로 채워졌는지만 검사한다.
    for filled in (fill_telea(holed, hole, 3), fill_ns(holed, hole, 3)):
        assert (filled[~hole] == holed[~hole]).all()
        assert filled[hole].std() > 0


def test_harmonic_fast_matches_harmonic():
    gt, holed, hole = gradient_with_hole()
    fast = fill_harmonic_fast(holed, hole)
    slow = fill_harmonic(holed, hole)
    assert (fast[~hole] == holed[~hole]).all()
    diff = np.abs(fast[hole].astype(float)
                  - slow[hole].astype(float)).mean()
    assert diff < 1.0, diff


if __name__ == "__main__":
    test_harmonic_beats_nearest_on_gradient()
    test_observed_pixels_untouched()
    test_no_hole_is_identity()
    test_hole_stats()
    test_telea_if_cv2_available()
    test_harmonic_fast_matches_harmonic()
    print("test_geo_inpaint 6/6")
