import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_ego import (DEFAULT_NIGHT_EGO_BRIGHTNESS,
                     draw_ego_default)
from geo_ego_night import ego_crop_box, variant_summary


def _blank():
    img = np.full((432, 768, 3), 100, dtype=np.uint8)
    zbuf = np.full((432, 768), 30.0, dtype=np.float32)
    return img, zbuf


def test_brightness_darkens_ego():
    img, zbuf = _blank()
    day, _ = draw_ego_default(img, zbuf, renderer="procedural",
                              brightness=1.0)
    img, zbuf = _blank()
    night, _ = draw_ego_default(img, zbuf, renderer="procedural",
                                brightness=0.4)
    changed = (day != 100).any(axis=-1)
    assert changed.sum() > 1000
    # ego 픽셀 평균이 배율만큼 어두워진다 (배경 100과 섞인
    # 가장자리 때문에 정확히 0.4배는 아니다).
    assert night[changed].mean() < day[changed].mean() * 0.75


def test_brightness_default_unchanged():
    img, zbuf = _blank()
    a, _ = draw_ego_default(img, zbuf, renderer="procedural")
    img, zbuf = _blank()
    b, _ = draw_ego_default(img, zbuf, renderer="procedural",
                            brightness=1.0)
    assert (a == b).all()


def test_invalid_brightness_raises():
    img, zbuf = _blank()
    try:
        draw_ego_default(img, zbuf, renderer="procedural",
                         brightness=0)
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def test_variant_summary_means():
    rows = [
        {"brightness": 1.0, "ssim": 0.3, "psnr": 10, "edge_f1": 0.2,
         "coverage": 0.98, "hole_mae": 30, "ego_mae": 80,
         "ego_crop_ssim": 0.4, "ego_brightness": 160,
         "gt_ego_brightness": 70},
        {"brightness": 1.0, "ssim": 0.4, "psnr": 12, "edge_f1": 0.3,
         "coverage": 0.98, "hole_mae": 32, "ego_mae": 90,
         "ego_crop_ssim": 0.5, "ego_brightness": 170,
         "gt_ego_brightness": 80},
        {"brightness": 0.4, "ssim": 0.45, "psnr": 14, "edge_f1": 0.25,
         "coverage": 0.98, "hole_mae": 31, "ego_mae": 30,
         "ego_crop_ssim": 0.6, "ego_brightness": 66,
         "gt_ego_brightness": 75},
    ]
    s = variant_summary(rows)
    assert s["1.0"]["ssim"] == 0.35
    assert s["1.0"]["ego_mae"] == 85.0
    assert s["0.4"]["ego_brightness"] == 66.0


def test_ego_crop_box():
    mask = np.zeros((432, 768), dtype=bool)
    mask[200:300, 300:450] = True
    assert ego_crop_box(mask, pad=10) == (290, 190, 460, 310)
    assert ego_crop_box(mask, pad=1000) == (0, 0, 768, 432)


def test_night_default_brightness():
    # 2026-12-20 Lee 결정: ego 야간 밝기 0.5배 확정.
    assert DEFAULT_NIGHT_EGO_BRIGHTNESS == 0.5
