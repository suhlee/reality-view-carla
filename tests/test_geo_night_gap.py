import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_night_gap import (COLLECT_VARIANTS, RENDER_VARIANTS,
                           post_apply)


def test_variants_include_base():
    names = [v[0] for v in COLLECT_VARIANTS]
    assert names[0] == "base"
    assert len(names) == len(set(names))
    rnames = [v[0] for v in RENDER_VARIANTS]
    assert len(rnames) == len(set(rnames))


def test_post_scale():
    img = np.full((2, 2, 3), 100, dtype=np.uint8)
    assert post_apply(img, None) is img
    assert post_apply(img, ("scale", 0.85)).mean() == 85
    bright = np.full((2, 2, 3), 250, dtype=np.uint8)
    assert post_apply(bright, ("scale", 1.15)).max() == 255


def test_post_tone_gamma():
    img = np.full((2, 2, 3), 64, dtype=np.uint8)
    out = post_apply(img, ("tone", "gamma0.85"))
    assert out.mean() > 64
