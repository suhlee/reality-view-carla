import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_ego import draw_ego_default, ego_renderer_status


def _blank():
    img = np.full((432, 768, 3), 100, dtype=np.uint8)
    zbuf = np.full((432, 768), 30.0, dtype=np.float32)
    return img, zbuf


def test_status_shape():
    status = ego_renderer_status()
    assert status["choice"] in ("auto", "extracted", "procedural", "box")
    assert status["will_use"] in ("extracted", "procedural", "box")


def test_explicit_procedural_and_box_draw():
    for renderer in ("procedural", "box"):
        img, zbuf = _blank()
        out, zb = draw_ego_default(img, zbuf, renderer=renderer)
        assert (out != 100).any(axis=-1).sum() > 1000
        assert ego_renderer_status()["last_used"] == renderer


def test_auto_draws_and_records_used():
    img, zbuf = _blank()
    out, zb = draw_ego_default(img, zbuf, renderer="auto")
    assert (out != 100).any(axis=-1).sum() > 1000
    # 에셋/CUDA가 있으면 extracted, 없으면 procedural 폴백
    assert ego_renderer_status()["last_used"] in ("extracted", "procedural")


def test_invalid_renderer_raises():
    img, zbuf = _blank()
    try:
        draw_ego_default(img, zbuf, renderer="nope")
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def test_assets_available_false_for_empty_dir():
    from geo_ego_extracted import assets_available
    with tempfile.TemporaryDirectory() as tmp:
        assert assets_available(tmp) is False
