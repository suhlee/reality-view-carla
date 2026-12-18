import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from c_cond_encoder import (COND_CHANNELS, normalize_feat,
                            residual_shapes_for)


def test_residual_shapes_train():
    shapes, mid = residual_shapes_for(36, 64)
    assert shapes == ([(320, 36, 64)] * 3 + [(320, 18, 32)]
                      + [(640, 18, 32)] * 2 + [(640, 9, 16)]
                      + [(1280, 9, 16)] * 2)
    assert mid == (1280, 9, 16)


def test_residual_shapes_infer():
    shapes, mid = residual_shapes_for(54, 96)
    assert shapes[0] == (320, 54, 96)
    assert shapes[-1] == (1280, 14, 24)
    assert mid == (1280, 14, 24)


def test_normalize_feat():
    feat = np.ones((2, 2, 3), dtype=np.float32)
    out = normalize_feat(feat, np.zeros(3), np.ones(3) * 2)
    assert np.allclose(out, 0.5)


def test_cond_channels():
    assert COND_CHANNELS == 66


def test_encoder_zero_init_and_shapes():
    try:
        import torch
    except ImportError:
        return
    from c_cond_encoder import build_encoder
    enc = build_encoder().eval()
    x = torch.randn(1, COND_CHANNELS, 72, 128)
    with torch.no_grad():
        down, mid = enc(x)
    shapes, mid_shape = residual_shapes_for(36, 64)
    assert [tuple(d.shape[1:]) for d in down] == shapes
    assert tuple(mid.shape[1:]) == mid_shape
    # zero-conv 헤드: 학습 시작점은 조건 없음
    assert all(float(d.abs().max()) == 0.0 for d in down)
    assert float(mid.abs().max()) == 0.0
