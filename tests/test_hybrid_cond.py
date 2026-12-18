import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hybrid_cond import add_residuals, parse_scale_pairs


def test_parse_scale_pairs():
    assert parse_scale_pairs("0.6:0.2,0.6:1.0") == [
        (0.6, 0.2), (0.6, 1.0)]
    assert parse_scale_pairs("0.45:0.6") == [(0.45, 0.6)]


def test_add_residuals_scales():
    cn_down = [np.ones((1, 2)), np.ones((1, 3)) * 2]
    enc_down = [np.ones((1, 2)) * 10, np.ones((1, 3)) * 20]
    down, mid = add_residuals(
        cn_down, np.ones((1, 1)), enc_down, np.ones((1, 1)) * 5,
        cn_scale=0.6, enc_scale=0.2)
    assert np.allclose(down[0], 0.6 + 2.0)
    assert np.allclose(down[1], 1.2 + 4.0)
    assert np.allclose(mid, 0.6 + 1.0)


def test_add_residuals_zero_encoder_is_controlnet_only():
    # zero-conv 헤드 초기화 상태: 인코더 잔차 0이면 옛 LoRA 학습과 동일
    cn_down = [np.random.randn(2, 3)]
    enc_down = [np.zeros((2, 3))]
    down, mid = add_residuals(
        cn_down, np.ones((2, 2)), enc_down, np.zeros((2, 2)),
        cn_scale=1.0, enc_scale=1.0)
    assert np.allclose(down[0], cn_down[0])
    assert np.allclose(mid, 1.0)
