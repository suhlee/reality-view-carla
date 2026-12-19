import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo_flicker import (DEFAULT_EMA_ALPHA,  # noqa: E402
                         DEFAULT_TEMPORAL_SMOOTHING, TemporalSmoother,
                         ema_sequence, gated_ema_sequence,
                         median3_sequence, sequence_metrics,
                         smoothing_choice, split_labeled)


def _const(v, shape=(8, 8, 3)):
    return np.full(shape, v, np.uint8)


def test_split_labeled():
    frame = np.zeros((460, 1536, 3), np.uint8)
    frame[28:, :768] = 10
    frame[28:, 768:] = 20
    gt, render = split_labeled(frame)
    assert gt.shape == (432, 768, 3) and render.shape == (432, 768, 3)
    assert gt.mean() == 10 and render.mean() == 20


def test_ema_first_frame_unchanged_and_converges():
    frames = [_const(0), _const(100), _const(100), _const(100)]
    out = ema_sequence(frames, 0.5)
    assert out[0].mean() == 0
    assert out[1].mean() == 50
    assert out[3].mean() > out[1].mean()


def test_gated_trusts_large_change():
    # 큰 변화(실제 장면 변화)는 현재 프레임을 거의 그대로 따른다
    frames = [_const(0), _const(200)]
    out = gated_ema_sequence(frames, alpha_min=0.3, thresh=24.0)
    assert out[1].mean() == 200


def test_gated_smooths_small_flicker():
    # 작은 흔들림은 강하게 평활된다
    frames = [_const(100), _const(104), _const(100), _const(104)]
    out = gated_ema_sequence(frames, alpha_min=0.3, thresh=24.0)
    raw_mad = np.mean([abs(int(frames[i].mean())
                           - int(frames[i - 1].mean()))
                       for i in range(1, 4)])
    out_mad = np.mean([abs(float(out[i].mean())
                           - float(out[i - 1].mean()))
                       for i in range(1, 4)])
    assert out_mad < raw_mad


def test_median3_removes_spike():
    frames = [_const(50), _const(200), _const(50)]
    out = median3_sequence(frames)
    assert out[1].mean() == 50


def test_sequence_metrics_identical():
    frames = [_const(80), _const(80)]
    m = sequence_metrics(frames, frames)
    assert m["ssim_mean"] == 1.0
    assert m["excess_flicker_mean"] == 0.0


def test_default_smoothing_is_ema05(monkeypatch):
    monkeypatch.delenv("VIDEO_SMOOTHING", raising=False)
    assert DEFAULT_TEMPORAL_SMOOTHING == "ema05"
    assert DEFAULT_EMA_ALPHA == 0.5
    assert smoothing_choice() == "ema05"
    assert TemporalSmoother().mode == "ema05"


def test_smoother_streaming_matches_ema05_sequence():
    frames = [_const(0), _const(100), _const(100), _const(40)]
    smoother = TemporalSmoother()
    streamed = [smoother(f) for f in frames]
    expected = ema_sequence(frames, 0.5)
    for got, want in zip(streamed, expected):
        assert np.array_equal(got, want)


def test_smoother_reset_and_base():
    smoother = TemporalSmoother()
    smoother(_const(0))
    assert smoother(_const(100)).mean() == 50
    smoother.reset()
    assert smoother(_const(100)).mean() == 100
    base = TemporalSmoother("base")
    assert base(_const(0)).mean() == 0
    assert base(_const(100)).mean() == 100


def test_smoothing_choice_env_and_invalid(monkeypatch):
    monkeypatch.setenv("VIDEO_SMOOTHING", "gated96")
    assert smoothing_choice() == "gated96"
    assert smoothing_choice("base") == "base"
    try:
        smoothing_choice("median3")
    except ValueError:
        pass
    else:
        raise AssertionError("median3는 스트리밍 평활이 아니다")
