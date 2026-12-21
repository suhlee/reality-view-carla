#!/usr/bin/env python3
"""geo_night_tone 순수 함수 단위 테스트."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from geo_night_tone import (DEFAULT_NIGHT_TONE,
                            DEFAULT_NIGHT_TONE_GAMMA,
                            DEFAULT_NIGHT_TONE_SCALE, VARIANTS,
                            apply_night_tone, apply_tone, tone_lut,
                            variant_summary)


def _img(values):
    arr = np.array(values, dtype=np.uint8)
    return np.stack([arr, arr, arr], axis=-1)


def test_identity_unchanged():
    img = _img([[0, 10], [100, 255]])
    assert (apply_tone(img, "identity") == img).all()


def test_gamma_lifts_dark_more_than_bright():
    img = _img([[10, 200]])
    out = apply_tone(img, "gamma0.45")[0, :, 0].astype(int)
    assert out[0] > 10 * 3          # 어두운 쪽은 크게 들어올림
    assert 200 < out[1] < 245       # 밝은 쪽은 조금만
    # 감마가 작을수록 더 밝다
    dark = _img([[20]])
    assert (apply_tone(dark, "gamma0.35")[0, 0, 0]
            > apply_tone(dark, "gamma0.65")[0, 0, 0])


def test_gamma_scale_dims():
    img = _img([[10, 200]])
    plain = apply_tone(img, "gamma0.45").astype(int)
    scaled = apply_tone(img, "gamma0.45_s0.60").astype(int)
    assert (scaled < plain).all()
    assert abs(scaled[0, 1, 0] - plain[0, 1, 0] * 0.6) <= 2


def test_log_reinhard_endpoints_and_lift():
    img = _img([[0, 20, 255]])
    for tone in ("log30", "reinhard4"):
        out = apply_tone(img, tone)[0, :, 0].astype(int)
        assert out[0] == 0
        assert out[1] > 20          # 어두운 쪽 들어올림
        assert out[2] == 255


def test_histeq_and_clahe_spread_dark_image():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 40, size=(64, 64, 3)).astype(np.uint8)
    for tone, lift in (("histeq", 30), ("clahe", 10),
                       ("clahe4", 30)):
        out = apply_tone(img, tone)
        assert out.shape == img.shape and out.dtype == np.uint8
        # 어두운 분포를 폄. CLAHE는 대비 제한이 작을수록 약하다.
        assert out.mean() > img.mean() + lift


def test_clahe_keeps_shape_odd_size():
    img = np.full((37, 53, 3), 30, dtype=np.uint8)
    out = apply_tone(img, "clahe")
    assert out.shape == img.shape


def test_variants_include_baseline_and_splits():
    names = [v[0] for v in VARIANTS]
    assert names[0] == "identity"
    assert "gamma0.45_depth_only" in names
    assert "gamma0.45_color_only" in names
    assert len(names) == len(set(names))


def test_variant_summary_means():
    rows = [
        {"variant": "a", "run": "r1", "ssim": 0.2, "psnr": 10,
         "edge_f1": 0.1, "coverage": 0.9, "hole_frac": 0.1,
         "hole_mae": 30, "anchor_frac_mean": 0.3,
         "past_kept_frac": 0.8, "input_brightness": 40},
        {"variant": "a", "run": "r2", "ssim": 0.4, "psnr": 12,
         "edge_f1": 0.3, "coverage": 1.0, "hole_frac": 0.0,
         "hole_mae": 20, "anchor_frac_mean": 0.5,
         "past_kept_frac": 0.9, "input_brightness": 60},
    ]
    s = variant_summary(rows)
    assert s["a"]["ssim"] == 0.3
    assert s["a"]["r1"]["ssim"] == 0.2
    assert s["a"]["input_brightness"] == 50.0


def test_default_night_tone_is_gamma025_s040():
    # 2026-12-21 Lee 결정: 감마0.25+0.40배 야간 기본 확정
    import inspect
    assert DEFAULT_NIGHT_TONE == "gamma0.25_s0.40"
    assert DEFAULT_NIGHT_TONE_GAMMA == 0.25
    assert DEFAULT_NIGHT_TONE_SCALE == 0.40
    assert inspect.signature(
        apply_night_tone).parameters["tone"].default \
        == DEFAULT_NIGHT_TONE
    img = _img([[10, 100, 200]])
    assert (apply_night_tone(img)
            == apply_tone(img, "gamma0.25_s0.40")).all()
    # 확정 변형이 실험 변형 목록에 both 형태로 있다
    assert ("gamma0.25_s0.40", "gamma0.25_s0.40",
            "gamma0.25_s0.40") in VARIANTS
    # 옛 기본도 명시 비교용으로 남아 있다
    assert ("gamma0.45_s0.60", "gamma0.45_s0.60",
            "gamma0.45_s0.60") in VARIANTS


def test_tone_lut_matches_apply_tone():
    # GPU 경로가 쓰는 룩업 테이블은 CPU apply_tone과 비트 동일
    img = _img([[0, 10, 100], [200, 255, 37]])
    for tone in ("gamma0.25_s0.40", "gamma0.45", "log30"):
        lut = tone_lut(tone)
        assert lut.shape == (256,)
        assert (lut[img] == apply_tone(img, tone)).all()
    assert tone_lut("identity") is None
    assert tone_lut("histeq") is None
    assert tone_lut("clahe") is None


if __name__ == "__main__":
    test_identity_unchanged()
    test_gamma_lifts_dark_more_than_bright()
    test_gamma_scale_dims()
    test_log_reinhard_endpoints_and_lift()
    test_histeq_and_clahe_spread_dark_image()
    test_clahe_keeps_shape_odd_size()
    test_variants_include_baseline_and_splits()
    test_variant_summary_means()
    test_default_night_tone_is_gamma025_s040()
    test_tone_lut_matches_apply_tone()
    print("test_geo_night_tone 10/10")
