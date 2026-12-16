import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdxl_lora_train import (COND_SCALE, LORA_TARGETS, TRAIN_RES,
                             hist_corr, lr_factor, psnr,
                             residual_shapes, select_eval_pairs, ssim_gray,
                             stratified_timesteps)


def test_stratified_timesteps_cover_range():
    rng = np.random.default_rng(0)
    ts = stratified_timesteps(4, rng)
    assert len(ts) == 4
    for i, t in enumerate(ts):
        assert i * 250 <= t < (i + 1) * 250


def test_lr_factor_warmup_cosine():
    assert lr_factor(0, 1000, warmup=50) < lr_factor(49, 1000, warmup=50)
    assert abs(lr_factor(49, 1000, warmup=50) - 1.0) < 1e-9
    assert lr_factor(500, 1000, warmup=50) > lr_factor(999, 1000, warmup=50)
    assert abs(lr_factor(999, 1000, warmup=50) - 0.1) < 0.01


def test_ssim_identical_and_different():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (64, 96)).astype(np.float64)
    assert abs(ssim_gray(a, a) - 1.0) < 1e-9
    b = rng.integers(0, 255, (64, 96)).astype(np.float64)
    assert ssim_gray(a, b) < 0.5


def test_psnr_and_hist():
    a = np.zeros((16, 16, 3), np.uint8)
    assert psnr(a, a) == float("inf")
    b = np.full((16, 16, 3), 255, np.uint8)
    assert abs(psnr(a, b)) < 1e-9
    rng = np.random.default_rng(2)
    img = rng.integers(0, 255, (32, 32, 3)).astype(np.uint8)
    assert hist_corr(img, img) > 0.99


def test_residual_shapes():
    down, mid = residual_shapes(TRAIN_RES)
    assert len(down) == 9
    assert down[0] == (320, 36, 64)
    assert down[3] == (320, 18, 32)
    assert down[6] == (640, 9, 16)
    assert down[-1] == (1280, 9, 16)
    assert mid == (1280, 9, 16)


def test_select_eval_pairs():
    pairs = (
        [{"id": f"town15_clear_frame_{i:06d}", "split": "eval",
          "map": "Town15", "weather": "ClearNoon"} for i in range(94)]
        + [{"id": f"town10_rain_frame_{i:06d}", "split": "eval",
            "map": "Town10HD_Opt", "weather": "MidRainyNoon"}
           for i in range(70)]
        + [{"id": f"town10_clear_frame_{i:06d}", "split": "train",
            "map": "Town10HD_Opt", "weather": "ClearNoon"}
           for i in range(58)])
    sel = select_eval_pairs(pairs, 3, 3, 1)
    assert len(sel) == 7
    assert sum(1 for p in sel if p["map"] == "Town15") == 3
    assert sum(1 for p in sel if p["weather"] == "MidRainyNoon") == 3
    assert sum(1 for p in sel if p["split"] == "train") == 1
    # 결정적: 같은 입력이면 같은 선택
    assert [p["id"] for p in sel] == \
        [p["id"] for p in select_eval_pairs(pairs, 3, 3, 1)]


def test_config():
    assert TRAIN_RES[0] % 8 == 0 and TRAIN_RES[1] % 8 == 0
    assert "to_q" in LORA_TARGETS and "conv1" in LORA_TARGETS
    assert COND_SCALE == 1.0
