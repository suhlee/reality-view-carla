import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdxl_lora_train import (B_PATH_DEFAULTS, COND_SCALE, EVAL_COND_SCALE,
                             LORA_TARGETS, TRAIN_RES,
                             hist_corr, lr_factor, main,
                             make_color_condition, median_blur_rgb, psnr,
                             quantize_levels, residual_shapes,
                             select_eval_pairs, ssim_gray,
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
    assert COND_SCALE == 1.0        # 학습 캐시용 (기존 LoRA 학습 조건)
    assert EVAL_COND_SCALE == 0.6   # B안 평가/추론 기본값 (2026-12-17 확정)
    assert B_PATH_DEFAULTS == {"condition": "canny",
                               "eval_cond_scale": 0.6}


def test_quantize_levels():
    a = np.array([0, 40, 43, 100, 128, 200, 255], np.uint8)
    q = quantize_levels(a, levels=4)
    assert set(q.tolist()) <= {0, 85, 170, 255}
    assert q[0] == 0 and q[-1] == 255 and q[3] == 85 and q[5] == 170


def test_make_color_condition():
    bev = np.zeros((9, 9, 3), np.uint8)
    bev[..., 0] = 200   # 빨강 우세 영역
    bev[..., 1] = 30
    bev[4, 4] = [0, 255, 0]  # median blur가 지울 고립 픽셀
    canny = np.zeros((9, 9, 3), np.uint8)
    canny[0, :] = 255   # 엣지 행
    cond = make_color_condition(bev, canny, median_ksize=5, levels=4)
    assert cond.shape == bev.shape and cond.dtype == np.uint8
    # 엣지는 흰색 오버레이
    assert (cond[0] == 255).all()
    # 비엣지: 양자화된 색 정체성 보존 (200->170, 30->0)
    assert cond[8, 4].tolist() == [170, 0, 0]
    # 고립 픽셀은 median blur로 사라짐
    assert cond[4, 4].tolist() == [170, 0, 0]
    # 값 집합은 양자화 단계뿐
    assert set(np.unique(cond).tolist()) <= {0, 85, 170, 255}


def test_median_blur_rgb_odd_only():
    try:
        median_blur_rgb(np.zeros((3, 3, 3), np.uint8), ksize=4)
        raise AssertionError("even ksize must fail")
    except ValueError:
        pass


def test_eval_cond_scale_and_after_only_options(monkeypatch):
    # argparse가 --cond-scale/--after-only를 받는지 (cmd_eval은 가로챔)
    import sdxl_lora_train as m
    seen = {}
    monkeypatch.setattr(m, "cmd_eval", lambda args: seen.update(vars(args)))
    monkeypatch.setattr("sys.argv", [
        "sdxl_lora_train.py", "eval", "--dataset", "d", "--model", "m",
        "--controlnet", "c", "--out", "o", "--cond-scale", "1.4",
        "--after-only"])
    main()
    assert seen["cond_scale"] == 1.4 and seen["after_only"] is True
    # 기본값은 B안 확정값 (cond 0.6, before 포함)
    monkeypatch.setattr("sys.argv", [
        "sdxl_lora_train.py", "eval", "--dataset", "d", "--model", "m",
        "--controlnet", "c", "--out", "o"])
    main()
    assert seen["cond_scale"] == EVAL_COND_SCALE == 0.6
    assert seen["after_only"] is False
