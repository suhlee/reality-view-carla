import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_transfer import CONDITIONS, keyframe_elapsed_median_ms, summarize


def fake_metrics(ssim):
    return {"segments": {}}


def test_conditions_cover_map_weather_night():
    runs = [c[0] for c in CONDITIONS]
    assert "town12_clear" in runs
    assert "town10_rain" in runs
    assert "town10_night_nopost" in runs
    assert len(runs) == len(set(runs)) == 8


def test_keyframe_median_ignores_display_frames():
    seg = {"rows": [
        {"keyframe": True, "elapsed_s": 0.30},
        {"keyframe": False, "elapsed_s": 0.01},
        {"keyframe": True, "elapsed_s": 0.40},
        {"keyframe": True, "elapsed_s": 0.35},
    ]}
    assert keyframe_elapsed_median_ms(seg) == 350.0


def test_summarize_day_range_and_night():
    by_run = {}
    for i, (run, *_rest) in enumerate(CONDITIONS):
        seg = {
            "frames": 50, "keyframes_rendered": 25,
            "ssim_mean": 0.50 + i * 0.01, "ssim_min": 0.40,
            "coverage_mean": 0.99, "mad_ratio": 1.0,
            "excess_flicker_mean": 1.0, "elapsed_s": 10.0,
            "video": f"{run}_gt_vs_geo.mp4",
            "rows": [{"keyframe": True, "elapsed_s": 0.33}],
        }
        by_run[run] = {"segments": {run: seg}}
    s = summarize(by_run)
    assert abs(s["day_ssim_min"] - 0.50) < 1e-9
    assert abs(s["night_ssim"] - 0.57) < 1e-9
    assert abs(s["night_day_control_ssim"] - 0.56) < 1e-9
