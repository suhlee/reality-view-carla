import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bev import CAMERA_NAMES, load_rig, make_bev, render_synthetic
from lora_dataset import BevSampler, prompt_for_weather, select_frames, yaw_diff

RIG = os.path.join(os.path.dirname(__file__), "..", "rig.yaml")


def _meta(x, y, yaw=0.0, vx=3.0):
    return {"ego_location": {"x": x, "y": y, "z": 0.0},
            "ego_rotation": {"pitch": 0.0, "yaw": yaw, "roll": 0.0},
            "ego_velocity": {"x": vx, "y": 0.0, "z": 0.0}}


def test_select_frames_stride_and_min_dist():
    # 0.15m/프레임 이동 (3m/s, 20Hz): stride 5 후보 간격 0.75m < 1.0m라
    # 한 칸씩 건너뛰어 약 1.5m 간격으로 선택돼야 한다.
    metas = [_meta(i * 0.15, 0.0) for i in range(200)]
    sel = select_frames(metas, stride=5, min_dist=1.0, skip_first=10)
    assert sel[0] == 10
    gaps = [metas[b]["ego_location"]["x"] - metas[a]["ego_location"]["x"]
            for a, b in zip(sel, sel[1:])]
    assert all(g >= 1.0 for g in gaps)
    assert 15 <= len(sel) <= 25  # 190프레임*0.15=28.5m / 약1.5m


def test_select_frames_drops_stopped():
    # 정체 구간(위치 고정)은 선택되지 않는다 (busy13 교훈).
    metas = [_meta(0.0, 0.0, vx=0.0) for _ in range(100)]
    sel = select_frames(metas, stride=5, min_dist=1.0, skip_first=10)
    assert sel == [10]


def test_select_frames_yaw_change():
    metas = [_meta(0.0, 0.0, yaw=float(i)) for i in range(100)]
    sel = select_frames(metas, stride=5, min_dist=1.0, min_yaw_deg=10.0,
                        skip_first=10)
    assert len(sel) >= 5  # 회전만으로도 선택된다


def test_yaw_diff_wrap():
    assert yaw_diff(179.0, -179.0) == 2.0
    assert yaw_diff(10.0, 350.0) == 20.0


def test_bev_sampler_matches_make_bev():
    cams = load_rig(RIG)
    images = {name: render_synthetic(cams[name]) for name in CAMERA_NAMES}
    expected, _cov, _xx, _yy, _fp = make_bev(images, cams, extent=15.0,
                                              res=0.05)
    got = BevSampler(cams).make_bev(images)
    assert got.shape == expected.shape == (600, 600, 3)
    assert np.array_equal(got, expected)


def test_prompt_for_weather():
    assert "sunny" in prompt_for_weather("ClearNoon")
    assert "sunset" in prompt_for_weather("ClearSunset")
    assert "rain" in prompt_for_weather("MidRainyNoon")
    assert "daytime" in prompt_for_weather(None)
