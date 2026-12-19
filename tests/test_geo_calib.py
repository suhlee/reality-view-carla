import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import da3_depth
from da3_depth import RIG
from geo_calib import ORIGINAL_RIG, VARIANTS, apply_calib_error, restore_rig


def test_apply_and_restore():
    apply_calib_error(1.0, 2.0, 0.05)
    for name, cam in ORIGINAL_RIG.items():
        assert RIG[name]["pitch"] == cam["pitch"] + 1.0
        assert RIG[name]["yaw"] == cam["yaw"] + 2.0
        assert RIG[name]["pos"][2] == cam["pos"][2] + 0.05
        assert RIG[name]["pos"][:2] == cam["pos"][:2]
    restore_rig()
    assert RIG == ORIGINAL_RIG


def test_cache_cleared():
    da3_depth._ground_range_cache[("x", 1, 1)] = None
    apply_calib_error(0.5, 0.0, 0.0)
    assert da3_depth._ground_range_cache == {}
    restore_rig()


def test_variants_cover_axes():
    assert VARIANTS["base"] == (0.0, 0.0, 0.0)
    assert VARIANTS["combo_good"] == (0.5, 0.5, 0.05)
    assert VARIANTS["combo_bad"] == (2.0, 2.0, 0.10)
    # 한 축씩만 움직이는 변형이 축마다 있어야 한다
    for axis in range(3):
        singles = [v for v in VARIANTS.values()
                   if sum(1 for x in v if x != 0) == 1 and v[axis] != 0]
        assert len(singles) >= 2


if __name__ == "__main__":
    test_apply_and_restore()
    test_cache_cleared()
    test_variants_cover_axes()
    print("3/3 passed")
