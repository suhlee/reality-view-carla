import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_accum import VARIANT_OFFSETS, adaptive_pick
from geo_nosem import DEFAULT_TEMPORAL_OFFSETS


def test_offsets():
    assert VARIANT_OFFSETS["cur_only"] == (0,)
    assert VARIANT_OFFSETS["accum1s"] == (0, -5, -10, -15, -20)
    # short가 코드 기본값과 같다 (2026-12-20 Lee 결정)
    assert VARIANT_OFFSETS["short"] == DEFAULT_TEMPORAL_OFFSETS
    for offsets in VARIANT_OFFSETS.values():
        assert offsets[0] == 0
        assert all(o <= 0 for o in offsets)
    # short/mid는 기본보다 구간이 짧다
    assert abs(VARIANT_OFFSETS["short"][-1]) < 20
    assert abs(VARIANT_OFFSETS["mid"][-1]) < 20


def test_adaptive_pick():
    speeds = [30.0, 60.0, 84.0]
    short = ["s0", "s1", "s2"]
    base = ["b0", "b1", "b2"]
    assert adaptive_pick(speeds, short, base) == ["b0", "s1", "s2"]
