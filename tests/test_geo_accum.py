import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_accum import VARIANT_OFFSETS, adaptive_pick
from geo_nosem import DEFAULT_TEMPORAL_OFFSETS


def test_offsets():
    assert VARIANT_OFFSETS["cur_only"] == (0,)
    assert VARIANT_OFFSETS["accum1s"] == (0, -5, -10, -15, -20)
    # short는 2026-12-20 확정 당시 간격2 정의(역사 기록)이고,
    # 2026-12-21 간격4 확정으로 코드 기본값은 구간 길이만 같다
    assert VARIANT_OFFSETS["short"] == (0, -2, -4, -6, -8)
    assert DEFAULT_TEMPORAL_OFFSETS == (0, -4, -8)
    assert VARIANT_OFFSETS["short"][-1] == \
        DEFAULT_TEMPORAL_OFFSETS[-1]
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
