#!/usr/bin/env python3
"""비+야간·고속 야간 검증 단위 테스트 (torch 불필요)."""
import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_night_validate import CONDITIONS
from geo_nosem import (DEFAULT_NIGHT_TEMPORAL_OFFSETS,
                       DEFAULT_TEMPORAL_OFFSETS)


def test_conditions_cover_rain_and_highspeed():
    assert CONDITIONS["rain_night"][1] is True
    assert CONDITIONS["rain_day"][1] is False
    assert CONDITIONS["highspeed_night"][1] is True
    assert CONDITIONS["clear_night"][1] is True


def test_night_accumulation_longer_than_day():
    assert -min(DEFAULT_NIGHT_TEMPORAL_OFFSETS) == 16
    assert -min(DEFAULT_TEMPORAL_OFFSETS) == 8


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok")
