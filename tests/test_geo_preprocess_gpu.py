import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_preprocess_gpu import target_size


def test_target_size_unfold_view():
    # 가상 핀홀 뷰 640x480, process_res 336 -> 336x252 (둘 다 14 배수)
    assert target_size(640, 480, 336) == (336, 252)


def test_target_size_patch_rounding():
    # 긴 변 504로 축소 후 각 변을 14 배수로 반올림
    w, h = target_size(1280, 720, 504)
    assert w % 14 == 0 and h % 14 == 0
    assert w == 504


def test_target_size_no_resize():
    assert target_size(336, 252, 336) == (336, 252)
