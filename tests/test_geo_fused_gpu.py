import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_fused_gpu import overlap_pairs, stride_step


def test_stride_step():
    assert stride_step(100, 6000) == 1
    assert stride_step(6000, 6000) == 1
    assert stride_step(6001, 6000) == 2
    assert stride_step(20000, 6000) == 4


def test_overlap_pairs_common_src():
    # 8x8 src, 4간격 부분표본은 (0,0),(0,4),(4,0),(4,4)
    a = np.arange(64).reshape(8, 8)
    b = a + 4  # 부분표본 값 4,8,36,40 -> 공통은 4,36
    pairs = overlap_pairs([a, b])
    assert len(pairs) == 1
    i, j, idx_i, idx_j = pairs[0]
    assert (i, j) == (0, 1)
    assert len(idx_i) == len(idx_j) == 2
    sub_a = a[::4, ::4].ravel()
    sub_b = b[::4, ::4].ravel()
    assert (sub_a[idx_i] == sub_b[idx_j]).all()


def test_overlap_pairs_first_observation():
    # 같은 src가 여러 번 나오면 첫 관측만 쓴다
    a = np.zeros((8, 8), dtype=int)
    b = np.zeros((8, 8), dtype=int)
    pairs = overlap_pairs([a, b])
    _i, _j, idx_i, idx_j = pairs[0]
    assert idx_i.tolist() == [0]
    assert idx_j.tolist() == [0]
