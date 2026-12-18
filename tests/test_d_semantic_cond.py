import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from d_semantic_cond import (D_CLASS_NAMES, TAG_TO_DCLASS,
                             class_codebook, encode_label)


def test_codebook_deterministic_unit_norm():
    a, b = class_codebook(), class_codebook()
    assert a.shape == (len(D_CLASS_NAMES), 64)
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)


def test_encode_label_unknown_zero():
    label = np.array([[0, -1], [5, 8]])
    feat, valid = encode_label(label)
    assert feat.shape == (2, 2, 64)
    assert valid.tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert np.all(feat[0, 1] == 0)
    assert np.allclose(feat[0, 0], class_codebook()[0])


def test_tag_mapping_covers_key_tags():
    # 도로/차선/보도/건물/차량/신호등/보행자/지면
    for tag in (1, 24, 2, 3, 14, 7, 12, 25):
        assert tag in TAG_TO_DCLASS
    assert D_CLASS_NAMES[TAG_TO_DCLASS[14]] == "vehicle"
    assert D_CLASS_NAMES[TAG_TO_DCLASS[1]] == "road"


def test_fill_label_nearest():
    from d_semantic_cond import fill_label_nearest
    label = np.full((120, 120), -1, dtype=np.int8)
    label[30, 30] = 0
    label[90, 90] = 5
    filled, weight = fill_label_nearest(label)
    assert filled[60, 60] == -1  # ego footprint
    assert (filled >= 0).mean() > 0.3
    assert weight[30, 30] == 1.0
    assert 0.7 <= weight[35, 35] < 1.0
