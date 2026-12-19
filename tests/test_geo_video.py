import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo_video import label_frame, temporal_metrics  # noqa: E402


def test_identical_frames_zero_flicker():
    img = np.full((10, 10, 3), 100, np.uint8)
    m = temporal_metrics(img, img, img, img)
    assert m == {"render_mad": 0.0, "gt_mad": 0.0,
                 "excess_flicker": 0.0}


def test_render_only_change_is_excess():
    prev = np.zeros((10, 10, 3), np.uint8)
    cur = np.full((10, 10, 3), 10, np.uint8)
    m = temporal_metrics(prev, cur, prev, prev)
    assert m["render_mad"] == 10.0
    assert m["gt_mad"] == 0.0
    assert m["excess_flicker"] == 10.0


def test_matching_change_no_excess():
    prev = np.zeros((10, 10, 3), np.uint8)
    cur = np.full((10, 10, 3), 10, np.uint8)
    m = temporal_metrics(prev, cur, prev, cur)
    assert m["excess_flicker"] == 0.0


def test_label_frame_shape():
    gt = np.zeros((432, 768, 3), np.uint8)
    frame = label_frame(gt, gt, "test")
    assert frame.shape == (460, 1536, 3)
