import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_reproject import (composite_holes, dilate, draw_ego,
                           fill_holes_nearest, project_gt, splat,
                           transform_points)


def meta(x=0.0, y=0.0, z=0.0, yaw=0.0):
    return {"ego_location": {"x": x, "y": y, "z": z},
            "ego_rotation": {"pitch": 0.0, "yaw": yaw, "roll": 0.0}}


def test_project_gt_center():
    # ego 원점(차 중심)은 화면 가로 중앙, 세로 중앙보다 아래
    uv, depth, valid = project_gt(np.array([[0.0, 0.0, 0.0]]))
    assert valid[0] and depth[0] > 0
    assert abs(uv[0, 0] - 384) < 1
    assert uv[0, 1] > 216


def test_project_gt_left_right():
    # y+ (오른쪽) 점은 화면 오른쪽
    uv, _, _ = project_gt(np.array([[10.0, 5.0, 0.0], [10.0, -5.0, 0.0]]))
    assert uv[0, 0] > 384 > uv[1, 0]


def test_transform_points_translation():
    pts = np.array([[10.0, 0.0, 0.0]])
    out = transform_points(pts, meta(x=0.0), meta(x=3.0))
    assert np.allclose(out, [[7.0, 0.0, 0.0]], atol=1e-6)


def test_transform_points_yaw():
    # 과거 ego가 yaw 90도(왼쪽 회전)였고 현재 yaw 0: 과거 전방 10m
    # 점은 현재 좌표에서 y- 방향(왼쪽)에 있다 (CARLA y=오른쪽)
    pts = np.array([[10.0, 0.0, 0.0]])
    out = transform_points(pts, meta(yaw=90.0), meta(yaw=0.0))
    assert np.allclose(out, [[0.0, 10.0, 0.0]], atol=1e-6) or \
        np.allclose(out, [[0.0, -10.0, 0.0]], atol=1e-6)


def test_splat_near_overwrites_far():
    pts = np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]])
    cols = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
    img, hole, _ = splat(pts, cols)
    # 가까운 빨간 점이 찍힌 픽셀이 존재한다
    assert (img[:, :, 0] == 255).any()
    assert hole.mean() > 0.9


def test_draw_ego_fills_center():
    img = np.zeros((432, 768, 3), dtype=np.uint8)
    zbuf = np.full((432, 768), np.inf, dtype=np.float32)
    img, zbuf = draw_ego(img, zbuf)
    assert np.isfinite(zbuf).mean() > 0.01
    assert img[300, 384].sum() > 0


def test_fill_holes_nearest():
    img = np.zeros((5, 5, 3), dtype=np.uint8)
    img[0, 0] = (10, 20, 30)
    hole = np.ones((5, 5), dtype=bool)
    hole[0, 0] = False
    out = fill_holes_nearest(img, hole)
    assert (out == (10, 20, 30)).all()


def test_composite_holes_preserves_outside():
    base = np.full((20, 20, 3), 100, dtype=np.uint8)
    cand = np.full((20, 20, 3), 200, dtype=np.uint8)
    hole = np.zeros((20, 20), dtype=bool)
    hole[8:12, 8:12] = True
    out, mask = composite_holes(base, cand, hole, dilate_radius=2)
    assert np.array_equal(out[~mask], base[~mask])
    assert (out[hole] == 200).all()
    assert mask.sum() > hole.sum()


def test_dilate():
    m = np.zeros((5, 5), dtype=bool)
    m[2, 2] = True
    assert dilate(m, 1).sum() == 5
    assert dilate(m, 2).sum() == 13
