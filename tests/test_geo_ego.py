import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_ego import (HALF_LENGTH, HALF_WIDTH, HEIGHT, draw_ego_v2,
                     ego_mask, ego_mesh)


def test_mesh_within_measured_dims():
    for verts, _faces, _c, _ss, _sp in ego_mesh():
        assert np.abs(verts[:, 0]).max() <= HALF_LENGTH + 0.03
        # 미러는 차체 폭 밖으로 조금 나간다
        assert np.abs(verts[:, 1]).max() <= HALF_WIDTH + 0.11
        assert verts[:, 2].min() >= -0.01
        assert verts[:, 2].max() <= HEIGHT + 0.01


def test_mask_sane_area_and_center():
    mask = ego_mask()
    frac = mask.mean()
    assert 0.015 < frac < 0.06
    ys, xs = np.where(mask)
    assert abs(xs.mean() - 384) < 25  # 화면 중앙 부근
    assert 150 < ys.min() < 260 < ys.max() < 380


def test_draw_ego_v2_respects_foreground_depth():
    img = np.full((432, 768, 3), 100, dtype=np.uint8)
    # 배경이 ego보다 앞에 있으면 ego가 덮지 못한다
    z_near = np.full((432, 768), 1.0, dtype=np.float32)
    out, _ = draw_ego_v2(img.copy(), z_near.copy(), shadow=False)
    assert (out == 100).all()
    # 배경이 멀면 ego가 그려진다
    z_far = np.full((432, 768), 30.0, dtype=np.float32)
    out, zbuf = draw_ego_v2(img.copy(), z_far.copy(), shadow=False)
    changed = (out != 100).any(axis=-1)
    assert changed.sum() > 5000
    assert (zbuf[changed] < 30.0).mean() > 0.9


def test_shadow_darkens_only_background():
    img = np.full((432, 768, 3), 160, dtype=np.uint8)
    z_far = np.full((432, 768), 30.0, dtype=np.float32)
    plain, _ = draw_ego_v2(img.copy(), z_far.copy(), shadow=False)
    shaded, _ = draw_ego_v2(img.copy(), z_far.copy(), shadow=True)
    # 그림자는 어둡게만 하고, ego 본체 색은 바꾸지 않는다
    assert (shaded.astype(int) <= plain.astype(int) + 1).all()
    assert (shaded < plain).any(axis=-1).sum() > 500
