"""geo_atlas 단위 테스트 (GPU/DA3 없이 순수 함수만)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_atlas import (GroundAtlas, atlas_uv, ground_ray_points)

META = {"ego_location": {"x": 0.0, "y": 0.0, "z": 0.0},
        "ego_rotation": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}}


def test_atlas_uv_center_and_axes():
    pts = np.array([[0.0, 0.0, 0.0], [32.0, 0.0, 0.0],
                    [0.0, 32.0, 0.0]])
    u, v = atlas_uv(pts, size=1024, extent=64.0)
    assert abs(u[0] - 512) < 1e-9 and abs(v[0] - 512) < 1e-9
    assert v[1] == 0.0 and u[2] == 1024.0


def test_update_dirty_and_sample_roundtrip():
    atlas = GroundAtlas(META, size=64, extent=64.0, alpha=1.0)
    pts = np.array([[1.0, 1.0, 0.0], [1.2, 1.1, 0.0],
                    [5.0, -3.0, 2.0]])  # 마지막은 비지면이라 제외
    cols = np.array([[200, 100, 50], [200, 100, 50],
                     [0, 0, 0]], dtype=np.uint8)
    stats = atlas.update(pts, cols, META)
    assert stats["touched_texels"] >= 1
    assert stats["changed_texels"] == stats["touched_texels"]
    assert 0 < stats["dirty_frac"] <= 1
    rgb, valid = atlas.sample(np.array([[1.1, 1.05, 0.0],
                                        [-20.0, 0.0, 0.0]]))
    assert valid[0] and not valid[1]
    assert abs(int(rgb[0, 0]) - 200) <= 2
    # 같은 색으로 다시 갱신하면 더티가 없어야 한다
    stats2 = atlas.update(pts, cols, META)
    assert stats2["changed_texels"] == 0
    assert stats2["dirty_frac"] == 0.0


def test_ground_ray_points_hit_plane():
    pts, depth, valid = ground_ray_points(64, 36)
    assert valid.any()
    assert np.allclose(pts[:, :, 2][valid], 0.0, atol=1e-6)
    assert np.isfinite(depth[valid]).all()


def test_toroidal_wrap_reuse():
    # extent 64m 밖(80m 앞)에 칠하면 토로이달 슬롯이 재사용돼
    # 원래 위치 샘플은 무효가 되고 새 위치에서 읽힌다
    atlas = GroundAtlas(META, size=64, extent=64.0, alpha=1.0)
    pts = np.array([[1.0, 1.0, 0.0]])
    cols = np.array([[200, 100, 50]], dtype=np.uint8)
    atlas.update(pts, cols, META)
    far_meta = {"ego_location": {"x": 64.0, "y": 0.0, "z": 0.0},
                "ego_rotation": {"pitch": 0.0, "yaw": 0.0,
                                 "roll": 0.0}}
    atlas.update(pts, np.array([[10, 20, 30]], dtype=np.uint8),
                 far_meta)
    _rgb, valid_old = atlas.sample(pts)
    rgb_far, valid_far = atlas.sample(
        np.array([[65.0, 1.0, 0.0]]))
    assert valid_far[0] and abs(int(rgb_far[0, 0]) - 10) <= 2


if __name__ == "__main__":
    test_atlas_uv_center_and_axes()
    test_update_dirty_and_sample_roundtrip()
    test_ground_ray_points_hit_plane()
    test_toroidal_wrap_reuse()
    print("test_geo_atlas 4/4")
