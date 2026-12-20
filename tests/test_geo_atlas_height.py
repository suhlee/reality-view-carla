"""geo_atlas_height 단위 테스트 (GPU/DA3 없이 순수 함수만)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_atlas_height import HeightAtlas, height_layer

META = {"ego_location": {"x": 0.0, "y": 0.0, "z": 0.0},
        "ego_rotation": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}}


def test_height_layer_bins():
    z = np.array([0.1, 0.35, 0.9, 1.5, 3.0, 5.0, 9.0])
    assert height_layer(z).tolist() == [-1, 0, 0, 1, 2, 3, 4]


def test_update_extract_roundtrip_and_age():
    atlas = HeightAtlas(META, size=64, extent=64.0, alpha=1.0)
    # 같은 기둥에 벽처럼 두 높이, 지면 점은 제외돼야 한다
    pts = np.array([[5.0, 2.0, 0.8], [5.0, 2.0, 2.5],
                    [5.0, 2.0, 0.1]], dtype=np.float32)
    cols = np.array([[200, 100, 50], [10, 20, 30], [0, 0, 0]],
                    dtype=np.uint8)
    atlas.update(pts, cols, META, frame_no=0)
    out_pts, out_cols = atlas.extract(META, frame_no=0)
    assert len(out_pts) == 2
    zs = sorted(out_pts[:, 2].tolist())
    assert abs(zs[0] - 0.8) < 0.01 and abs(zs[1] - 2.5) < 0.01
    # 과거만(min_age=1)이면 현재 프레임 관측은 빠진다
    past_pts, _ = atlas.extract(META, frame_no=0, min_age=1)
    assert len(past_pts) == 0
    # 만료: 10키프레임 뒤 max_age=3이면 사라진다
    old_pts, _ = atlas.extract(META, frame_no=10, max_age=3)
    assert len(old_pts) == 0
    keep_pts, _ = atlas.extract(META, frame_no=10, max_age=None)
    assert len(keep_pts) == 2


def test_stale_texel_replaced_not_blended():
    atlas = HeightAtlas(META, size=64, extent=64.0, alpha=0.5)
    pts = np.array([[5.0, 2.0, 0.8]], dtype=np.float32)
    atlas.update(pts, np.array([[200, 0, 0]], dtype=np.uint8),
                 META, frame_no=0)
    # 오래 뒤 같은 텍셀에 다른 색: 섞이지 않고 새 색이어야 한다
    atlas.update(pts, np.array([[0, 0, 200]], dtype=np.uint8),
                 META, frame_no=20)
    _p, cols = atlas.extract(META, frame_no=20)
    assert cols[0].tolist() == [0, 0, 200]


if __name__ == "__main__":
    test_height_layer_bins()
    test_update_extract_roundtrip_and_age()
    test_stale_texel_replaced_not_blended()
    print("test_geo_atlas_height 3/3")
