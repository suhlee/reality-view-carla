import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo_gaussian_head2 import (FEAT_DIMS, estimate_normals,
                                local_density, project_fisheye)


def test_density_counts():
    pts = np.array([[0, 0, 0], [0.1, 0, 0], [5, 5, 0]], np.float32)
    d = local_density(pts)
    assert d.shape == (3, 2)
    assert d[0, 0] > d[2, 0]


def test_normals_ground_plane():
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.uniform(-1, 1, (200, 2)),
                          rng.normal(0, 0.005, (200, 1))], axis=1)
    n = estimate_normals(pts.astype(np.float32))
    assert np.median(np.abs(n[:, 2])) > 0.9


def test_projection_front_center():
    # 전방 카메라 광축 방향 점은 화면 중심 근처여야 한다.
    import math
    pitch = math.radians(-10)
    axis = np.array([math.cos(pitch), 0, math.sin(pitch)])
    pts = (np.array([2.40, 0, 0.75]) + axis * 10)[None].astype(np.float32)
    uv, valid, theta = project_fisheye(pts, "front")
    assert valid[0] and theta[0] < 0.01
    assert abs(uv[0, 0] - 640) < 2 and abs(uv[0, 1] - 360) < 2


def test_projection_right_up_all_cameras():
    # 2026-12-23 거울상 버그 재발 방지: 4개 카메라 모두 카메라
    # 오른쪽 점은 이미지 오른쪽(u>640), 위 점은 이미지 위(v<360).
    # 중심점만 보면 좌우 반전을 못 잡는다.
    from da3_depth import CAMERAS, RIG, camera_axes
    for cam in CAMERAS:
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        pos = np.array(RIG[cam]["pos"], np.float64)
        pts = np.stack([pos + (f + 0.5 * r) * 10,
                        pos + (f - 0.5 * r) * 10,
                        pos + (f + 0.5 * u) * 10]).astype(np.float32)
        uv, valid, _ = project_fisheye(pts, cam)
        assert valid.all(), cam
        assert uv[0, 0] > 640 + 50, (cam, uv[0])   # 오른쪽 점
        assert uv[1, 0] < 640 - 50, (cam, uv[1])   # 왼쪽 점
        assert uv[2, 1] < 360 - 50, (cam, uv[2])   # 위 점
        # 거울상 재현 옵션은 좌우만 뒤집고 상하는 같아야 한다.
        uvm, _, _ = project_fisheye(pts, cam, mirror=True)
        assert uvm[0, 0] < 640 - 50, (cam, uvm[0])
        assert abs(uvm[2, 1] - uv[2, 1]) < 1.0, cam


def test_feat_dims():
    assert FEAT_DIMS["data300"] == 11
    assert FEAT_DIMS["offset"] == 32
