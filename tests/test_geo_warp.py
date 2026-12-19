#!/usr/bin/env python3
"""geo_warp 단위 테스트 (CARLA/GPU 없이 실행)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo_reproject import GT_POS, project_gt
from geo_warp import WarpSmoother, unproject_gt, warp_previous, \
    warp_sequence

W, H = 768, 432


def meta(x=0.0, y=0.0, yaw=0.0):
    return {"ego_location": {"x": x, "y": y, "z": 0.0},
            "ego_rotation": {"pitch": 0.0, "yaw": yaw, "roll": 0.0}}


def ground_zbuf():
    """지면 평면(z=0)만 있는 장면의 깊이 버퍼."""
    pts, valid, _ = unproject_gt(np.full((H, W), np.inf))
    # 지면 교차점의 카메라 깊이를 다시 계산
    from geo_warp import _gt_axes
    f, _r, _u = _gt_axes()
    depth = (pts - GT_POS) @ f
    return np.where(valid, depth, np.inf).astype(np.float32)


class TestGeoWarp(unittest.TestCase):
    def test_unproject_roundtrip(self):
        # 알려진 3D 점을 투영한 깊이로 복원하면 원래 점이어야 함
        pt = np.array([[10.0, 2.0, 0.0]])
        uv, depth, valid = project_gt(pt)
        self.assertTrue(valid[0])
        zbuf = np.full((H, W), np.inf, dtype=np.float32)
        u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
        zbuf[v, u] = depth[0]
        pts, ok, finite = unproject_gt(zbuf)
        self.assertTrue(finite[v, u])
        self.assertLess(np.linalg.norm(pts[v, u] - pt[0]), 0.1)

    def test_identity_pose_warp_is_prev(self):
        rng = np.random.default_rng(0)
        prev = (rng.random((H, W, 3)) * 255)
        zbuf = ground_zbuf()
        warped, valid = warp_previous(prev, zbuf, zbuf,
                                      meta(), meta())
        # 지면이 보이는 픽셀에서는 이전 화면 그대로여야 함
        self.assertGreater(valid.mean(), 0.5)
        err = np.abs(warped - prev)[valid].mean()
        self.assertLess(err, 2.0)

    def test_forward_motion_shifts_ground(self):
        # 앞으로 2m 이동하면 지면 무늬는 화면 아래쪽(가까운 쪽)으로
        # 옮겨져야 한다: 워핑 결과의 밝은 띠가 원래보다 아래 행에 옴
        prev = np.zeros((H, W, 3))
        prev[200:210, :] = 255.0
        zbuf = ground_zbuf()
        warped, valid = warp_previous(prev, zbuf, zbuf,
                                      meta(x=0.0), meta(x=2.0))
        # 중심 열은 ego 상자 항등 구간이라 옆 열에서 확인
        rows = np.where(warped[:, 100, 0] > 128)[0]
        self.assertTrue(len(rows) > 0)
        self.assertGreater(rows.mean(), 210)

    def test_ego_pixels_identity(self):
        # ego 차체 깊이 픽셀은 자세가 바뀌어도 같은 픽셀을 샘플링
        rng = np.random.default_rng(1)
        prev = (rng.random((H, W, 3)) * 255)
        # ego 중심(0,0,0.8)을 향한 픽셀 깊이 설정
        pt = np.array([[0.0, 0.0, 0.8]])
        uv, depth, _ = project_gt(pt)
        zbuf = ground_zbuf()
        u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
        zbuf[v, u] = depth[0]
        warped, valid = warp_previous(prev, zbuf, zbuf,
                                      meta(yaw=0.0), meta(yaw=20.0))
        self.assertTrue(valid[v, u])
        self.assertTrue(np.allclose(warped[v, u], prev[v, u]))

    def test_prev_ego_sample_rejected(self):
        # 전진 후 차 뒤 지면 점이 이전 ego 차체 픽셀을 샘플링하면
        # 잔상이 생기므로 거부돼야 한다
        prev = np.full((H, W, 3), 255.0)
        zbuf = ground_zbuf()
        uv, _d, _v = project_gt(np.array([[-4.0, 0.0, 0.0]]))
        u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
        _warped, valid = warp_previous(prev, zbuf, zbuf,
                                       meta(x=0.0), meta(x=2.0))
        self.assertFalse(valid[v, u])

    def test_occlusion_rejects(self):
        # 이전 깊이가 크게 다르면(가려졌던 점) 무효여야 함
        prev = np.full((H, W, 3), 100.0)
        zbuf = ground_zbuf()
        prev_zbuf = zbuf.copy()
        prev_zbuf[:] = 3.0  # 이전 화면은 가까운 벽으로 가득
        _warped, valid = warp_previous(prev, prev_zbuf, zbuf,
                                       meta(), meta())
        self.assertLess(valid.mean(), 0.2)

    def test_smoother_first_frame_and_alpha(self):
        zbuf = ground_zbuf()
        f1 = np.full((H, W, 3), 0, dtype=np.uint8)
        f2 = np.full((H, W, 3), 200, dtype=np.uint8)
        outs, fracs = warp_sequence([f1, f2], [zbuf, zbuf],
                                    [meta(), meta()])
        self.assertTrue(np.array_equal(outs[0], f1))
        # 같은 자세·지면 픽셀은 0.5*200+0.5*0=100
        self.assertEqual(int(outs[1][300, W // 2, 0]), 100)
        self.assertEqual(len(fracs), 1)

    def test_mix_unwarped_and_tol(self):
        # 가림 허용오차를 크게 주면 거부되던 픽셀이 유효해진다
        prev = np.full((H, W, 3), 100.0)
        zbuf = ground_zbuf()
        prev_zbuf = np.full_like(zbuf, 3.0)
        _w, valid_strict = warp_previous(prev, prev_zbuf, zbuf,
                                         meta(), meta())
        _w, valid_loose = warp_previous(prev, prev_zbuf, zbuf,
                                        meta(), meta(),
                                        occlusion_tol=100.0)
        self.assertGreater(valid_loose.mean(), valid_strict.mean())
        # mix_unwarped=1이면 워핑 없이 ema와 같아야 한다
        f1 = np.full((H, W, 3), 0, dtype=np.uint8)
        f2 = np.full((H, W, 3), 200, dtype=np.uint8)
        outs, _ = warp_sequence([f1, f2], [zbuf, zbuf],
                                [meta(), meta(x=2.0)],
                                mix_unwarped=1.0)
        self.assertEqual(int(outs[1][300, W // 2, 0]), 100)

    def test_smoother_reset(self):
        zbuf = ground_zbuf()
        s = WarpSmoother()
        f = np.full((H, W, 3), 50, dtype=np.uint8)
        s(f, zbuf, meta())
        s.reset()
        out = s(np.full((H, W, 3), 90, dtype=np.uint8), zbuf, meta())
        self.assertTrue(np.all(out == 90))


if __name__ == "__main__":
    unittest.main()
