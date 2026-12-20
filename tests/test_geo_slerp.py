#!/usr/bin/env python3
"""geo_slerp 단위 테스트 (CARLA/GPU 없이 실행)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo_reproject import ego_matrix
from geo_slerp import (display_sequence, forward_warp,
                       interpolate_pose, matrix_from_quat,
                       quat_from_matrix, slerp)
from geo_warp import unproject_gt

W, H = 768, 432


def meta(x=0.0, y=0.0, yaw=0.0, pitch=0.0, roll=0.0):
    return {"ego_location": {"x": x, "y": y, "z": 0.0},
            "ego_rotation": {"pitch": pitch, "yaw": yaw,
                             "roll": roll}}


def ground_zbuf():
    from geo_reproject import GT_POS
    from geo_warp import _gt_axes
    pts, valid, _ = unproject_gt(np.full((H, W), np.inf))
    f, _r, _u = _gt_axes()
    depth = (pts - GT_POS) @ f
    return np.where(valid, depth, np.inf).astype(np.float32)


class TestSlerp(unittest.TestCase):
    def test_quat_roundtrip(self):
        r, _ = ego_matrix(meta(yaw=30.0, pitch=5.0, roll=-3.0))
        r2 = matrix_from_quat(quat_from_matrix(r))
        self.assertLess(np.abs(r - r2).max(), 1e-9)

    def test_slerp_midpoint_yaw(self):
        # yaw 0 -> 90도 중간은 45도여야 한다
        r, pos = interpolate_pose(meta(), meta(x=10.0, yaw=90.0), 0.5)
        r45, _ = ego_matrix(meta(yaw=45.0))
        self.assertLess(np.abs(r - r45).max(), 1e-9)
        self.assertAlmostEqual(pos[0], 5.0)

    def test_slerp_constant_angular_speed(self):
        # 구간을 반씩 나눠도 각도 간격이 같아야 한다
        qa = quat_from_matrix(ego_matrix(meta(yaw=0.0))[0])
        qb = quat_from_matrix(ego_matrix(meta(yaw=80.0,
                                              pitch=10.0))[0])
        angles = []
        prev = qa
        for t in (0.25, 0.5, 0.75, 1.0):
            q = slerp(qa, qb, t)
            angles.append(2 * np.arccos(
                min(1.0, abs(float(np.dot(prev, q))))))
            prev = q
        self.assertLess(max(angles) - min(angles), 1e-9)

    def test_slerp_extrapolate(self):
        # yaw 0->10도 구간을 1.5배 외삽하면 15도
        r, _ = interpolate_pose(meta(), meta(yaw=10.0), 1.5)
        r15, _ = ego_matrix(meta(yaw=15.0))
        self.assertLess(np.abs(r - r15).max(), 1e-9)

    def test_identity_forward_warp(self):
        rng = np.random.default_rng(0)
        frame = (rng.random((H, W, 3)) * 255).astype(np.uint8)
        zbuf = ground_zbuf()
        out, hole = forward_warp(frame, zbuf, meta(),
                                 interpolate_pose(meta(), meta(), 0.5))
        self.assertLess(hole, 0.2)
        self.assertLess(
            np.abs(out.astype(float) - frame.astype(float)).mean(),
            30.0)

    def test_display_sequence_hold_and_slerp(self):
        rng = np.random.default_rng(1)
        renders = [(rng.random((H, W, 3)) * 255).astype(np.uint8)
                   for _ in range(5)]
        zbufs = [ground_zbuf()] * 5
        metas = [meta(x=float(i), yaw=float(i * 2)) for i in range(5)]
        hold, _ = display_sequence(renders, zbufs, metas, "hold2")
        self.assertTrue(np.array_equal(hold[1], renders[0]))
        self.assertTrue(np.array_equal(hold[2], renders[2]))
        slerp_out, holes = display_sequence(
            renders, zbufs, metas, "slerp2")
        self.assertTrue(np.array_equal(slerp_out[0], renders[0]))
        self.assertFalse(np.array_equal(slerp_out[1], renders[0]))
        self.assertEqual(len(holes), 2)


if __name__ == "__main__":
    unittest.main()


class TestSlerpDefault(unittest.TestCase):
    def test_default_display_mode(self):
        import inspect

        from geo_slerp import (DEFAULT_DISPLAY_MODE, DISPLAY_DELAY_S,
                               RENDER_FRACTION, display_mode_choice,
                               slerp2_ema05_sequence)
        from geo_video import is_keyframe
        self.assertEqual(DEFAULT_DISPLAY_MODE, "slerp2_ema05")
        self.assertEqual(display_mode_choice(), "slerp2_ema05")
        self.assertEqual(display_mode_choice("every_frame"),
                         "every_frame")
        self.assertEqual(DISPLAY_DELAY_S, 0.2)
        self.assertEqual(RENDER_FRACTION, 0.5)
        self.assertTrue(callable(slerp2_ema05_sequence))
        # 표시 50장 중 키프레임 렌더는 짝수 25장 + 마지막 1장
        self.assertEqual(
            sum(is_keyframe(n, 50) for n in range(50)), 26)
        with self.assertRaises(ValueError):
            display_mode_choice("hold2")

    def test_slerp2_ema05_sequence_keyframes_only(self):
        from geo_slerp import slerp2_ema05_sequence
        rng = np.random.default_rng(2)
        renders = [(rng.random((H, W, 3)) * 255).astype(np.uint8)
                   if i % 2 == 0 else None for i in range(5)]
        zbufs = [ground_zbuf() if i % 2 == 0 else None
                 for i in range(5)]
        metas = [meta(x=float(i), yaw=float(i * 2)) for i in range(5)]
        out, holes = slerp2_ema05_sequence(renders, zbufs, metas)
        self.assertEqual(len(out), 5)
        self.assertEqual(len(holes), 2)
        self.assertTrue(np.array_equal(out[0], renders[0]))
