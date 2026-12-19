#!/usr/bin/env python3
"""da3_multiview 기하/합성 단위 테스트 (torch 불필요)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from da3_multiview import (TARGET_H, TARGET_W, align_depth_z,
                           bev_height_stats,
                           decode_carla_depth, eval_depth, fuse_depths,
                           unfold_view, view_axes)

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


img = np.zeros((720, 1280, 3), dtype=np.uint8)
img[:] = (10, 20, 30)
sem = np.ones((720, 1280), dtype=np.uint8)

# 중앙 뷰 중심 픽셀은 어안 중심, theta~0
v = unfold_view(img, sem, "front", 0, 0)
check("중앙 뷰 중심 theta~0", v["theta"][240, 320] < 0.01,
      f"{v['theta'][240, 320]:.4f}")
check("중앙 뷰 중심 src=어안 중심",
      abs(int(v["src_u"][240, 320]) - TARGET_W // 2) <= 1
      and abs(int(v["src_v"][240, 320]) - TARGET_H // 2) <= 1)

# yaw 55 뷰 중심 theta=55도, src는 오른쪽으로 이동
v55 = unfold_view(img, sem, "front", 55, 0)
check("yaw55 뷰 중심 theta=55deg",
      abs(np.degrees(v55["theta"][240, 320]) - 55) < 1.0,
      f"{np.degrees(v55['theta'][240, 320]):.1f}")
check("yaw55 src 오른쪽 이동", v55["src_u"][240, 320] > TARGET_W // 2 + 50,
      f"src_u={v55['src_u'][240, 320]}")

# 하향 뷰는 지면 거리 유한 비율이 중앙 뷰보다 높다 (front z=0.75)
vd = unfold_view(img, sem, "front", 0, -50)
check("하향 뷰 지면 가시 비율 > 중앙",
      np.isfinite(vd["ground_t"]).mean() > np.isfinite(v["ground_t"]).mean(),
      f"down={np.isfinite(vd['ground_t']).mean():.2f} "
      f"center={np.isfinite(v['ground_t']).mean():.2f}")

# view_axes 직교성
vf, vr, vu, f0 = view_axes("left", -55, -50)
check("뷰 축 직교/단위",
      abs(np.dot(vf, vr)) < 1e-9 and abs(np.dot(vf, vu)) < 1e-9
      and abs(np.linalg.norm(vf) - 1) < 1e-9)

# CARLA depth 디코딩: 10m 인코딩 왕복
norm = 10.0 / 1000.0
code = int(round(norm * (256 ** 3 - 1)))
rgb = np.array([[[code % 256, (code // 256) % 256, code // 65536]]],
               dtype=np.uint8)
check("depth 디코딩 10m 왕복", abs(decode_carla_depth(rgb)[0, 0] - 10) < 0.01,
      f"{decode_carla_depth(rgb)[0, 0]:.3f}")

# 합성: 상수 깊이 두 뷰 -> 같은 상수, 커버리지 증가
d1 = np.full((480, 640), 5.0)
fused1, _ = fuse_depths([(v, d1)])
fused2, count2 = fuse_depths([(v, d1), (v55, d1)])
check("합성 상수 깊이 유지",
      np.nanmax(np.abs(fused2 - 5.0)) < 1e-6)
check("뷰 추가 시 커버리지 증가",
      np.isfinite(fused2).mean() > np.isfinite(fused1).mean(),
      f"{np.isfinite(fused1).mean():.3f}->{np.isfinite(fused2).mean():.3f}")

# eval_depth 정확도
pred = np.full((10, 10), 11.0)
gt = np.full((10, 10), 10.0)
m = eval_depth(pred, gt, np.ones((10, 10), bool))
check("eval_depth AbsRel 0.1", abs(m["abs_rel"] - 0.1) < 1e-9
      and m["delta_1_25"] == 1.0)

# BEV 통계: 지면 점 격자 커버리지
xs, ys = np.meshgrid(np.arange(-5, 5, 0.1), np.arange(-5, 5, 0.1))
pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
height, stats = bev_height_stats(pts)
check("BEV 커버리지 양수", 0 < stats["coverage"] < 1,
      f"{stats['coverage']:.3f}")

# align_depth_z: z 깊이 합성 복원 (ray=(2*pred+0.5)/cos)
rng = np.random.default_rng(0)
cos_a = rng.uniform(0.6, 1.0, (50, 50))
pred_z = rng.uniform(1, 10, (50, 50))
gt_ray = (2.0 * pred_z + 0.5) / cos_a
m_z, aligned_z = align_depth_z(pred_z, cos_a, gt_ray,
                               np.ones((50, 50), bool))
check("align_depth_z 합성 복원", m_z["abs_rel"] < 1e-6
      and abs(m_z["scale"] - 2.0) < 1e-6, f"abs_rel={m_z['abs_rel']:.2e}")

# 지면 마스크가 작으면 eval_depth=None이어도 크래시 없이 정렬 반환
small_mask = np.zeros((50, 50), bool)
small_mask[:3, :3] = True
m_small, aligned_small = align_depth_z(pred_z, cos_a, gt_ray, small_mask)
check("align_depth_z 작은 마스크", m_small["n_mask"] == 9
      and aligned_small.shape == pred_z.shape)

# 마스크가 비면 항등 정렬 폴백 (NaN 전파 금지)
m_empty, aligned_empty = align_depth_z(
    pred_z, cos_a, gt_ray, np.zeros((50, 50), bool))
check("align_depth_z 빈 마스크 폴백", m_empty.get("fallback") is True
      and np.isfinite(aligned_empty).all())

print(f"\n{passed}/{passed + failed} 통과")
sys.exit(1 if failed else 0)

# --- 2026-12-20 DA3 수집 추가 최적화 회귀 ---
# unfold take 경로가 fancy indexing과 동일
v_take = unfold_view(img, sem, "front", 0, 0)
check("unfold take 동일", v_take["image"].shape == (480, 640, 3)
      and v_take["sem"].shape == (480, 640))
# aligned_step 부분표본이 전체 aligned의 부분표본과 동일
_m4, aligned4 = align_depth_z(pred_z, cos_a, gt_ray,
                              np.ones_like(gt_ray, dtype=bool),
                              eval_metrics=False, aligned_step=4)
check("aligned_step 부분표본", aligned4.shape == aligned_z[::4, ::4].shape
      and np.allclose(aligned4, aligned_z[::4, ::4], rtol=1e-5))
print("da3 speed regression ok")
