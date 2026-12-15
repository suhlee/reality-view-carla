#!/usr/bin/env python3
"""동적 잔상 제거 단위 테스트 (CARLA 불필요).

실행: python3 tests/test_dynamic_ghost.py
검증: 시맨틱 태그 마스크, bev.make_bev 동적 샘플 제외,
시간 누적에서 동적 물체가 차 밑으로 들어가도 잔상이 남지 않음(전/후).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bev  # noqa: E402
import temporal  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# 1. 시맨틱 태그 -> 동적 마스크 (CARLA 1.0: Car14/Pedestrians12/Dynamic21만,
#    Roads1/Buildings3 제외. 0.9.x 번호와 다름에 주의)
sem = np.zeros((20, 30, 3), dtype=np.uint8)
sem[:, :, 0] = 1
sem[2:5, 2:5, 0] = 14
sem[10, 10, 0] = 12
sem[15, 15, 0] = 21
sem[0, 0, 0] = 3
mask = temporal.dynamic_mask_from_semantic(sem, dilate_px=0)
check("동적 태그만 마스크", mask[3, 3] and mask[10, 10] and mask[15, 15]
      and not mask[0, 0] and not mask[19, 29] and mask.sum() == 11,
      f"sum={mask.sum()}")
mask_d = temporal.dynamic_mask_from_semantic(sem, dilate_px=2)
check("마스크 팽창", mask_d.sum() > mask.sum() and mask_d[1, 1],
      f"{mask.sum()}->{mask_d.sum()}")

# 2. bev.make_bev: 전방 카메라 전체가 동적이면 그 기여 제외 + dynamic_only 표시
cams = bev.load_rig(os.path.join(ROOT, "rig.yaml"))
colors = {"front": (255, 0, 0), "rear": (0, 200, 0),
          "left": (0, 0, 255), "right": (255, 255, 0)}
images = {n: np.full((720, 1280, 3), colors[n], dtype=np.uint8)
          for n in bev.CAMERA_NAMES}
bev_plain, _c, xx, yy, fp = bev.make_bev(images, cams, body_render=False)
masks = {n: np.zeros((360, 640), dtype=bool) for n in bev.CAMERA_NAMES}
masks["front"][:] = True  # 전방 전체 동적 (시맨틱 절반 해상도)
bev_masked, _c2, _x, _y, _f2, dyn = bev.make_bev(
    images, cams, body_render=False, dynamic_masks=masks, return_dynamic=True)
ahead = (np.abs(xx - 10.0) < 0.1) & (np.abs(yy) < 0.1)
check("마스킹 전 전방 셀은 전방 카메라 색 우세",
      bev_plain[ahead][0][0] > 150, str(bev_plain[ahead][0]))
check("마스킹 후 전방 카메라 색 제거",
      bev_masked[ahead][0][0] < bev_plain[ahead][0][0] - 50,
      f"{bev_plain[ahead][0]}->{bev_masked[ahead][0]}")
check("동적 우세 셀(가중치>0.5) 존재 (전방 영역)",
      (dyn["dynamic_weight_frac"] > 0.5).sum() > 1000
      and dyn["dynamic_weight_frac"][ahead][0] > 0.5,
      f"dominant={(dyn['dynamic_weight_frac'] > 0.5).sum()} "
      f"ahead_frac={dyn['dynamic_weight_frac'][ahead][0]:.2f} "
      f"only={dyn['dynamic_only'].sum()}")
check("clean_coverage <= coverage",
      (dyn["clean_coverage"] <= _c2).all())

# 3. 시간 누적 잔상 시나리오 (합성 BEV 그리드):
#    f0: 앞 지면 깨끗이 관측 -> f1: 그 자리에 다른 차량(동적, 빨강)
#    -> f2: ego가 그 자리로 진입해 차 밑(footprint)이 됨.
#    마스킹 전: 차 밑에 빨강 잔상. 마스킹 후: 과거 지면(회색)으로 채움.
extent, res = 8.0, 0.1
n = int(2 * extent / res)
cols = (np.arange(n) + 0.5) * res - extent
rows = extent - (np.arange(n) + 0.5) * res
gy, gx = np.meshgrid(cols, rows)
footprint = ((gx >= bev.FOOTPRINT["x_min"]) & (gx <= bev.FOOTPRINT["x_max"])
             & (gy >= bev.FOOTPRINT["y_min"]) & (gy <= bev.FOOTPRINT["y_max"]))
seen = ~footprint
gray = np.full((n, n, 3), 100, dtype=np.uint8)

def run_acc(mask_dynamic):
    acc = temporal.TemporalAccumulator(extent, res, decay=0.9,
                                       mask_dynamic=mask_dynamic)
    # f0 ego x=-4: 문제 영역(월드 x 3~4)은 상대 x 7~8이라 그리드 밖.
    # 대신 f0 ego x=0에서 깨끗이 보고, f1도 x=0에서 차량 등장,
    # f2 x=3.5 진입으로 단순화 (자세 warp 검증은 test_temporal 담당).
    pos, basis = temporal.pose_from_yaw(0.0, 0.0, 0.0)
    acc.update(gray, seen, pos, basis)
    dyn_cells = (gx >= 3.0) & (gx <= 4.0) & (np.abs(gy) <= 0.5)
    bev_dyn = gray.copy()
    bev_dyn[dyn_cells] = (255, 0, 0)
    # 마스킹 모드에서는 bev 합성 단계에서 이미 제외돼 지면색이 들어온다
    bev_in = gray if mask_dynamic else bev_dyn
    m1 = acc.update(bev_in, seen, pos, basis, dynamic=dyn_cells)
    pos2, basis2 = temporal.pose_from_yaw(3.5, 0.0, 0.0)
    m2 = acc.update(gray, seen, pos2, basis2)
    return acc, m1, m2

acc_before, mb1, mb2 = run_acc(mask_dynamic=False)
acc_after, ma1, ma2 = run_acc(mask_dynamic=True)
check("마스킹 전: 동적 셀 오염으로 기록", mb1["contaminated_cells"] > 50,
      str(mb1["contaminated_cells"]))
check("마스킹 전: 차 밑 진입 후 잔상(ghost) 잔존", mb2["ghost_cells"] > 50,
      f"ghost={mb2['ghost_cells']} area={mb2['ghost_area_m2']}m2")
fp_before = acc_before.acc[footprint]
check("마스킹 전: 차 밑 지면에 차량색(빨강) 잔상",
      (fp_before[:, 0] > 180).sum() > 50,
      f"red_cells={(fp_before[:, 0] > 180).sum()}")
check("마스킹 후: 오염/잔상 0",
      ma1["contaminated_cells"] == 0 and ma2["ghost_cells"] == 0)
check("마스킹 후: 동적 셀 과거 지면으로 채움",
      ma1["dynamic_filled_pct"] == 100.0, str(ma1["dynamic_filled_pct"]))
fp_after = acc_after.acc[footprint]
check("마스킹 후: 차 밑 지면 회색 유지 (빨강 없음)",
      (fp_after[:, 0] > 180).sum() == 0
      and acc_after.observed[footprint].mean() > 0.7,
      f"observed={acc_after.observed[footprint].mean():.2f}")

passed = sum(ok for _n, ok in checks)
print(f"\n{passed}/{len(checks)} passed")
sys.exit(0 if passed == len(checks) else 1)
