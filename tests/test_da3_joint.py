#!/usr/bin/env python3
"""da3_joint 공동 정렬 단위 테스트 (torch 불필요)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from da3_joint import aligned_depth, joint_align, overlap_consistency
from da3_multiview import TARGET_W

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# 합성 장면: 같은 src 격자를 보는 3개 뷰, 진짜 깊이 d, 뷰별 진짜
# (a, b). 지면 마스크는 뷰마다 거리 구간이 달라(근/중/원) 독립 정렬
# 외삽이 흔들리는 상황을 흉내 낸다.
rng = np.random.default_rng(1)
h, w = 60, 90
d_true = rng.uniform(2, 25, (h, w))
src = np.arange(h * w).reshape(h, w)
true_params = [(4.0, -0.3), (1.0, 0.4), (12.0, -1.0)]
ground_ranges = [(2, 6), (5, 15), (12, 25)]
view_data = []
for (a, b), (lo, hi) in zip(true_params, ground_ranges):
    cos_axis = rng.uniform(0.7, 1.0, (h, w))
    pred = (d_true * cos_axis - b) / a
    ground_mask = (d_true >= lo) & (d_true < hi)
    view_data.append({
        "pred": pred, "cos_axis": cos_axis, "ground_t": d_true.copy(),
        "ground_mask": ground_mask, "src_index": src,
        "indep_depth": d_true.copy(),
    })

# 독립 파라미터가 어긋난 상태(스케일 15% 오차)에서 시작
indep = [(a * 1.15, b + 0.2) for a, b in true_params]
for vd, p in zip(view_data, indep):
    vd["indep_depth"] = aligned_depth(vd["pred"], vd["cos_axis"], p)

params, diag = joint_align(view_data, indep, lambda_overlap=1.0)
err_indep = np.mean([abs(p[0] / t[0] - 1) for p, t in zip(indep, true_params)])
err_joint = np.mean([abs(p[0] / t[0] - 1) for p, t in zip(params, true_params)])
check("공동 정렬이 진짜 스케일에 더 가까움", err_joint < err_indep / 3,
      f"indep {err_indep:.3f} -> joint {err_joint:.3f}")
check("겹침 쌍 생성", diag["n_overlap_pairs"] > 100,
      f"n={diag['n_overlap_pairs']}")

cons_indep = overlap_consistency(view_data, indep)
cons_joint = overlap_consistency(view_data, params)
check("겹침 일치 개선",
      cons_joint["rel_diff_median"] < cons_indep["rel_diff_median"] / 3,
      f"{cons_indep['rel_diff_median']:.3f} -> "
      f"{cons_joint['rel_diff_median']:.3f}")

# lambda=0이면 지면 항만으로 풀려도 발산하지 않는다
params0, _ = joint_align(view_data, indep, lambda_overlap=0.0)
check("lambda=0 유한", all(np.isfinite(p).all() for p in params0))

# 정렬 깊이 복원: 진짜 파라미터면 d_true 그대로
rec = aligned_depth(view_data[0]["pred"], view_data[0]["cos_axis"],
                    true_params[0])
# float32 연산이라 허용 오차 1e-5 (2026-12-20 속도 최적화)
check("aligned_depth 복원", np.max(np.abs(rec - d_true)) < 1e-5)

print(f"\n{passed}/{passed + failed} 통과")
sys.exit(1 if failed else 0)
