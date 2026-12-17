#!/usr/bin/env python3
"""bev_depth_empty 빈 셀 채움 + sigma 파라미터 단위 테스트 (torch 불필요)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bev_depth_empty import CANDIDATES, fill_empty
from dinov2_lss import BEV_N, depth_distribution

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# sigma가 작을수록 분포가 좁다 (최대 확률 큼, 유효 bin 수 적음)
p_narrow = depth_distribution(np.array([10.0]), "da3_gauss", sigma_log=0.05)
p_base = depth_distribution(np.array([10.0]), "da3_gauss", sigma_log=0.10)
p_wide = depth_distribution(np.array([10.0]), "da3_gauss", sigma_log=0.20)
check("sigma 분포 합=1",
      all(abs(p.sum() - 1) < 1e-9 for p in (p_narrow, p_base, p_wide)))
check("sigma 좁을수록 최대 확률 큼",
      p_narrow.max() > p_base.max() > p_wide.max(),
      f"{p_narrow.max():.3f}>{p_base.max():.3f}>{p_wide.max():.3f}")
check("기본 sigma=0.10 (기존 동작 유지)",
      np.allclose(depth_distribution(np.array([10.0]), "da3_gauss"), p_base))

# fill_empty: 관측 셀 사이 빈 셀 1칸이 이웃 평균으로 채워진다
feat = np.zeros((BEV_N, BEV_N, 2), dtype=np.float32)
weight = np.zeros((BEV_N, BEV_N), dtype=np.float32)
feat[60, 59] = [2.0, 0.0]; weight[60, 59] = 1.0
feat[60, 61] = [0.0, 2.0]; weight[60, 61] = 1.0
f2, w2 = fill_empty(feat, weight)
check("빈 셀 채워짐 (이웃 평균)",
      np.allclose(f2[60, 60], [1.0, 1.0]) and w2[60, 60] > 0.01,
      f"feat={f2[60, 60]} w={w2[60, 60]:.3f}")
check("채워진 weight는 관측보다 낮음", w2[60, 60] < 1.0)
check("관측 셀 불변",
      np.allclose(f2[60, 59], [2.0, 0.0]) and w2[60, 59] == 1.0)
check("먼 빈 셀은 그대로", w2[0, 0] == 0 and (f2[0, 0] == 0).all())
check("원본 배열 불변", weight[60, 60] == 0)

# 후보 구성: 기준선 sigma010 포함 5개
check("후보 5개 + 기준선",
      len(CANDIDATES) == 5 and CANDIDATES["sigma010"] == ("da3_gauss", 0.10, False))

print(f"\n{passed}/{passed + failed} 통과")
sys.exit(1 if failed else 0)
