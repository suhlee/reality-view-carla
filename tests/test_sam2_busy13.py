#!/usr/bin/env python3
"""sam2_busy13 유틸 단위 테스트 (torch/SAM 가중치 불필요)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sam2_busy13 import mask_fraction_grid, metric, select_grid_masks

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


m = metric(tp=80, fp=20, fn=20)
check("metric recall/precision/iou",
      abs(m["recall"] - 0.8) < 1e-9 and abs(m["precision"] - 0.8) < 1e-9
      and abs(m["iou"] - 80 / 120) < 1e-9)

frac = mask_fraction_grid(np.ones((480, 640), dtype=bool))
check("mask_fraction_grid 전부 1", frac.shape == (27, 36)
      and np.allclose(frac, 1.0))
frac0 = mask_fraction_grid(np.zeros((480, 640), dtype=bool))
check("mask_fraction_grid 전부 0", np.allclose(frac0, 0.0))

# 객체 선택: 높은 점수+높이 있는 마스크만, 중복 제거, 지면 제외
masks = np.zeros((4, 100, 100), dtype=bool)
masks[0, 10:30, 10:30] = True       # 객체
masks[1, 10:30, 10:30] = True       # 중복
masks[2, 50:90, 10:90] = True       # 지면 (낮은 높이)
masks[3, 60:70, 60:70] = True       # 낮은 점수
scores = np.array([0.95, 0.90, 0.99, 0.50])
heights = [(1.0, 1.5), (1.0, 1.5), (0.0, 0.1), (1.0, 1.2)]
union, kept = select_grid_masks(masks, scores, heights)
check("grid 선택 객체 1개만", kept == [0] and union.sum() == 400,
      f"kept={kept}")

print(f"\n{passed}/{passed + failed} 통과")
sys.exit(1 if failed else 0)
