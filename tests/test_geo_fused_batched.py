import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch
except ImportError:  # pytest 환경에서는 건너뛴다
    import pytest
    torch = pytest.importorskip("torch")

from geo_nosem import Da3DepthMode


def test_masked_median_lower_middle():
    values = torch.tensor([[1.0, 3.0, 2.0, 100.0],
                           [5.0, 1.0, 9.0, 9.0]])
    mask = torch.tensor([[True, True, True, False],
                         [True, True, False, False]])
    med, counts = Da3DepthMode._masked_median(torch, values, mask)
    # 짝수 개수는 torch.median과 같은 하위 중앙값.
    assert med.tolist() == [2.0, 1.0]
    assert counts.tolist() == [3, 2]


def test_stride_select_matches_idx_stride():
    mask = torch.zeros((2, 20), dtype=torch.bool)
    mask[0, ::2] = True       # 10개, cap 4 -> stride 3
    mask[1, :3] = True        # 3개, cap 4 -> stride 1
    sel, counts = Da3DepthMode._stride_select(torch, mask, 4)
    idx0 = torch.nonzero(mask[0]).ravel()[::3]
    assert torch.nonzero(sel[0]).ravel().tolist() == \
        idx0.tolist()
    assert sel[1].sum().item() == 3
    assert counts.tolist() == [10, 3]


def test_batched_is_default():
    # 정렬·합성 배치화 기본값 (2026-12-21 Lee 결정).
    import inspect
    sig = inspect.signature(Da3DepthMode.__init__)
    assert sig.parameters["fused_batched"].default is True
