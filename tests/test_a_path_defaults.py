#!/usr/bin/env python3
"""A안 기본 설정(2026-12-17 Lee 승인) 단위 테스트 (torch 불필요).

기본값: 어안4 본선 + DINOv2 ViT-S/14 + da3_gauss sigma_log=0.10 +
빈 셀 1칸 채움(특징+SAM 게이트 점수) + SAM 게이팅 임계값 0.05.
"""
import inspect
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bev_depth_empty import CANDIDATES, DEFAULT_CANDIDATE, GATE_THRESHOLD
from dinov2_lss import (A_PATH_DEFAULTS, BEV_N, DEFAULT_ENCODER,
                        DEFAULT_SAM_GATE_THRESHOLD, GAUSS_SIGMA_LOG,
                        build_bev_modes, build_dinov2, build_gate_score_map,
                        depth_distribution)
from pinhole_bev import GATE_THRESHOLD as PIN_GATE
from sam2_busy13 import DEFAULT_GATE_THRESHOLD

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


check("A_PATH_DEFAULTS 값",
      A_PATH_DEFAULTS == {
          "camera_rig": "fisheye4", "encoder": "vits14",
          "depth_mode": "da3_gauss", "sigma_log": 0.10,
          "fill_empty_cells": True, "fill_radius_cells": 1,
          "sam_gate_threshold": 0.05}, str(A_PATH_DEFAULTS))
check("sigma 기본 0.10",
      GAUSS_SIGMA_LOG == 0.10 and np.allclose(
          depth_distribution(np.array([10.0]), "da3_gauss"),
          depth_distribution(np.array([10.0]), "da3_gauss", sigma_log=0.10)))
check("인코더 기본 ViT-S",
      DEFAULT_ENCODER == "vits14"
      and inspect.signature(build_dinov2).parameters["encoder"].default
      == "vits14")
check("SAM 임계값 0.05 전 모듈 일치",
      DEFAULT_SAM_GATE_THRESHOLD == DEFAULT_GATE_THRESHOLD
      == GATE_THRESHOLD == PIN_GATE == 0.05)
check("기본 후보 sigma010_fill",
      DEFAULT_CANDIDATE == "sigma010_fill"
      and CANDIDATES[DEFAULT_CANDIDATE] == ("da3_gauss", 0.10, True))
check("build_bev_modes 채움 기본 켜짐",
      inspect.signature(build_bev_modes).parameters[
          "fill_empty_cells"].default is True)
check("build_gate_score_map 채움 기본 켜짐",
      inspect.signature(build_gate_score_map).parameters[
          "fill_empty_cells"].default is True)

# 합성 뷰 기록: 전방 광선 1개 -> 기본 BEV는 빈 이웃 셀이 채워져
# 채움 끈 경우보다 커버 셀이 많고, 게이트 점수 맵도 마찬가지다.
rec = [{
    "cam": "front", "feat64": np.ones((1, 4), np.float32),
    "rgb": np.ones((1, 3), np.float32), "dirs": np.array([[1.0, 0, 0]]),
    "da3_depth": np.array([10.0]), "gt_depth": np.array([10.0]),
    "ground_depth": np.array([10.0]), "cos_axis": np.array([1.0]),
    "sam_frac": np.array([1.0], np.float32),
}]
bev_default = build_bev_modes(rec)["da3_gauss"]
bev_nofill = build_bev_modes(rec, fill_empty_cells=False)["da3_gauss"]
check("기본 BEV 빈 셀 채워짐 (커버 셀 증가)",
      (bev_default[1] > 0.01).sum() > (bev_nofill[1] > 0.01).sum(),
      f"{(bev_nofill[1] > 0.01).sum()}->{(bev_default[1] > 0.01).sum()}")
score_default, _ = build_gate_score_map(rec)
score_nofill, _ = build_gate_score_map(rec, fill_empty_cells=False)
check("기본 게이트 점수 맵 빈 셀 채워짐",
      (score_default > 0.05).sum() > (score_nofill > 0.05).sum(),
      f"{(score_nofill > 0.05).sum()}->{(score_default > 0.05).sum()}")
# 대조 모드는 채우지 않는다 (깊이 소스 비교 의미 유지)
modes = build_bev_modes(rec)
check("대조 모드 da3_point는 채움 없음",
      (modes["da3_point"][1] > 0.01).sum()
      == (build_bev_modes(rec, fill_empty_cells=False)["da3_point"][1]
          > 0.01).sum())

rec_norgb = [{k: v for k, v in rec[0].items() if k != "rgb"}]
check("rgb 없는 기록도 기본 BEV 동작",
      "da3_gauss" in build_bev_modes(rec_norgb)
      and "dino_rgb_da3_gauss" not in build_bev_modes(rec_norgb))
rec_da3only = [{k: v for k, v in rec[0].items()
                if k not in ("rgb", "gt_depth", "ground_depth")}]
check("da3 깊이만 있는 기록은 본선 모드만 생성",
      set(build_bev_modes(rec_da3only)) == {"da3_gauss", "da3_point",
                                            "uniform"})

print(f"\n{passed}/{passed + failed} 통과")
sys.exit(1 if failed else 0)
