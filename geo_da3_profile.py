#!/usr/bin/env python3
"""DA3 수집 단계별 프로파일 (2026-12-20 추가 최적화).

프레임 1장(어안 4대 x 가상 핀홀 3뷰 = 12뷰) 수집의 단계별 시간을
잰다. geo_nosem.Da3DepthMode(geo 앵커) 경로를 그대로 쓰되 단계
함수를 타이머로 감싼다.
"""
import argparse
import logging
logging.disable(logging.WARNING)
import json
import os
import time
from collections import defaultdict

import numpy as np
from PIL import Image

import geo_nosem
from da3_depth import CAMERAS
from geo_nosem import Da3DepthMode

TIMES = defaultdict(list)


def timed(name, fn):
    def wrap(*a, **k):
        t0 = time.perf_counter()
        out = fn(*a, **k)
        TIMES[name].append(time.perf_counter() - t0)
        return out
    return wrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--frames", default="town15_clear:260,town10_rain:320,town12_clear:55")
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()

    # 단계 함수 래핑 (geo_nosem 네임스페이스 기준)
    geo_nosem.unfold_view = timed("unfold", geo_nosem.unfold_view)
    geo_nosem.geometric_anchor_mask = timed(
        "anchor", geo_nosem.geometric_anchor_mask)
    geo_nosem.align_depth_z = timed("indep_align", geo_nosem.align_depth_z)
    geo_nosem.joint_align = timed("joint", geo_nosem.joint_align)
    geo_nosem.fuse_depths = timed("fuse", geo_nosem.fuse_depths)
    orig_run = Da3DepthMode._run
    Da3DepthMode._run = timed("da3_infer", orig_run)

    import torch
    assert torch.cuda.is_available()
    da3 = Da3DepthMode(args.model, "geo", eval_gt=False)

    specs = []
    for part in args.frames.split(","):
        run, idx = part.split(":")
        specs.append((run, int(idx)))

    # 워밍업 1프레임 (캐시·커널)
    run, idx = specs[0]
    for name in CAMERAS:
        da3.fused_depth(os.path.join(args.data_root, run,
                                     f"frame_{idx:06d}"), name)
    TIMES.clear()
    da3._cache.clear()
    da3._rgb_small_cache.clear()

    per_frame = []
    for run, idx in specs:
        da3._cache.clear()
        t0 = time.perf_counter()
        da3.preload_frame(os.path.join(args.data_root, run,
                                       f"frame_{idx:06d}"))
        for name in CAMERAS:
            da3.fused_depth(os.path.join(args.data_root, run,
                                         f"frame_{idx:06d}"), name)
        per_frame.append(time.perf_counter() - t0)
    n = len(specs)
    out = {"frames": n, "per_frame_s": [round(x, 3) for x in per_frame],
           "mean_frame_s": round(float(np.mean(per_frame)), 3),
           "stages_per_frame_s": {
               k: round(sum(v) / n, 4) for k, v in sorted(TIMES.items())},
           "stage_calls": {k: len(v) for k, v in TIMES.items()}}
    accounted = sum(out["stages_per_frame_s"].values())
    out["unaccounted_per_frame_s"] = round(
        out["mean_frame_s"] - accounted, 4)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
