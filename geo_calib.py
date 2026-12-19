#!/usr/bin/env python3
"""캘리브레이션 오차 검증 (2026-12-19, Lee 결정).

현재 파이프라인(무시맨틱 geo_both + DA3 추정 깊이 + soft r2 +
추출 Model3 기본 ego)은 카메라 위치·각도 가정이 정확하다고
전제한다. 실차에서는 장착 오차·캘리브레이션 잔차로 가정이
틀어지므로, 재구성에 쓰는 리그 가정만 틀어뜨려 같은 7쌍으로
하락폭을 잰다. 입력 이미지는 정답 리그로 찍힌 그대로다.

오차 모델 (4대 전부에 같은 부호로 적용하는 계통 오차):
- pitch: 가정 pitch에 +deg (실제보다 덜 숙였다고 가정)
- yaw: 가정 yaw에 +deg (전 카메라 방향 회전 가정 오차)
- z: 가정 높이에 +m (장착 높이 가정 오차)
오차는 가상 핀홀 전개(DA3 입력 샘플링), 지면 앵커 거리,
점구름 광선 방향·원점에 모두 들어간다. 실차에서 틀린
캘리브레이션으로 전 과정을 돌리는 것과 동일하다.

변형: base / pitch 0.5·1·2도 / yaw 0.5·1·2도 / z 0.05·0.10m /
combo_good(0.5도+0.5도+0.05m, 좋은 캘리브레이션 수준 가정) /
combo_bad(2도+2도+0.10m, 나쁜 장착 수준 가정).
같은 7쌍(자세 오차 실험과 동일 구성), 렌더 soft r2 고정.
"""

import argparse
import copy
import json
import os
import time

import numpy as np
from PIL import Image

import da3_depth
import da3_multiview
from da3_depth import RIG
from geo_da3 import image_metrics
from geo_ego import ego_renderer_status
from geo_nosem import Da3DepthMode
from geo_pose import build_points, collect_pair_frames, render_soft_r2
from geo_splat import edge_f1

# 변형 이름 -> (pitch 오차 deg, yaw 오차 deg, z 오차 m)
VARIANTS = {
    "base": (0.0, 0.0, 0.0),
    "pitch05": (0.5, 0.0, 0.0),
    "pitch1": (1.0, 0.0, 0.0),
    "pitch2": (2.0, 0.0, 0.0),
    "yaw05": (0.0, 0.5, 0.0),
    "yaw1": (0.0, 1.0, 0.0),
    "yaw2": (0.0, 2.0, 0.0),
    "z05": (0.0, 0.0, 0.05),
    "z10": (0.0, 0.0, 0.10),
    "combo_good": (0.5, 0.5, 0.05),
    "combo_bad": (2.0, 2.0, 0.10),
}

ORIGINAL_RIG = copy.deepcopy(RIG)


def apply_calib_error(pitch_deg, yaw_deg, z_m):
    """가정 리그(RIG)에 계통 오차를 적용하고 기하 캐시를 비운다."""
    for name, cam in ORIGINAL_RIG.items():
        x, y, z = cam["pos"]
        RIG[name] = {
            "pos": (x, y, z + z_m),
            "pitch": cam["pitch"] + pitch_deg,
            "yaw": cam["yaw"] + yaw_deg,
        }
    da3_depth._ground_range_cache.clear()
    da3_multiview._unfold_geom_cache.clear()


def restore_rig():
    apply_calib_error(0.0, 0.0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    da3 = Da3DepthMode(args.model, "geo")
    print("DA3 loaded", round(time.time() - t_start, 1), "s", flush=True)

    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]

    rows = {f"{run}_frame_{idx:06d}": {"id": f"{run}_frame_{idx:06d}",
                                       "run": run, "index": idx,
                                       "variants": {}}
            for run, idx in specs}
    try:
        for name, (pitch, yaw, z) in VARIANTS.items():
            t0 = time.time()
            apply_calib_error(pitch, yaw, z)
            da3._cache.clear()
            for run, index in specs:
                pid = f"{run}_frame_{index:06d}"
                frames, cur_meta, gt_img = collect_pair_frames(
                    da3, args.data_root, run, index)
                if name == "base":
                    Image.fromarray(gt_img).save(
                        os.path.join(args.out, f"{pid}_target.png"))
                    rows[pid]["frames_used"] = [f["index"]
                                                for f in frames]
                points, colors, kept_frac = build_points(
                    frames, cur_meta, 0.0, 0.0)
                img, cov = render_soft_r2(points, colors)
                Image.fromarray(img).save(
                    os.path.join(args.out, f"{pid}_{name}.png"))
                m = image_metrics(img, gt_img, img)
                m["edge_f1"] = round(edge_f1(img, gt_img), 4)
                m["coverage"] = round(cov, 4)
                m["points"] = int(len(points))
                m["past_kept_frac"] = round(kept_frac, 4)
                rows[pid]["variants"][name] = m
            elapsed = round(time.time() - t0, 1)
            mean_ssim = float(np.mean(
                [r["variants"][name]["ssim_gt"] for r in rows.values()]))
            print(name, "mean_ssim", round(mean_ssim, 4),
                  "elapsed_s", elapsed, flush=True)
            with open(os.path.join(args.out, "metrics.json"), "w") as f:
                json.dump(list(rows.values()), f,
                          ensure_ascii=False, indent=2)
    finally:
        restore_rig()

    summary = {
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2),
        "da3_views": len(da3.infer_ms),
        "ego_renderer": ego_renderer_status(),
        "variants": {k: {"pitch_deg": v[0], "yaw_deg": v[1], "z_m": v[2]}
                     for k, v in VARIANTS.items()},
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
