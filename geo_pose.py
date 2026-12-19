#!/usr/bin/env python3
"""자세(pose) 오차 검증 (2026-12-19, Lee 결정).

현재 파이프라인(무시맨틱 geo_both + DA3 추정 깊이 + soft r2 +
추출 Model3 기본 ego)은 과거 프레임 점들을 현재 ego 좌표계로
옮길 때 CARLA 정답 자세를 쓴다. 실차에서는 odometry(주행 거리
추정) 자세를 쓰므로, 상대 자세 오차가 시간 누적 정합을 얼마나
깨는지 잰다.

오차 모델: 현재 프레임이 좌표계 기준이라 절대 자세 오차는
상쇄되고, 과거 프레임과의 상대 오차만 남는다. odometry 드리프트는
시간에 비례해 쌓이므로, 오차 크기는 프레임 간격(lag)에 비례하게
넣는다(lag 20프레임=1.0초에서 최대값, lag 5에서 1/4).
- yaw 오차: 현재 ego 원점 기준 z축 회전 (방향 드리프트)
- lat 오차: 현재 ego 좌표계 옆방향(y) 이동 (횡방향 드리프트)
오차는 동적 제외 검사와 ego 차체 제외 전에 적용한다(실차에서
오차 있는 자세로 그 검사들을 수행하는 것과 동일).

변형 (lag20 기준 최대값):
- base: 오차 없음 (정답 자세, 추출 ego 기준 재측정)
- yaw05/yaw1/yaw2: 방향 오차 0.5/1/2도
- lat01/lat03/lat10: 횡방향 오차 0.1/0.3/1.0m
- combo_good: 0.5도+0.1m (좋은 시각 odometry 수준 가정)
- combo_mid: 1도+0.3m (휠 odometry 수준 가정)
- combo_bad: 2도+1.0m (나쁜 드리프트)

같은 7쌍(시맨틱 제거 실험과 동일 구성), 렌더 soft r2 고정.
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image

from geo_da3 import image_metrics
from geo_ego import draw_ego_default, ego_renderer_status
from geo_nosem import Da3DepthMode, frame_points_mode, geometric_dynamic_keep
from geo_reproject import EGO_HALF, fill_holes_nearest, load_meta, transform_points
from geo_splat import edge_f1, splat_soft

W, H = 768, 432
MAX_LAG = 20
OFFSETS = (0, -5, -10, -15, -20)

# 변형 이름 -> (yaw 최대 오차 deg, lat 최대 오차 m) @ lag20
VARIANTS = {
    "base": (0.0, 0.0),
    "yaw05": (0.5, 0.0),
    "yaw1": (1.0, 0.0),
    "yaw2": (2.0, 0.0),
    "lat01": (0.0, 0.1),
    "lat03": (0.0, 0.3),
    "lat10": (0.0, 1.0),
    "combo_good": (0.5, 0.1),
    "combo_mid": (1.0, 0.3),
    "combo_bad": (2.0, 1.0),
}


def apply_pose_error(points, lag, yaw_deg_max, lat_m_max):
    """현재 ego 좌표계 점들에 lag 비례 자세 오차를 적용한다.

    lag: 과거 프레임 간격(프레임 수, 양수). 오차는 lag/MAX_LAG
    비율로 선형 증가한다. yaw는 원점 기준 z축 회전, lat는
    y축(오른쪽) 이동이다.
    """
    if lag <= 0 or (yaw_deg_max == 0.0 and lat_m_max == 0.0):
        return points
    frac = lag / MAX_LAG
    yaw = math.radians(yaw_deg_max * frac)
    lat = lat_m_max * frac
    out = np.array(points, dtype=np.float64, copy=True)
    if yaw != 0.0:
        c, s = math.cos(yaw), math.sin(yaw)
        x = out[:, 0] * c - out[:, 1] * s
        y = out[:, 0] * s + out[:, 1] * c
        out[:, 0], out[:, 1] = x, y
    out[:, 1] += lat
    return out


def ego_box_keep(points):
    return ~((np.abs(points[:, 0]) < EGO_HALF[0] + 0.25)
             & (np.abs(points[:, 1]) < EGO_HALF[1] + 0.25)
             & (points[:, 2] < EGO_HALF[2]))


def collect_pair_frames(da3, data_root, run, index):
    """쌍 1개의 프레임별 점구름(각 프레임 ego 좌표계)을 1회 수집."""
    run_dir = os.path.join(data_root, run)
    cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
    cur_meta = load_meta(cur_dir)
    frames = []
    for off in OFFSETS:
        idx = index + off
        if idx < 0:
            continue
        frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
        if not os.path.isdir(frame_dir):
            continue
        pts, cols, _ = frame_points_mode(da3, frame_dir, "geo",
                                         is_past=(off != 0))
        frames.append({"index": idx, "lag": -off, "pts": pts,
                       "cols": cols, "meta": load_meta(frame_dir)})
    gt_img = np.asarray(Image.open(os.path.join(cur_dir, "gt.png"))
                        .convert("RGB").resize((W, H), Image.LANCZOS))
    return frames, cur_meta, gt_img


def build_points(frames, cur_meta, yaw_deg_max, lat_m_max):
    """자세 오차를 넣어 시간 누적 점구름을 만든다."""
    cur = frames[0]
    pts_list, col_list = [cur["pts"]], [cur["cols"]]
    past_kept = past_total = 0
    for fr in frames[1:]:
        pts = transform_points(fr["pts"], fr["meta"], cur_meta)
        pts = apply_pose_error(pts, fr["lag"], yaw_deg_max, lat_m_max)
        keep = ego_box_keep(pts)
        pts, cols = pts[keep], fr["cols"][keep]
        past_total += len(pts)
        keep = geometric_dynamic_keep(pts, cur["pts"])
        pts, cols = pts[keep], cols[keep]
        past_kept += len(pts)
        pts_list.append(pts)
        col_list.append(cols)
    return (np.concatenate(pts_list), np.concatenate(col_list),
            past_kept / max(past_total, 1))


def render_soft_r2(points, colors):
    img, _hole, zbuf = splat_soft(points, colors, 2.0)
    img, zbuf = draw_ego_default(img, zbuf)
    hole = ~np.isfinite(zbuf)
    return fill_holes_nearest(img, hole), float((~hole).mean())


def travel_stats(frames, cur_meta):
    """가장 오래된 과거 프레임과의 실제 이동 거리/방향 변화."""
    if len(frames) < 2:
        return {}
    old = frames[-1]["meta"]["ego_location"]
    cur = cur_meta["ego_location"]
    dist = math.hypot(cur["x"] - old["x"], cur["y"] - old["y"])
    dyaw = (cur_meta["ego_rotation"]["yaw"]
            - frames[-1]["meta"]["ego_rotation"]["yaw"])
    dyaw = (dyaw + 180.0) % 360.0 - 180.0
    return {"travel_m_oldest": round(dist, 2),
            "true_dyaw_deg_oldest": round(dyaw, 2),
            "max_lag": frames[-1]["lag"]}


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

    rows = []
    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        t0 = time.time()
        frames, cur_meta, gt_img = collect_pair_frames(
            da3, args.data_root, run, index)
        Image.fromarray(gt_img).save(
            os.path.join(args.out, f"{pid}_target.png"))
        row = {"id": pid, "run": run, "index": index,
               "frames_used": [f["index"] for f in frames],
               **travel_stats(frames, cur_meta), "variants": {}}
        for name, (yaw_max, lat_max) in VARIANTS.items():
            points, colors, kept_frac = build_points(
                frames, cur_meta, yaw_max, lat_max)
            img, cov = render_soft_r2(points, colors)
            Image.fromarray(img).save(
                os.path.join(args.out, f"{pid}_{name}.png"))
            m = image_metrics(img, gt_img, img)
            m["edge_f1"] = round(edge_f1(img, gt_img), 4)
            m["coverage"] = round(cov, 4)
            m["points"] = int(len(points))
            m["past_kept_frac"] = round(kept_frac, 4)
            row["variants"][name] = m
        row["elapsed_s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(pid, {k: v["ssim_gt"] for k, v in row["variants"].items()},
              flush=True)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    summary = {
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2),
        "da3_views": len(da3.infer_ms),
        "ego_renderer": ego_renderer_status(),
        "variants": {k: {"yaw_deg_max": v[0], "lat_m_max": v[1]}
                     for k, v in VARIANTS.items()},
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
