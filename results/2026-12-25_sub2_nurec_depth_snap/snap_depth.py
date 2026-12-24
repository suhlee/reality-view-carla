#!/usr/bin/env python3
"""NuRec 가우시안 위치를 센서 깊이로 고정하는 후처리 (서브2, 2026-12-25).

방식: 각 가우시안을 수집 카메라(프레임 x 카메라)에 투영해, 같은 픽셀의
센서 깊이와 가우시안 거리 비율 |log(d_g/d_s)|가 가장 작은 관측을 대응으로
고른다. 비율이 게이트(기본 log 0.7) 안이고 센서 깊이가 [2, 80]m인 경우에만
카메라 광선 방향으로 거리를 센서 깊이 쪽으로 강도 alpha만큼 이동한다.
학습 없음. 깊이는 CARLA depth_fisheye PNG 인코딩
(R+G*256+B*256^2)/(256^3-1)*1000 m, equidistant f=217.1px pp=(640,360).
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
from render_gt import (CLIP, axes_carla, edge_retention, flip_y, load_ply,
                       ssim, t_cam_rig, t_rig_world, torch_splat)

MOUNTS = {
    "camera_front_wide_120fov": (1.70, 0.01, 1.44, 0, 0, 0),
    "camera_cross_left_120fov": (2.47, -0.94, 0.92, 0, -66, 0),
    "camera_cross_right_120fov": (2.48, 0.96, 0.93, 0, 66, 0),
    "camera_rear_left_70fov": (-1.80, -0.80, 1.20, 0, -140, 0),
    "camera_rear_right_70fov": (-1.80, 0.80, 1.20, 0, 140, 0),
}
SRC_F = 360.0 / math.radians(95.0)
OUT = os.path.expanduser("~/carla-work/nurec-snap")
DEV = "cuda"


def t_sensor_rig(mount):
    x, y, z, pitch, yaw, roll = mount
    f, r, u = axes_carla(pitch, yaw, roll)
    R = np.stack([flip_y(r), flip_y(-u), flip_y(f)], axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, -y, z]
    return T


def load_depth(frame_dir, cam):
    im = np.asarray(Image.open(os.path.join(frame_dir, cam + "_depth.png"))
                    .convert("RGB")).astype(np.float64)
    return ((im[..., 0] + im[..., 1] * 256 + im[..., 2] * 65536)
            / (256 ** 3 - 1) * 1000.0).astype(np.float32)


def snap(means_np, cams, metas, frames, alpha, gate=0.7, dmin=2.0, dmax=80.0):
    """Return snapped means (numpy), stats dict."""
    means = torch.tensor(means_np, device=DEV)
    n = len(means)
    best_err = torch.full((n,), 1e9, device=DEV)
    best_target = means.clone()
    for fi, (frame, meta) in enumerate(zip(frames, metas)):
        T_rig = t_rig_world(meta)
        for cam in cams:
            T = T_rig @ t_sensor_rig(MOUNTS[cam])  # sensor -> world
            R = torch.tensor(T[:3, :3], dtype=torch.float32, device=DEV)
            c = torch.tensor(T[:3, 3], dtype=torch.float32, device=DEV)
            depth = torch.tensor(load_depth(os.path.join(CLIP, frame), cam),
                                 device=DEV)
            for s0 in range(0, n, 262144):
                p = means[s0:s0 + 262144]
                rel = p - c
                dist = rel.norm(dim=1)
                cam_xyz = rel @ R  # world->sensor (R columns are sensor axes)
                rho = torch.hypot(cam_xyz[:, 0], cam_xyz[:, 1])
                theta = torch.atan2(rho, cam_xyz[:, 2])
                phi = torch.atan2(cam_xyz[:, 1], cam_xyz[:, 0])
                r_px = SRC_F * theta
                u = 640.0 + r_px * torch.cos(phi)
                v = 360.0 + r_px * torch.sin(phi)
                ui = u.round().long()
                vi = v.round().long()
                valid = ((theta < math.radians(92)) & (ui >= 0) & (ui < 1280)
                         & (vi >= 0) & (vi < 720) & (dist > dmin)
                         & (dist < dmax * 2))
                if not valid.any():
                    continue
                ds = torch.zeros_like(dist)
                ds[valid] = depth[vi[valid], ui[valid]]
                valid &= (ds >= dmin) & (ds <= dmax)
                err = torch.where(valid, (dist / ds.clamp_min(1e-6)).log().abs(),
                                  torch.full_like(dist, 1e9))
                upd = err < best_err[s0:s0 + 262144]
                if upd.any():
                    idx = torch.nonzero(upd).squeeze(1)
                    best_err[s0 + idx] = err[idx]
                    direction = rel[idx] / dist[idx, None]
                    new_dist = dist[idx] * (ds[idx] / dist[idx]) ** alpha
                    best_target[s0 + idx] = c + direction * new_dist[:, None]
        print(f"  snap obs frame {fi} done", flush=True)
    moved = best_err <= gate
    out = means.clone()
    out[moved] = best_target[moved]
    stats = {
        "n_gaussians": int(n),
        "moved_frac": float(moved.float().mean()),
        "median_abs_log_ratio_moved": float(best_err[moved].median())
        if moved.any() else None,
        "median_move_m": float((out - means).norm(dim=1)[moved].median())
        if moved.any() else None,
        "p90_move_m": float((out - means).norm(dim=1)[moved].quantile(0.9))
        if moved.any() else None,
    }
    return out.cpu().numpy(), stats


def evaluate(means_np, quats, scales, opac, colors, metas, gts, tag):
    mt = torch.tensor(means_np, device=DEV)
    qt = torch.tensor(quats, device=DEV)
    qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    st = torch.tensor(scales, device=DEV)
    ot = torch.tensor(opac, device=DEV)
    ct = torch.tensor(colors, device=DEV)
    per = []
    for i, meta in enumerate(metas):
        T = t_rig_world(meta) @ t_cam_rig()
        view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device=DEV)
        with torch.no_grad():
            render_t, alpha_t = torch_splat(mt, qt, st, ot, ct, view)
        render = render_t.clamp(0, 1).cpu().numpy()
        alpha = alpha_t.cpu().numpy()
        per.append({"frame": i, "ssim": ssim(render, gts[i]),
                    "edge": edge_retention(render, gts[i]),
                    "coverage": float((alpha > 0.5).mean()),
                    "alpha_mean": float(alpha.mean())})
        Image.fromarray((render * 255).astype(np.uint8)).save(
            os.path.join(OUT, f"{tag}_frame{i:02d}.png"))
        print(tag, i, {k: round(v, 4) for k, v in per[-1].items()
                       if isinstance(v, float)}, flush=True)
    agg = {k: float(np.mean([p[k] for p in per]))
           for k in ["ssim", "edge", "coverage", "alpha_mean"]}
    print(tag, "MEAN", {k: round(v, 4) for k, v in agg.items()}, flush=True)
    del mt, qt, st, ot, ct
    torch.cuda.empty_cache()
    return {"per_frame": per, "mean": agg}


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
    metas = [json.load(open(os.path.join(CLIP, f, "meta.json"))) for f in frames]
    gts = [np.asarray(Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB"),
                      dtype=np.float32) / 255.0 for f in frames]
    arms = {
        "nurec-out3": list(MOUNTS)[:3],
        "nurec-out5": list(MOUNTS),
    }
    results = {}
    for arm, cams in arms.items():
        ply = sorted(glob.glob(os.path.expanduser(
            f"~/carla-work/{arm}/*/*/*/*.ply")))[0]
        means, quats, scales, opac, colors = load_ply(ply)
        print(arm, len(means), "gaussians, cams", len(cams), flush=True)
        results[arm] = {}
        for alpha, gate in [(0.25,0.1),(0.5,0.05),(0.5,0.2),(1.0,0.1),(1.0,0.2),(1.0,0.35)]:
            t0 = time.time()
            snapped, stats = snap(means, cams, metas, frames, alpha, gate=gate)
            tag = f"{arm}-snap{int(alpha*100):03d}g{int(gate*100):02d}"
            print(tag, stats, f"{time.time() - t0:.1f}s", flush=True)
            ev = evaluate(snapped, quats, scales, opac, colors, metas, gts, tag)
            results[arm][f"snap_alpha{alpha}_gate{gate}"] = {"stats": stats, **ev}
    with open(os.path.join(OUT, "metrics_weak.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("SNAP_OK", json.dumps(
        {a: {k: v["mean"] for k, v in r.items()} for a, r in results.items()}))


if __name__ == "__main__":
    main()
