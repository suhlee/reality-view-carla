#!/usr/bin/env python3
"""겹침 영역 스테레오 활용 실험 (2026-12-20, Lee 결정).

현재 기본값(scale30_tol15 렌더 + views4_down 깊이)은 같은
7쌍 SSIM 0.5403이다. 어안 카메라 4대는 190도라 인접
카메라끼리 겹치는 영역이 넓고, 카메라 사이 거리(베이스라인)가
약 2.6m라 같은 지점을 두 위치에서 본다. 이 시차 정보를
DA3(Depth Anything 3, 카메라 영상에서 거리(깊이)를 추정하는
모델) 깊이 보정에 쓸 수 있는지 본다.

두 방향을 비교한다.
1. 교차 깊이(cross): 인접 카메라의 DA3 깊이 점을 이 카메라로
   옮겨(워핑) 같은 픽셀의 깊이와 섞는다. 독립 추정치 두 개를
   합치는 방식이다.
2. 색상 일치 스테레오(stereo): 깊이 배율 가설들을 세우고,
   각 가설의 3D 점을 인접 카메라에 투영해 그 위치 색상이
   원래 픽셀 색상과 가장 잘 맞는 배율을 고른다. DA3 깊이를
   사전값(prior)으로 두고 가설이 멀어질수록 벌점을 준다.
   진짜 시차 기반 삼각측량에 해당한다.

변형 (같은 7쌍, short 0.4초 누적, scale30_tol15 렌더):
- base: 현행 기본 재현
- cross03_gate / cross05_gate: 교차 깊이를 log 공간에서
  0.3/0.5 섞되 비율 0.8~1.25로 일관된 픽셀만
- cross_median: 자기 깊이와 인접 2대 워핑 깊이의 log 중앙값
- stereo_lam003: 색상 일치, 사전값 벌점 lambda=0.03
- stereo_lam01: lambda=0.1 (DA3를 더 믿음)
- stereo_lam001: lambda=0.01 (색상 일치를 더 믿음)
- stereo_blend05: lambda=0.03 결과를 log 공간에서 0.5만 반영
- stereo_near15: lambda=0.03, 15m 이내 픽셀만 보정

영상은 town15 맑음 키프레임 25장 GT|결과 2분할 ema05다.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

import logging
logging.disable(logging.WARNING)

from da3_depth import CAMERAS, RIG, camera_axes
from geo_da3 import image_metrics
from geo_fused_gpu import PAIRS
from geo_nosem import _dirs32, render
from geo_splat import edge_f1
from geo_temporal_depth import TemporalDepth, blend_depth, make_da3

NEIGHBORS = {
    "front": ("left", "right"),
    "rear": ("left", "right"),
    "left": ("front", "rear"),
    "right": ("front", "rear"),
}
VARIANTS = ("base", "cross03_gate", "cross05_gate", "cross_median",
            "cross_median_blend05", "cross_mean",
            "stereo_lam001", "stereo_lam003", "stereo_lam01",
            "stereo_blend05", "stereo_near15")
# 깊이 배율 가설 (log 간격).
LOG_SCALES = np.arange(-0.35, 0.3501, 0.025, dtype=np.float32)


def pick_best_scale(costs, log_scales, lam):
    """색상 비용 + 사전값 벌점이 최소인 가설 인덱스 (numpy).

    costs: (..., K) 색상 비용, 유효하지 않으면 inf.
    벌점 lam * (log_scale / 0.1)^2 를 더한다.
    """
    costs = np.asarray(costs, dtype=np.float64)
    penalty = lam * (np.asarray(log_scales, dtype=np.float64)
                     / 0.1) ** 2
    return np.argmin(costs + penalty, axis=-1)


def log_median_depth(depths):
    """여러 깊이 지도의 log 중앙값. 없는 값은 nan으로 둔다."""
    stack = []
    for d in depths:
        d = np.asarray(d, dtype=np.float32)
        stack.append(np.where(np.isfinite(d) & (d > 0.3)
                              & (d < 80.0), d, np.nan))
    arr = np.stack(stack)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(np.log(arr), axis=0)
    return np.exp(med).astype(np.float32)


def log_median_depth_gpu(depths):
    """log 중앙값을 GPU로 계산한다 (CPU nanmedian이 병목이었다)."""
    import torch
    stack = []
    for d in depths:
        t = torch.as_tensor(np.ascontiguousarray(d), device="cuda")
        t = torch.where(torch.isfinite(t) & (t > 0.3) & (t < 80.0),
                        torch.log(t.clamp(min=0.3)),
                        torch.full_like(t, float("nan")))
        stack.append(t)
    arr = torch.stack(stack)
    med = torch.nanmedian(arr, dim=0).values
    return torch.exp(med).cpu().numpy().astype(np.float32)


def log_mean_depth_gpu(depths):
    """log 평균을 GPU로 계산한다."""
    import torch
    stack = []
    for d in depths:
        t = torch.as_tensor(np.ascontiguousarray(d), device="cuda")
        t = torch.where(torch.isfinite(t) & (t > 0.3) & (t < 80.0),
                        torch.log(t.clamp(min=0.3)),
                        torch.full_like(t, float("nan")))
        stack.append(t)
    arr = torch.stack(stack)
    mean = torch.nanmean(arr, dim=0)
    return torch.exp(mean).cpu().numpy().astype(np.float32)


def _project_torch(pts, cam):
    """ego 좌표 점들을 cam 어안 픽셀로 투영한다 (GPU).

    반환 px, py (float), dist, theta.
    """
    import torch
    h, w = 360, 640
    pos = torch.tensor(RIG[cam]["pos"], dtype=torch.float32,
                       device="cuda")
    rel = pts - pos[None, :]
    dist = torch.linalg.norm(rel, dim=1)
    f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
    axes = torch.as_tensor(np.stack([f, r, u]).astype(np.float32),
                           device="cuda")
    local = (rel / dist[:, None].clamp(min=1e-9)) @ axes.T
    theta = torch.acos(local[:, 0].clamp(-1, 1))
    f_px = (h / 2.0) / math.radians(190.0 / 2.0)
    rho = f_px * theta
    sin_t = torch.sin(theta)
    scale = torch.where(sin_t > 1e-9, rho / sin_t.clamp(min=1e-9),
                        torch.zeros_like(rho))
    px = w / 2.0 + scale * local[:, 1]
    py = h / 2.0 - scale * local[:, 2]
    return px, py, dist, theta


def warp_neighbor_depth(src_depth, src_cam, dst_cam):
    """인접 카메라 깊이 점을 dst 카메라 깊이 지도로 옮긴다."""
    import torch
    h, w = src_depth.shape
    depth = torch.as_tensor(np.ascontiguousarray(src_depth),
                            device="cuda")
    dirs = torch.as_tensor(_dirs32(src_cam, w, h), device="cuda")
    valid = torch.isfinite(depth) & (depth > 0.3) & (depth < 80.0)
    idx = torch.nonzero(valid.ravel()).ravel()
    if len(idx) == 0:
        return np.full((h, w), np.nan, dtype=np.float32)
    pos = torch.tensor(RIG[src_cam]["pos"], dtype=torch.float32,
                       device="cuda")
    pts = pos[None, :] + dirs[idx] * depth.ravel()[idx, None]
    px, py, dist, _theta = _project_torch(pts, dst_cam)
    px = torch.round(px).long()
    py = torch.round(py).long()
    inside = ((px >= 0) & (px < w) & (py >= 0) & (py < h)
              & (dist > 0.3) & (dist < 80.0))
    buf = torch.full((h * w,), float("inf"), dtype=torch.float32,
                     device="cuda")
    lin = py[inside] * w + px[inside]
    buf.scatter_reduce_(0, lin, dist[inside], reduce="amin",
                        include_self=True)
    out = buf.reshape(h, w).cpu().numpy()
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def _blur_rgb(rgb):
    """색상 일치용 5x5 평균 흐림 (GPU 텐서 1x3xHxW, 0~1)."""
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(np.ascontiguousarray(rgb), device="cuda")
    x = x.float().permute(2, 0, 1)[None] / 255.0
    x = F.pad(x, (2, 2, 2, 2), mode="replicate")
    return F.avg_pool2d(x, 5, stride=1)


def stereo_correct(depth, rgb, cam, neighbor_data, lam=0.03,
                   alpha=1.0, max_dist=80.0):
    """색상 일치 스테레오로 깊이 배율을 보정한다.

    neighbor_data: [(인접 카메라, 깊이, RGB), ...]
    반환 (보정 깊이, 보정된 픽셀 비율, 평균 |log 배율|).
    """
    import torch
    import torch.nn.functional as F
    h, w = depth.shape
    own = _blur_rgb(rgb)[0].permute(1, 2, 0).reshape(-1, 3)
    depth_t = torch.as_tensor(np.ascontiguousarray(depth),
                              device="cuda").ravel()
    dirs = torch.as_tensor(_dirs32(cam, w, h), device="cuda")
    pos = torch.tensor(RIG[cam]["pos"], dtype=torch.float32,
                       device="cuda")
    scales = torch.as_tensor(np.exp(LOG_SCALES), device="cuda")
    penalty = lam * (torch.as_tensor(LOG_SCALES, device="cuda")
                     / 0.1) ** 2
    valid = (torch.isfinite(depth_t) & (depth_t > 0.3)
             & (depth_t < max_dist))
    idx_all = torch.nonzero(valid).ravel()
    out = depth_t.clone()
    applied = 0
    log_sum = 0.0
    neigh = [(n, _blur_rgb(nrgb),
              torch.as_tensor(np.ascontiguousarray(ndepth),
                              device="cuda"))
             for n, ndepth, nrgb in neighbor_data]
    chunk = 40000
    for s in range(0, len(idx_all), chunk):
        idx = idx_all[s:s + chunk]
        d = depth_t[idx]                       # (N,)
        base_pts = dirs[idx]                   # (N,3) 방향
        # 가설별 점: pos + dir * d * scale -> (N,K,3)
        dists = d[:, None] * scales[None, :]   # (N,K)
        pts = (pos[None, None, :]
               + base_pts[:, None, :] * dists[:, :, None])
        n, k = dists.shape
        cost_sum = torch.zeros((n, k), device="cuda")
        cost_cnt = torch.zeros((n, k), device="cuda")
        for ncam, nrgb_t, ndepth_t in neigh:
            px, py, dist, theta = _project_torch(
                pts.reshape(-1, 3), ncam)
            px = px.reshape(n, k)
            py = py.reshape(n, k)
            dist = dist.reshape(n, k)
            theta = theta.reshape(n, k)
            grid = torch.stack(
                [px / (w - 1) * 2 - 1, py / (h - 1) * 2 - 1],
                dim=-1)[None]                  # 1xNxKx2
            sampled = F.grid_sample(
                nrgb_t, grid, mode="bilinear",
                padding_mode="zeros", align_corners=True)
            sampled = sampled[0].permute(1, 2, 0)   # NxKx3
            sampled_depth = F.grid_sample(
                ndepth_t[None, None], grid, mode="bilinear",
                padding_mode="zeros", align_corners=True)
            sampled_depth = sampled_depth[0, 0]     # NxK
            inside = ((px >= 1) & (px < w - 1) & (py >= 1)
                      & (py < h - 1) & (theta < 1.62))
            # 인접 카메라에서 더 가까운 표면이 가리면 무효.
            occluded = (sampled_depth > 0.3) & \
                (sampled_depth < dist * 0.85)
            ok = inside & ~occluded
            diff = (sampled - own[idx][:, None, :]).abs().mean(-1)
            cost_sum += torch.where(ok, diff,
                                    torch.zeros_like(diff))
            cost_cnt += ok.float()
        has = cost_cnt > 0
        cost = torch.where(has, cost_sum / cost_cnt.clamp(min=1),
                           torch.full_like(cost_sum, float("inf")))
        total = cost + penalty[None, :]
        best = torch.argmin(total, dim=1)
        best_cost = cost.gather(1, best[:, None])[:, 0]
        # 배율 1 가설 비용과 비교해 실제로 나아질 때만 적용.
        k1 = int(np.argmin(np.abs(LOG_SCALES)))
        cost1 = cost[:, k1]
        apply = (torch.isfinite(best_cost)
                 & (best_cost < cost1 - 0.002))
        if apply.any():
            log_scale = torch.as_tensor(
                LOG_SCALES, device="cuda")[best]
            new_d = d * torch.exp(alpha * log_scale)
            sel = idx[apply]
            out[sel] = new_d[apply]
            applied += int(apply.sum())
            log_sum += float((alpha * log_scale[apply]).abs().sum())
    out_np = out.reshape(h, w).cpu().numpy().astype(np.float32)
    frac = applied / float(h * w)
    mean_log = log_sum / applied if applied else 0.0
    return out_np, frac, mean_log


class StereoDepth(TemporalDepth):
    """프레임 단위로 4대 깊이를 한꺼번에 보정한다."""

    def __init__(self, da3, data_root):
        super().__init__(da3, data_root)
        self.stereo = {}   # (variant, run, idx, cam) -> depth

    def corrected_frame(self, variant, run, idx):
        if (variant, run, idx, CAMERAS[0]) in self.stereo:
            return
        raw = {cam: self.raw_depth(run, idx, cam)
               for cam in CAMERAS}
        if variant == "base":
            for cam in CAMERAS:
                self.stereo[(variant, run, idx, cam)] = raw[cam][0]
            return
        t0 = time.perf_counter()
        fracs = []
        for cam in CAMERAS:
            depth, rgb = raw[cam]
            if variant.startswith("cross"):
                warps = [warp_neighbor_depth(raw[n][0], n, cam)
                         for n in NEIGHBORS[cam]]
                if variant in ("cross_median",
                               "cross_median_blend05", "cross_mean"):
                    if variant == "cross_mean":
                        med = log_mean_depth_gpu([depth] + warps)
                    else:
                        med = log_median_depth_gpu([depth] + warps)
                    ok = np.isfinite(med) & np.isfinite(depth)
                    frac = float(ok.mean())
                    if variant == "cross_median_blend05":
                        med, _f = blend_depth(depth, med, 0.5,
                                              gate=None)
                    out = np.where(ok, med, depth).astype(np.float32)
                else:
                    alpha = 0.3 if variant == "cross03_gate" else 0.5
                    cross = log_median_depth_gpu(warps)
                    out, frac = blend_depth(depth, cross, alpha)
            elif variant.startswith("stereo"):
                lam = {"stereo_lam001": 0.01,
                       "stereo_lam003": 0.03,
                       "stereo_lam01": 0.1,
                       "stereo_blend05": 0.03,
                       "stereo_near15": 0.03}[variant]
                alpha = 0.5 if variant == "stereo_blend05" else 1.0
                max_dist = 15.0 if variant == "stereo_near15" \
                    else 80.0
                ndata = [(n, raw[n][0], raw[n][1])
                         for n in NEIGHBORS[cam]]
                out, frac, _ml = stereo_correct(
                    depth, rgb, cam, ndata, lam=lam, alpha=alpha,
                    max_dist=max_dist)
            else:
                raise ValueError(variant)
            self.stereo[(variant, run, idx, cam)] = out
            fracs.append(frac)
        ms = (time.perf_counter() - t0) * 1000
        self.stats.setdefault(variant, []).append(
            float(np.mean(fracs)))
        self.correct_ms.setdefault(variant, []).append(ms / 4)

    def frame_points(self, variant, run, idx, chain_start=None):
        self.corrected_frame(variant, run, idx)
        all_pts, all_cols = [], []
        from geo_nosem import _dirs32 as dirs32
        from geo_reproject import EGO_HALF
        for cam in CAMERAS:
            depth = self.stereo[(variant, run, idx, cam)]
            _raw, rgb = self.raw_depth(run, idx, cam)
            h, w = depth.shape
            valid = (np.isfinite(depth) & (depth > 0.3)
                     & (depth < 80.0))
            sel = np.flatnonzero(valid.ravel())
            pts = (np.array(RIG[cam]["pos"], dtype=np.float32)[None]
                   + dirs32(cam, w, h)[sel]
                   * depth.ravel()[sel, None].astype(np.float32))
            keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                     & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
            all_pts.append(pts[keep])
            all_cols.append(rgb.reshape(-1, 3)[sel[keep]])
        return np.concatenate(all_pts), np.concatenate(all_cols)


def run_pairs(data_root, weights_root):
    da3 = make_da3(weights_root)
    sd = StereoDepth(da3, data_root)
    pts, cols, _gt = sd.collect("base", "town15_clear", 100)
    render(pts, cols, modes=("soft_r2",))
    da3.reset_timers()
    sd.stats, sd.correct_ms = {}, {}
    results, sheets = {}, {}
    for variant in VARIANTS:
        rows, render_ms = [], []
        sheets[variant] = {}
        t0 = time.perf_counter()
        for run, idx in PAIRS:
            points, colors, gt = sd.collect(variant, run, idx)
            tr = time.perf_counter()
            img, cov = render(points, colors,
                              modes=("soft_r2",))["soft_r2"]
            render_ms.append((time.perf_counter() - tr) * 1000)
            m = image_metrics(img, gt, img)
            rows.append({"id": f"{run}_{idx}",
                         "ssim": round(m["ssim_gt"], 4),
                         "psnr": round(m["psnr_gt"], 2),
                         "edge_f1": round(edge_f1(img, gt), 4),
                         "coverage": round(cov, 4)})
            sheets[variant][f"{run}_{idx}"] = (gt, img)
        elapsed = time.perf_counter() - t0
        fracs = sd.stats.get(variant, [])
        cms = sd.correct_ms.get(variant, [])
        results[variant] = {
            "ssim_mean": round(float(np.mean(
                [r["ssim"] for r in rows])), 4),
            "psnr_mean": round(float(np.mean(
                [r["psnr"] for r in rows])), 2),
            "edge_f1_mean": round(float(np.mean(
                [r["edge_f1"] for r in rows])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in rows])), 4),
            "elapsed_7pairs_s": round(elapsed, 1),
            "render_ms_median": round(
                float(np.median(render_ms)), 1),
            "correct_ms_per_frame": round(
                float(np.median(cms)) * 4, 1) if cms else 0.0,
            "corrected_frac_mean": round(
                float(np.mean(fracs)), 4) if fracs else 0.0,
            "rows": rows}
        print(variant, json.dumps(
            {k: v for k, v in results[variant].items()
             if k != "rows"}), flush=True)
    info = {"infer_ms_per_frame": round(
                float(np.median(da3.infer_ms)) * 16, 1),
            "fused_ms_per_frame": round(
                float(np.sum(da3.timers["fused"])) / 35 * 1000, 1)}
    return results, sheets, info


def run_video(data_root, weights_root, out, variant):
    da3 = make_da3(weights_root)
    sd = StereoDepth(da3, data_root)
    pts, cols, _gt = sd.collect("base", "town15_clear", 100)
    render(pts, cols, modes=("soft_r2",))
    sd.stats, sd.correct_ms = {}, {}
    frames, ssims, ssims_raw = [], [], []
    diffs, gt_diffs = [], []
    prev = prev_raw = prev_gt = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt = sd.collect(
            variant, "town15_clear", idx, chain_start=242)
        img, _cov = render(points, colors,
                           modes=("soft_r2",))["soft_r2"]
        ssims_raw.append(image_metrics(img, gt, img)["ssim_gt"])
        if prev_raw is not None:
            diffs.append(float(np.abs(
                img.astype(np.float32)
                - prev_raw.astype(np.float32)).mean()))
            gt_diffs.append(float(np.abs(
                gt.astype(np.float32)
                - prev_gt.astype(np.float32)).mean()))
        prev_raw, prev_gt = img, gt
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        ssims.append(image_metrics(img, gt, img)["ssim_gt"])
        frames.append(np.concatenate([gt, img], axis=1))
    elapsed = time.perf_counter() - t0
    import cv2
    h, w = frames[0].shape[:2]
    path = os.path.join(out, f"town15_clear_gt_vs_{variant}.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    cms = sd.correct_ms.get(variant, [])
    info = {"variant": variant, "frames": len(frames),
            "ssim_mean_ema05": round(float(np.mean(ssims)), 4),
            "ssim_mean_raw": round(float(np.mean(ssims_raw)), 4),
            "frame_diff_mean": round(float(np.mean(diffs)), 2),
            "gt_frame_diff_mean": round(
                float(np.mean(gt_diffs)), 2),
            "correct_ms_per_frame": round(
                float(np.median(cms)) * 4, 1) if cms else 0.0,
            "elapsed_s": round(elapsed, 1),
            "per_keyframe_s": round(elapsed / len(frames), 3),
            "video": os.path.basename(path)}
    print("video", json.dumps(info), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--weights-root", default=os.path.expanduser(
        "~/carla-work/da3-weights"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-variant", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    if args.video_variant:
        info = run_video(args.data_root, args.weights_root,
                         args.out, args.video_variant)
        vpath = os.path.join(args.out, "video.json")
        merged = {}
        if os.path.exists(vpath):
            with open(vpath) as f:
                merged = json.load(f)
        merged[args.video_variant] = info
        with open(vpath, "w") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
        return
    results, sheets, info = run_pairs(args.data_root,
                                      args.weights_root)
    best = max(results, key=lambda v: results[v]["ssim_mean"])
    payload = {"collect": info, "best": best,
               "peak_vram_mib":
                   torch.cuda.max_memory_allocated() // 1048576,
               "variants": results}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    sel = ["town15_clear_260", "town10_rain_320",
           "town12_clear_55"]
    cols = [("GT", None), ("base", "base")]
    for v in (best, "cross05_gate", "stereo_lam003"):
        if v not in [c[1] for c in cols]:
            cols.append((v, v))
    W, H = 512, 288
    sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, key) in enumerate(cols):
            gt, img = sheets["base"][pid]
            arr = gt if key is None else sheets[key][pid][1]
            sheet.paste(Image.fromarray(arr).resize((W, H)),
                        (c * W, r * (H + 22) + 22))
            draw.text((c * W + 6, r * (H + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 0))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
               quality=88)
    print("best", best)
    print(json.dumps({v: results[v]["ssim_mean"]
                      for v in results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
