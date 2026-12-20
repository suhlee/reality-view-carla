#!/usr/bin/env python3
"""시간 방향 깊이 일관성 실험 (2026-12-20, Lee 결정).

현재 기본값(scale30_tol15 렌더 + views4_down 깊이)은 같은
7쌍 SSIM 0.5403이다. DA3(Depth Anything 3, 카메라 영상에서
거리(깊이)를 추정하는 모델) 깊이는 프레임마다 독립 추정이라
같은 지점 깊이가 시간 방향으로 흔들릴 수 있다. 이전 프레임
깊이 지도를 차량 자세 변화로 현재 카메라에 옮겨(워핑) 현재
깊이와 섞거나 튀는 값을 거르면 SSIM과 영상 안정성이 오르는지
본다.

변형 (같은 7쌍, short 0.4초 누적, scale30_tol15 렌더):
- base: 현행 기본 재현 (보정 없음)
- blend03_gate: 워핑한 직전(0.1초 전) 깊이와 log 공간에서
  0.3 섞되, 비율 0.8~1.25로 일관된 픽셀만 섞는다
- blend05_gate: 같은 방식, 섞는 비율 0.5
- blend03_all: 일관성 검사 없이 전부 0.3 섞는다 (대조군)
- blend05_gate_ground: 지면 높이(z<0.35m) 점에서 온 워핑
  깊이만 0.5 섞는다 (동적 물체 오염 회피)
- median3: 현재·0.1초 전·0.2초 전 워핑 깊이의 log 중앙값
- outlier_replace: 비율이 0.75~1.33 밖으로 튀면 현재 깊이를
  워핑 깊이로 교체한다 (튀는 값 제거)

보정은 인과적이다. 각 프레임 깊이는 그보다 과거 프레임만으로
보정하고, 보정된 깊이가 다음 프레임 보정의 입력이 된다.
7쌍 평가는 쌍마다 0.5초 전부터 상태를 시작한다.
영상은 town15 맑음 키프레임 25장 GT|결과 2분할 ema05다.
"""
import argparse
import json
import logging
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

from da3_depth import CAMERAS, RIG, camera_axes, ground_range
from geo_da3 import image_metrics
from geo_da3_fused_opt import OptDa3
from geo_fused_gpu import PAIRS
from geo_nosem import (DEFAULT_TEMPORAL_OFFSETS, _dirs32,
                       geometric_dynamic_keep,
                       prepare_dynamic_reference, render)
from geo_reproject import EGO_HALF, ego_matrix, load_meta
from geo_reproject import transform_points
from geo_splat import edge_f1

VARIANTS = ("base", "blend03_gate", "blend05_gate", "blend03_all",
            "blend05_gate_ground", "median3", "outlier_replace",
            "blend01_gate", "blend015_all", "blend03_gate_dilate",
            "blend03_gate_cur", "blend01_all_cur")
# 현재 프레임 깊이만 보정하고 누적 과거 프레임은 원본을 쓰는 변형.
CURRENT_ONLY = {"blend03_gate_cur", "blend01_all_cur"}
STEP = 2  # 키프레임 간격 (프레임). 1프레임=0.05초라 0.1초.


def blend_depth(cur, warped, alpha, gate=(0.8, 1.25)):
    """현재 깊이와 워핑 깊이를 log 공간에서 섞는다.

    gate가 있으면 비율(cur/warped)이 구간 안인 픽셀만 섞고
    나머지는 현재 깊이를 유지한다. 반환 (보정 깊이, 섞인 비율).
    """
    cur = np.asarray(cur, dtype=np.float32)
    warped = np.asarray(warped, dtype=np.float32)
    valid = (np.isfinite(cur) & np.isfinite(warped)
             & (cur > 0.3) & (cur < 80.0)
             & (warped > 0.3) & (warped < 80.0))
    if gate is not None:
        ratio = np.where(valid, cur / np.where(valid, warped, 1.0), 0)
        valid &= (ratio >= gate[0]) & (ratio <= gate[1])
    out = cur.copy()
    if valid.any():
        out[valid] = np.exp(
            (1.0 - alpha) * np.log(cur[valid])
            + alpha * np.log(warped[valid])).astype(np.float32)
    return out, float(valid.mean())


def median_depth(cur, warped_list):
    """현재와 워핑 깊이들의 log 중앙값. 워핑이 없는 픽셀은 현재."""
    cur = np.asarray(cur, dtype=np.float32)
    stack = [np.where(np.isfinite(cur) & (cur > 0.3), cur, np.nan)]
    for w in warped_list:
        w = np.asarray(w, dtype=np.float32)
        stack.append(np.where(
            np.isfinite(w) & (w > 0.3) & (w < 80.0), w, np.nan))
    arr = np.stack(stack)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(np.log(arr), axis=0)
    out = cur.copy()
    ok = np.isfinite(med) & np.isfinite(cur)
    out[ok] = np.exp(med[ok]).astype(np.float32)
    frac = float((np.isfinite(arr[1:]).any(axis=0)
                  & np.isfinite(cur)).mean()) if len(arr) > 1 else 0.0
    return out, frac


def outlier_depth(cur, warped, gate=(0.75, 1.33)):
    """비율이 gate 밖으로 튀는 픽셀을 워핑 깊이로 교체한다."""
    cur = np.asarray(cur, dtype=np.float32)
    warped = np.asarray(warped, dtype=np.float32)
    valid = (np.isfinite(cur) & np.isfinite(warped)
             & (cur > 0.3) & (cur < 80.0)
             & (warped > 0.3) & (warped < 80.0))
    ratio = np.where(valid, cur / np.where(valid, warped, 1.0), 1.0)
    bad = valid & ((ratio < gate[0]) | (ratio > gate[1]))
    out = cur.copy()
    out[bad] = warped[bad]
    return out, float(bad.mean())


def warp_depth(prev_depth, cam, meta_from, meta_to, ground_only=False,
               dilate=False):
    """이전 프레임 깊이 지도를 현재 같은 카메라로 워핑한다.

    이전 깊이 점을 이전 ego 좌표에서 현재 ego 좌표로 옮기고
    현재 카메라 어안 픽셀로 투영해, 픽셀마다 가장 가까운
    거리만 남긴다(z-버퍼). GPU 텐서 연산으로 수행한다.
    ground_only면 이전 ego 기준 z<0.35m인 점만 쓴다.
    반환: 현재 카메라 깊이 지도 (없으면 nan).
    """
    import torch
    h, w = prev_depth.shape
    depth = torch.as_tensor(
        np.ascontiguousarray(prev_depth), device="cuda")
    dirs = torch.as_tensor(_dirs32(cam, w, h), device="cuda")
    valid = torch.isfinite(depth) & (depth > 0.3) & (depth < 80.0)
    idx = torch.nonzero(valid.ravel()).ravel()
    if len(idx) == 0:
        return np.full((h, w), np.nan, dtype=np.float32)
    pos = torch.tensor(RIG[cam]["pos"], dtype=torch.float32,
                       device="cuda")
    pts = pos[None, :] + dirs[idx] * depth.ravel()[idx, None]
    if ground_only:
        keep = pts[:, 2] < 0.35
        pts = pts[keep]
        if len(pts) == 0:
            return np.full((h, w), np.nan, dtype=np.float32)
    r_from, t_from = ego_matrix(meta_from)
    r_to, t_to = ego_matrix(meta_to)
    matrix = torch.as_tensor((r_from.T @ r_to).astype(np.float32),
                             device="cuda")
    offset = torch.as_tensor(((t_from - t_to) @ r_to).astype(
        np.float32), device="cuda")
    pts = pts @ matrix + offset
    rel = pts - pos[None, :]
    dist = torch.linalg.norm(rel, dim=1)
    f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
    axes = torch.as_tensor(np.stack([f, r, u]).astype(np.float32),
                           device="cuda")
    local = (rel / dist[:, None]) @ axes.T
    theta = torch.acos(local[:, 0].clamp(-1, 1))
    f_px = (h / 2.0) / math.radians(190.0 / 2.0)
    rho = f_px * theta
    sin_t = torch.sin(theta)
    scale = torch.where(sin_t > 1e-9, rho / sin_t.clamp(min=1e-9),
                        torch.zeros_like(rho))
    px = torch.round(w / 2.0 + scale * local[:, 1]).long()
    py = torch.round(h / 2.0 - scale * local[:, 2]).long()
    inside = ((px >= 0) & (px < w) & (py >= 0) & (py < h)
              & (dist > 0.3) & (dist < 80.0))
    buf = torch.full((h * w,), float("inf"), dtype=torch.float32,
                     device="cuda")
    if dilate:
        # 워핑 점이 닿지 않는 픽셀이 많아(섞인 비율 약 22%)
        # 3x3 이웃까지 같은 거리를 퍼뜨려 커버를 넓힌다.
        offs = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        for dy, dx in offs:
            qx, qy = px + dx, py + dy
            ok = ((qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
                  & (dist > 0.3) & (dist < 80.0))
            buf.scatter_reduce_(0, qy[ok] * w + qx[ok], dist[ok],
                                reduce="amin", include_self=True)
    else:
        lin = py[inside] * w + px[inside]
        buf.scatter_reduce_(0, lin, dist[inside], reduce="amin",
                            include_self=True)
    out = buf.reshape(h, w).cpu().numpy()
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


class TemporalDepth:
    """프레임별 원본 깊이 캐시 + 변형별 인과 보정."""

    def __init__(self, da3, data_root):
        self.da3 = da3
        self.data_root = data_root
        self.raw = {}      # (run, idx, cam) -> (depth, rgb)
        self.meta = {}     # (run, idx) -> meta
        self.corrected = {}  # (variant, run, idx, cam) -> depth
        self.stats = {}    # variant -> [섞인 비율, 보정 ms]
        self.correct_ms = {}

    def frame_dir(self, run, idx):
        return os.path.join(self.data_root, run, f"frame_{idx:06d}")

    def load_meta(self, run, idx):
        if (run, idx) not in self.meta:
            self.meta[(run, idx)] = load_meta(
                self.frame_dir(run, idx))
        return self.meta[(run, idx)]

    def raw_depth(self, run, idx, cam):
        key = (run, idx, cam)
        if key not in self.raw:
            frame_dir = self.frame_dir(run, idx)
            self.da3.preload_frame(frame_dir)
            depth, _ = self.da3.fused_depth(frame_dir, cam)
            rgb = self.da3._rgb_small_cache.get((frame_dir, cam))
            if rgb is None:
                rgb = np.asarray(Image.open(os.path.join(
                    frame_dir, f"{cam}.png")).convert("RGB").resize(
                        (depth.shape[1], depth.shape[0]),
                        Image.BILINEAR))
            self.raw[key] = (depth.astype(np.float32), rgb)
        return self.raw[key]

    def corrected_depth(self, variant, run, idx, cam, chain_start):
        """chain_start부터 idx까지 인과적으로 보정한 깊이.

        chain_start 프레임은 원본을 쓰고, 이후 프레임은 직전
        보정 깊이를 워핑해 변형 규칙으로 섞는다.
        """
        key = (variant, run, idx, cam)
        if key in self.corrected:
            return self.corrected[key]
        # 체인을 순서대로 채운다.
        prev_idx = None
        for cur_idx in range(chain_start, idx + 1, STEP):
            ckey = (variant, run, cur_idx, cam)
            if ckey in self.corrected:
                prev_idx = cur_idx
                continue
            raw, _rgb = self.raw_depth(run, cur_idx, cam)
            if variant == "base" or prev_idx is None:
                self.corrected[ckey] = raw
                prev_idx = cur_idx
                continue
            t0 = time.perf_counter()
            prev_depth = self.corrected[
                (variant, run, prev_idx, cam)]
            warped = warp_depth(
                prev_depth, cam, self.load_meta(run, prev_idx),
                self.load_meta(run, cur_idx),
                ground_only=(variant == "blend05_gate_ground"),
                dilate=(variant == "blend03_gate_dilate"))
            if variant in ("blend03_gate", "blend03_gate_dilate",
                           "blend03_gate_cur"):
                out, frac = blend_depth(raw, warped, 0.3)
            elif variant == "blend01_gate":
                out, frac = blend_depth(raw, warped, 0.1)
            elif variant == "blend015_all":
                out, frac = blend_depth(raw, warped, 0.15, gate=None)
            elif variant == "blend01_all_cur":
                out, frac = blend_depth(raw, warped, 0.1, gate=None)
            elif variant in ("blend05_gate",
                             "blend05_gate_ground"):
                out, frac = blend_depth(raw, warped, 0.5)
            elif variant == "blend03_all":
                out, frac = blend_depth(raw, warped, 0.3, gate=None)
            elif variant == "outlier_replace":
                out, frac = outlier_depth(raw, warped)
            elif variant == "median3":
                warps = [warped]
                prev2 = prev_idx - STEP
                if prev2 >= chain_start:
                    warps.append(warp_depth(
                        self.corrected[(variant, run, prev2, cam)],
                        cam, self.load_meta(run, prev2),
                        self.load_meta(run, cur_idx)))
                out, frac = median_depth(raw, warps)
            else:
                raise ValueError(variant)
            ms = (time.perf_counter() - t0) * 1000
            self.stats.setdefault(variant, []).append(frac)
            self.correct_ms.setdefault(variant, []).append(ms)
            self.corrected[ckey] = out
            prev_idx = cur_idx
        return self.corrected[key]

    def frame_points(self, variant, run, idx, chain_start):
        all_pts, all_cols = [], []
        for cam in CAMERAS:
            depth = self.corrected_depth(
                variant, run, idx, cam, chain_start)
            _raw, rgb = self.raw_depth(run, idx, cam)
            h, w = depth.shape
            valid = (np.isfinite(depth) & (depth > 0.3)
                     & (depth < 80.0))
            sel = np.flatnonzero(valid.ravel())
            pts = (np.array(RIG[cam]["pos"], dtype=np.float32)[None]
                   + _dirs32(cam, w, h)[sel]
                   * depth.ravel()[sel, None].astype(np.float32))
            keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                     & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
            all_pts.append(pts[keep])
            all_cols.append(rgb.reshape(-1, 3)[sel[keep]])
        return np.concatenate(all_pts), np.concatenate(all_cols)

    def collect(self, variant, run, index, chain_start=None):
        """short 누적 점구름. collect_variant와 같은 구성이다."""
        if chain_start is None:
            chain_start = index + min(DEFAULT_TEMPORAL_OFFSETS) - STEP
        cur_meta = self.load_meta(run, index)
        cur_pts, cur_cols = self.frame_points(
            variant, run, index, chain_start)
        pts_list, col_list = [cur_pts], [cur_cols]
        dyn_ref = prepare_dynamic_reference(cur_pts)
        for off in DEFAULT_TEMPORAL_OFFSETS[1:]:
            idx = index + off
            if idx < 0 or not os.path.isdir(
                    self.frame_dir(run, idx)):
                continue
            pts, cols = self.frame_points(
                "base" if variant in CURRENT_ONLY else variant,
                run, idx, chain_start)
            pts = transform_points(pts, self.load_meta(run, idx),
                                   cur_meta)
            keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                     & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
            sub = np.flatnonzero(keep)
            dyn = geometric_dynamic_keep(pts, reference=dyn_ref,
                                         indices=sub)
            final = sub[dyn]
            pts_list.append(pts[final])
            col_list.append(cols[final])
        gt = np.asarray(Image.open(os.path.join(
            self.frame_dir(run, index), "gt.png")).convert(
                "RGB").resize((768, 432), Image.LANCZOS))
        return np.concatenate(pts_list), np.concatenate(col_list), gt


def make_da3(weights_root):
    return OptDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                  eval_gt=False, compile_model=True,
                  fused_fast=True,
                  views=["center", "left", "right", "down"])


def run_pairs(data_root, weights_root):
    da3 = make_da3(weights_root)
    td = TemporalDepth(da3, data_root)
    # 워밍업: compile·커널·ego 캐시 흡수 (측정 제외).
    pts, cols, _gt = td.collect("base", "town15_clear", 100)
    render(pts, cols, modes=("soft_r2",))
    da3.reset_timers()
    td.stats, td.correct_ms = {}, {}
    results, sheets = {}, {}
    for variant in VARIANTS:
        rows, render_ms = [], []
        sheets[variant] = {}
        t0 = time.perf_counter()
        for run, idx in PAIRS:
            points, colors, gt = td.collect(variant, run, idx)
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
        fracs = td.stats.get(variant, [])
        cms = td.correct_ms.get(variant, [])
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
            "correct_ms_per_cam_frame": round(
                float(np.median(cms)), 2) if cms else 0.0,
            "correct_ms_per_frame": round(
                float(np.median(cms)) * 4, 1) if cms else 0.0,
            "blended_frac_mean": round(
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
    td = TemporalDepth(da3, data_root)
    pts, cols, _gt = td.collect("base", "town15_clear", 100)
    render(pts, cols, modes=("soft_r2",))
    td.stats, td.correct_ms = {}, {}
    frames, ssims, ssims_raw = [], [], []
    diffs, gt_diffs = [], []
    prev = prev_raw = prev_gt = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt = td.collect(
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
    cms = td.correct_ms.get(variant, [])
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
    for v in (best, "blend05_gate", "median3"):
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
