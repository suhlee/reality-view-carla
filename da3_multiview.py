#!/usr/bin/env python3
"""A안 2단계: 카메라당 다중 가상 핀홀 전개 + 깊이 합성 (2026-12-15).

DA3 깊이 교체 실험(results/2026-12-15_da3_depth) 결론의 후속이다.
어안 190° 직접 입력은 가장자리에서 붕괴하고, 같은 광축 가상 핀홀
90° 전개 1장은 어안의 일부만 덮는다. 여기서는 카메라마다 여러
방향(중앙/좌/우/하/상)의 가상 핀홀 뷰로 나눠 전개해 DA3-BASE를
각각 돌리고, 뷰별 깊이를 어안 픽셀 좌표계로 되돌려 가중 합성한다.

- 정렬: 뷰마다 시맨틱 지면(Roads/RoadLines) 픽셀의 광선-지면
  거리로 scale+shift 정렬 (이전 실험과 같은 기준). 실차에서는
  분할 모델 + 지면 가정이 필요함을 명시한다.
- 합성: log 깊이 가중평균, 가중치는 뷰 광축과의 각도 cos^2.
  합성 해상도는 시맨틱/깊이 GT와 같은 640x360.
- 평가: 지면 픽셀(정렬에 쓴 집합이라 낙관적)과, depth GT가 있으면
  전체/비지면/차량 픽셀까지 GT 깊이와 대조한다. 부분집합 비교
  (중앙 1뷰 / 좌중앙우 3뷰 / 5뷰)로 뷰 수 이득을 분리한다.
- BEV 높이 지도: 합성 깊이 점구름을 BEV 셀에 올려 커버리지와
  지면 점 높이 잔차를 잰다 (IPM 지면 평면 가정의 대안 검증).

CARLA와 동시 실행 금지 (순차 실행 원칙).

사용법 (서버 venv-da3):
    python da3_multiview.py --frame-dir ~/carla-work/depth-data/frame_000050 \
        --out ~/carla-work/multiview-out
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from da3_depth import (CAMERAS, FOV_DEG, GROUND_TAGS, RIG, align_metrics,
                       camera_axes, colorize, ground_range, rig_key)

# 가상 핀홀 뷰 방향 (yaw, pitch) deg — 카메라 광축 기준.
# yaw +는 카메라 오른쪽(r), pitch +는 위(u). 하향 뷰는 근거리 지면,
# 상향 뷰는 건물/신호등 등 위쪽을 덮는다.
VIEWS = {
    "center": (0.0, 0.0),
    "left": (-55.0, 0.0),
    "right": (55.0, 0.0),
    "down": (0.0, -50.0),
    "up": (0.0, 35.0),
}
SUBSETS = {
    "center1": ["center"],
    "yaw3": ["center", "left", "right"],
    "all5": ["center", "left", "right", "down", "up"],
}
VEHICLE_TAGS = (12, 13, 14, 15, 16, 18, 19)  # 보행자/라이더/차량류
TARGET_W, TARGET_H = 640, 360  # 합성/평가 해상도 (시맨틱·깊이 GT와 동일)


def view_axes(cam_name, yaw_deg, pitch_deg, rig=None):
    """카메라 축(f,r,u)을 yaw(u축 회전)→pitch(r축 회전)로 돌린 뷰 축."""
    cam = (RIG if rig is None else rig)[cam_name]
    f, r, u = camera_axes(cam["pitch"], cam["yaw"])
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f1 = math.cos(y) * f + math.sin(y) * r
    r1 = -math.sin(y) * f + math.cos(y) * r
    f2 = math.cos(p) * f1 + math.sin(p) * u
    u2 = -math.sin(p) * f1 + math.cos(p) * u
    return f2, r1, u2, f  # 마지막은 원래 광축 (theta 계산용)


_unfold_geom_cache = {}


def unfold_view(img, sem, cam_name, yaw_deg, pitch_deg,
                out_w=640, out_h=480, fov_deg=90.0, rig=None,
                fisheye_fov_deg=FOV_DEG):
    """어안 이미지를 임의 방향 가상 핀홀 뷰로 전개한다.

    반환 dict: image, sem, ground_t(지면 광선 거리), theta(원 광축 각),
    dirs(ego 좌표 광선), src_u/src_v(합성 해상도 기준 어안 픽셀),
    axis_angle(뷰 광축과의 각).
    기하(광선/각도/원본 픽셀)는 리그 고정이라 캐시하고,
    이미지/시맨틱 샘플링만 매번 한다. 캐시 배열은 읽기 전용으로
    취급해야 한다(호출자가 수정하지 않음).
    """
    h, w = img.shape[:2]
    rig = RIG if rig is None else rig
    key = (cam_name, yaw_deg, pitch_deg, out_w, out_h, fov_deg, h, w,
           rig_key(rig), float(fisheye_fov_deg))
    geom = _unfold_geom_cache.get(key)
    if geom is not None:
        iu, iv, rest = geom
        # np.take 평탄 인덱스가 2D fancy indexing보다 약 3.7배 빠르다
        # (결과 비트 동일, 2026-12-20 DA3 수집 추가 최적화).
        flat = rest["_flat_idx"]
        # sem=None이면 시맨틱 샘플링 생략 (무시맨틱 경로, 2026-12-19)
        return {"image": np.take(img.reshape(-1, img.shape[2]), flat,
                                 axis=0).reshape(out_h, out_w, -1),
                "sem": None if sem is None else np.take(
                    sem.reshape(-1), flat).reshape(out_h, out_w), **rest}
    cam = rig[cam_name]
    vf, vr, vu, f0 = view_axes(cam_name, yaw_deg, pitch_deg, rig)
    fx = (out_w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    us, vs = np.meshgrid(np.arange(out_w), np.arange(out_h))
    du, dv = (us - out_w / 2.0) / fx, (out_h / 2.0 - vs) / fx
    norm = np.sqrt(1 + du ** 2 + dv ** 2)
    local = np.stack([np.ones_like(du), du, dv], axis=-1) / norm[..., None]
    dirs = (local[..., 0:1] * vf + local[..., 1:2] * vr
            + local[..., 2:3] * vu)
    theta = np.arccos(np.clip(dirs @ f0, -1, 1))
    axis_angle = np.arccos(np.clip(local[..., 0], -1, 1))
    # 광선 -> 어안 픽셀 (등거리 rho=f*theta, 방향은 광축 수직 성분)
    f_px = (h / 2.0) / math.radians(fisheye_fov_deg / 2.0)
    rho = f_px * theta
    perp = dirs - (dirs @ f0)[..., None] * f0
    _, r0, u0 = camera_axes(cam["pitch"], cam["yaw"])
    pr, pu = perp @ r0, perp @ u0
    pn = np.hypot(pr, pu)
    with np.errstate(divide="ignore", invalid="ignore"):
        su = w / 2.0 + np.where(pn > 1e-9,
                                rho * pr / np.where(pn > 1e-9, pn, 1), 0)
        sv = h / 2.0 - np.where(pn > 1e-9,
                                rho * pu / np.where(pn > 1e-9, pn, 1), 0)
    iu = np.clip(np.round(su).astype(int), 0, w - 1)
    iv = np.clip(np.round(sv).astype(int), 0, h - 1)
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6,
                     -cam["pos"][2] / np.where(dz < -1e-6, dz, -1), np.inf)
    src_u = np.clip((su * TARGET_W / w).astype(int), 0, TARGET_W - 1)
    src_v = np.clip((sv * TARGET_H / h).astype(int), 0, TARGET_H - 1)
    rest = {
        "ground_t": t.astype(np.float32), "theta": theta, "dirs": dirs,
        "axis_angle": axis_angle,
        "_flat_idx": (iv.astype(np.int64) * w + iu).ravel(),
        "src_u": src_u, "src_v": src_v,
        # 합성용 사전 계산 (리그 고정, 2026-12-19 속도 최적화)
        "cos_axis": np.cos(axis_angle).astype(np.float32),
        "fuse_weight": (np.cos(axis_angle) ** 2).astype(np.float32),
        "fuse_lin": (src_v.astype(np.int64) * TARGET_W + src_u).ravel(),
    }
    _unfold_geom_cache[key] = (iu, iv, rest)
    flat = rest["_flat_idx"]
    return {"image": np.take(img.reshape(-1, img.shape[2]), flat,
                             axis=0).reshape(out_h, out_w, -1),
            "sem": None if sem is None else np.take(
                sem.reshape(-1), flat).reshape(out_h, out_w), **rest}


def align_depth_z(pred, cos_axis, gt, mask, eval_metrics=True,
                  aligned_step=1):
    """DA3 깊이(z, 뷰 광축 성분)를 광선 거리로 바꿔 정렬한다.

    2026-12-15 실측: pred를 광선 거리로 보면 지면 AbsRel 약 0.09,
    z로 보고 ray=(a*pred+b)/cos(axis_angle)로 정렬하면 약 0.03으로
    떨어진다. 즉 DA3 출력은 핀홀 z 깊이다.
    반환: (metrics dict, aligned_ray_depth 배열). aligned_step>1이면
    aligned를 [::step, ::step] 부분표본으로만 계산한다(공동 정렬
    겹침 검사는 부분표본만 쓴다, 2026-12-20 속도 최적화).
    """
    # scale/shift 추정은 결정적 부분표본으로 충분하다(최대 약 2만 개).
    # aligned 전체 배열 계산은 그대로다 (2026-12-19 속도 최적화).
    idx = np.flatnonzero(mask)
    if len(idx) > 20000:
        idx = idx[:: int(np.ceil(len(idx) / 20000))]
    p, c, g = pred.ravel()[idx], cos_axis.ravel()[idx], gt.ravel()[idx]
    ok = np.isfinite(p) & np.isfinite(g) & (p > 0) & (c > 0.2)
    p, c, g = p[ok], c[ok], g[ok]
    if len(p) < 10:
        # 정렬 앵커 부족: NaN 전파 대신 항등 정렬로 폴백
        aligned = (pred[::aligned_step, ::aligned_step]
                   / np.maximum(cos_axis[::aligned_step, ::aligned_step],
                                np.float32(0.05)))
        return {"scale": 1.0, "shift": 0.0, "n_mask": int(mask.sum()),
                "fallback": True}, aligned
    a0 = np.median(g * c) / max(np.median(p), 1e-9)
    resid = np.abs(a0 * p / c - g)
    keep = resid < max(3.0 * np.median(resid), 0.5)
    A = np.stack([p[keep] / c[keep], 1.0 / c[keep]], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, g[keep], rcond=None)
    # float32 연산이 float64 승격보다 약 7배 빠르다 (차이 ~1e-7 상대).
    aligned = ((np.float32(a) * pred[::aligned_step, ::aligned_step]
                + np.float32(b))
               / np.maximum(cos_axis[::aligned_step, ::aligned_step],
                            np.float32(0.05)))
    # 지면 마스크 픽셀이 50개 미만이면 eval_depth가 None (2026-12-17
    # Town15 비 frame20 front/center에서 재현). 정렬 자체는 유지한다.
    if eval_metrics and aligned_step > 1:
        full = ((np.float32(a) * pred + np.float32(b))
                / np.maximum(cos_axis, np.float32(0.05)))
        metrics = eval_depth(full, gt, mask) or {}
    else:
        metrics = (eval_depth(aligned, gt, mask) or {}) \
            if eval_metrics else {}
    metrics.update({"scale": float(a), "shift": float(b),
                    "n_mask": int(mask.sum())})
    return metrics, aligned


def decode_carla_depth(rgb):
    """CARLA depth PNG(RGB 24비트) -> 거리(m). 1000m 정규화 가정."""
    arr = rgb.astype(np.float64)
    norm = (arr[..., 0] + arr[..., 1] * 256 + arr[..., 2] * 256 ** 2) \
        / (256 ** 3 - 1)
    return norm * 1000.0


def fuse_depths(view_entries, need_count=True):
    """뷰별 정렬 깊이를 어안 합성 해상도로 가중 합성한다.

    view_entries: [(unfold dict, aligned_depth)] — log 가중평균,
    가중치 cos(axis_angle)^2. 반환: fused(H,W, 무효 nan), count.
    """
    acc = np.zeros(TARGET_H * TARGET_W)
    wsum = np.zeros(TARGET_H * TARGET_W)
    count = np.zeros(TARGET_H * TARGET_W, dtype=int)
    for view, depth in view_entries:
        # nan/inf는 비교에서 자동 제외된다 (isfinite 검사 생략).
        valid = ((depth > 0.1) & (depth < 60)).ravel()
        # 전개 기하 캐시의 사전 계산값 사용 (없으면 즉석 계산)
        weight = view.get("fuse_weight")
        if weight is None:
            weight = np.cos(view["axis_angle"]) ** 2
        weight = weight.ravel()[valid]
        lin_all = view.get("fuse_lin")
        if lin_all is None:
            lin_all = (view["src_v"].astype(np.int64) * TARGET_W
                       + view["src_u"]).ravel()
        lin = lin_all[valid]
        acc += np.bincount(lin, weights=weight
                           * np.log(depth.ravel()[valid]),
                           minlength=TARGET_H * TARGET_W)
        wsum += np.bincount(lin, weights=weight,
                            minlength=TARGET_H * TARGET_W)
        if need_count:
            count += np.bincount(lin, minlength=TARGET_H * TARGET_W)
    fused = np.full(TARGET_H * TARGET_W, np.nan)
    ok = wsum > 0
    fused[ok] = np.exp(acc[ok] / wsum[ok])
    return (fused.reshape(TARGET_H, TARGET_W),
            count.reshape(TARGET_H, TARGET_W))


def eval_depth(pred, gt, mask):
    """이미 정렬된 pred를 gt와 대조 (재정렬 없음)."""
    p, g = pred[mask], gt[mask]
    ok = np.isfinite(p) & np.isfinite(g) & (p > 0) & (g > 0)
    p, g = p[ok], g[ok]
    if len(p) < 50:
        return None
    ratio = np.maximum(p / g, g / p)
    return {
        "n": int(len(g)),
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "rmse_m": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta_1_25": float(np.mean(ratio < 1.25)),
    }


def bev_height_stats(points, extent=15.0, cell=0.1):
    """점구름 BEV 셀 커버리지와 높이 분포."""
    n = int(2 * extent / cell)
    ix = ((points[:, 1] + extent) / cell).astype(int)
    iy = ((extent - points[:, 0]) / cell).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    ix, iy, z = ix[ok], iy[ok], points[ok, 2]
    height = np.full((n, n), np.nan)
    order = np.argsort(z)  # 높은 점이 마지막에 남도록
    height[iy[order], ix[order]] = z[order]
    # ego footprint 셀 제외 커버리지
    ex = (np.arange(n) * cell - extent)
    footprint = (np.abs(ex[None, :]) < 0.925) & (np.abs(ex[:, None]) < 2.347)
    covered = np.isfinite(height) & ~footprint
    return height, {
        "cells_covered": int(covered.sum()),
        "cells_total_excl_footprint": int((~footprint).sum()),
        "coverage": float(covered.sum() / (~footprint).sum()),
    }


def render_bev(height, extent=15.0):
    """높이 지도 -> RGB (지면 파랑, 높을수록 빨강, 무효 검정)."""
    img = colorize(np.clip(3.0 - np.where(np.isfinite(height), height, 99),
                           0.05, 3.0), max_m=3.0)
    img[~np.isfinite(height)] = (10, 10, 10)
    n = height.shape[0]
    scale = 720 / n
    out = np.asarray(Image.fromarray(img).resize((720, 720), Image.NEAREST))
    draw_img = Image.fromarray(out)
    draw = ImageDraw.Draw(draw_img)
    cx = cy = 360
    draw.rectangle([cx - 0.925 / extent * 360, cy - 2.347 / extent * 360,
                    cx + 0.925 / extent * 360, cy + 2.347 / extent * 360],
                   outline=(255, 255, 255), width=2)
    return np.asarray(draw_img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model",
                    default=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    from depth_anything_3.api import DepthAnything3

    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    images, sems, gt_depths = {}, {}, {}
    for name in CAMERAS:
        images[name] = np.asarray(Image.open(
            os.path.join(args.frame_dir, f"{name}.png")).convert("RGB"))
        sem = np.asarray(Image.open(
            os.path.join(args.frame_dir, f"{name}_semantic.png")))
        sems[name] = sem[:, :, 0] if sem.ndim == 3 else sem
        depth_path = os.path.join(args.frame_dir, f"{name}_depth.png")
        if os.path.exists(depth_path):
            gt_depths[name] = decode_carla_depth(np.asarray(
                Image.open(depth_path).convert("RGB")))
    has_gt = len(gt_depths) == len(CAMERAS)
    print(f"depth GT: {'있음' if has_gt else '없음 (지면 기준만)'}", flush=True)

    # depth GT 인코딩 검증: 지면 픽셀에서 GT vs 광선-지면 거리
    report = {"frame_dir": args.frame_dir, "model": args.model,
              "has_depth_gt": has_gt, "views": VIEWS}
    if has_gt:
        check = {}
        for name in CAMERAS:
            t, theta, _ = ground_range(name, TARGET_W, TARGET_H)
            mask = (np.isin(sems[name], GROUND_TAGS) & np.isfinite(t)
                    & (t > 2) & (t < 25) & (gt_depths[name] < 100))
            ratio = gt_depths[name][mask] / t[mask]
            check[name] = {
                "n": int(mask.sum()),
                "median_ratio_gt_over_ground_ray": float(np.median(ratio)),
                "p10_ratio": float(np.percentile(ratio, 10)),
                "p90_ratio": float(np.percentile(ratio, 90)),
            }
        report["depth_gt_encoding_check"] = check
        print("depth GT/지면광선 중앙값 비율:",
              {k: round(v["median_ratio_gt_over_ground_ray"], 3)
               for k, v in check.items()}, flush=True)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = DepthAnything3.from_pretrained(args.model).to("cuda").eval()
    report["load_s"] = time.time() - t0

    def run(arr):
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        Image.fromarray(arr).save(path)
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            pred = model.inference([path])
        torch.cuda.synchronize()
        elapsed = time.time() - start
        os.unlink(path)
        d = np.asarray(pred.depth[0], dtype=np.float32)
        if d.shape != arr.shape[:2]:
            d = np.asarray(Image.fromarray(d).resize(
                (arr.shape[1], arr.shape[0]), Image.BILINEAR))
        return d, elapsed

    run(images["front"])  # 워밍업

    # 카메라별: 직접 어안 + 뷰별 전개 예측·정렬
    per_cam = {}
    fused_maps = {}   # subset -> cam -> fused depth
    bev_points = {k: [] for k in SUBSETS}
    bev_ground_z = {k: [] for k in SUBSETS}
    times = []
    for name in CAMERAS:
        sem_full = np.asarray(Image.fromarray(sems[name]).resize(
            (images[name].shape[1], images[name].shape[0]), Image.NEAREST))
        entry = {"views": {}}
        view_entries = {}
        for view_name, (yaw, pitch) in VIEWS.items():
            view = unfold_view(images[name], sem_full, name, yaw, pitch)
            pred, elapsed = run(view["image"])
            times.append(elapsed)
            mask = (np.isin(view["sem"], GROUND_TAGS)
                    & np.isfinite(view["ground_t"])
                    & (view["ground_t"] > 2) & (view["ground_t"] < 25))
            # DA3 깊이는 z(광축 성분)다 — ray=(a*pred+b)/cos로 정렬.
            # 광선 거리로 보는 옛 해석도 비교용으로 함께 기록한다.
            m_ray = align_metrics(pred, view["ground_t"], mask)
            m, aligned = align_depth_z(
                pred, np.cos(view["axis_angle"]), view["ground_t"], mask)
            entry["views"][view_name] = {
                "align": m,
                "abs_rel_if_ray_interpretation": m_ray["abs_rel"],
                "ms": elapsed * 1000,
            }
            view_entries[view_name] = (view, aligned)
            print(f"{name}/{view_name}: AbsRel(지면) {m['abs_rel']:.3f} "
                  f"delta {m['delta_1_25']:.3f} n={m['n']}", flush=True)

        # 직접 어안 (비교 기준)
        pred_direct, _ = run(images[name])
        t_full, theta_full, _ = ground_range(
            name, images[name].shape[1], images[name].shape[0])
        mask_full = (np.isin(sem_full, GROUND_TAGS) & np.isfinite(t_full)
                     & (t_full > 2) & (t_full < 25))
        m_direct = align_metrics(pred_direct, t_full, mask_full)
        entry["direct_align"] = m_direct
        direct_aligned = np.asarray(Image.fromarray(
            (m_direct["scale"] * pred_direct + m_direct["shift"])
            .astype(np.float32)).resize((TARGET_W, TARGET_H), Image.BILINEAR))

        # 부분집합 합성 + 평가
        t_tgt, theta_tgt, dirs_tgt = ground_range(name, TARGET_W, TARGET_H)
        ground_mask = (np.isin(sems[name], GROUND_TAGS) & np.isfinite(t_tgt)
                       & (t_tgt > 2) & (t_tgt < 25))
        entry["subsets"] = {}
        for subset, view_names in SUBSETS.items():
            fused, count = fuse_depths([view_entries[v] for v in view_names])
            fused_maps.setdefault(subset, {})[name] = fused
            sub = {
                "coverage_pixels": float(np.mean(np.isfinite(fused))),
                "ground_coverage": float(np.mean(
                    np.isfinite(fused[ground_mask]))),
                "ground_eval": eval_depth(fused, t_tgt, ground_mask),
                "ground_theta_bins": {},
            }
            for lo, hi in ((0, 45), (45, 75), (75, 95), (95, 180)):
                bm = ground_mask & (np.degrees(theta_tgt) >= lo) \
                    & (np.degrees(theta_tgt) < hi)
                sub["ground_theta_bins"][f"theta_{lo}_{hi}"] = \
                    eval_depth(fused, t_tgt, bm)
            if has_gt:
                gt = gt_depths[name]
                valid = np.isfinite(gt) & (gt > 0.5) & (gt < 25)
                sub["gt_coverage"] = float(np.mean(np.isfinite(fused[valid])))
                sub["gt_all"] = eval_depth(fused, gt, valid)
                sub["gt_nonground"] = eval_depth(
                    fused, gt, valid & ~np.isin(sems[name], GROUND_TAGS))
                # 차량 태그는 ego 차체도 포함한다 (근거리 픽셀 대부분이
                # 자기 차체라 깊이 평가가 왜곡됨, 2026-12-15 실측).
                # 타 차량 평가는 gt>5m로 분리한다.
                sub["gt_vehicle"] = eval_depth(
                    fused, gt, valid & np.isin(sems[name], VEHICLE_TAGS))
                sub["gt_vehicle_far"] = eval_depth(
                    fused, gt, valid & np.isin(sems[name], VEHICLE_TAGS)
                    & (gt > 5))
                sub["gt_all_excl_ego_near"] = eval_depth(
                    fused, gt, valid & ~(np.isin(sems[name], VEHICLE_TAGS)
                                         & (gt < 3)))
                sub["gt_theta_bins"] = {}
                for lo, hi in ((0, 45), (45, 75), (75, 95), (95, 180)):
                    bm = valid & (np.degrees(theta_tgt) >= lo) \
                        & (np.degrees(theta_tgt) < hi)
                    sub["gt_theta_bins"][f"theta_{lo}_{hi}"] = \
                        eval_depth(fused, gt, bm)
            entry["subsets"][subset] = sub
            # BEV 점구름 (뷰 픽셀 직접 리프트, step 2)
            for v in view_names:
                view, aligned = view_entries[v]
                d = aligned[::2, ::2]
                dirs = view["dirs"][::2, ::2]
                sem_v = view["sem"][::2, ::2]
                pos = np.array(RIG[name]["pos"])
                pts = pos + dirs * d[..., None]
                ego_body = ((np.abs(pts[..., 0]) < 2.6)
                            & (np.abs(pts[..., 1]) < 1.1)
                            & (pts[..., 2] < 1.6)
                            & np.isin(sem_v, VEHICLE_TAGS))
                ok = ((d > 0.5) & (d < 25) & ~ego_body
                      & (np.abs(pts[..., 0]) < 15) & (np.abs(pts[..., 1]) < 15)
                      & (pts[..., 2] > -1) & (pts[..., 2] < 8))
                bev_points[subset].append(pts[ok])
                gok = ok & np.isin(sem_v, GROUND_TAGS)
                bev_ground_z[subset].append(pts[gok][:, 2])
        if has_gt:
            gt = gt_depths[name]
            valid = np.isfinite(gt) & (gt > 0.5) & (gt < 25)
            entry["direct_gt_all"] = eval_depth(direct_aligned, gt, valid)
            entry["direct_gt_vehicle"] = eval_depth(
                direct_aligned, gt,
                valid & np.isin(sems[name], VEHICLE_TAGS))
            entry["direct_gt_vehicle_far"] = eval_depth(
                direct_aligned, gt,
                valid & np.isin(sems[name], VEHICLE_TAGS) & (gt > 5))
        entry["direct_ground_eval"] = eval_depth(
            direct_aligned, t_tgt, ground_mask)
        per_cam[name] = entry

    report["per_camera"] = per_cam
    report["view_inference_ms_median"] = float(np.median(times) * 1000)
    report["views_per_frame"] = len(CAMERAS) * len(VIEWS)
    report["est_frame_ms"] = float(np.median(times) * 1000
                                   * len(CAMERAS) * len(VIEWS))
    report["peak_vram_mib"] = float(
        torch.cuda.max_memory_allocated() / 1024 ** 2)

    # 평균 요약
    def avg(path_fn):
        vals = [path_fn(per_cam[c]) for c in CAMERAS]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    summary = {}
    for subset in SUBSETS:
        s = {
            "coverage_pixels": avg(
                lambda e, s=subset: e["subsets"][s]["coverage_pixels"]),
            "ground_abs_rel": avg(
                lambda e, s=subset: e["subsets"][s]["ground_eval"]["abs_rel"]),
            "ground_delta": avg(
                lambda e, s=subset: e["subsets"][s]["ground_eval"]["delta_1_25"]),
            "ground_coverage": avg(
                lambda e, s=subset: e["subsets"][s]["ground_coverage"]),
        }
        if has_gt:
            for key in ("gt_all", "gt_all_excl_ego_near", "gt_nonground",
                        "gt_vehicle", "gt_vehicle_far"):
                s[f"{key}_abs_rel"] = avg(
                    lambda e, s=subset, k=key:
                    e["subsets"][s][k]["abs_rel"]
                    if e["subsets"][s][k] else None)
                s[f"{key}_delta"] = avg(
                    lambda e, s=subset, k=key:
                    e["subsets"][s][k]["delta_1_25"]
                    if e["subsets"][s][k] else None)
        summary[subset] = s
    summary["direct"] = {
        "ground_abs_rel": avg(lambda e: e["direct_ground_eval"]["abs_rel"]),
        "ground_delta": avg(lambda e: e["direct_ground_eval"]["delta_1_25"]),
    }
    if has_gt:
        summary["direct"]["gt_all_abs_rel"] = avg(
            lambda e: e["direct_gt_all"]["abs_rel"])
        summary["direct"]["gt_vehicle_abs_rel"] = avg(
            lambda e: e["direct_gt_vehicle"]["abs_rel"]
            if e["direct_gt_vehicle"] else None)
        summary["direct"]["gt_vehicle_far_abs_rel"] = avg(
            lambda e: e["direct_gt_vehicle_far"]["abs_rel"]
            if e["direct_gt_vehicle_far"] else None)
    report["summary_avg"] = summary

    # BEV 높이 지도 비교
    bev_imgs, bev_stats = {}, {}
    for subset in SUBSETS:
        pts = np.concatenate(bev_points[subset])
        height, stats = bev_height_stats(pts)
        gz = np.concatenate(bev_ground_z[subset])
        stats["ground_z_median"] = float(np.median(gz))
        stats["ground_z_mad"] = float(np.median(np.abs(gz - np.median(gz))))
        stats["ground_z_abs_p90"] = float(np.percentile(np.abs(gz), 90))
        stats["points"] = int(len(pts))
        bev_stats[subset] = stats
        bev_imgs[subset] = render_bev(height)
    if has_gt:
        pts_all = []
        for name in CAMERAS:
            _, _, dirs = ground_range(name, TARGET_W, TARGET_H)
            gt = gt_depths[name]
            pos = np.array(RIG[name]["pos"])
            pts = pos + dirs * gt[..., None]
            ok = ((gt > 0.5) & (gt < 25)
                  & (np.abs(pts[..., 0]) < 15) & (np.abs(pts[..., 1]) < 15)
                  & (pts[..., 2] > -1) & (pts[..., 2] < 8))
            pts_all.append(pts[ok])
        height, stats = bev_height_stats(np.concatenate(pts_all))
        bev_stats["gt_depth"] = stats
        bev_imgs["gt_depth"] = render_bev(height)
    report["bev"] = bev_stats

    # 이미지: BEV 비교 시트
    labels = list(bev_imgs)
    sheet = Image.new("RGB", (720 * len(labels), 720 + 28), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(labels):
        sheet.paste(Image.fromarray(bev_imgs[label]), (i * 720, 28))
        cov = bev_stats[label]["coverage"]
        draw.text((i * 720 + 8, 8),
                  f"BEV height {label} coverage {cov:.1%} "
                  f"(blue=ground red=high)", fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "bev_height_compare.jpg"), quality=88)

    # 이미지: front 합성 깊이 vs GT/오차
    panels = [("front RGB", np.asarray(Image.fromarray(images["front"])
                                       .resize((640, 360))))]
    for subset in SUBSETS:
        panels.append((f"fused depth {subset}",
                       colorize(fused_maps[subset]["front"])))
    if has_gt:
        gt = gt_depths["front"]
        panels.append(("GT depth", colorize(np.where(gt < 60, gt, np.nan))))
        err = np.abs(fused_maps["all5"]["front"] - gt) \
            / np.where(gt > 0, gt, np.nan)
        panels.append(("all5 rel error (red=100%+)",
                       colorize(np.clip(1.0 - err, 0.01, 1.0), max_m=1.0)))
    cols = 3
    rows = math.ceil(len(panels) / cols)
    sheet = Image.new("RGB", (640 * cols, (360 + 24) * rows), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(panels):
        x, y = (i % cols) * 640, (i // cols) * (360 + 24)
        sheet.paste(Image.fromarray(arr).resize((640, 360)), (x, y + 24))
        draw.text((x + 8, y + 6), label, fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "multiview_compare.jpg"), quality=88)

    np.savez_compressed(
        os.path.join(args.out, "fused_depth.npz"),
        **{f"{s}_{c}": fused_maps[s][c] for s in SUBSETS for c in CAMERAS})
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({"summary_avg": summary, "bev": bev_stats,
                      "view_ms_median": report["view_inference_ms_median"],
                      "est_frame_ms": report["est_frame_ms"],
                      "peak_vram_mib": report["peak_vram_mib"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
