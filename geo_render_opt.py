#!/usr/bin/env python3
"""구성 나머지·렌더 최적화 실험 (2026-12-20, Lee 결정).

어안 본선 현재 기본(batch_base336+gpu_area+gpu 깊이 합성)에서
남은 병목은 렌더 키프레임당 스플랫 약 188ms·ego 약 176ms와
구성 나머지 고유 프레임당 약 86ms다. 같은 7쌍 점구름에서
렌더 방식만 바꾼 변형 4종을 비교한다.

- base: 현행 기본 재현. 소프트 스플랫(torch 기여 펼침) +
  추출 ego CPU float64 슈퍼샘플 합성.
- ego_gpu: ego 래스터(고정 시점이라 캐시됨) 합성만 GPU
  float32로 수행. 배경 가림 판정·다운샘플 수식은 동일.
- splat_gpu: 점 투영부터 GPU에서 하고, 기여를 한 번에
  펼치는 대신 오프셋 13x13을 돌며 반경 내림차순 prefix만
  누적한다. 가중치·깊이 허용오차 수식은 동일.
- both: ego_gpu + splat_gpu.

구성은 영상 구간(town15 맑음 키프레임 25장)에서 프레임별
점구름 캐시(과거 프레임 재사용)를 현행 재구성과 비교한다.
깊이 합성 캐시가 데워진 상태라 차이는 구성 단계만이다.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_da3 import image_metrics
from geo_ego import draw_ego_default
from geo_fused_gpu import PAIRS, FusedDa3
from geo_inpaint import fill_holes
from geo_nosem import (GROUND_Z_MAX, VOXEL, collect_variant,
                       frame_points_mode, geometric_dynamic_keep,
                       load_meta, prepare_dynamic_reference)
from geo_reproject import (EGO_HALF, GT_FOV, GT_PITCH, GT_POS, GT_YAW,
                           ego_matrix, transform_points)
from geo_splat import H, W, splat_soft

VARIANTS = ("base", "ego_gpu", "splat_gpu", "both")


def splat_gpu_offset(points, colors, radius_scale=2.0, cap=6,
                     depth_tol=0.75, sigma_div=1.5, device="cuda"):
    """GPU 투영 + 오프셋 순회 소프트 스플랫.

    기존 splat_soft_torch와 같은 가중치(가우시안, sigma=
    max(radius/1.5, 0.6))·깊이 허용오차(중심 최근접 깊이
    +0.75m)를 쓴다. 차이는 투영을 GPU float32로 하고 기여
    배열을 펼치지 않는 것뿐이라 픽셀 차이는 반올림 수준이다.
    반환 (img uint8, hole bool, zbuf float32).
    """
    import torch
    if isinstance(points, torch.Tensor):
        pts = points.to(device=device, dtype=torch.float32)
        col_all = colors.to(device=device, dtype=torch.float32)
    else:
        pts = torch.as_tensor(
            np.ascontiguousarray(points, dtype=np.float32),
            device=device)
        col_all = torch.as_tensor(np.ascontiguousarray(colors),
                                  device=device).float()
    p, y = math.radians(GT_PITCH), math.radians(GT_YAW)
    f = torch.tensor([math.cos(p) * math.cos(y),
                      math.cos(p) * math.sin(y), math.sin(p)],
                     dtype=torch.float32, device=device)
    r = torch.tensor([-math.sin(y), math.cos(y), 0.0],
                     dtype=torch.float32, device=device)
    u = torch.cross(f, r, dim=0)
    d = pts - torch.tensor(GT_POS, dtype=torch.float32, device=device)
    depth = d @ f
    fx = (W / 2.0) / math.tan(math.radians(GT_FOV) / 2.0)
    u_px = W / 2.0 + fx * (d @ r) / depth
    v_px = H / 2.0 - fx * (d @ u) / depth
    valid = ((depth > 0.5) & (u_px >= -2) & (u_px <= W + 1)
             & (v_px >= -2) & (v_px <= H + 1))
    depth, col = depth[valid], col_all[valid]
    base_u = torch.round(u_px[valid]).long()
    base_v = torch.round(v_px[valid]).long()
    inb = (base_u >= 0) & (base_u < W) & (base_v >= 0) & (base_v < H)
    depth, col = depth[inb], col[inb]
    base_u, base_v = base_u[inb], base_v[inb]
    radius = torch.clamp(
        torch.round(14.0 / torch.clamp(depth, min=1.0) * radius_scale),
        1, cap).long()
    order = torch.argsort(-radius, stable=True)
    base_u, base_v = base_u[order], base_v[order]
    depth, col, radius = depth[order], col[order], radius[order]
    znear = torch.full((H * W,), float("inf"), device=device)
    znear.scatter_reduce_(0, base_v * W + base_u, depth,
                          reduce="amin", include_self=True)
    # 가중치 표 [반경, dv+cap, du+cap]
    offs = torch.arange(-cap, cap + 1, dtype=torch.float32,
                        device=device)
    dist2 = offs[None, :] ** 2 + offs[:, None] ** 2
    rads = torch.arange(cap + 1, dtype=torch.float32, device=device)
    sigma = torch.clamp(rads / sigma_div, min=0.6)
    wtab = torch.exp(-dist2[None] / (2.0 * sigma[:, None, None] ** 2))
    prefix = {k: int((radius >= k).sum()) for k in range(1, cap + 1)}
    acc = torch.zeros((H * W, 4), device=device)
    zbuf = torch.full((H * W,), float("inf"), device=device)
    for dv in range(-cap, cap + 1):
        for du in range(-cap, cap + 1):
            n = prefix[max(abs(du), abs(dv), 1)]
            if n == 0:
                continue
            uu, vv = base_u[:n] + du, base_v[:n] + dv
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            idx = torch.nonzero(ok).flatten()
            if len(idx) == 0:
                continue
            lin = vv[idx] * W + uu[idx]
            dep = depth[idx]
            keep = dep <= znear[lin] + depth_tol
            idx, lin, dep = idx[keep], lin[keep], dep[keep]
            if len(idx) == 0:
                continue
            w = wtab[radius[idx], dv + cap, du + cap]
            vals = torch.cat([col[idx] * w[:, None], w[:, None]], dim=1)
            acc.index_add_(0, lin, vals)
            zbuf.scatter_reduce_(0, lin, dep, reduce="amin",
                                 include_self=True)
    wsum = acc[:, 3]
    hole = wsum <= 0
    img = torch.zeros((H * W, 3), device=device)
    img[~hole] = acc[~hole, :3] / wsum[~hole, None]
    img = img.reshape(H, W, 3).clamp(0, 255).to(torch.uint8)
    return (img.cpu().numpy(), hole.reshape(H, W).cpu().numpy(),
            zbuf.reshape(H, W).cpu().numpy())


class EgoGpu:
    """추출 ego 고정 래스터를 GPU float32로 합성한다.

    draw_extracted와 같은 수식(슈퍼샘플 2배, 배경 깊이 가림,
    알파 합성, 평균 다운샘플, 커버리지 절반 이상 z버퍼 갱신)을
    쓰되 float64 전체 화면 numpy 반복 대신 GPU 텐서로 한다.
    """

    def __init__(self, width=W, height=H, supersample=2,
                 brightness=1.0, device="cuda"):
        import torch
        from geo_ego_extracted import _raster_cache, get_parts
        from geo_ego_extracted import draw_extracted
        self.ss = supersample
        self.device = device
        parts = get_parts()
        # 캐시 채우기 (첫 래스터 비용은 워밍업에서 제외)
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        dz = np.full((height, width), np.inf, dtype=np.float32)
        draw_extracted(parts, dummy, dz, supersample=supersample,
                       brightness=brightness)
        key = (id(parts), width * supersample, height * supersample,
               brightness)
        color, depth, alpha = _raster_cache[key]
        self.color = torch.as_tensor(
            np.ascontiguousarray(color, dtype=np.float32), device=device)
        self.depth = torch.as_tensor(
            np.ascontiguousarray(depth, dtype=np.float32), device=device)
        self.alpha = torch.as_tensor(
            np.ascontiguousarray(alpha, dtype=np.float32), device=device)

    def __call__(self, img, zbuf):
        import torch
        ss = self.ss
        height, width = img.shape[:2]
        bg = torch.as_tensor(np.ascontiguousarray(img), device=self.device)
        bg = bg.float().repeat_interleave(ss, 0).repeat_interleave(ss, 1)
        bg_depth = torch.as_tensor(
            np.ascontiguousarray(zbuf), device=self.device)
        bg_depth = bg_depth.repeat_interleave(ss, 0) \
            .repeat_interleave(ss, 1)
        visible = (self.depth < bg_depth) & (self.alpha > 0)
        a = torch.where(visible, self.alpha,
                        torch.zeros_like(self.alpha))[..., None]
        comp = self.color * a + bg * (1 - a)
        out = comp.reshape(height, ss, width, ss, 3).mean(dim=(1, 3))
        out = out.clamp(0, 255).to(torch.uint8).cpu().numpy()
        ego_depth = torch.where(
            visible & (self.alpha > 0.5), self.depth,
            torch.full_like(self.depth, float("inf")))
        ego_depth = ego_depth.reshape(height, ss, width, ss) \
            .amin(dim=(1, 3))
        cov = (visible & (self.alpha > 0.5)).float() \
            .reshape(height, ss, width, ss).mean(dim=(1, 3))
        zb = torch.as_tensor(np.ascontiguousarray(zbuf),
                             device=self.device).clone()
        upd = cov >= 0.5
        zb[upd] = torch.minimum(zb[upd], ego_depth[upd])
        return out, zb.cpu().numpy()


def render_variant(points, colors, variant, ego_gpu):
    """(filled, coverage, stage_ms dict)"""
    stages = {}
    t0 = time.perf_counter()
    if variant in ("splat_gpu", "both"):
        img, _hole, zbuf = splat_gpu_offset(points, colors, 2.0)
    else:
        img, _hole, zbuf = splat_soft(points, colors, 2.0)
    stages["splat_ms"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    if variant in ("ego_gpu", "both"):
        img, zbuf = ego_gpu(img, zbuf)
    else:
        img, zbuf = draw_ego_default(img, zbuf)
    stages["ego_ms"] = (time.perf_counter() - t0) * 1000
    hole = ~np.isfinite(zbuf)
    t0 = time.perf_counter()
    filled = fill_holes(img, hole)
    stages["hole_ms"] = (time.perf_counter() - t0) * 1000
    return filled, float((~hole).mean()), stages


class PointCache:
    """프레임별 점구름(자기 ego 좌표계) 캐시.

    영상에서는 각 프레임이 현재 1회+과거 4회로 재사용되므로,
    깊이에서 점구름을 만드는 비용을 한 번만 낸다. 자세 변환과
    동적 제외는 키프레임마다 다시 한다(현재 자세 기준이라서).
    """

    def __init__(self, da3):
        self.da3 = da3
        self.cache = {}
        self.timers = {"frame_points_s": 0.0, "transform_dyn_s": 0.0,
                       "concat_s": 0.0}
        self.misses = 0

    def frame_points(self, frame_dir):
        if frame_dir not in self.cache:
            t0 = time.perf_counter()
            pts, cols, _ = frame_points_mode(
                self.da3, frame_dir, "geo", is_past=False)
            self.timers["frame_points_s"] += time.perf_counter() - t0
            self.cache[frame_dir] = (pts, cols)
            self.misses += 1
        return self.cache[frame_dir]

    def collect(self, data_root, run, index,
                offsets=(0, -2, -4, -6, -8)):
        run_dir = os.path.join(data_root, run)
        cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
        cur_meta = load_meta(cur_dir)
        cur_pts, cur_cols = self.frame_points(cur_dir)
        pts_list, col_list = [cur_pts], [cur_cols]
        dyn_ref = prepare_dynamic_reference(cur_pts)
        for off in offsets[1:]:
            idx = index + off
            if idx < 0:
                continue
            frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
            if not os.path.isdir(frame_dir):
                continue
            pts, cols = self.frame_points(frame_dir)
            t0 = time.perf_counter()
            pts = transform_points(pts, load_meta(frame_dir), cur_meta)
            keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                     & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
            sub = np.flatnonzero(keep)
            dyn = geometric_dynamic_keep(pts, reference=dyn_ref,
                                         indices=sub)
            final = sub[dyn]
            pts_list.append(pts[final])
            col_list.append(cols[final])
            self.timers["transform_dyn_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        out = (np.concatenate(pts_list), np.concatenate(col_list))
        self.timers["concat_s"] += time.perf_counter() - t0
        return out


class PointCacheGpu(PointCache):
    """점구름 캐시를 GPU 텐서로 두고 구성까지 GPU에서 한다.

    자세 변환·ego 상자 제외·동적 제외(현재 복셀 격자 27 이웃
    팽창 조회)를 GPU 텐서 연산으로 수행하고, 결과를 GPU에 둔
    채 splat_gpu_offset에 바로 넘긴다. 판정 수식은 CPU 구성과
    동일하다.
    """

    def __init__(self, da3, device="cuda"):
        super().__init__(da3)
        self.device = device
        self.gpu_cache = {}

    def frame_points_gpu(self, frame_dir):
        import torch
        if frame_dir not in self.gpu_cache:
            pts, cols = self.frame_points(frame_dir)
            self.gpu_cache[frame_dir] = (
                torch.as_tensor(np.ascontiguousarray(pts),
                                device=self.device),
                torch.as_tensor(np.ascontiguousarray(cols),
                                device=self.device))
        return self.gpu_cache[frame_dir]

    def _dilated_grid(self, cur_pts):
        import torch
        import torch.nn.functional as F
        cell = torch.clamp(
            torch.floor(cur_pts / VOXEL).long() + 256, 0, 511)
        lo = torch.clamp(cell.amin(dim=0) - 1, 0, 511)
        hi = torch.clamp(cell.amax(dim=0) + 1, 0, 511)
        dims = (hi - lo + 1).tolist()
        grid = torch.zeros(dims, dtype=torch.bool, device=self.device)
        q = cell - lo
        grid[q[:, 0], q[:, 1], q[:, 2]] = True
        dilated = F.max_pool3d(
            grid.float()[None, None], kernel_size=3, stride=1,
            padding=1)[0, 0] > 0
        return dilated, lo, hi

    def collect_gpu(self, data_root, run, index,
                    offsets=(0, -2, -4, -6, -8)):
        import torch
        run_dir = os.path.join(data_root, run)
        cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
        cur_meta = load_meta(cur_dir)
        cur_pts, cur_cols = self.frame_points_gpu(cur_dir)
        pts_list, col_list = [cur_pts], [cur_cols]
        t0 = time.perf_counter()
        dilated, lo, hi = self._dilated_grid(cur_pts)
        _r_to, t_to = ego_matrix(cur_meta)
        for off in offsets[1:]:
            idx = index + off
            if idx < 0:
                continue
            frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
            if not os.path.isdir(frame_dir):
                continue
            pts, cols = self.frame_points_gpu(frame_dir)
            r_from, t_from = ego_matrix(load_meta(frame_dir))
            r_to, _ = ego_matrix(cur_meta)
            matrix = torch.as_tensor(
                (r_from.T @ r_to).astype(np.float32),
                device=self.device)
            offset = torch.as_tensor(
                ((t_from - t_to) @ r_to).astype(np.float32),
                device=self.device)
            pts = pts @ matrix + offset
            ego_keep = ~((pts[:, 0].abs() < EGO_HALF[0] + 0.25)
                         & (pts[:, 1].abs() < EGO_HALF[1] + 0.25)
                         & (pts[:, 2] < EGO_HALF[2]))
            cell = torch.clamp(
                torch.floor(pts / VOXEL).long() + 256, 0, 511)
            inside = ((cell >= lo) & (cell <= hi)).all(dim=1)
            hit = torch.zeros(len(pts), dtype=torch.bool,
                              device=self.device)
            q = cell[inside] - lo
            hit[inside] = dilated[q[:, 0], q[:, 1], q[:, 2]]
            keep = ego_keep & ((pts[:, 2] < GROUND_Z_MAX) | hit)
            pts_list.append(pts[keep])
            col_list.append(cols[keep])
        torch.cuda.synchronize()
        self.timers["transform_dyn_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        out = (torch.cat(pts_list), torch.cat(col_list))
        torch.cuda.synchronize()
        self.timers["concat_s"] += time.perf_counter() - t0
        return out


def median_stage(rows, key):
    return round(float(np.median([r[key] for r in rows])), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--weights-root", default=os.path.expanduser(
        "~/carla-work/da3-weights"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()

    da3 = FusedDa3(os.path.join(args.weights_root, "DA3-BASE"), "geo",
                   eval_gt=False, process_res=336, fused_mode="gpu")
    by_anchor = {"geo": da3, "sem": da3}
    # 워밍업: 모델·ego 래스터·커널
    _p, _c, _g, _u, _e = collect_variant(
        args.data_root, "town15_clear", 100, by_anchor, "geo_both")
    ego_gpu = EgoGpu()
    for variant in VARIANTS:
        render_variant(_p, _c, variant, ego_gpu)

    # 같은 7쌍 점구름 수집 (깊이 합성은 현재 기본 gpu)
    pairs = []
    for run, idx in PAIRS:
        points, colors, gt, used, _extra = collect_variant(
            args.data_root, run, idx, by_anchor, "geo_both")
        pairs.append({"id": f"{run}_{idx}", "points": points,
                      "colors": colors, "gt": gt,
                      "n_points": int(len(points))})
    print("pairs collected", [p["n_points"] for p in pairs], flush=True)

    results = {"variants": {}}
    imgs = {}
    base_imgs = {}
    for variant in VARIANTS:
        rows = []
        for rep in range(args.repeats):
            for pair in pairs:
                img, cov, stages = render_variant(
                    pair["points"], pair["colors"], variant, ego_gpu)
                row = {"id": pair["id"], "rep": rep,
                       "coverage": round(cov, 4), **{
                           k: round(v, 1) for k, v in stages.items()}}
                if rep == 0:
                    m = image_metrics(img, pair["gt"], img)
                    row["ssim"] = round(m["ssim_gt"], 4)
                    imgs[(variant, pair["id"])] = img
                    if variant == "base":
                        base_imgs[pair["id"]] = img
                    else:
                        diff = np.abs(
                            img.astype(int)
                            - base_imgs[pair["id"]].astype(int))
                        row["pixel_diff_mean"] = round(float(diff.mean()), 3)
                        row["pixel_diff_max"] = int(diff.max())
                rows.append(row)
        first = [r for r in rows if r["rep"] == 0]
        summary = {
            "ssim_mean": round(float(np.mean(
                [r["ssim"] for r in first])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in first])), 4),
            "splat_ms_median": median_stage(rows, "splat_ms"),
            "ego_ms_median": median_stage(rows, "ego_ms"),
            "hole_ms_median": median_stage(rows, "hole_ms"),
        }
        summary["render_ms_median"] = round(
            summary["splat_ms_median"] + summary["ego_ms_median"]
            + summary["hole_ms_median"], 1)
        if variant != "base":
            summary["pixel_diff_mean"] = round(float(np.mean(
                [r["pixel_diff_mean"] for r in first])), 3)
            summary["pixel_diff_max"] = int(max(
                r["pixel_diff_max"] for r in first))
        summary["rows"] = first
        results["variants"][variant] = summary
        print(variant, json.dumps(
            {k: v for k, v in summary.items() if k != "rows"}),
            flush=True)

    # 구성: 영상 구간 재구성 비교 (깊이 캐시 데운 상태)
    video_idx = list(range(250, 300, 2))
    for idx in video_idx:  # 깊이 캐시 워밍업 (측정 제외)
        collect_variant(args.data_root, "town15_clear", idx,
                        by_anchor, "geo_both", load_gt=False)
    t0 = time.perf_counter()
    for idx in video_idx:
        collect_variant(args.data_root, "town15_clear", idx,
                        by_anchor, "geo_both", load_gt=False)
    base_collect_s = time.perf_counter() - t0
    cache = PointCache(da3)
    t0 = time.perf_counter()
    cached_pairs = [cache.collect(args.data_root, "town15_clear", idx)
                    for idx in video_idx]
    cache_cold_s = time.perf_counter() - t0
    cold_timers = dict(cache.timers)
    cache.timers = {k: 0.0 for k in cache.timers}
    t0 = time.perf_counter()
    for idx in video_idx:
        cache.collect(args.data_root, "town15_clear", idx)
    cache_warm_s = time.perf_counter() - t0
    results["compose"] = {
        "keyframes": len(video_idx),
        "base_recollect_s": round(base_collect_s, 3),
        "base_per_keyframe_ms": round(
            base_collect_s / len(video_idx) * 1000, 1),
        "point_cache_cold_s": round(cache_cold_s, 3),
        "point_cache_cold_per_keyframe_ms": round(
            cache_cold_s / len(video_idx) * 1000, 1),
        "point_cache_warm_s": round(cache_warm_s, 3),
        "point_cache_warm_per_keyframe_ms": round(
            cache_warm_s / len(video_idx) * 1000, 1),
        "cache_misses": cache.misses,
        "cold_timers_s": {k: round(v, 3)
                          for k, v in cold_timers.items()},
        "warm_timers_s": {k: round(v, 3)
                          for k, v in cache.timers.items()},
        "cache_frames": len(cache.cache),
        "cache_mb": round(sum(
            p.nbytes + c.nbytes for p, c in cache.cache.values())
            / 1024 ** 2, 1),
    }
    print("compose", json.dumps(results["compose"]), flush=True)

    # GPU 구성: 점구름 캐시+자세 변환·동적 제외 GPU, 렌더 직결
    gpu_cache = PointCacheGpu(da3)
    t0 = time.perf_counter()
    gpu_pairs = [gpu_cache.collect_gpu(args.data_root, "town15_clear",
                                       idx) for idx in video_idx]
    gpu_cold_s = time.perf_counter() - t0
    gpu_cold_timers = dict(gpu_cache.timers)
    gpu_cache.timers = {k: 0.0 for k in gpu_cache.timers}
    t0 = time.perf_counter()
    for idx in video_idx:
        gpu_cache.collect_gpu(args.data_root, "town15_clear", idx)
    gpu_warm_s = time.perf_counter() - t0
    # GPU 구성 점 수·렌더 품질이 CPU 구성과 같은지 확인
    gpu_counts = [int(len(p)) for p, _c in gpu_pairs]
    cpu_counts = [int(len(p)) for p, _c in cached_pairs]
    results["compose_gpu"] = {
        "keyframes": len(video_idx),
        "cold_s": round(gpu_cold_s, 3),
        "cold_per_keyframe_ms": round(
            gpu_cold_s / len(video_idx) * 1000, 1),
        "warm_s": round(gpu_warm_s, 3),
        "warm_per_keyframe_ms": round(
            gpu_warm_s / len(video_idx) * 1000, 1),
        "cold_timers_s": {k: round(v, 3)
                          for k, v in gpu_cold_timers.items()},
        "warm_timers_s": {k: round(v, 3)
                          for k, v in gpu_cache.timers.items()},
        "point_counts_match_cpu": gpu_counts == cpu_counts,
        "point_count_diff_max": int(max(
            abs(a - b) for a, b in zip(gpu_counts, cpu_counts))),
    }
    print("compose_gpu", json.dumps(results["compose_gpu"]), flush=True)
    # 영상은 GPU 구성+both 렌더로 만든다
    cached_pairs = gpu_pairs

    # 대표 이미지 GT|base|both, 영상 GT|both (ema05)
    sel = ["town15_clear_260", "town10_rain_320", "town12_clear_55"]
    gt_by_id = {p["id"]: p["gt"] for p in pairs}
    cw, ch = 512, 288
    sheet = Image.new("RGB", (cw * 3, (ch + 22) * len(sel)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, arr) in enumerate((
                ("GT", gt_by_id[pid]),
                ("base", imgs[("base", pid)]),
                ("both", imgs[("both", pid)]))):
            sheet.paste(Image.fromarray(arr).resize((cw, ch)),
                        (c * cw, r * (ch + 22) + 22))
            draw.text((c * cw + 6, r * (ch + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)

    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx, (points, colors) in zip(video_idx, cached_pairs):
        gt_dir = os.path.join(args.data_root, "town15_clear",
                              f"frame_{idx:06d}")
        gt = np.asarray(Image.open(os.path.join(gt_dir, "gt.png"))
                        .convert("RGB").resize((W, H), Image.LANCZOS))
        img, _cov, _stages = render_variant(points, colors, "both",
                                            ego_gpu)
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        ssims.append(image_metrics(img, gt, img)["ssim_gt"])
        frames.append(np.concatenate([gt, img], axis=1))
    elapsed = time.perf_counter() - t0
    import cv2
    h, w = frames[0].shape[:2]
    vpath = os.path.join(args.out, "town15_clear_gt_vs_both.mp4")
    writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    results["video"] = {
        "variant": "both+point_cache_gpu", "frames": len(frames),
        "ssim_mean_ema05": round(float(np.mean(ssims)), 4),
        "render_only_elapsed_s": round(elapsed, 1),
        "video": os.path.basename(vpath)}
    results["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps({"video": results["video"],
                      "peak_vram_mib": results["peak_vram_mib"]}),
          flush=True)


if __name__ == "__main__":
    main()
