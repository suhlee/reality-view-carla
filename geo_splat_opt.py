#!/usr/bin/env python3
"""스플랫 추가 최적화 + DA3 수집 병목 재측정 (2026-12-20).

현재 기본 both(스플랫 GPU 오프셋 순회 + ego GPU 합성)에서
스플랫이 키프레임당 약 128ms로 남았다. 점 약 91만~101만 개를
오프셋 13x13으로 순회하는 구조라, 두 방향을 비교한다.

- 반경 상한 축소: cap 6 -> 5/4/3. 가까운 점의 번짐 반경을
  줄여 오프셋 순회 횟수(169 -> 121/81/49)를 줄인다.
- 점 사전 집계(preagg): 같은 중심 픽셀·같은 반경의 점들을
  스플랫 전에 하나로 합친다. mean은 색 평균+최근접 깊이,
  near는 최근접 점만, bin은 깊이 0.75m 구간별로 나눠 합친다.
- 조합: 사전 집계 + cap4.

같은 7쌍(short 0.4초 누적, harmonic_fast 구멍 채움)에서
SSIM/커버리지/스플랫 시간을 잰다. 이어서 새 DA3 인스턴스로
town15 맑음 키프레임 25장을 기본 경로(PointCacheGpu 구성 +
both 렌더, 승자 변형은 스플랫만 교체)로 돌려 DA3 수집
단계별 병목을 재측정한다. 영상은 GT|결과 2분할 ema05다.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_da3 import image_metrics
from geo_fused_gpu import PAIRS, FusedDa3, stage_summary
from geo_inpaint import fill_holes
from geo_nosem import EgoGpu, PointCacheGpu, collect_variant
from geo_reproject import GT_FOV, GT_PITCH, GT_POS, GT_YAW
from geo_splat import H, W

VARIANTS = (
    ("both_cap6", 6, None),
    ("cap5", 5, None),
    ("cap4", 4, None),
    ("cap3", 3, None),
    ("preagg_mean_cap6", 6, "mean"),
    ("preagg_near_cap6", 6, "near"),
    ("preagg_bin_cap6", 6, "bin"),
    ("preagg_mean_cap4", 4, "mean"),
    ("preagg_bin_cap4", 4, "bin"),
)


def _preaggregate(torch, base_u, base_v, depth, col, radius, cap, mode):
    """중심 픽셀·반경(±깊이 구간) 단위 사전 집계.

    반환 (base_u, base_v, depth, col, radius, 입력 점 수).
    mean/bin은 색 평균·깊이 최근접, near는 최근접 점의 색·깊이.
    """
    lin = base_v * W + base_u
    key = lin * (cap + 1) + radius
    if mode == "bin":
        depth_bin = torch.clamp((depth / 0.75).long(), 0, 127)
        key = key * 128 + depth_bin
    uniq, inverse = torch.unique(key, return_inverse=True)
    n_out = len(uniq)
    if mode == "near":
        order_depth = torch.argsort(depth, stable=True)
        order_key = torch.argsort(key[order_depth], stable=True)
        order = order_depth[order_key]
        sorted_key = key[order]
        first = torch.ones(len(order), dtype=torch.bool,
                           device=key.device)
        first[1:] = sorted_key[1:] != sorted_key[:-1]
        sel = order[first]
        return (base_u[sel], base_v[sel], depth[sel], col[sel],
                radius[sel], n_out)
    counts = torch.zeros(n_out, device=key.device)
    counts.index_add_(0, inverse,
                      torch.ones(len(key), device=key.device))
    col_sum = torch.zeros((n_out, 3), device=key.device)
    col_sum.index_add_(0, inverse, col)
    depth_min = torch.full((n_out,), float("inf"), device=key.device)
    depth_min.scatter_reduce_(0, inverse, depth, reduce="amin",
                              include_self=True)
    # 대표 중심·반경은 그룹 첫 점에서 가져온다 (같은 그룹은 동일).
    first_idx = torch.full((n_out,), len(key), dtype=torch.long,
                           device=key.device)
    first_idx.scatter_reduce_(
        0, inverse,
        torch.arange(len(key), device=key.device),
        reduce="amin", include_self=True)
    return (base_u[first_idx], base_v[first_idx], depth_min,
            col_sum / counts[:, None], radius[first_idx], n_out)


def splat_variant(points, colors, cap=6, preagg=None,
                  radius_scale=2.0, depth_tol=0.75, sigma_div=1.5,
                  device="cuda"):
    """geo_nosem.splat_gpu_offset와 같은 수식 + cap/사전 집계 변형.

    반환 (img, hole, zbuf, stats dict). stats에는 입력/집계 후
    점 수와 투영·집계/오프셋 순회 ms가 들어간다.
    """
    import torch
    stats = {}
    t0 = time.perf_counter()
    if isinstance(points, torch.Tensor):
        pts = points.to(device=device, dtype=torch.float32)
        col_all = colors.to(device=device, dtype=torch.float32)
    else:
        pts = torch.as_tensor(
            np.ascontiguousarray(points, dtype=np.float32),
            device=device)
        col_all = torch.as_tensor(np.ascontiguousarray(colors),
                                  device=device).float()
    stats["n_input"] = int(len(pts))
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
    stats["n_projected"] = int(len(depth))
    if preagg:
        base_u, base_v, depth, col, radius, n_out = _preaggregate(
            torch, base_u, base_v, depth, col, radius, cap, preagg)
        stats["n_aggregated"] = int(n_out)
    else:
        stats["n_aggregated"] = int(len(depth))
    order = torch.argsort(-radius, stable=True)
    base_u, base_v = base_u[order], base_v[order]
    depth, col, radius = depth[order], col[order], radius[order]
    znear = torch.full((H * W,), float("inf"), device=device)
    znear.scatter_reduce_(0, base_v * W + base_u, depth,
                          reduce="amin", include_self=True)
    torch.cuda.synchronize()
    stats["project_preagg_ms"] = round(
        (time.perf_counter() - t0) * 1000, 1)

    t0 = time.perf_counter()
    offs = torch.arange(-cap, cap + 1, dtype=torch.float32,
                        device=device)
    dist2 = offs[None, :] ** 2 + offs[:, None] ** 2
    rads = torch.arange(cap + 1, dtype=torch.float32, device=device)
    sigma = torch.clamp(rads / sigma_div, min=0.6)
    wtab = torch.exp(-dist2[None] / (2.0 * sigma[:, None, None] ** 2))
    prefix = {k: int((radius >= k).sum()) for k in range(1, cap + 1)}
    stats["radius_counts"] = {
        str(k): int((radius == k).sum()) for k in range(1, cap + 1)}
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
    out = (img.cpu().numpy(), hole.reshape(H, W).cpu().numpy(),
           zbuf.reshape(H, W).cpu().numpy())
    stats["offset_loop_ms"] = round(
        (time.perf_counter() - t0) * 1000, 1)
    return (*out, stats)


def render_variant(points, colors, cap, preagg, ego_gpu):
    stages = {}
    t0 = time.perf_counter()
    img, _hole, zbuf, stats = splat_variant(points, colors, cap, preagg)
    stages["splat_ms"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    img, zbuf = ego_gpu(img, zbuf)
    stages["ego_ms"] = (time.perf_counter() - t0) * 1000
    hole = ~np.isfinite(zbuf)
    t0 = time.perf_counter()
    filled = fill_holes(img, hole)
    stages["hole_ms"] = (time.perf_counter() - t0) * 1000
    return filled, float((~hole).mean()), stages, stats


def pick_winner(summaries):
    """SSIM -0.001·커버리지 -0.002 이내에서 가장 빠른 변형."""
    base = summaries["both_cap6"]
    eligible = [name for name, s in summaries.items()
                if s["ssim_mean"] >= base["ssim_mean"] - 0.001
                and s["coverage_mean"] >= base["coverage_mean"] - 0.002]
    return min(eligible,
               key=lambda n: summaries[n]["splat_ms_median"])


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
    _p, _c, _g, _u, _e = collect_variant(
        args.data_root, "town15_clear", 100, by_anchor, "geo_both")
    ego_gpu = EgoGpu()
    for _name, cap, preagg in VARIANTS:
        render_variant(_p, _c, cap, preagg, ego_gpu)

    pairs = []
    for run, idx in PAIRS:
        points, colors, gt, _used, _extra = collect_variant(
            args.data_root, run, idx, by_anchor, "geo_both")
        pairs.append({"id": f"{run}_{idx}", "points": points,
                      "colors": colors, "gt": gt,
                      "n_points": int(len(points))})
    print("pairs collected", [p["n_points"] for p in pairs],
          flush=True)
    del da3
    torch.cuda.empty_cache()

    summaries, imgs, base_imgs = {}, {}, {}
    for name, cap, preagg in VARIANTS:
        rows = []
        for rep in range(args.repeats):
            for pair in pairs:
                img, cov, stages, stats = render_variant(
                    pair["points"], pair["colors"], cap, preagg,
                    ego_gpu)
                row = {"id": pair["id"], "rep": rep,
                       "coverage": round(cov, 4),
                       **{k: round(v, 1) for k, v in stages.items()},
                       "n_projected": stats["n_projected"],
                       "n_aggregated": stats["n_aggregated"],
                       "project_preagg_ms":
                           stats["project_preagg_ms"],
                       "offset_loop_ms": stats["offset_loop_ms"]}
                if rep == 0:
                    m = image_metrics(img, pair["gt"], img)
                    row["ssim"] = round(m["ssim_gt"], 4)
                    row["radius_counts"] = stats["radius_counts"]
                    imgs[(name, pair["id"])] = img
                    if name == "both_cap6":
                        base_imgs[pair["id"]] = img
                    else:
                        diff = np.abs(
                            img.astype(int)
                            - base_imgs[pair["id"]].astype(int))
                        row["pixel_diff_mean"] = round(
                            float(diff.mean()), 3)
                        row["pixel_diff_max"] = int(diff.max())
                rows.append(row)
        first = [r for r in rows if r["rep"] == 0]

        def med(key):
            return round(float(np.median([r[key] for r in rows])), 1)

        summary = {
            "cap": cap, "preagg": preagg,
            "ssim_mean": round(float(np.mean(
                [r["ssim"] for r in first])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in first])), 4),
            "splat_ms_median": med("splat_ms"),
            "project_preagg_ms_median": med("project_preagg_ms"),
            "offset_loop_ms_median": med("offset_loop_ms"),
            "ego_ms_median": med("ego_ms"),
            "hole_ms_median": med("hole_ms"),
            "n_projected_median": int(np.median(
                [r["n_projected"] for r in rows])),
            "n_aggregated_median": int(np.median(
                [r["n_aggregated"] for r in rows])),
            "rows": first,
        }
        summary["render_ms_median"] = round(
            summary["splat_ms_median"] + summary["ego_ms_median"]
            + summary["hole_ms_median"], 1)
        if name != "both_cap6":
            summary["pixel_diff_mean"] = round(float(np.mean(
                [r["pixel_diff_mean"] for r in first])), 3)
            summary["pixel_diff_max"] = int(max(
                r["pixel_diff_max"] for r in first))
        summaries[name] = summary
        print(name, json.dumps(
            {k: v for k, v in summary.items() if k != "rows"}),
            flush=True)

    winner = pick_winner(summaries)
    win_cap, win_preagg = next(
        (cap, preagg) for name, cap, preagg in VARIANTS
        if name == winner)
    print("winner", winner, flush=True)

    # DA3 수집 병목 재측정: 새 인스턴스, 기본 경로 그대로
    # town15 맑음 키프레임 25장. 승자 변형은 스플랫만 교체.
    da3 = FusedDa3(os.path.join(args.weights_root, "DA3-BASE"), "geo",
                   eval_gt=False, process_res=336, fused_mode="gpu")
    by_anchor = {"geo": da3, "sem": da3}
    _p, _c, _g, _u, _e = collect_variant(
        args.data_root, "town15_clear", 100, by_anchor, "geo_both")
    render_variant(_p, _c, win_cap, win_preagg, ego_gpu)
    da3.reset_timers()
    cache = PointCacheGpu(da3)  # 기본: 누적 구간 밖 폐기
    video_idx = list(range(250, 300, 2))
    frames, ssims, keyframe_s = [], [], []
    prev = None
    t_all = time.perf_counter()
    for idx in video_idx:
        t0 = time.perf_counter()
        points, colors = cache.collect_gpu(
            args.data_root, "town15_clear", idx)
        img, _cov, _stages, _stats = render_variant(
            points, colors, win_cap, win_preagg, ego_gpu)
        keyframe_s.append(time.perf_counter() - t0)
        gt_dir = os.path.join(args.data_root, "town15_clear",
                              f"frame_{idx:06d}")
        gt = np.asarray(Image.open(os.path.join(gt_dir, "gt.png"))
                        .convert("RGB").resize((W, H), Image.LANCZOS))
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        ssims.append(image_metrics(img, gt, img)["ssim_gt"])
        frames.append(np.concatenate([gt, img], axis=1))
    elapsed = time.perf_counter() - t_all
    n_unique = cache.misses
    stages = stage_summary(da3, n_unique)
    da3_stages = ("decode", "unfold_batch", "preprocess", "forward",
                  "depth_post", "fused")
    da3_collect_ms = round(sum(
        stages[s]["per_unique_frame_ms"] for s in da3_stages), 1)
    video_info = {
        "variant": winner, "frames": len(frames),
        "unique_frames_collected": int(n_unique),
        "ssim_mean_ema05": round(float(np.mean(ssims)), 4),
        "elapsed_s": round(elapsed, 1),
        "keyframe_median_s": round(float(np.median(keyframe_s)), 3),
        "keyframe_mean_s": round(float(np.mean(keyframe_s)), 3),
        "da3_collect_ms_per_unique_frame": da3_collect_ms,
        "da3_stages": {s: stages[s] for s in da3_stages},
        "construction_timers_s": {k: round(v, 3)
                                  for k, v in cache.timers.items()},
        "point_cache_max_entries": int(cache.max_entries),
        "point_cache_evicted": int(cache.evicted),
    }
    print("video", json.dumps(video_info), flush=True)

    sel = ["town15_clear_260", "town10_rain_320", "town12_clear_55"]
    gt_by_id = {p["id"]: p["gt"] for p in pairs}
    cw, ch = 512, 288
    sheet = Image.new("RGB", (cw * 3, (ch + 22) * len(sel)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, arr) in enumerate((
                ("GT", gt_by_id[pid]),
                ("both_cap6", imgs[("both_cap6", pid)]),
                (winner, imgs[(winner, pid)]))):
            sheet.paste(Image.fromarray(arr).resize((cw, ch)),
                        (c * cw, r * (ch + 22) + 22))
            draw.text((c * cw + 6, r * (ch + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)

    import cv2
    h, w = frames[0].shape[:2]
    vpath = os.path.join(args.out,
                         f"town15_clear_gt_vs_{winner}.mp4")
    writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    video_info["video"] = os.path.basename(vpath)

    results = {"variants": summaries, "winner": winner,
               "video": video_info,
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"winner": winner,
                      "peak_vram_mib": results["peak_vram_mib"]}),
          flush=True)


if __name__ == "__main__":
    main()
