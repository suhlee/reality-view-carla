#!/usr/bin/env python3
"""오프셋 순회 커널 합치기·동기화 제거 (2026-12-20).

현재 기본 preagg_mean_cap4 스플랫은 오프셋 9x9=81회를 파이썬
루프로 순회하며, 회차마다 nonzero 결과 길이(len)를 CPU에서
확인한다. 길이 확인은 GPU 작업이 끝날 때까지 CPU가 기다리는
동기화라, 점 수를 줄여도(사전 집계) 순회 시간이 줄지 않았다.

같은 7쌍(short 0.4초 누적, harmonic_fast 구멍 채움)에서
오프셋 구간만 바꾼 변형 4종을 비교한다. 투영·사전 집계·
ego 합성·구멍 채움은 현행과 같다.

- base_loop: 현행 splat_variant(cap4, mean). 오프셋마다
  len(idx) 확인 동기화가 최대 2회씩 있다.
- nosync_loop: 같은 루프에서 길이 확인을 없앤다. 반경별
  개수는 bincount 한 번으로 받아 오프셋별 접두 구간을 미리
  정하고, 범위 밖·깊이 탈락 점은 가중치 0으로 눌러
  index_add에 그대로 넣는다. 루프 안 동기화 0회.
- expand_group: 반경 그룹(1~4)별로 점x오프셋을 한 번에
  펼쳐 index_add 한 번으로 누적한다. 루프는 그룹 4회뿐이다.
- triton_fused: Triton 커널 하나로 점마다 오프셋 81회를
  커널 안에서 순회하며 원자적 덧셈(atomic add)으로 누적한다.
  커널 실행 1회, 동기화 0회.

주의: 투영·사전 집계 구간에는 boolean 인덱싱·unique의 암묵
동기화가 남아 있다. 이번 실험은 오프셋 순회 구간만 다룬다.
영상은 승자 변형으로 GT|결과 2분할 ema05다.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_da3 import image_metrics
from geo_fused_gpu import PAIRS, FusedDa3
from geo_inpaint import fill_holes
from geo_nosem import EgoGpu, PointCacheGpu, collect_variant, \
    preaggregate_points as _preaggregate
from geo_reproject import GT_FOV, GT_PITCH, GT_POS, GT_YAW
from geo_splat import H, W
from geo_splat_opt import splat_variant

CAP = 4
VARIANTS = ("base_loop", "nosync_loop", "expand_group",
            "triton_fused")


def prepare(points, colors, cap=CAP, preagg="mean",
            radius_scale=2.0, device="cuda"):
    """투영+사전 집계+znear. splat_variant 앞부분과 같은 수식."""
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
    n_projected = int(len(depth))
    if preagg:
        base_u, base_v, depth, col, radius, _n = _preaggregate(
            torch, base_u, base_v, depth, col, radius, cap, preagg)
    order = torch.argsort(-radius, stable=True)
    base_u, base_v = base_u[order], base_v[order]
    depth, col, radius = depth[order], col[order], radius[order]
    znear = torch.full((H * W,), float("inf"), device=device)
    znear.scatter_reduce_(0, base_v * W + base_u, depth,
                          reduce="amin", include_self=True)
    return {"base_u": base_u, "base_v": base_v, "depth": depth,
            "col": col, "radius": radius, "znear": znear,
            "n_projected": n_projected,
            "n_aggregated": int(len(depth))}


def _wtab(cap, sigma_div, device):
    import torch
    offs = torch.arange(-cap, cap + 1, dtype=torch.float32,
                        device=device)
    dist2 = offs[None, :] ** 2 + offs[:, None] ** 2
    rads = torch.arange(cap + 1, dtype=torch.float32, device=device)
    sigma = torch.clamp(rads / sigma_div, min=0.6)
    return torch.exp(-dist2[None] / (2.0 * sigma[:, None, None] ** 2))


def _finalize(acc, zbuf):
    import torch
    wsum = acc[:, 3]
    hole = wsum <= 0
    img = torch.zeros((H * W, 3), device=acc.device)
    img[~hole] = acc[~hole, :3] / wsum[~hole, None]
    img = img.reshape(H, W, 3).clamp(0, 255).to(torch.uint8)
    return (img.cpu().numpy(), hole.reshape(H, W).cpu().numpy(),
            zbuf.reshape(H, W).cpu().numpy())


def kernel_nosync_loop(prep, cap=CAP, depth_tol=0.75, sigma_div=1.5):
    """오프셋 루프에서 길이 확인 동기화를 없앤 변형."""
    import torch
    device = prep["depth"].device
    base_u, base_v = prep["base_u"], prep["base_v"]
    depth, col, radius = prep["depth"], prep["col"], prep["radius"]
    znear = prep["znear"]
    wtab = _wtab(cap, sigma_div, device)
    # 반경별 개수는 한 번만 받아온다 (동기화 1회).
    counts = torch.bincount(radius, minlength=cap + 1).tolist()
    prefix = {k: int(sum(counts[k:])) for k in range(1, cap + 1)}
    acc = torch.zeros((H * W, 4), device=device)
    zbuf = torch.full((H * W,), float("inf"), device=device)
    inf = float("inf")
    for dv in range(-cap, cap + 1):
        for du in range(-cap, cap + 1):
            n = prefix[max(abs(du), abs(dv), 1)]
            if n == 0:
                continue
            uu, vv = base_u[:n] + du, base_v[:n] + dv
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            lin = vv.clamp(0, H - 1) * W + uu.clamp(0, W - 1)
            dep = depth[:n]
            keep = ok & (dep <= znear[lin] + depth_tol)
            w = wtab[radius[:n], dv + cap, du + cap] * keep
            vals = torch.cat([col[:n] * w[:, None], w[:, None]],
                             dim=1)
            acc.index_add_(0, lin, vals)
            zbuf.scatter_reduce_(
                0, lin, torch.where(keep, dep,
                                    torch.full_like(dep, inf)),
                reduce="amin", include_self=True)
    return _finalize(acc, zbuf)


def kernel_expand_group(prep, cap=CAP, depth_tol=0.75, sigma_div=1.5):
    """반경 그룹별로 점x오프셋을 펼쳐 한 번에 누적하는 변형."""
    import torch
    device = prep["depth"].device
    base_u, base_v = prep["base_u"], prep["base_v"]
    depth, col, radius = prep["depth"], prep["col"], prep["radius"]
    znear = prep["znear"]
    wtab = _wtab(cap, sigma_div, device)
    counts = torch.bincount(radius, minlength=cap + 1).tolist()
    acc = torch.zeros((H * W, 4), device=device)
    zbuf = torch.full((H * W,), float("inf"), device=device)
    inf = float("inf")
    start = 0  # radius 내림차순 정렬이라 그룹이 연속 구간이다
    for rad in range(cap, 0, -1):
        n = int(counts[rad])
        if n == 0:
            continue
        s, e = start, start + n
        start = e
        offs = torch.arange(-rad, rad + 1, device=device)
        dv_g, du_g = torch.meshgrid(offs, offs, indexing="ij")
        du_f, dv_f = du_g.reshape(-1), dv_g.reshape(-1)
        k = len(du_f)
        uu = (base_u[s:e, None] + du_f[None, :]).reshape(-1)
        vv = (base_v[s:e, None] + dv_f[None, :]).reshape(-1)
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        lin = vv.clamp(0, H - 1) * W + uu.clamp(0, W - 1)
        dep = depth[s:e, None].expand(n, k).reshape(-1)
        keep = ok & (dep <= znear[lin] + depth_tol)
        w_off = wtab[rad, dv_f + cap, du_f + cap]
        w = (w_off[None, :].expand(n, k).reshape(-1) * keep)
        vals = torch.empty((n, k, 4), device=device)
        vals[:, :, :3] = col[s:e, None, :] * w.reshape(n, k, 1)
        vals[:, :, 3] = w.reshape(n, k)
        acc.index_add_(0, lin, vals.reshape(-1, 4))
        zbuf.scatter_reduce_(
            0, lin, torch.where(keep, dep, torch.full_like(dep, inf)),
            reduce="amin", include_self=True)
    return _finalize(acc, zbuf)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _splat_fused_kernel(
            bu_ptr, bv_ptr, dep_ptr, cr_ptr, cg_ptr, cb_ptr,
            rad_ptr, znear_ptr, acc_ptr, zbuf_ptr, n,
            depth_tol, CAP: tl.constexpr, W_: tl.constexpr,
            H_: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        bu = tl.load(bu_ptr + offs, mask=mask)
        bv = tl.load(bv_ptr + offs, mask=mask)
        dep = tl.load(dep_ptr + offs, mask=mask, other=1e9)
        rad = tl.load(rad_ptr + offs, mask=mask)
        cr = tl.load(cr_ptr + offs, mask=mask)
        cg = tl.load(cg_ptr + offs, mask=mask)
        cb = tl.load(cb_ptr + offs, mask=mask)
        sigma = tl.maximum(rad.to(tl.float32) / 1.5, 0.6)
        inv = 1.0 / (2.0 * sigma * sigma)
        dep_bits = dep.to(tl.int32, bitcast=True)
        for dv in tl.static_range(-CAP, CAP + 1):
            for du in tl.static_range(-CAP, CAP + 1):
                rr = du if du >= 0 else -du
                rv = dv if dv >= 0 else -dv
                rr = rr if rr >= rv else rv
                rr = rr if rr >= 1 else 1
                uu = bu + du
                vv = bv + dv
                bounds = mask & (rad >= rr) & (uu >= 0) & (uu < W_) \
                    & (vv >= 0) & (vv < H_)
                lin = vv * W_ + uu
                lin_c = tl.maximum(tl.minimum(lin, W_ * H_ - 1), 0)
                zn = tl.load(znear_ptr + lin_c, mask=bounds,
                             other=float("inf"))
                keep = bounds & (dep <= zn + depth_tol)
                w = tl.exp(-(du * du + dv * dv) * inv)
                tl.atomic_add(acc_ptr + lin_c * 4 + 0, cr * w,
                              mask=keep)
                tl.atomic_add(acc_ptr + lin_c * 4 + 1, cg * w,
                              mask=keep)
                tl.atomic_add(acc_ptr + lin_c * 4 + 2, cb * w,
                              mask=keep)
                tl.atomic_add(acc_ptr + lin_c * 4 + 3, w, mask=keep)
                # 깊이는 양수라 float 비트 패턴 순서가 값 순서와
                # 같아 int32 atomic_min으로 최소 깊이를 구한다.
                tl.atomic_min(zbuf_ptr + lin_c, dep_bits, mask=keep)
except ImportError:  # 로컬 등 Triton 없는 환경
    triton = None


def kernel_triton_fused(prep, cap=CAP, depth_tol=0.75, block=128):
    """Triton 커널 하나로 오프셋 순회를 합친 변형."""
    import torch
    if triton is None:
        raise RuntimeError("triton 없음")
    device = prep["depth"].device
    col = prep["col"]
    acc = torch.zeros((H * W, 4), device=device)
    # inf의 float 비트 패턴으로 초기화한 int32 z버퍼
    zbuf_i = torch.full((H * W,), 0x7F800000, dtype=torch.int32,
                        device=device)
    n = prep["n_aggregated"]
    grid = ((n + block - 1) // block,)
    _splat_fused_kernel[grid](
        prep["base_u"].to(torch.int32).contiguous(),
        prep["base_v"].to(torch.int32).contiguous(),
        prep["depth"].contiguous(),
        col[:, 0].contiguous(), col[:, 1].contiguous(),
        col[:, 2].contiguous(),
        prep["radius"].to(torch.int32).contiguous(),
        prep["znear"].contiguous(), acc, zbuf_i, n,
        float(depth_tol), CAP=cap, W_=W, H_=H, BLOCK=block)
    return _finalize(acc, zbuf_i.view(torch.float32))


KERNELS = {"nosync_loop": kernel_nosync_loop,
           "expand_group": kernel_expand_group,
           "triton_fused": kernel_triton_fused}


def splat_kernel_variant(points, colors, name, cap=CAP):
    """변형별 스플랫. 반환 (img, hole, zbuf, stats)."""
    import torch
    if name == "base_loop":
        img, hole, zbuf, stats = splat_variant(points, colors, cap,
                                               "mean")
        return img, hole, zbuf, {
            "n_projected": stats["n_projected"],
            "n_aggregated": stats["n_aggregated"],
            "prepare_ms": stats["project_preagg_ms"],
            "kernel_ms": stats["offset_loop_ms"]}
    t0 = time.perf_counter()
    prep = prepare(points, colors, cap=cap)
    torch.cuda.synchronize()
    prepare_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    img, hole, zbuf = KERNELS[name](prep, cap=cap)
    kernel_ms = (time.perf_counter() - t0) * 1000
    return img, hole, zbuf, {
        "n_projected": prep["n_projected"],
        "n_aggregated": prep["n_aggregated"],
        "prepare_ms": round(prepare_ms, 1),
        "kernel_ms": round(kernel_ms, 1)}


def render_kernel_variant(points, colors, name, ego_gpu):
    stages = {}
    t0 = time.perf_counter()
    img, _hole, zbuf, stats = splat_kernel_variant(points, colors,
                                                   name)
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
    """base_loop 대비 SSIM -0.001·커버리지 -0.002 이내에서
    스플랫이 가장 빠른 변형."""
    base = summaries["base_loop"]
    eligible = [name for name, s in summaries.items()
                if s["ssim_mean"] >= base["ssim_mean"] - 0.001
                and s["coverage_mean"] >= base["coverage_mean"] - 0.002]
    return min(eligible, key=lambda n: summaries[n]["splat_ms_median"])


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
    for name in VARIANTS:  # 워밍업(Triton 컴파일 포함)
        render_kernel_variant(_p, _c, name, ego_gpu)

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
    for name in VARIANTS:
        rows = []
        for rep in range(args.repeats):
            for pair in pairs:
                img, cov, stages, stats = render_kernel_variant(
                    pair["points"], pair["colors"], name, ego_gpu)
                row = {"id": pair["id"], "rep": rep,
                       "coverage": round(cov, 4),
                       **{k: round(v, 1) for k, v in stages.items()},
                       "n_projected": stats["n_projected"],
                       "n_aggregated": stats["n_aggregated"],
                       "prepare_ms": stats["prepare_ms"],
                       "kernel_ms": stats["kernel_ms"]}
                if rep == 0:
                    m = image_metrics(img, pair["gt"], img)
                    row["ssim"] = round(m["ssim_gt"], 4)
                    imgs[(name, pair["id"])] = img
                    if name == "base_loop":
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
            "ssim_mean": round(float(np.mean(
                [r["ssim"] for r in first])), 4),
            "coverage_mean": round(float(np.mean(
                [r["coverage"] for r in first])), 4),
            "splat_ms_median": med("splat_ms"),
            "prepare_ms_median": med("prepare_ms"),
            "kernel_ms_median": med("kernel_ms"),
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
        if name != "base_loop":
            summary["pixel_diff_mean"] = round(float(np.mean(
                [r["pixel_diff_mean"] for r in first])), 3)
            summary["pixel_diff_max"] = int(max(
                r["pixel_diff_max"] for r in first))
        summaries[name] = summary
        print(name, json.dumps(
            {k: v for k, v in summary.items() if k != "rows"}),
            flush=True)

    winner = pick_winner(summaries)
    print("winner", winner, flush=True)

    # 승자 변형 영상: town15 맑음 키프레임 25장, 기본 경로
    # (PointCacheGpu 구성 + both 렌더, 스플랫만 승자 변형).
    da3 = FusedDa3(os.path.join(args.weights_root, "DA3-BASE"), "geo",
                   eval_gt=False, process_res=336, fused_mode="gpu")
    by_anchor = {"geo": da3, "sem": da3}
    _p, _c, _g, _u, _e = collect_variant(
        args.data_root, "town15_clear", 100, by_anchor, "geo_both")
    render_kernel_variant(_p, _c, winner, ego_gpu)
    cache = PointCacheGpu(da3)
    video_idx = list(range(250, 300, 2))
    frames, ssims, keyframe_s = [], [], []
    prev = None
    t_all = time.perf_counter()
    for idx in video_idx:
        t0 = time.perf_counter()
        points, colors = cache.collect_gpu(
            args.data_root, "town15_clear", idx)
        img, _cov, _stages, _stats = render_kernel_variant(
            points, colors, winner, ego_gpu)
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
    video_info = {
        "variant": winner, "frames": len(frames),
        "unique_frames_collected": int(cache.misses),
        "ssim_mean_ema05": round(float(np.mean(ssims)), 4),
        "elapsed_s": round(elapsed, 1),
        "keyframe_median_s": round(float(np.median(keyframe_s)), 3),
        "keyframe_mean_s": round(float(np.mean(keyframe_s)), 3),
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
                ("base_loop", imgs[("base_loop", pid)]),
                (winner, imgs[(winner, pid)]))):
            sheet.paste(Image.fromarray(arr).resize((cw, ch)),
                        (c * cw, r * (ch + 22) + 22))
            draw.text((c * cw + 6, r * (ch + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)

    import cv2
    h, w = frames[0].shape[:2]
    vpath = os.path.join(args.out, f"town15_clear_gt_vs_{winner}.mp4")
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
