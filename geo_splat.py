#!/usr/bin/env python3
"""스플랫 반경/슈퍼샘플링 반점 제거 실험 (2026-12-19, Lee 결정).

기하 DA3 깊이 재투영의 반점은 median 평활로 잡았으나 엣지가
흐려진다(median5 SSIM 0.466, median7 0.504, 엣지 F1 하락).
여기서는 렌더링 단계에서 스플랫 반경을 키우거나 슈퍼샘플링
(고해상도 렌더 후 축소)해 평활 없이 반점을 줄이는지 잰다.

변형 (같은 7쌍, DA3 깊이, 시간 누적 동일):
- base: 기존 반경(깊이 기반 0~2px) + 최근접 채움 / median5 / median7
- r1.5/r2/r3: 반경 배율 확대 (상한 6px), 평활 없음
- r2_median3: 반경 2배 + 약한 median3
- ss2/ss2_r1.5/ss2_r2: 2배 해상도 렌더 후 가중 축소, 평활 없음
- soft_r2/soft_r3: 가우시안 가중 누적 스플랫 (깊이 허용오차 내 점만)

지표: SSIM/PSNR (geo_da3와 동일 구현) + 엣지 F1 (canny, tol 2px,
sdxl_lora_train.edge_f1과 동일 정의, cv2 없으면 numpy 근사).
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image

from geo_da3 import Da3Depth, frame_points_da3, image_metrics, median_filter
from geo_reproject import (EGO_HALF, draw_ego, fill_holes_nearest,
                           load_meta, project_gt, transform_points)

W, H = 768, 432


def splat_param(points, colors, radius_scale=1.0, ss=1, cap=6):
    """반경 배율/슈퍼샘플링을 받는 하드 스플랫. 반환 img, hole, zbuf."""
    width, height = W * ss, H * ss
    uv, depth, valid = project_gt(points, width, height)
    uv, depth, colors = uv[valid], depth[valid], colors[valid]
    order = np.argsort(-depth)
    uv, depth, colors = uv[order], depth[order], colors[order]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    radius = np.clip(
        np.round(14.0 / np.maximum(depth, 1.0) * radius_scale * ss),
        0, cap * ss).astype(int)
    base_u = np.round(uv[:, 0]).astype(int)
    base_v = np.round(uv[:, 1]).astype(int)
    rmax = int(radius.max()) if len(radius) else 0
    for dv in range(-rmax, rmax + 1):
        for du in range(-rmax, rmax + 1):
            sel = radius >= max(abs(du), abs(dv))
            if not sel.any():
                continue
            uu, vv = base_u[sel] + du, base_v[sel] + dv
            ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            uu, vv = uu[ok], vv[ok]
            img[vv, uu] = colors[sel][ok]
            zbuf[vv, uu] = depth[sel][ok]
    return img, ~np.isfinite(zbuf), zbuf


def _splat_soft_prepare(points, colors, radius_scale, cap):
    uv, depth, valid = project_gt(points, W, H)
    uv, depth, colors = uv[valid], depth[valid], colors[valid]
    base_u = np.round(uv[:, 0]).astype(np.int32)
    base_v = np.round(uv[:, 1]).astype(np.int32)
    inb = (base_u >= 0) & (base_u < W) & (base_v >= 0) & (base_v < H)
    depth, colors = depth[inb], colors[inb]
    base_u, base_v = base_u[inb], base_v[inb]
    radius = np.clip(
        np.round(14.0 / np.maximum(depth, 1.0) * radius_scale),
        1, cap).astype(np.int32)
    return base_u, base_v, depth, colors, radius


def _splat_soft_finish(acc, wsum, zbuf):
    hole = (wsum <= 0).reshape(H, W)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    nz = ~hole
    img[nz] = np.clip(acc.reshape(H, W, 3)[nz]
                      / wsum.reshape(H, W)[nz][:, None],
                      0, 255).astype(np.uint8)
    return img, hole, zbuf.reshape(H, W)


def splat_soft_numpy(points, colors, radius_scale=2.0, cap=6,
                     depth_tol=0.75, sigma_div=1.5):
    """가우시안 가중 누적 스플랫 (numpy 기준 구현).

    1차 하드 스플랫으로 픽셀별 최근접 깊이를 구하고, 그 깊이에서
    depth_tol(m) 이내인 점만 가중 평균해 경계 번짐을 제한한다.
    반경 내림차순 정렬 + bincount 누적으로 기존 add.at 구현과
    같은 결과를 낸다(합산 순서 차이로 최대 1단계 픽셀 차이 가능).
    """
    base_u, base_v, depth, colors, radius = _splat_soft_prepare(
        points, colors, radius_scale, cap)
    znear = np.full(H * W, np.inf, dtype=np.float32)
    np.minimum.at(znear, base_v.astype(np.int64) * W + base_u, depth)
    order = np.argsort(-radius)
    base_u, base_v = base_u[order], base_v[order]
    depth, colors, radius = depth[order], colors[order], radius[order]
    cols64 = colors.astype(np.float64)
    # 반경 내림차순이라 radius>=k 인 점은 앞부분 prefix다.
    prefix = {k: int((radius >= k).sum()) for k in range(1, cap + 1)}
    acc = np.zeros((H * W, 3))
    wsum = np.zeros(H * W)
    zbuf = np.full(H * W, np.inf, dtype=np.float32)
    for dv in range(-cap, cap + 1):
        for du in range(-cap, cap + 1):
            n = prefix.get(max(abs(du), abs(dv), 1), 0)
            if n == 0:
                continue
            uu, vv = base_u[:n] + du, base_v[:n] + dv
            idx = np.flatnonzero((uu >= 0) & (uu < W)
                                 & (vv >= 0) & (vv < H))
            lin = vv[idx].astype(np.int64) * W + uu[idx]
            dep = depth[idx]
            keep = dep <= znear[lin] + depth_tol
            idx, lin, dep = idx[keep], lin[keep], dep[keep]
            if len(idx) == 0:
                continue
            sigma = np.maximum(radius[idx] / sigma_div, 0.6)
            w = np.exp(-(du * du + dv * dv) / (2.0 * sigma ** 2))
            wc = cols64[idx] * w[:, None]
            for ch in range(3):
                acc[:, ch] += np.bincount(lin, weights=wc[:, ch],
                                           minlength=H * W)
            wsum += np.bincount(lin, weights=w, minlength=H * W)
            np.minimum.at(zbuf, lin, dep)
    return _splat_soft_finish(acc, wsum, zbuf)


def splat_soft_torch(points, colors, radius_scale=2.0, cap=6,
                     depth_tol=0.75, sigma_div=1.5, device="cuda"):
    """torch 누적 스플랫. 기여(점x오프셋)를 한 번에 펼쳐
    index_add_/scatter amin으로 누적한다. float32 누적이라
    numpy 기준 구현과 최대 1단계 픽셀 차이가 날 수 있다."""
    import torch
    base_u, base_v, depth, colors, radius = _splat_soft_prepare(
        points, colors, radius_scale, cap)
    if len(depth) == 0:
        return _splat_soft_finish(np.zeros((H * W, 3)), np.zeros(H * W),
                                  np.full(H * W, np.inf, np.float32))
    bu = torch.tensor(base_u, device=device)
    bv = torch.tensor(base_v, device=device)
    dep = torch.tensor(depth, device=device)  # float64: 허용오차 경계 판정 유지
    rad = torch.tensor(radius, device=device)
    col = torch.tensor(colors.astype(np.float32), device=device)
    znear = torch.full((H * W,), float("inf"), dtype=torch.float64,
                       device=device)
    znear.scatter_reduce_(0, bv.long() * W + bu.long(), dep,
                          reduce="amin", include_self=True)
    acc = torch.zeros((H * W, 4), device=device)
    zbuf = torch.full((H * W,), float("inf"), dtype=torch.float64,
                      device=device)
    # 기여 배열 메모리 상한을 위해 점 단위로 청크 처리한다.
    for s in range(0, len(dep), 200_000):
        e = min(s + 200_000, len(dep))
        side = 2 * rad[s:e] + 1
        cnt = side * side
        pid = torch.repeat_interleave(
            torch.arange(s, e, device=device), cnt)
        starts = torch.zeros(e - s, dtype=torch.long, device=device)
        starts[1:] = torch.cumsum(cnt, 0)[:-1]
        local = (torch.arange(int(cnt.sum()), device=device)
                 - starts[pid - s])
        sd = side[pid - s]
        du = (local % sd) - rad[pid]
        dv = (local // sd) - rad[pid]
        uu, vv = bu[pid] + du, bv[pid] + dv
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        pid, uu, vv, du, dv = pid[ok], uu[ok], vv[ok], du[ok], dv[ok]
        lin = vv.long() * W + uu.long()
        cdep = dep[pid]
        keep = cdep <= znear[lin] + depth_tol
        pid, lin, cdep, du, dv = (pid[keep], lin[keep], cdep[keep],
                                  du[keep], dv[keep])
        sigma = torch.clamp(rad[pid].float() / sigma_div, min=0.6)
        w = torch.exp(-(du.float() ** 2 + dv.float() ** 2)
                      / (2.0 * sigma ** 2))
        vals = torch.cat([col[pid] * w[:, None], w[:, None]], dim=1)
        acc.index_add_(0, lin, vals)
        zbuf.scatter_reduce_(0, lin, cdep, reduce="amin",
                             include_self=True)
    acc = acc.cpu().numpy().astype(np.float64)
    return _splat_soft_finish(acc[:, :3], acc[:, 3],
                              zbuf.cpu().numpy().astype(np.float32))


def splat_soft(points, colors, radius_scale=2.0, cap=6, depth_tol=0.75,
               sigma_div=1.5):
    """가우시안 가중 누적 스플랫 (기본 진입점).

    SPLAT_BACKEND 환경변수: auto(기본, torch CUDA -> torch CPU ->
    numpy) / torch-cuda / torch-cpu / numpy.
    """
    backend = os.environ.get("SPLAT_BACKEND", "auto")
    if backend != "numpy":
        try:
            import torch
            if backend == "torch-cpu" or not torch.cuda.is_available():
                device = "cpu"
            else:
                device = "cuda"
            return splat_soft_torch(points, colors, radius_scale, cap,
                                    depth_tol, sigma_div, device)
        except ImportError:
            if backend != "auto":
                raise
    return splat_soft_numpy(points, colors, radius_scale, cap,
                            depth_tol, sigma_div)


def downsample(img, hole, ss):
    """ss배 렌더를 관측 가중 평균으로 축소한다."""
    h, w = img.shape[:2]
    valid = (~hole).astype(np.float64)
    a = img.astype(np.float64) * valid[..., None]
    a = a.reshape(h // ss, ss, w // ss, ss, 3).sum(axis=(1, 3))
    v = valid.reshape(h // ss, ss, w // ss, ss).sum(axis=(1, 3))
    out = np.zeros((h // ss, w // ss, 3), dtype=np.uint8)
    nz = v > 0
    out[nz] = np.clip(a[nz] / v[nz][:, None], 0, 255).astype(np.uint8)
    return out, ~nz


def edge_f1(gen, gt, tol=2):
    try:
        import cv2

        def edges(img):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            return cv2.Canny(gray, 100, 200) > 0

        def dilate(m):
            k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
            return cv2.dilate(m.astype(np.uint8), k) > 0
    except ImportError:
        def edges(img):
            g = img.mean(axis=-1)
            gx = np.abs(np.gradient(g, axis=1))
            gy = np.abs(np.gradient(g, axis=0))
            return (gx + gy) > 60

        def dilate(m):
            out = m.copy()
            for _ in range(tol):
                o = out.copy()
                o[1:, :] |= out[:-1, :]
                o[:-1, :] |= out[1:, :]
                o[:, 1:] |= out[:, :-1]
                o[:, :-1] |= out[:, 1:]
                out = o
            return out
    eg, et = edges(gen), edges(gt)
    if eg.sum() == 0 or et.sum() == 0:
        return 0.0
    prec = float((eg & dilate(et)).sum() / eg.sum())
    rec = float((et & dilate(eg)).sum() / et.sum())
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def render_variants(points, colors):
    """점구름 1개 -> 변형별 최종 이미지 (ego 그림 + 구멍 채움 포함)."""
    out = {}

    def finish(img, hole, zbuf, ss=1):
        img, zbuf = draw_ego(img, zbuf)
        hole = ~np.isfinite(zbuf)
        if ss > 1:
            img, hole = downsample(img, hole, ss)
            # ego 경계 축소 후 구멍은 최근접 채움으로 마감
        return fill_holes_nearest(img, hole), float((~hole).mean())

    img, hole, zbuf = splat_param(points, colors, 1.0, 1, cap=2)
    base, cov = finish(img, hole, zbuf)
    out["base_filled"] = (base, cov)
    out["base_median5"] = (median_filter(base, 5), cov)
    out["base_median7"] = (median_filter(base, 7), cov)
    for name, scale in (("r1.5", 1.5), ("r2", 2.0), ("r3", 3.0)):
        img, hole, zbuf = splat_param(points, colors, scale, 1)
        out[name] = finish(img, hole, zbuf)
    out["r2_median3"] = (median_filter(out["r2"][0], 3), out["r2"][1])
    for name, scale in (("ss2", 1.0), ("ss2_r1.5", 1.5), ("ss2_r2", 2.0)):
        img, hole, zbuf = splat_param(points, colors, scale, 2)
        out[name] = finish(img, hole, zbuf, ss=2)
    for name, scale in (("soft_r2", 2.0), ("soft_r3", 3.0),
                        ("soft_r4", 4.0)):
        img, hole, zbuf = splat_soft(points, colors, scale)
        out[name] = finish(img, hole, zbuf)
    img, hole, zbuf = splat_soft(points, colors, 2.0, depth_tol=0.3)
    out["soft_r2_tol03"] = finish(img, hole, zbuf)
    img, hole, zbuf = splat_soft(points, colors, 2.0, sigma_div=1.0)
    out["soft_r2_sig1"] = finish(img, hole, zbuf)
    out["soft_r2_median3"] = (median_filter(out["soft_r2"][0], 3),
                              out["soft_r2"][1])
    out["soft_r3_median3"] = (median_filter(out["soft_r3"][0], 3),
                              out["soft_r3"][1])
    return out


def collect_points(data_root, run, index, da3,
                   temporal_offsets=(0, -5, -10, -15, -20)):
    run_dir = os.path.join(data_root, run)
    cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
    cur_meta = load_meta(cur_dir)
    pts_list, col_list, used = [], [], []
    for off in temporal_offsets:
        idx = index + off
        if idx < 0:
            continue
        frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
        if not os.path.isdir(frame_dir):
            continue
        pts, cols, _stats = frame_points_da3(
            da3, frame_dir, static_only=(off != 0))
        if off != 0:
            pts = transform_points(pts, load_meta(frame_dir), cur_meta)
            keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                     & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
            pts, cols = pts[keep], cols[keep]
        pts_list.append(pts)
        col_list.append(cols)
        used.append(idx)
    gt_img = np.asarray(Image.open(os.path.join(cur_dir, "gt.png"))
                        .convert("RGB").resize((W, H), Image.LANCZOS))
    return (np.concatenate(pts_list), np.concatenate(col_list),
            gt_img, used)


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
    da3 = Da3Depth(args.model)
    print("DA3 loaded", round(time.time() - t_start, 1), "s", flush=True)

    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]

    rows = []
    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        t0 = time.time()
        points, colors, gt_img, used = collect_points(
            args.data_root, run, index, da3)
        variants = render_variants(points, colors)
        Image.fromarray(gt_img).save(os.path.join(args.out, f"{pid}_target.png"))
        row = {"id": pid, "run": run, "index": index,
               "points": int(len(points)), "frames_used": used,
               "variants": {}}
        for name, (img, cov) in variants.items():
            Image.fromarray(img).save(
                os.path.join(args.out, f"{pid}_{name}.png"))
            m = image_metrics(img, gt_img, img)
            m["edge_f1"] = round(edge_f1(img, gt_img), 4)
            m["coverage"] = round(cov, 4)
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
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
