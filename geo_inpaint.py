#!/usr/bin/env python3
"""구멍 인페인팅 비교 (2026-12-20 일일 단계).

현재 파이프라인은 렌더 후 남은 구멍(관측 못 한 픽셀, 커버리지
약 98.4%라 전체의 약 1.6%)을 가장 가까운 관측 색으로 채운다
(fill_holes_nearest, BFS 전파). 이 실험은 같은 7쌍·같은 렌더에서
채움 방식만 바꿔 비교한다.

- nearest: 현재 방식 (가장 가까운 관측 색 복사)
- telea3 / telea7: OpenCV Telea 인페인팅 (반경 3/7픽셀,
  경계에서 안쪽으로 등고선 방향을 따라 채움)
- ns3: OpenCV Navier-Stokes 인페인팅 (반경 3픽셀, 유체 방정식
  기반이라 경계 윤곽을 이어감)
- harmonic: 라플라스 방정식 해 (구멍 안 색이 이웃 평균과 같아
  지도록 반복, 가장 매끄러운 채움)

지표: 전체 SSIM/PSNR/엣지 F1(높을수록 좋음), 구멍 픽셀만
GT와 비교한 MAE(평균 절대 오차, 낮을수록 좋음), 채움 시간.
구멍이 전체의 1~2%뿐이라 전체 지표 차이는 작을 수밖에 없어
구멍 전용 MAE를 함께 본다.

확산 복구는 2026-12-18에 기각됐고(구멍 마스크 안에서만 합성해도
SSIM 하락), 전용 인페인팅 모델은 라이선스·속도 검토가 따로
필요해 이번에는 고전 방식만 비교한다.
"""
import argparse
import json
import logging
import os
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

# 구멍 채움 기본값 (2026-12-20 Lee 결정: harmonic_fast 확정).
# harmonic_fast는 구멍 안 색이 주변과 매끄럽게 이어지도록
# 라플라스 방정식을 희소 선형방정식으로 직접 푸는 방식이다.
# 근거: 같은 7쌍 SSIM 0.5040 vs nearest 0.5023, 구멍 MAE
# 35.11 vs 45.70, 채움 시간 9.8ms vs 46.2ms.
# nearest는 fill_holes(..., method="nearest")로 비교용 유지.
DEFAULT_HOLE_FILL = "harmonic_fast"

PAIRS = [("town12_clear", 55), ("town15_clear", 10),
         ("town15_clear", 260), ("town15_clear", 495),
         ("town10_rain", 10), ("town10_rain", 320),
         ("town10_rain", 495)]


def fill_telea(img, hole, radius=3):
    import cv2
    mask = (hole.astype(np.uint8)) * 255
    # cv2.inpaint는 채널 순서를 따지지 않으므로 RGB 그대로 넣는다.
    return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)


def fill_ns(img, hole, radius=3):
    import cv2
    mask = (hole.astype(np.uint8)) * 255
    return cv2.inpaint(img, mask, radius, cv2.INPAINT_NS)


def fill_harmonic(img, hole, iterations=400):
    """라플라스 방정식 반복 해법. 구멍 픽셀을 이웃 4픽셀 평균으로
    반복 교체한다 (Jacobi). 초기값은 가장 가까운 관측 색이라
    수렴이 빠르다. 관측 픽셀은 건드리지 않는다."""
    from geo_reproject import fill_holes_nearest
    if not hole.any() or hole.all():
        return img.copy()
    out = fill_holes_nearest(img, hole).astype(np.float32)
    fixed = ~hole
    for _ in range(iterations):
        avg = 0.25 * (np.roll(out, 1, 0) + np.roll(out, -1, 0)
                      + np.roll(out, 1, 1) + np.roll(out, -1, 1))
        # 가장자리 roll은 반대편을 끌어오지만 구멍이 가장자리에
        # 닿는 경우에만 영향이 있고, 그 픽셀은 경계 조건으로 고정한다.
        new = np.where(hole[..., None], avg, out)
        if np.abs(new - out).max() < 0.01:
            out = new
            break
        out = new
    out[fixed] = img[fixed]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def fill_harmonic_fast(img, hole):
    """harmonic과 같은 라플라스 방정식을 희소 선형방정식으로 직접
    푼다. 미지수는 구멍 픽셀뿐(수천 개)이라 반복법(Jacobi, 전체
    화면을 400회 순회)보다 훨씬 빠르다. scipy가 없으면 반복법으로
    폴백한다. 화면 가장자리에서는 없는 이웃을 방정식에서 뺀다
    (반복법의 roll 랩어라운드와 가장자리에서만 다름)."""
    if not hole.any() or hole.all():
        return img.copy()
    try:
        from scipy import sparse
        from scipy.sparse.linalg import spsolve
    except ImportError:
        return fill_harmonic(img, hole)
    h, w = hole.shape
    idx = -np.ones((h, w), dtype=np.int64)
    ys, xs = np.where(hole)
    idx[ys, xs] = np.arange(len(ys))
    rows, cols, vals = [], [], []
    rhs = np.zeros((len(ys), 3), dtype=np.float64)
    diag = np.zeros(len(ys), dtype=np.float64)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        diag += inside
        # 구멍 이웃: -1 계수 / 관측 이웃: 우변으로 이동
        nidx = np.where(inside, idx[np.clip(ny, 0, h - 1),
                                     np.clip(nx, 0, w - 1)], -1)
        hole_nb = inside & (nidx >= 0)
        rows.append(np.flatnonzero(hole_nb))
        cols.append(nidx[hole_nb])
        vals.append(np.full(hole_nb.sum(), -1.0))
        obs_nb = inside & (nidx < 0)
        if obs_nb.any():
            rhs[obs_nb] += img[ny[obs_nb], nx[obs_nb]].astype(np.float64)
    rows.append(np.arange(len(ys)))
    cols.append(np.arange(len(ys)))
    vals.append(diag)
    mat = sparse.csr_matrix(
        (np.concatenate(vals),
         (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(ys), len(ys)))
    sol = spsolve(mat, rhs)
    out = img.copy()
    out[ys, xs] = np.clip(np.rint(sol), 0, 255).astype(np.uint8)
    return out


def fill_holes(img, hole, method=DEFAULT_HOLE_FILL):
    """기본 구멍 채움 진입점. method로 비교용 방식을 명시할 수 있다."""
    if method == "harmonic_fast":
        return fill_harmonic_fast(img, hole)
    if method == "nearest":
        from geo_reproject import fill_holes_nearest
        return fill_holes_nearest(img, hole)
    raise ValueError(f"unknown hole fill method: {method}")


def hole_stats(hole):
    """구멍 비율과 덩어리(연결 요소) 크기 분포."""
    stats = {"hole_frac": round(float(hole.mean()), 4),
             "hole_px": int(hole.sum())}
    try:
        import cv2
        n, _, comp_stats, _ = cv2.connectedComponentsWithStats(
            hole.astype(np.uint8), connectivity=4)
        sizes = comp_stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    except ImportError:
        sizes = np.array([])
    if len(sizes):
        stats.update({
            "components": int(len(sizes)),
            "largest_px": int(sizes.max()),
            "median_px": float(np.median(sizes)),
            "px_in_large_over_100": int(sizes[sizes > 100].sum()),
        })
    return stats


def variants():
    from geo_reproject import fill_holes_nearest
    return [
        ("nearest", fill_holes_nearest),
        ("telea3", lambda im, h: fill_telea(im, h, 3)),
        ("telea7", lambda im, h: fill_telea(im, h, 7)),
        ("ns3", lambda im, h: fill_ns(im, h, 3)),
        ("harmonic", fill_harmonic),
        ("harmonic_fast", fill_harmonic_fast),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()

    from geo_da3 import image_metrics
    from geo_ego import draw_ego_default
    from geo_nosem import Da3DepthMode, collect_variant
    from geo_splat import edge_f1, splat_soft

    da3 = Da3DepthMode(args.model, "geo", eval_gt=False)
    by_anchor = {"geo": da3, "sem": da3}
    fills = variants()

    rows, sheets = [], {}
    for run, idx in PAIRS:
        pid = f"{run}_{idx}"
        points, colors, gt, used, extra = collect_variant(
            args.data_root, run, idx, by_anchor, "geo_both")
        img, hole, zbuf = splat_soft(points, colors, 2.0)
        img, zbuf = draw_ego_default(img, zbuf)
        hole = ~np.isfinite(zbuf)
        row = {"id": pid, "coverage": round(float((~hole).mean()), 4),
               "hole": hole_stats(hole), "variants": {}}
        imgs = {"gt": gt}
        for name, fn in fills:
            t0 = time.perf_counter()
            filled = fn(img, hole)
            fill_ms = (time.perf_counter() - t0) * 1000
            m = image_metrics(filled, gt, filled)
            hole_mae = (float(np.abs(
                filled[hole].astype(np.float64)
                - gt[hole].astype(np.float64)).mean())
                if hole.any() else 0.0)
            row["variants"][name] = {
                "ssim": round(m["ssim_gt"], 4),
                "psnr": m["psnr_gt"],
                "edge_f1": round(edge_f1(filled, gt), 4),
                "hole_mae": round(hole_mae, 2),
                "fill_ms": round(fill_ms, 1),
            }
            imgs[name] = filled
        rows.append(row)
        sheets[pid] = (imgs, hole)
        print(pid, {k: (v["ssim"], v["hole_mae"])
                    for k, v in row["variants"].items()}, flush=True)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    summary = {}
    for name, _ in fills:
        vs = [r["variants"][name] for r in rows]
        summary[name] = {
            "ssim_mean": round(float(np.mean([v["ssim"] for v in vs])), 4),
            "psnr_mean": round(float(np.mean([v["psnr"] for v in vs])), 2),
            "edge_f1_mean": round(
                float(np.mean([v["edge_f1"] for v in vs])), 4),
            "hole_mae_mean": round(
                float(np.mean([v["hole_mae"] for v in vs])), 2),
            "fill_ms_median": round(
                float(np.median([v["fill_ms"] for v in vs])), 1),
        }
    summary["coverage_mean"] = round(
        float(np.mean([r["coverage"] for r in rows])), 4)
    summary["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))

    # 콘택트 시트: GT | nearest(현재) | telea3 | harmonic, 대표 3쌍.
    sel = ["town15_clear_260", "town10_rain_320", "town12_clear_55"]
    cols = ["gt", "nearest", "telea3", "harmonic"]
    W, H = 512, 288
    sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        imgs, _ = sheets[pid]
        for c, lab in enumerate(cols):
            x, y = c * W, r * (H + 22)
            sheet.paste(Image.fromarray(imgs[lab]).resize((W, H)),
                        (x, y + 22))
            draw.text((x + 6, y + 5), f"{pid} {lab}",
                      fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)

    # 구멍 확대: 가장 큰 구멍 덩어리 주변을 잘라 nearest와 비교.
    pid = max(sheets, key=lambda p: sheets[p][1].sum())
    imgs, hole = sheets[pid]
    ys, xs = np.where(hole)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    half_w, half_h = 160, 90
    x0 = min(max(cx - half_w, 0), imgs["gt"].shape[1] - 2 * half_w)
    y0 = min(max(cy - half_h, 0), imgs["gt"].shape[0] - 2 * half_h)
    zoom_cols = ["gt", "nearest", "telea3", "harmonic"]
    zoom = Image.new("RGB", (2 * half_w * len(zoom_cols), 2 * half_h + 22),
                     (15, 15, 15))
    draw = ImageDraw.Draw(zoom)
    for c, lab in enumerate(zoom_cols):
        crop = imgs[lab][y0:y0 + 2 * half_h, x0:x0 + 2 * half_w]
        zoom.paste(Image.fromarray(crop), (c * 2 * half_w, 22))
        draw.text((c * 2 * half_w + 6, 5), f"{pid} zoom {lab}",
                  fill=(255, 255, 255))
    zoom.save(os.path.join(args.out, "hole_zoom.jpg"), quality=90)


if __name__ == "__main__":
    main()
