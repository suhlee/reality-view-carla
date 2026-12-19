#!/usr/bin/env python3
"""ego 렌더 품질 비교 평가 (2026-12-19, Lee 결정).

같은 7쌍, 무시맨틱 geo_both 점구름 + soft r2 스플랫 배경 위에
ego만 바꿔 그린다: box(기존 2박스) / mesh(절차적 메시+그림자) /
mesh_noshadow(그림자 기여 분리). 배경·점구름이 동일하므로
지표 차이는 ego 렌더만의 효과다.

지표: 전체 SSIM/PSNR/엣지F1 + ego 크롭(실루엣 bbox+여유) SSIM/PSNR.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from geo_da3 import image_metrics
from geo_ego import draw_ego_v2, ego_mask
from geo_nosem import Da3DepthMode, collect_variant
from geo_reproject import draw_ego, fill_holes_nearest
from geo_splat import edge_f1, splat_soft

W, H = 768, 432


def ego_crop_box(pad=36):
    mask = ego_mask(W, H)
    ys, xs = np.where(mask)
    return (int(max(0, xs.min() - pad)), int(max(0, ys.min() - pad)),
            int(min(W, xs.max() + pad + 1)),
            int(min(H, ys.max() + pad + 1)))


def render_variants(points, colors):
    img, hole, zbuf = splat_soft(points, colors, 2.0)
    out = {}
    for name, fn in (
            ("box", lambda im, zb: draw_ego(im, zb)),
            ("mesh", lambda im, zb: draw_ego_v2(im, zb, shadow=True)),
            ("mesh_noshadow",
             lambda im, zb: draw_ego_v2(im, zb, shadow=False))):
        im2, zb2 = fn(img.copy(), zbuf.copy())
        hole2 = ~np.isfinite(zb2)
        out[name] = fill_holes_nearest(im2, hole2)
    return out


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
    crop = ego_crop_box()
    print("ego crop", crop, flush=True)

    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]

    rows = []
    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        t0 = time.time()
        points, colors, gt_img, used, extra = collect_variant(
            args.data_root, run, index, {"geo": da3}, "geo_both")
        Image.fromarray(gt_img).save(
            os.path.join(args.out, f"{pid}_target.png"))
        entry = {"id": pid, "run": run, "index": index,
                 "points": int(len(points)), "frames_used": used,
                 "variants": {}}
        for name, img in render_variants(points, colors).items():
            Image.fromarray(img).save(
                os.path.join(args.out, f"{pid}_{name}.png"))
            m = image_metrics(img, gt_img, img)
            m["edge_f1"] = round(edge_f1(img, gt_img), 4)
            x0, y0, x1, y1 = crop
            cm = image_metrics(img[y0:y1, x0:x1], gt_img[y0:y1, x0:x1],
                               img[y0:y1, x0:x1])
            m["crop_ssim"] = cm["ssim_gt"]
            m["crop_psnr"] = cm["psnr_gt"]
            entry["variants"][name] = m
        entry["elapsed_s"] = round(time.time() - t0, 1)
        rows.append(entry)
        print(pid, {k: (v["ssim_gt"], v["crop_ssim"])
                    for k, v in entry["variants"].items()}, flush=True)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    summary = {"elapsed_s": round(time.time() - t_start, 1),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2),
               "da3_views": len(da3.infer_ms), "ego_crop": crop}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
