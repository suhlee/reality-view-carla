#!/usr/bin/env python3
"""soft splat 속도 최적화 검증 (2026-12-19, Lee 결정).

프로파일링(같은 7쌍, 쌍당 단일 렌더 기준):
- DA3 수집 5프레임 12.5~19.4초 (추론 자체는 3~4초, 나머지는
  임시 PNG 왕복·전개 기하 재계산·합성 add.at)
- splat_soft 4.4~6.6초 (기여 약 1,400만~2,200만 개를
  오프셋 169회 add.at/minimum.at)
- ego 추출 메시 래스터 1.77초 (고정 장면인데 매번 재계산)
- 구멍 채움 2.73초 (전체 33만 픽셀 BFS, 구멍은 약 1%)
자세 오차 실험의 쌍당 약 2분은 변형 10개 렌더 합계다.

최적화:
- splat_soft: 기여를 한 번에 펼쳐 torch index_add_/scatter amin
  누적 (CUDA 없으면 torch CPU, torch 없으면 numpy bincount)
- ego: 래스터 결과 캐시 (ego·GT 카메라 고정)
- 구멍 채움: BFS 프론티어만 순회 (결과 정확히 동일)
- DA3: 배열 직접 입력 (임시 PNG 왕복 제거)
- 전개/지면 기하 캐시, 깊이 합성 bincount

검증: 같은 7쌍 base 렌더 SSIM이 자세 오차 실험 기준선
0.5008과 같은지, torch/numpy 스플랫 픽셀 차이가 최대 1단계인지,
단계별 시간이 얼마나 줄었는지 잰다.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from geo_da3 import image_metrics
from geo_ego import draw_ego_default, ego_renderer_status
from geo_nosem import Da3DepthMode
from geo_pose import build_points, collect_pair_frames
from geo_reproject import fill_holes_nearest
from geo_splat import edge_f1, splat_soft, splat_soft_numpy


def render_timed(points, colors, splat_fn):
    t0 = time.time()
    img, _hole, zbuf = splat_fn(points, colors, 2.0)
    t_splat = time.time() - t0
    t0 = time.time()
    img, zbuf = draw_ego_default(img, zbuf)
    t_ego = time.time() - t0
    hole = ~np.isfinite(zbuf)
    t0 = time.time()
    filled = fill_holes_nearest(img, hole)
    t_fill = time.time() - t0
    return filled, float((~hole).mean()), {
        "splat_s": round(t_splat, 3), "ego_s": round(t_ego, 3),
        "fill_s": round(t_fill, 3)}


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

    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]

    rows = []
    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        t0 = time.time()
        frames, cur_meta, gt_img = collect_pair_frames(
            da3, args.data_root, run, index)
        t_collect = time.time() - t0
        t0 = time.time()
        points, colors, kept = build_points(frames, cur_meta, 0.0, 0.0)
        t_build = time.time() - t0
        img, cov, times = render_timed(points, colors, splat_soft)
        # numpy 기준 구현과 픽셀 차이 (정확성 대조)
        img_n, _cov_n, times_n = render_timed(
            points, colors, splat_soft_numpy)
        diff = np.abs(img.astype(int) - img_n.astype(int))
        m = image_metrics(img, gt_img, img)
        m["edge_f1"] = round(edge_f1(img, gt_img), 4)
        m["coverage"] = round(cov, 4)
        row = {"id": pid, "run": run, "index": index,
               "points": int(len(points)),
               "collect_s": round(t_collect, 2),
               "build_s": round(t_build, 2),
               **times, "numpy_splat_s": times_n["splat_s"],
               "pix_diff_max": int(diff.max()),
               "pix_diff_count": int((diff.max(axis=2) > 0).sum()),
               **m}
        rows.append(row)
        Image.fromarray(img).save(os.path.join(args.out, f"{pid}.png"))
        Image.fromarray(gt_img).save(
            os.path.join(args.out, f"{pid}_target.png"))
        print(pid, "ssim", m["ssim_gt"], "collect", row["collect_s"],
              "splat", times["splat_s"], "ego", times["ego_s"],
              "fill", times["fill_s"], flush=True)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    def mean(key):
        return round(float(np.mean([r[key] for r in rows])), 3)

    summary = {
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated()
                               / 1024 ** 2),
        "da3_views": len(da3.infer_ms),
        "ego_renderer": ego_renderer_status(),
        "mean_ssim": round(float(np.mean(
            [r["ssim_gt"] for r in rows])), 4),
        "mean_collect_s": mean("collect_s"),
        "mean_build_s": mean("build_s"),
        "mean_splat_s": mean("splat_s"),
        "mean_numpy_splat_s": mean("numpy_splat_s"),
        "mean_ego_s": mean("ego_s"),
        "mean_fill_s": mean("fill_s"),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
