#!/usr/bin/env python3
"""자차 분리 합성 재측정 (2026-12-22 Lee 지시).

베이스(DA3 점구름), 2번 보완 최고(DA3+3DGS 0.5891),
4번 최고(VGGT 점구름 0.5848)를 자차 분리 조건으로 다시 잰다:
자차 영역 점 제거, 평활은 주변만, 자차는 평활 이후 불투명 합성.
"""
import argparse, json, os, statistics, subprocess, sys, time
sys.path.append(os.path.expanduser(
    "~/carla-work/vggt-fisheye3r-exp/venv/lib/python3.12/site-packages"))
import numpy as np
from PIL import Image
from geo_3dgs_render import render_3dgs
from geo_ego_separated import (composite_ego_opaque,
                               composite_sequence_opaque,
                               coverage_with_ego, fill_surround_holes,
                               filter_ego_points)
from geo_flicker import ema_sequence, label_frame
from geo_night_gap import sequence_metrics
from geo_nosem import render, warmup_splat_kernel
from geo_sdxl_combo import make_depth_src
from geo_slerp import display_sequence
from geo_splat import edge_f1
from geo_video import _load_gt, _load_meta, is_keyframe
from geo_vggt_3dgs import evaluate as eval_gs
from geo_vggt_3dgs import render_keys as render_gs_keys
from geo_vggt_native import INDICES, RUN, Cache, VggtNative, collect

OLD = {"base_da3_pointcloud": 0.5745, "no2_da3_3dgs_best": 0.5891,
       "no4_vggt_pointcloud_best": 0.5848}


def eval_pointcloud(name, key_points, collect_ms, gts, metas,
                    splat_mode, alpha=0.5):
    renders, zbufs, covs = [None]*len(INDICES), [None]*len(INDICES), \
        [None]*len(INDICES)
    ms, f1s = [], []
    ki = 0
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            continue
        pts, cols = filter_ego_points(*key_points[ki]); ki += 1
        t0 = time.perf_counter()
        img, cov, zbuf = render(
            pts, cols, modes=("soft_r2",), return_zbuf=True,
            ego_brightness=1.0, splat_mode=splat_mode,
            ego=False)["soft_r2"]  # 구멍 채움은 render 내부에서 수행
        ms.append((time.perf_counter()-t0)*1000)
        renders[n], zbufs[n], covs[n] = img, zbuf, cov
        f1s.append(edge_f1(composite_ego_opaque(img), gts[n]))
    seq, holes = display_sequence(renders, zbufs, metas, "slerp2")
    imgs = composite_sequence_opaque(ema_sequence(seq, alpha))
    coverages = list(covs); hole_iter = iter(holes)
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            coverages[n] = 1.0 - next(hole_iter)
    coverages = [coverage_with_ego(c) for c in coverages]
    elapsed = [c+r for c, r in zip(collect_ms, ms)]
    m = sequence_metrics(imgs, gts, coverages, elapsed)
    m.pop("rows", None)
    m["edge_f1"] = round(float(np.mean(
        [edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
    m["edge_f1_key"] = round(float(np.mean(f1s)), 4)
    m["render_median_ms"] = round(statistics.median(ms), 1)
    print(name, json.dumps(m), flush=True)
    return m, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(root, RUN, i) for i in INDICES]
    metas = [_load_meta(root, RUN, i) for i in INDICES]
    print("warmup", warmup_splat_kernel(), flush=True)
    results, images = {}, {}

    # DA3 수집 (베이스 누적0.4초 / 2번 누적0초)
    from geo_nosem import PointCacheGpu
    class A:  # make_depth_src 인자 흉내
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))

    def da3_collect(offsets):
        kp, cms = [], []
        for n, index in enumerate(INDICES):
            if not is_keyframe(n, len(INDICES)):
                continue
            t0 = time.perf_counter()
            kp.append(cache.collect_gpu(root, RUN, index,
                                        offsets=offsets))
            cms.append((time.perf_counter()-t0)*1000)
        return kp, cms

    base_kp, base_cms = da3_collect((0, -4, -8))
    gs_kp, gs_cms = da3_collect((0,))
    cache.clear()
    import torch; torch.cuda.empty_cache()

    m, imgs = eval_pointcloud("base_da3_pointcloud", base_kp, base_cms,
                              gts, metas, "scale30_tol15")
    results["base_da3_pointcloud"] = m
    images["base_da3_pointcloud"] = imgs

    rend = render_gs_keys(gs_kp, gts, dict(scale_mode="iso_dist",
                                           opacity=0.15, dist_coef=0.009))
    m, imgs = eval_gs("no2_da3_3dgs_best", rend, gs_cms, gts, metas, 0.5)
    results["no2_da3_3dgs_best"] = m
    images["no2_da3_3dgs_best"] = imgs
    del base_kp, gs_kp; torch.cuda.empty_cache()

    # 4번 최고: VGGT 미세조정 토큰, conf0.65, scale40, 누적0.8초
    net = VggtNative(); vcache = Cache(net)
    vcache.prefetch("surround", "ft")
    kp, cms = collect(vcache, "surround", "ft", "depth_ray", 0.65,
                      "raw", "a08")
    m, imgs = eval_pointcloud("no4_vggt_pointcloud_best", kp, cms,
                              gts, metas, "scale40_tol30")
    results["no4_vggt_pointcloud_best"] = m
    images["no4_vggt_pointcloud_best"] = imgs

    for name, m in results.items():
        m["old_ssim"] = OLD[name]
        m["delta_vs_old"] = round(m["ssim_mean"] - OLD[name], 4)
    summary = {"old": OLD, "ego_separated": results,
               "peak_vram_mib": int(net.peak_mib)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps(
        {k: (v["ssim_mean"], v["delta_vs_old"], v["coverage_mean"])
         for k, v in results.items()}), flush=True)

    mid = len(INDICES)//2
    rows = [label_frame(gts[mid], images[n][mid],
                        f"ego-sep {n} SSIM {results[n]['ssim_mean']} "
                        f"(old {OLD[n]})", smoothing="ego_separated")
            for n in results]
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name, imgs in images.items():
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"ego-sep {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18",
                        os.path.join(args.out, f"gt_vs_{name}.mp4")],
                       check=True, capture_output=True)


if __name__ == "__main__":
    main()
