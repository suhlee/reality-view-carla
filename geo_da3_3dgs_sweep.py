#!/usr/bin/env python3
"""2번 DA3+3DGS 전용 설정 스윕 (2026-12-22, Lee 지시).

이전 3DGS x 깊이5종은 모델 공통 6종만 봤다. 여기서는 DA3
점구름에 맞춰 가우시안 크기(dist_coef/const)·불투명도·알파
임계값·정규화·복셀·누적 길이를 하나씩 바꿔가며, 같은
town10_day 표시 50프레임/키프레임 26장으로 DA3 베이스
(SSIM 0.5745, 엣지 0.1776, 커버리지 0.9109)와 비교한다.

판정 게이트: 엣지 F1 >= max(0.12, 베이스 엣지 80%) 인 변형 중
SSIM 최고를 gated_best로. SSIM만 오르고 엣지 무너진 건 탈락.
"""
import argparse, json, os, statistics, subprocess, time
import numpy as np
from PIL import Image
from geo_3dgs_combo import render_variant_3dgs
from geo_sdxl_combo import make_depth_src

DA3_BASE = {"ssim": 0.5745, "coverage": 0.9109, "edge_f1": 0.1776}

# (이름, render_3dgs kwargs) 누적 0.4초 고정 1단계
VARIANTS = []
for dc in (0.003, 0.0045, 0.006, 0.009, 0.012):
    VARIANTS.append((f"dist{dc}_op060", dict(scale_mode="iso_dist", dist_coef=dc, opacity=0.60)))
for op in (0.35, 0.45, 0.75, 0.90, 1.00):
    VARIANTS.append((f"dist_op{op}", dict(scale_mode="iso_dist", opacity=op)))
for cs in (0.03, 0.05, 0.07, 0.10, 0.14):
    VARIANTS.append((f"const{cs}_op060", dict(scale_mode="iso_const", const_scale=cs, opacity=0.60)))
for at in (0.10, 0.30, 0.80):
    VARIANTS.append((f"dist_op060_alpha{at}", dict(scale_mode="iso_dist", opacity=0.60, alpha_threshold=at)))
VARIANTS.append(("dist_op060_nonorm", dict(scale_mode="iso_dist", opacity=0.60, normalize=False)))
for vx in (0.03, 0.05, 0.08):
    VARIANTS.append((f"dist_op060_vox{vx}", dict(scale_mode="iso_dist", opacity=0.60, voxel=vx)))
    VARIANTS.append((f"dist_op060_vox{vx}_opcount", dict(scale_mode="iso_dist", opacity=0.60, voxel=vx, opacity_by_count=True)))
for rs in (1.5, 2.0, 4.0):
    VARIANTS.append((f"screen_rs{rs}_op060", dict(scale_mode="iso_screen", radius_scale=rs, opacity=0.60)))
for smin, smax in ((0.015, 0.15), (0.05, 0.30), (0.03, 0.15)):
    VARIANTS.append((f"dist_op060_s{smin}_{smax}", dict(scale_mode="iso_dist", opacity=0.60, scale_min=smin, scale_max=smax)))

ACCUMS = [("accum0", (0,)), ("accum02", (0, -2, -4)),
          ("accum04", (0, -4, -8)), ("accum08", tuple(range(0, -17, -4))),
          ("accum12", tuple(range(0, -25, -4)))]


def eval_variant(name, kwargs, key_points, indices, gts, metas, collect_ms):
    from geo_night_gap import render_sequence, sequence_metrics
    from geo_splat import edge_f1
    if kwargs is None:
        imgs, covs, render_ms, f1s = render_sequence(
            key_points, indices, gts, metas, ego=1.0, splat_mode="scale30_tol15")
        agg = {}
    else:
        imgs, covs, render_ms, f1s, agg = render_variant_3dgs(
            key_points, indices, gts, metas, kwargs, 1500000)
    m = sequence_metrics(imgs, gts, covs,
                         [c + r for c, r in zip(collect_ms, render_ms)])
    m.pop("rows", None)
    disp_f1 = float(np.mean([edge_f1(im, gt) for im, gt in zip(imgs, gts)]))
    res = {**m, "edge_f1": round(disp_f1, 4),
           "edge_f1_key": round(float(np.mean(f1s)), 4),
           "render_median_ms": round(statistics.median(render_ms), 1), **agg}
    print(name, json.dumps(res), flush=True)
    return res, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work"))
    ap.add_argument("--run", default="geo-night-ped-data/town10_day")
    ap.add_argument("--da3-model", default=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--model", default="da3")
    ap.add_argument("--lora-file", default="")
    args = ap.parse_args()
    from geo_flicker import label_frame
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_video import _load_gt, _load_meta, is_keyframe
    os.makedirs(args.out, exist_ok=True)
    indices = list(range(20, 119, 2))
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i) for i in indices]
    print("warmup", warmup_splat_kernel(), flush=True)
    src = make_depth_src("da3", args)
    cache = PointCacheGpu(src)

    def collect(offsets):
        kp, cms = [], []
        for n, index in enumerate(indices):
            if not is_keyframe(n, len(indices)):
                continue
            t0 = time.perf_counter()
            kp.append(cache.collect_gpu(args.data_root, args.run, index, offsets=offsets))
            cms.append((time.perf_counter() - t0) * 1000)
        return kp, cms

    results, images = {}, {}
    # 1단계: 누적 0.4초 고정, 렌더 설정 격자
    key_points, collect_ms = collect((0, -4, -8))
    results["base_scale30"], images["base_scale30"] = eval_variant(
        "base_scale30", None, key_points, indices, gts, metas, collect_ms)
    for name, kwargs in VARIANTS:
        try:
            results[name], images[name] = eval_variant(
                name, kwargs, key_points, indices, gts, metas, collect_ms)
        except Exception as e:
            print(name, "FAILED", repr(e), flush=True)
            try:
                import torch; torch.cuda.empty_cache()
            except Exception:
                pass
    gate = max(0.12, 0.8 * results["base_scale30"]["edge_f1"])
    gated = [n for n in results if n != "base_scale30" and results[n]["edge_f1"] >= gate]
    gated_best = max(gated, key=lambda n: results[n]["ssim_mean"]) if gated else None
    print("STAGE1 gated_best", gated_best, flush=True)

    # 2단계: gated_best 설정으로 누적 길이만 변경
    accum_results = {}
    if gated_best:
        best_kwargs = dict(VARIANTS)[gated_best]
        for aname, offsets in ACCUMS:
            if offsets == (0, -4, -8):
                accum_results[aname] = results[gated_best]
                continue
            kp, cms = collect(offsets)
            r, imgs = eval_variant(f"{gated_best}_{aname}", best_kwargs,
                                   kp, indices, gts, metas, cms)
            accum_results[aname] = r
            images[f"{gated_best}_{aname}"] = imgs
    cache.clear()
    summary = {"da3_base_recorded": DA3_BASE, "edge_gate": round(gate, 4),
               "gated_best": gated_best, "variants": results,
               "accum_stage2": accum_results,
               "collect_median_ms": round(statistics.median(collect_ms), 1)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY gated_best", gated_best,
          results[gated_best]["ssim_mean"] if gated_best else None,
          results[gated_best]["edge_f1"] if gated_best else None,
          "base", results["base_scale30"]["ssim_mean"],
          results["base_scale30"]["edge_f1"], flush=True)
    # 사진: GT|base, GT|gated_best 중간 프레임
    mid = len(indices) // 2
    rows = []
    for tag in ("base_scale30", gated_best):
        if tag and tag in images:
            r = results[tag]
            rows.append(label_frame(gts[mid], images[tag][mid],
                f"DA3 {tag} SSIM {r['ssim_mean']} edge {r['edge_f1']} cov {r['coverage_mean']}",
                smoothing="slerp2_ema05"))
    if rows:
        Image.fromarray(np.vstack(rows)).save(
            os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    if gated_best:
        seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[gated_best], gts)):
            Image.fromarray(label_frame(gt, img,
                f"DA3 {gated_best} frame {indices[n]}",
                smoothing="slerp2_ema05")).save(os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(args.out, "gt_vs_da3_3dgs_gated.mp4")],
                       check=True, capture_output=True)


if __name__ == "__main__":
    main()
