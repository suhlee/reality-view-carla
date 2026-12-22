#!/usr/bin/env python3
"""2번 DA3+3DGS 후속: 최고 SSIM 설정 x 누적0/0.4초 교차 확인."""
import argparse, json, os, statistics, subprocess
import numpy as np
from PIL import Image
from geo_da3_3dgs_sweep import eval_variant
from geo_sdxl_combo import make_depth_src

CONFIGS = [
    ("dist_op035", dict(scale_mode="iso_dist", opacity=0.35)),
    ("dist_op045", dict(scale_mode="iso_dist", opacity=0.45)),
    ("dist0012_op060", dict(scale_mode="iso_dist", dist_coef=0.012, opacity=0.60)),
    ("gated_s015_015", dict(scale_mode="iso_dist", opacity=0.60, scale_min=0.015, scale_max=0.15)),
    ("vox008_op060", dict(scale_mode="iso_dist", opacity=0.60, voxel=0.08)),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work"))
    ap.add_argument("--run", default="geo-night-ped-data/town10_day")
    ap.add_argument("--da3-model", default=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--model", default="da3"); ap.add_argument("--lora-file", default="")
    args = ap.parse_args()
    from geo_flicker import label_frame
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_video import _load_gt, _load_meta, is_keyframe
    import time
    os.makedirs(args.out, exist_ok=True)
    indices = list(range(20, 119, 2))
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i) for i in indices]
    print("warmup", warmup_splat_kernel(), flush=True)
    cache = PointCacheGpu(make_depth_src("da3", args))
    results, images = {}, {}
    for aname, offsets in [("accum0", (0,)), ("accum04", (0, -4, -8))]:
        kp, cms = [], []
        for n, index in enumerate(indices):
            if not is_keyframe(n, len(indices)): continue
            t0 = time.perf_counter()
            kp.append(cache.collect_gpu(args.data_root, args.run, index, offsets=offsets))
            cms.append((time.perf_counter() - t0) * 1000)
        if aname == "accum0":
            results["base_accum0"], images["base_accum0"] = eval_variant(
                "base_accum0", None, kp, indices, gts, metas, cms)
        for name, kwargs in CONFIGS:
            tag = f"{name}_{aname}"
            results[tag], images[tag] = eval_variant(tag, kwargs, kp, indices, gts, metas, cms)
    cache.clear()
    json.dump(results, open(os.path.join(args.out, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    best = max(results, key=lambda n: results[n]["ssim_mean"])
    print("BEST", best, results[best]["ssim_mean"], results[best]["edge_f1"],
          results[best]["edge_f1_key"], flush=True)
    mid = len(indices) // 2; rows = []
    for tag in ("base_accum0", best):
        r = results[tag]
        rows.append(label_frame(gts[mid], images[tag][mid],
            f"DA3 {tag} SSIM {r['ssim_mean']} edge {r['edge_f1']} cov {r['coverage_mean']}",
            smoothing="slerp2_ema05"))
    Image.fromarray(np.vstack(rows)).save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(images[best], gts)):
        Image.fromarray(label_frame(gt, img, f"DA3 {best} frame {indices[n]}",
            smoothing="slerp2_ema05")).save(os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(args.out, "gt_vs_da3_3dgs_best.mp4")],
                   check=True, capture_output=True)

if __name__ == "__main__":
    main()
