#!/usr/bin/env python3
"""2번 보완 경계 확장: 불투명도 최적점이 격자 하한 0.15라 아래 확인."""
import argparse, json, os, time
from geo_da3_3dgs_follow2 import evaluate, render_keys
from geo_sdxl_combo import make_depth_src

CONFIGS = [(f"iso_op{op}_dc{dc}",
            dict(scale_mode="iso_dist", opacity=op, dist_coef=dc))
           for op in (0.05, 0.08, 0.10, 0.12)
           for dc in (0.006, 0.009, 0.012)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work"))
    ap.add_argument("--run", default="geo-night-ped-data/town10_day")
    ap.add_argument("--da3-model",
                    default=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--model", default="da3")
    ap.add_argument("--lora-file", default="")
    args = ap.parse_args()
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_video import _load_gt, _load_meta, is_keyframe
    os.makedirs(args.out, exist_ok=True)
    indices = list(range(20, 119, 2))
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i) for i in indices]
    print("warmup", warmup_splat_kernel(), flush=True)
    cache = PointCacheGpu(make_depth_src("da3", args))
    kp, cms = [], []
    for n, index in enumerate(indices):
        if not is_keyframe(n, len(indices)):
            continue
        t0 = time.perf_counter()
        kp.append(cache.collect_gpu(args.data_root, args.run, index,
                                    offsets=(0,)))
        cms.append((time.perf_counter() - t0) * 1000)
    cache.clear()
    results = {}
    for name, kwargs in CONFIGS:
        rendered = render_keys(kp, indices, gts, "3dgs", kwargs)
        results[name], _ = evaluate(name, rendered, indices, gts, metas, cms)
    json.dump(results, open(os.path.join(args.out, "summary_ext.json"), "w"),
              ensure_ascii=False, indent=2)
    best = max(results, key=lambda n: results[n]["ssim_mean"])
    print("EXT_BEST", best, json.dumps(results[best]), flush=True)

if __name__ == "__main__":
    main()
