#!/usr/bin/env python3
"""8번 후속: 커버리지 회복 격자.

본 격자 66종은 커버리지 최대 0.755로 하한 0.85에 못 미쳤다.
SSIM 최고 0.587은 커버리지 0.45의 빈곳 회색 채움 함정이라 기각.
덩어리 크기(dist_coef)를 키우고 신뢰도 유지율을 높여 점 밀도를
회복하는 방향으로 후속 격자를 추가한다. 자차 분리 조건 동일.
"""
import argparse, itertools, json, os, statistics, subprocess
from PIL import Image
from geo_flicker import label_frame
from geo_nosem import warmup_splat_kernel
from geo_video import _load_gt, _load_meta
from geo_mapanything_3dgs import evaluate, render_keys
from geo_mapanything_native import INDICES, RUN, Cache, MapNative, collect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(root, RUN, i) for i in INDICES]
    metas = [_load_meta(root, RUN, i) for i in INDICES]
    print("warmup", warmup_splat_kernel(), flush=True)
    net = MapNative(); cache = Cache(net)
    cache.prefetch("surround", "ft", "rays_pose")
    results, images, pts_cache = {}, {}, {}

    def run(name, conf, accum, op, dc, alpha=0.2):
        if (conf, accum) not in pts_cache:
            pts_cache[(conf, accum)] = collect(
                cache, "surround", "ft", "rays_pose", "depth_ray",
                conf, "ema", accum)
        kp, cms = pts_cache[(conf, accum)]
        rend = render_keys(kp, gts, dict(scale_mode="iso_dist",
                                         opacity=op, dist_coef=dc))
        m, imgs = evaluate(name, rend, cms, gts, metas, alpha)
        m.update({"conf_keep": conf, "accum": accum, "opacity": op,
                  "dist_coef": dc, "ema_alpha": alpha})
        results[name] = m; images[name] = imgs
        with open(os.path.join(args.out, "summary_partial.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    for op, dc, conf in itertools.product(
            (0.10, 0.15, 0.20), (0.020, 0.025, 0.032),
            (0.65, 0.75, 0.85, 0.95)):
        run(f"f_a08_op{op}_dc{dc}_conf{conf}", conf, "a08", op, dc)
    ok = [n for n, m in results.items()
          if m["coverage_mean"] >= 0.85
          and m["edge_retention_disp"] >= 0.8
          and m["edge_retention_key"] >= 0.8]
    pool = ok or [n for n, m in results.items()
                  if m["coverage_mean"] >= 0.80] or list(results)
    top = sorted(pool, key=lambda n: -results[n]["ssim_mean"])[:3]
    print("FOLLOW_TOP", top, flush=True)
    for name in top:
        r = results[name]
        for alpha in (0.5, 0.3):
            run(f"{name}_ema{alpha}", r["conf_keep"], r["accum"],
                r["opacity"], r["dist_coef"], alpha)

    gated = [n for n, m in results.items() if m["gate_pass"]]
    balanced = [n for n, m in results.items()
                if m["coverage_mean"] >= 0.85
                and m["edge_retention_disp"] >= 0.8
                and m["edge_retention_key"] >= 0.8]
    best = max(gated or balanced or pool,
               key=lambda n: results[n]["ssim_mean"])
    summary = {"best": best, "best_result": results[best],
               "gate_pass_any": bool(gated),
               "peak_vram_mib": int(net.peak_mib),
               "infer_median_ms": round(statistics.median(net.infer_ms), 1)
               if net.infer_ms else None,
               "variants": results}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST", best, json.dumps(results[best]), "gate", bool(gated),
          flush=True)
    imgs = images[best]; mid = len(INDICES)//2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"8 mapanything-3dgs follow {best} SSIM {results[best]['ssim_mean']}",
        smoothing="ego_separated")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"8 mapanything-3dgs follow frame {INDICES[n]}",
            smoothing="ego_separated")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(args.out,
                                 "gt_vs_mapanything_3dgs_follow.mp4")],
                   check=True, capture_output=True)


if __name__ == "__main__":
    main()
