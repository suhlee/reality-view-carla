#!/usr/bin/env python3
"""5번 후속: 커버리지·키 엣지 회복 격자.

본 격자는 불투명도 0.1에서 SSIM 0.6159까지 올랐지만 커버리지
0.63, 키 엣지 유지 68%로 게이트 실패(빈곳 회색 채움 함정).
불투명도를 올리고 신뢰도 유지율을 높여 점 밀도를 회복하는 방향으로
같은 횟수 격자를 추가한다. 자차 분리 합성 조건 동일.
"""
import argparse, itertools, json, os, statistics, subprocess
import numpy as np
from PIL import Image
from geo_flicker import label_frame
from geo_nosem import warmup_splat_kernel
from geo_video import _load_gt, _load_meta
from geo_vggt_3dgs import evaluate, render_keys
from geo_vggt_native import INDICES, RUN, Cache, VggtNative, collect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(root, RUN, i) for i in INDICES]
    metas = [_load_meta(root, RUN, i) for i in INDICES]
    print("warmup", warmup_splat_kernel(), flush=True)
    net = VggtNative(); cache = Cache(net)
    cache.prefetch("surround", "ft")
    results, images, pts_cache = {}, {}, {}

    def run(name, conf, accum, op, dc, alpha=0.5):
        if (conf, accum) not in pts_cache:
            pts_cache[(conf, accum)] = collect(
                cache, "surround", "ft", "depth_ray", conf, "raw", accum)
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
            (0.35, 0.45, 0.60), (0.006, 0.009), (0.65, 0.75, 0.85)):
        run(f"f_a08_op{op}_dc{dc}_conf{conf}", conf, "a08", op, dc)
    # 상위 3종 평활 교차
    ok = [n for n, m in results.items()
          if m["coverage_mean"] >= 0.85
          and m["edge_retention_disp"] >= 0.8]
    pool = ok or list(results)
    top = sorted(pool, key=lambda n: -results[n]["ssim_mean"])[:3]
    print("FOLLOW_TOP", top, flush=True)
    for name in top:
        r = results[name]
        for alpha in (0.7, 0.3):
            run(f"{name}_ema{alpha}", r["conf_keep"], r["accum"],
                r["opacity"], r["dist_coef"], alpha)

    gated = [n for n, m in results.items() if m["gate_pass"]]
    balanced = [n for n, m in results.items()
                if m["coverage_mean"] >= 0.85
                and m["edge_retention_disp"] >= 0.8]
    best = max(gated or balanced or list(results),
               key=lambda n: results[n]["ssim_mean"])
    summary = {"best": best, "best_result": results[best],
               "gate_pass_any": bool(gated),
               "peak_vram_mib": int(net.peak_mib), "variants": results}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST", best, json.dumps(results[best]), "gate", bool(gated),
          flush=True)
    imgs = images[best]; mid = len(INDICES)//2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"5 vggt-3dgs follow {best} SSIM {results[best]['ssim_mean']}",
        smoothing="ego_separated")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"5 vggt-3dgs follow frame {INDICES[n]}",
            smoothing="ego_separated")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(args.out, "gt_vs_vggt_3dgs_follow.mp4")],
                   check=True, capture_output=True)


if __name__ == "__main__":
    main()
