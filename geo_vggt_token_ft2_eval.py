#!/usr/bin/env python3
"""서브 트랙: 확장 학습 토큰 화면 평가 (2026-12-22).

4번 최고 설정(동시 입력, 신뢰도 상위 65%, 렌더 scale40,
누적 0.8초, ema0.5, 자차 분리)을 그대로 두고 토큰만 바꿔
같은 town10_day 구간(표시 50·키 26)에서 비교한다.
신뢰도 유지율은 0.60/0.65/0.70 세 값을 같이 본다(토큰이
바뀌면 최적 경계가 움직일 수 있어 같은 횟수 튜닝).
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
from geo_ego_separated import (composite_ego_opaque,
                               composite_sequence_opaque,
                               coverage_with_ego, filter_ego_points)
from geo_flicker import ema_sequence, label_frame
from geo_night_gap import sequence_metrics
from geo_nosem import render, warmup_splat_kernel
from geo_slerp import display_sequence
from geo_splat import edge_f1
from geo_video import _load_gt, _load_meta, is_keyframe
import geo_vggt_native as vn
from geo_vggt_native import INDICES, RUN, Cache, VggtNative, collect


def eval_pointcloud(name, key_points, collect_ms, gts, metas):
    renders, zbufs, covs = [None] * len(INDICES), [None] * len(INDICES), \
        [None] * len(INDICES)
    ms, f1s = [], []
    ki = 0
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            continue
        pts, cols = filter_ego_points(*key_points[ki]); ki += 1
        t0 = time.perf_counter()
        img, cov, zbuf = render(
            pts, cols, modes=("soft_r2",), return_zbuf=True,
            ego_brightness=1.0, splat_mode="scale40_tol30",
            ego=False)["soft_r2"]
        ms.append((time.perf_counter() - t0) * 1000)
        renders[n], zbufs[n], covs[n] = img, zbuf, cov
        f1s.append(edge_f1(composite_ego_opaque(img), gts[n]))
    seq, holes = display_sequence(renders, zbufs, metas, "slerp2")
    imgs = composite_sequence_opaque(ema_sequence(seq, 0.5))
    coverages = list(covs); hole_iter = iter(holes)
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            coverages[n] = 1.0 - next(hole_iter)
    coverages = [coverage_with_ego(c) for c in coverages]
    elapsed = [c + r for c, r in zip(collect_ms, ms)]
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
    ap.add_argument("--tokens", required=True,
                    help="이름=경로 쉼표 구분. 예: ft1000=/path/a.pth,ft2=/path/b.pth")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    token_paths = dict(kv.split("=", 1) for kv in args.tokens.split(","))
    # VggtNative.set_token이 임의 경로를 받도록 교체
    def set_token(self, token):
        if token == self.token:
            return
        torch = self.torch
        ckpt = torch.load(token_paths[token], map_location="cuda",
                          weights_only=True)
        self.model.calib_tokens.load_state_dict(
            {k.removeprefix("calib_tokens."): v for k, v in ckpt.items()},
            strict=True)
        self.token = token
        print("token ->", token, flush=True)
    VggtNative.set_token = set_token

    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    print("warmup", warmup_splat_kernel(), flush=True)
    net = VggtNative(); net.token = None
    cache = Cache(net)
    results, images = {}, {}
    for tname in token_paths:
        cache.prefetch("surround", tname)
        for conf in (0.60, 0.65, 0.70):
            name = f"{tname}_conf{conf}"
            kp, cms = collect(cache, "surround", tname, "depth_ray",
                              conf, "raw", "a08")
            m, imgs = eval_pointcloud(name, kp, cms, gts, metas)
            m.update({"token": tname, "conf_keep": conf})
            results[name] = m; images[name] = imgs
            json.dump(results, open(os.path.join(
                args.out, "summary_partial.json"), "w"),
                ensure_ascii=False, indent=2)
    json.dump(results, open(os.path.join(args.out, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    best = max(results, key=lambda n: results[n]["ssim_mean"]
               if results[n]["coverage_mean"] >= 0.85 else -1)
    print("BEST_GATED", best, results[best]["ssim_mean"],
          results[best]["coverage_mean"], flush=True)
    imgs = images[best]; mid = len(INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"sub ft2 {best} SSIM {results[best]['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"sub ft2 frame {INDICES[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    ff = "ffmpeg"
    try:
        subprocess.run([ff, "-version"], capture_output=True, check=True)
    except Exception:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ff, "-y", "-framerate", "10", "-i",
         os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(args.out, "gt_vs_sub_ft2_best.mp4")],
        check=True, capture_output=True)
    open(os.path.join(args.out, "media_name.txt"), "w").write(best + "\n")


if __name__ == "__main__":
    main()
