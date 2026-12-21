#!/usr/bin/env python3
"""Camera3R 추가 개선 (렌더·누적·시간 평활) (2026-12-21 Lee 결정).

깊이 평활·반점 제거·렌더 튜닝·누적 방식을 하나씩 바꿔
같은 town10_day 구간에서 DA3 베이스 0.5745와 비교한다.
모델은 한 번만 로드하고 원본 깊이를 캐시해 변형마다
후처리만 다시 적용한다. 가중치·LoRA는 서버에만 둔다.
"""
import argparse, json, os, statistics, subprocess, time
import numpy as np
from PIL import Image
from da3_depth import CAMERAS
from geo_flicker import label_frame
from geo_night_gap import render_sequence, sequence_metrics
import geo_nosem
from geo_nosem import PointCacheGpu, warmup_splat_kernel
for _n,_sc,_tol in (("scale40_tol30",4.0,3.0),("scale50_tol40",5.0,4.0),
                    ("scale60_tol50",6.0,5.0)):
    geo_nosem._SPLAT_MODE_PARAMS[_n] = (
        geo_nosem.DEFAULT_SPLAT_CAP, geo_nosem.DEFAULT_SPLAT_PREAGG,
        geo_nosem.DEFAULT_SPLAT_KERNEL, _sc, _tol)
    geo_nosem.SPLAT_MODE_CHOICES += (_n,)
from geo_video import _load_gt, _load_meta, is_keyframe
from geo_vggt_fisheye3r import VggtFisheye3rDepth

def box_blur(a, k):
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

def median3(a):
    p = np.pad(a, 1, mode="edge")
    stack = np.stack([p[i:i+a.shape[0], j:j+a.shape[1]]
                      for i in range(3) for j in range(3)])
    return np.median(stack, axis=0)

def post(depth, mode):
    d = np.clip(depth, 0.3, 80.0)
    if mode == "base":
        return d
    logd = np.log(d)
    if mode == "smooth3":
        return np.exp(box_blur(logd, 3)).astype(np.float32)
    if mode == "smooth5":
        return np.exp(box_blur(logd, 5)).astype(np.float32)
    if mode == "smooth9":
        return np.exp(box_blur(logd, 9)).astype(np.float32)
    if mode == "speckle":
        med = median3(logd)
        out = np.where(np.abs(logd - med) > 0.25, med, logd)
        return np.exp(out).astype(np.float32)
    if mode == "smooth_speckle":
        med = median3(logd)
        out = np.where(np.abs(logd - med) > 0.25, med, logd)
        return np.exp(box_blur(out, 3)).astype(np.float32)
    raise ValueError(mode)

LONG=(0,-4,-8,-12,-16)
VARIANTS = [
    ("combo_repro", "smooth5", "scale40_tol30", LONG, None),
    ("smooth9", "smooth9", "scale40_tol30", LONG, None),
    ("scale50", "smooth5", "scale50_tol40", LONG, None),
    ("scale60", "smooth5", "scale60_tol50", LONG, None),
    ("accum_1p2s", "smooth5", "scale40_tol30", (0,-4,-8,-12,-16,-20,-24), None),
    ("accum_dense", "smooth5", "scale40_tol30", tuple(range(0,-17,-2)), None),
    ("ema03", "smooth5", "scale40_tol30", LONG, 0.3),
    ("ema02", "smooth5", "scale40_tol30", LONG, 0.2),
    ("combo_all", "smooth5", "scale50_tol40", (0,-4,-8,-12,-16,-20,-24), 0.3),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-file", default=os.path.expanduser(
        "~/carla-work/camera3r-lora-out/camera3r_lora_vggt.pth"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    run, indices = "geo-night-ped-data/town10_day", list(range(20, 119, 2))
    gts = [_load_gt(args.data_root, run, i) for i in indices]
    metas = [_load_meta(args.data_root, run, i) for i in indices]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    src = VggtFisheye3rDepth(
        os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/fisheye3r"),
        os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/model/vggt"),
        392, 224, use_fisheye3r=False, lora_file=args.lora_file)
    # 필요한 모든 프레임 원본 깊이를 한 번만 추론해 보관
    needed = sorted({indices[n] + o for n in range(len(indices))
                     if is_keyframe(n, len(indices))
                     for _, _, _, offs, _ in VARIANTS for o in offs if indices[n]+o>=0})
    raw = {}
    for idx in needed:
        fd = os.path.join(args.data_root, run, f"frame_{idx:06d}")
        src.preload_frame(fd)
        raw[fd] = {name: src._cache[fd][name].copy() for name in CAMERAS}
        raw[fd]["_anchor_frac"] = src._cache[fd]["_anchor_frac"]
        print("infer", idx, flush=True)
    results, best = {}, None
    for name, mode, splat, offsets, ema_alpha in VARIANTS:
        src._cache = {fd: {**{c: post(raw[fd][c], mode) for c in CAMERAS},
                           "_anchor_frac": raw[fd]["_anchor_frac"]}
                      for fd in raw}
        src._rgb_small_cache = {}
        cache = PointCacheGpu(src)
        key_points, collect_ms = [], []
        for n, index in enumerate(indices):
            if not is_keyframe(n, len(indices)):
                continue
            t0 = time.perf_counter()
            key_points.append(cache.collect_gpu(
                args.data_root, run, index, offsets=offsets))
            collect_ms.append((time.perf_counter() - t0) * 1000)
        cache.clear()
        imgs, covs, render_ms, f1s = render_sequence(
            key_points, indices, gts, metas, ego=1.0, splat_mode=splat)
        if ema_alpha:
            out, prev = [], None
            for im in imgs:
                cur = im.astype(np.float32)
                prev = cur if prev is None else ema_alpha*cur+(1-ema_alpha)*prev
                out.append(np.clip(prev,0,255).astype(np.uint8))
            imgs = out
        key_ms = [c + r for c, r in zip(collect_ms, render_ms)]
        m = sequence_metrics(imgs, gts, covs, key_ms); m.pop("rows", None)
        results[name] = {**m, "edge_f1": round(float(np.mean(f1s)), 4),
                         "post": mode, "splat": splat,
                         "offsets": list(offsets), "ema_alpha": ema_alpha}
        print(name, json.dumps(results[name]), flush=True)
        if best is None or m["ssim_mean"] > results[best[0]]["ssim_mean"]:
            best = (name, imgs)
    json.dump({"variants": results, "best": best[0],
               "da3_base_ssim": 0.5745},
              open(os.path.join(args.out, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    imgs = best[1]
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"camera3r-fix2 {best[0]} frame {indices[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    mid = len(indices) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"camera3r-fix2 {best[0]} SSIM {results[best[0]]['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(args.out, "gt_vs_camera3r_fix2.mp4")],
                   check=True, capture_output=True)
    print("BEST", best[0], results[best[0]]["ssim_mean"])

if __name__ == "__main__":
    main()
