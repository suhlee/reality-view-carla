#!/usr/bin/env python3
"""전처리 GPU화 + 구성·렌더 프로파일 재측정 (2026-12-20, Lee 결정).

현재 기본 batch_base336: 어안 4대 x 가상 핀홀 3뷰 = 12뷰를
B 차원 배치로 추론한다. 다만 전처리(640x480 -> 336x252 축소 +
ImageNet 정규화)는 뷰마다 CPU에서 _preprocess_inputs를 따로
호출한다. 여기서는 12뷰를 한 텐서로 GPU에 올려 축소·정규화를
한 번에 하는 변형과 비교한다.

변형:
- cpu_batch: 현행 기본 재현 (뷰별 CPU 전처리)
- gpu_area: GPU F.interpolate area 축소 + 정규화
- gpu_bilinear: GPU F.interpolate bilinear(antialias) + 정규화

같은 7쌍(short 0.4초 누적, soft r2, harmonic_fast)에서
SSIM/커버리지와 단계별 시간(디코딩/전개/전처리/추론/깊이후처리/
합성/구성/렌더)을 잰다. 영상은 gpu_area로 town15 맑음
키프레임 25장 GT|결과 2분할 ema05.
"""
import argparse
import cProfile
import io
import json
import logging
import os
import pstats
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

from da3_depth import CAMERAS
from da3_multiview import VIEWS, unfold_view
from geo_da3 import image_metrics
from geo_ego import draw_ego_default
from geo_inpaint import fill_holes
from geo_night_tone import apply_tone
from geo_nosem import Da3DepthMode, collect_variant
from geo_splat import splat_soft

PAIRS = [("town12_clear", 55), ("town15_clear", 10),
         ("town15_clear", 260), ("town15_clear", 495),
         ("town10_rain", 10), ("town10_rain", 320),
         ("town10_rain", 495)]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
STAGES = ("decode", "unfold_batch", "preprocess", "forward",
          "depth_post", "fused", "collect_rest", "render_splat",
          "render_ego", "render_hole")


def target_size(w, h, process_res, patch=14):
    """InputProcessor upper_bound_resize + patch 배수 반올림 재현."""
    longest = max(w, h)
    if longest != process_res:
        scale = process_res / float(longest)
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))

    def nearest(x):
        down = (x // patch) * patch
        up = down + patch
        return up if abs(up - x) <= abs(x - down) else down
    return max(patch, nearest(w)), max(patch, nearest(h))


def gpu_preprocess(torch, arrs, process_res, mode):
    """12뷰 uint8 배열 -> (B,1,3,H,W) 정규화 GPU 텐서."""
    import torch.nn.functional as F
    h, w = arrs[0].shape[:2]
    tw, th = target_size(w, h, process_res)
    x = torch.from_numpy(np.stack(arrs)).cuda()
    x = x.permute(0, 3, 1, 2).float() / 255.0
    if (tw, th) != (w, h):
        if mode == "gpu_area":
            x = F.interpolate(x, size=(th, tw), mode="area")
        elif mode == "gpu_bilinear":
            x = F.interpolate(x, size=(th, tw), mode="bilinear",
                              align_corners=False, antialias=True)
        else:
            raise ValueError(mode)
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
    x = (x - mean) / std
    return x[:, None].contiguous()


class ProfileDa3(Da3DepthMode):
    """전처리 방식 교체 + 단계별 타이머."""

    def __init__(self, *a, preprocess="cpu_batch", **kw):
        kw["batch"] = True
        super().__init__(*a, **kw)
        self.preprocess = preprocess
        self.timers = {s: [] for s in STAGES}
        self.last_batch_tensor = None

    def reset_timers(self):
        self.timers = {s: [] for s in STAGES}
        self.infer_ms.clear()

    def preload_frame(self, frame_dir):
        if not all((frame_dir, n) in self._img_cache for n in CAMERAS):
            from concurrent.futures import ThreadPoolExecutor
            t0 = time.perf_counter()

            def load(name):
                img = np.asarray(Image.open(
                    os.path.join(frame_dir, f"{name}.png"))
                    .convert("RGB"))
                return name, img
            with ThreadPoolExecutor(max_workers=len(CAMERAS)) as ex:
                for name, img in ex.map(load, CAMERAS):
                    self._img_cache[(frame_dir, name)] = img
            self.timers["decode"].append(time.perf_counter() - t0)
        todo = [n for n in CAMERAS
                if (self.anchor_mode, self.night_tone, frame_dir, n)
                not in self._cache
                and (self.night_tone, frame_dir, n)
                not in self._batch_preds]
        if todo:
            self._batch_predict(frame_dir, todo)

    def _batch_predict(self, frame_dir, names):
        arrs, owners = [], []
        t0 = time.perf_counter()
        for name in names:
            img = self._img_cache.get((frame_dir, name))
            if img is None:
                img = np.asarray(Image.open(
                    os.path.join(frame_dir, f"{name}.png"))
                    .convert("RGB"))
                self._img_cache[(frame_dir, name)] = img
            if self.night_tone != "identity":
                img = apply_tone(img, self.night_tone)
            for view_name in self.views:
                view = unfold_view(img, None, name, *VIEWS[view_name],
                                   out_w=self.unfold_w,
                                   out_h=self.unfold_h)
                arrs.append(view["image"])
                owners.append(name)
        self.timers["unfold_batch"].append(time.perf_counter() - t0)

        self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        if self.preprocess == "cpu_batch":
            tensors = []
            for arr in arrs:
                imgs_cpu, ex, ix = self.model._preprocess_inputs(
                    [arr], None, None, self.process_res,
                    "upper_bound_resize")
                imgs, _ex, _ix = self.model._prepare_model_inputs(
                    imgs_cpu, ex, ix)
                tensors.append(imgs)
            batch = self.torch.cat(tensors, dim=0)
        else:
            batch = gpu_preprocess(self.torch, arrs,
                                   self.process_res, self.preprocess)
        self.torch.cuda.synchronize()
        self.timers["preprocess"].append(time.perf_counter() - t0)
        self.last_batch_tensor = batch.detach().clone()

        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model(batch, None, None, [], False, False,
                             "saddle_balanced")
        self.torch.cuda.synchronize()
        fwd = time.perf_counter() - t0
        self.timers["forward"].append(fwd)
        self.infer_ms.extend([fwd * 1000 / len(arrs)] * len(arrs))

        t0 = time.perf_counter()
        depth = out["depth"][:, 0].float().cpu().numpy()
        grouped = {name: [] for name in names}
        for name, arr, d in zip(owners, arrs, depth):
            if d.shape != arr.shape[:2]:
                d = np.asarray(Image.fromarray(d).resize(
                    (arr.shape[1], arr.shape[0]), Image.BILINEAR))
            grouped[name].append(d.astype(np.float32))
        for name, preds in grouped.items():
            self._batch_preds[(self.night_tone, frame_dir, name)] = preds
        self.timers["depth_post"].append(time.perf_counter() - t0)

    def fused_depth(self, frame_dir, name):
        t0 = time.perf_counter()
        result = super().fused_depth(frame_dir, name)
        self.timers["fused"].append(time.perf_counter() - t0)
        return result


def render_timed(da3, points, colors):
    """geo_nosem.render soft_r2와 동일하되 단계별 시간을 잰다."""
    t0 = time.perf_counter()
    img, _hole, zbuf = splat_soft(points, colors, 2.0)
    da3.timers["render_splat"].append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    img, zbuf = draw_ego_default(img, zbuf)
    da3.timers["render_ego"].append(time.perf_counter() - t0)
    hole = ~np.isfinite(zbuf)
    t0 = time.perf_counter()
    filled = fill_holes(img, hole)
    da3.timers["render_hole"].append(time.perf_counter() - t0)
    return filled, float((~hole).mean())


def stage_summary(da3, n_unique):
    out = {}
    for s in STAGES:
        vals = da3.timers[s]
        out[s] = {
            "total_s": round(float(np.sum(vals)), 3),
            "per_unique_frame_ms": round(
                float(np.sum(vals)) / n_unique * 1000, 1),
            "calls": len(vals),
        }
    return out


def run_variant(data_root, weights_root, label):
    import torch
    da3 = ProfileDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                     eval_gt=False, process_res=336,
                     preprocess=label)
    by_anchor = {"geo": da3, "sem": da3}
    t_w = time.perf_counter()
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    # ego 에셋 첫 로딩이 첫 변형 렌더 시간에 섞이지 않게
    # 워밍업에서 렌더까지 한 번 돌린다.
    render_timed(da3, _p, _c)
    warmup_s = time.perf_counter() - t_w
    da3.reset_timers()
    rows, imgs = [], {}
    t0 = time.perf_counter()
    for run, idx in PAIRS:
        tc = time.perf_counter()
        points, colors, gt, used, extra = collect_variant(
            data_root, run, idx, by_anchor, "geo_both")
        collect_s = time.perf_counter() - tc
        accounted = sum(np.sum(da3.timers[s]) for s in
                        ("decode", "unfold_batch", "preprocess",
                         "forward", "depth_post", "fused"))
        # collect_rest는 쌍마다 누적 차분으로 계산한다
        img, cov = render_timed(da3, points, colors)
        m = image_metrics(img, gt, img)
        rows.append({"id": f"{run}_{idx}",
                     "ssim": round(m["ssim_gt"], 4),
                     "coverage": round(cov, 4),
                     "collect_s": round(collect_s, 3)})
        imgs[f"{run}_{idx}"] = (gt, img)
        da3.timers["_accounted"] = accounted
    elapsed = time.perf_counter() - t0
    stages = stage_summary(da3, 35)
    known = sum(stages[s]["total_s"] for s in
                ("decode", "unfold_batch", "preprocess", "forward",
                 "depth_post", "fused", "render_splat", "render_ego",
                 "render_hole"))
    stages["collect_rest"] = {
        "total_s": round(elapsed - known, 3),
        "per_unique_frame_ms": round((elapsed - known) / 35 * 1000, 1),
        "calls": len(PAIRS)}
    result = {
        "ssim_mean": round(float(np.mean([r["ssim"] for r in rows])), 4),
        "coverage_mean": round(float(np.mean(
            [r["coverage"] for r in rows])), 4),
        "elapsed_7pairs_s": round(elapsed, 1),
        "per_unique_frame_s": round(elapsed / 35, 3),
        "per_keyframe_s": round(elapsed / len(PAIRS), 3),
        "infer_ms_median": round(float(np.median(da3.infer_ms)), 1),
        "warmup_s": round(warmup_s, 1),
        "stages": stages,
        "rows": rows}
    print(label, json.dumps(result), flush=True)
    del da3
    torch.cuda.empty_cache()
    return result, imgs


def equivalence(data_root, weights_root):
    """같은 프레임 전처리 텐서·깊이 차이 (cpu vs gpu 변형)."""
    import torch
    frame_dir = os.path.join(data_root, "town15_clear",
                             "frame_000260")
    tensors, depths = {}, {}
    for label in ("cpu_batch", "gpu_area", "gpu_bilinear"):
        da3 = ProfileDa3(os.path.join(weights_root, "DA3-BASE"),
                         "geo", eval_gt=False, process_res=336,
                         preprocess=label)
        da3.preload_frame(frame_dir)
        tensors[label] = da3.last_batch_tensor.float().cpu().numpy()
        depths[label] = np.stack(
            [p for n in CAMERAS for p in
             da3._batch_preds[(da3.night_tone, frame_dir, n)]])
        del da3
        torch.cuda.empty_cache()
    out = {"tensor_shape": list(tensors["cpu_batch"].shape)}
    for label in ("gpu_area", "gpu_bilinear"):
        td = np.abs(tensors[label] - tensors["cpu_batch"])
        dd = np.abs(depths[label] - depths["cpu_batch"])
        rel = dd / np.maximum(np.abs(depths["cpu_batch"]), 1e-6)
        out[label] = {
            "tensor_max_abs": round(float(td.max()), 5),
            "tensor_mean_abs": round(float(td.mean()), 6),
            "depth_max_abs_m": round(float(dd.max()), 4),
            "depth_mean_abs_m": round(float(dd.mean()), 5),
            "depth_rel_mean": round(float(rel.mean()), 5),
            "depth_rel_p99": round(float(np.percentile(rel, 99)), 5)}
    print("equivalence", json.dumps(out), flush=True)
    return out


def profile_one(data_root, weights_root, label="gpu_area"):
    """키프레임 1장 cProfile 상위 함수 (구성·렌더 병목)."""
    import torch
    da3 = ProfileDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                     eval_gt=False, process_res=336,
                     preprocess=label)
    by_anchor = {"geo": da3, "sem": da3}
    collect_variant(data_root, "town15_clear", 100, by_anchor,
                    "geo_both")  # 워밍업
    pr = cProfile.Profile()
    pr.enable()
    points, colors, gt, used, extra = collect_variant(
        data_root, "town15_clear", 260, by_anchor, "geo_both")
    img, cov = render_timed(da3, points, colors)
    pr.disable()
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(28)
    text = s.getvalue()
    print(text, flush=True)
    del da3
    torch.cuda.empty_cache()
    return text


def run_video(data_root, weights_root, out, label):
    da3 = ProfileDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                     eval_gt=False, process_res=336,
                     preprocess=label)
    by_anchor = {"geo": da3, "sem": da3}
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render_timed(da3, _p, _c)
    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt, used, extra = collect_variant(
            data_root, "town15_clear", idx, by_anchor, "geo_both")
        img, cov = render_timed(da3, points, colors)
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        ssims.append(image_metrics(img, gt, img)["ssim_gt"])
        frames.append(np.concatenate([gt, img], axis=1))
    elapsed = time.perf_counter() - t0
    import cv2
    h, w = frames[0].shape[:2]
    path = os.path.join(out, f"town15_clear_gt_vs_{label}.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    info = {"variant": label, "frames": len(frames),
            "ssim_mean_ema05": round(float(np.mean(ssims)), 4),
            "elapsed_s": round(elapsed, 1),
            "per_keyframe_s": round(elapsed / len(frames), 3),
            "video": os.path.basename(path)}
    print("video", json.dumps(info), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--weights-root", default=os.path.expanduser(
        "~/carla-work/da3-weights"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()

    results = {"equivalence": equivalence(args.data_root,
                                          args.weights_root)}
    sheets = {}
    for label in ("cpu_batch", "gpu_area", "gpu_bilinear"):
        if args.only and label not in args.only.split(","):
            continue
        results[label], sheets[label] = run_variant(
            args.data_root, args.weights_root, label)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    if {"cpu_batch", "gpu_area", "gpu_bilinear"} <= set(sheets):
        sel = ["town15_clear_260", "town10_rain_320",
               "town12_clear_55"]
        cols = [("GT", None), ("cpu_batch", "cpu_batch"),
                ("gpu_area", "gpu_area"),
                ("gpu_bilinear", "gpu_bilinear")]
        W, H = 512, 288
        sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                          (15, 15, 15))
        draw = ImageDraw.Draw(sheet)
        for r, pid in enumerate(sel):
            for c, (lab, key) in enumerate(cols):
                gt, img = sheets["cpu_batch"][pid]
                arr = gt if key is None else sheets[key][pid][1]
                x, y = c * W, r * (H + 22)
                sheet.paste(Image.fromarray(arr).resize((W, H)),
                            (x, y + 22))
                draw.text((x + 6, y + 5), f"{pid} {lab}",
                          fill=(255, 255, 255))
        sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
                   quality=88)

    prof = profile_one(args.data_root, args.weights_root)
    with open(os.path.join(args.out, "profile.txt"), "w") as f:
        f.write(prof)
    results["video"] = run_video(args.data_root, args.weights_root,
                                 args.out, "gpu_area")
    results["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in results.items()
                      if k in ("equivalence", "video",
                               "peak_vram_mib")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
