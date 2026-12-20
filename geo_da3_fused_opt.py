#!/usr/bin/env python3
"""DA3 추론·깊이 합성 추가 최적화 (2026-12-20, Lee 결정).

현재 기본 batch_base336(어안 4대 x 가상 핀홀 3뷰=12뷰 B 차원
배치)+gpu_area(GPU 전처리)+gpu 깊이 합성에서 남은 병목은
DA3(Depth Anything 3, 깊이 추정 모델) 추론 약 123ms와
깊이 합성 약 96ms(고유 프레임당)다.

사전 실측(같은 배치 입력 반복):
- autocast fp16/bf16(반정밀도 자동 변환)과 TF32는 효과 없음
  (123ms 그대로, 깊이 동일). 모델 내부가 float32로 돈다.
- torch.compile(모델 그래프를 미리 컴파일해 커널을 합치는
  방식)을 forward에 직접 걸면 122.9->91.5ms, 깊이 상대
  차이 평균 0.096%/p99 0.44%. 예전 compile 무효는
  inference() 경로를 가로채지 못해서였다.

합성 하위 프로파일(카메라당): 공동 정렬 9.8ms, 앵커
1.81ms/뷰, 독립 정렬 1.86ms/뷰, 나머지(누적·색상·복사)
약 4ms. 공동 정렬은 float64 설계행렬(지면 최대 6000행/뷰
+겹침 행)과 IRLS(반복 재가중 최소제곱) 4회가 본체다.

변형 (같은 7쌍, short 0.4초 누적, harmonic_fast):
- base: 현행 기본 재현
- compile: DA3 forward torch.compile
- fused_fast: 합성 float32 + 표본 축소(앵커 ::4, 독립
  정렬 상한 4000, 공동 지면 상한 1500/뷰, 겹침 상한
  4000/쌍) + IRLS 2회 + 누적 float32
- combo: compile + fused_fast
- compile_small: DA3-SMALL + compile (품질 교환 대조)

영상은 combo로 town15 맑음 키프레임 25장 GT|결과 2분할
ema05다.
"""
import argparse
import json
import logging
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

from da3_depth import CAMERAS
from da3_joint import PRIMARY_LAMBDA
from da3_multiview import TARGET_H, TARGET_W
from geo_da3 import image_metrics
from geo_fused_gpu import PAIRS
from geo_night_tone import apply_tone
from geo_nosem import Da3DepthMode, collect_variant, render, \
    stride_step

VARIANTS = ("base", "compile", "fused_fast", "combo",
            "compile_small")


class OptDa3(Da3DepthMode):
    """추론 compile / 합성 fast 교체 + 단계 타이머."""

    def __init__(self, *a, compile_model=False, fused_fast=False,
                 **kw):
        super().__init__(*a, **kw)
        self.fused_fast = fused_fast
        self.timers = {"preload": [], "fused": []}
        if compile_model:
            import torch
            self._raw_model = self.model
            self.model = torch.compile(self.model)

    def reset_timers(self):
        self.timers = {"preload": [], "fused": []}
        self.infer_ms.clear()

    def preload_frame(self, frame_dir):
        t0 = time.perf_counter()
        super().preload_frame(frame_dir)
        self.timers["preload"].append(time.perf_counter() - t0)

    def fused_depth(self, frame_dir, name):
        t0 = time.perf_counter()
        out = super().fused_depth(frame_dir, name)
        self.timers["fused"].append(time.perf_counter() - t0)
        return out

    # --- fused_fast: 앵커 표본 ::4 ---
    def _anchor_mask_gpu(self, pred, cos_axis, ground_t):
        if not self.fused_fast:
            return super()._anchor_mask_gpu(pred, cos_axis,
                                            ground_t)
        torch = self.torch
        valid = (torch.isfinite(pred) & torch.isfinite(ground_t)
                 & (pred > 0) & (cos_axis > 0.2)
                 & (ground_t > 2) & (ground_t < 25))
        mask = torch.zeros_like(valid)
        if int(valid.sum()) < 50:
            return mask
        sub = torch.zeros_like(valid)
        sub[::4, ::4] = valid[::4, ::4]
        log_sub = torch.log(ground_t[sub] * cos_axis[sub]
                            / pred[sub])
        lo = float(torch.quantile(log_sub, 0.01))
        hi = float(torch.quantile(log_sub, 0.99))
        edges = np.arange(lo, hi + 0.05, 0.05)
        if len(edges) < 2:
            return mask
        hist = torch.histc(log_sub, bins=len(edges) - 1,
                           min=float(edges[0]),
                           max=float(edges[-1]))
        threshold = max(0.3 * float(hist.max()), 5)
        first = int(torch.argmax((hist >= threshold).int()))
        in_peak = (log_sub >= float(edges[first])) & \
            (log_sub < float(edges[first]) + 0.2)
        center = float(torch.median(log_sub[in_peak]))
        ratio = ground_t * cos_axis / pred
        return valid & (ratio > math.exp(center - 0.35)) & \
            (ratio < math.exp(center + 0.35))

    # --- fused_fast: 독립 정렬 상한 4000, float32 lstsq ---
    def _align_gpu(self, pred, cos_axis, ground_t, mask):
        if not self.fused_fast:
            return super()._align_gpu(pred, cos_axis, ground_t,
                                      mask)
        torch = self.torch
        idx = torch.nonzero(mask.ravel()).ravel()
        if len(idx) > 4000:
            idx = idx[::stride_step(len(idx), 4000)]
        p = pred.ravel()[idx]
        c = cos_axis.ravel()[idx]
        g = ground_t.ravel()[idx]
        ok = torch.isfinite(p) & torch.isfinite(g) & (p > 0) \
            & (c > 0.2)
        p, c, g = p[ok], c[ok], g[ok]
        if len(p) < 10:
            return 1.0, 0.0
        a0 = torch.median(g * c) / torch.clamp(torch.median(p),
                                               min=1e-9)
        resid = torch.abs(a0 * p / c - g)
        keep = resid < torch.clamp(3.0 * torch.median(resid),
                                   min=0.5)
        A = torch.stack([p[keep] / c[keep], 1.0 / c[keep]], dim=1)
        sol = torch.linalg.lstsq(A, g[keep][:, None]).solution
        return float(sol[0]), float(sol[1])

    # --- fused_fast: 공동 정렬 float32·표본 축소·IRLS 2회 ---
    def _joint_gpu(self, preds, geoms, masks, indep_params,
                   pairs):
        if not self.fused_fast:
            return super()._joint_gpu(preds, geoms, masks,
                                      indep_params, pairs)
        torch = self.torch
        n_view = len(preds)
        ground = []
        for v in range(n_view):
            gt = geoms[v]["ground_t"]
            mask = (masks[v] & torch.isfinite(gt) & (gt > 2)
                    & (gt < 25) & (preds[v] > 0)
                    & (geoms[v]["cos"] > 0.2))
            idx = torch.nonzero(mask.ravel()).ravel()
            if len(idx) > 1500:
                idx = idx[::stride_step(len(idx), 1500)]
            ground.append((preds[v].ravel()[idx],
                           geoms[v]["cos"].ravel()[idx],
                           gt.ravel()[idx]))
        n_ground = sum(len(g[0]) for g in ground)
        pred_sub = [preds[v][::4, ::4].ravel()
                    for v in range(n_view)]
        depth_sub = []
        for v in range(n_view):
            a, b = indep_params[v]
            depth_sub.append(
                ((a * preds[v][::4, ::4] + b)
                 / torch.clamp(geoms[v]["cos"][::4, ::4],
                               min=0.05)).ravel())
        ov_blocks = []
        for pair in pairs:
            i, j = pair["i"], pair["j"]
            di = depth_sub[i][pair["idx_i"]]
            dj = depth_sub[j][pair["idx_j"]]
            ok = (pred_sub[i][pair["idx_i"]] > 0) \
                & (pred_sub[j][pair["idx_j"]] > 0) \
                & (pair["cos_i"] > 0.5) & (pair["cos_j"] > 0.5) \
                & torch.isfinite(di) & torch.isfinite(dj) \
                & (di > 0.5) & (di < 40) & (dj > 0.5) \
                & (dj < 40)
            ratio = di / dj
            ok = ok & (ratio >= 0.5) & (ratio <= 2.0)
            idx = torch.nonzero(ok).ravel()
            if len(idx) == 0:
                continue
            if len(idx) > 4000:
                idx = idx[::stride_step(len(idx), 4000)]
            ii, jj = pair["idx_i"][idx], pair["idx_j"][idx]
            ov_blocks.append({
                "i": i, "j": j,
                "p_i": pred_sub[i][ii], "c_i": pair["cos_i"][idx],
                "p_j": pred_sub[j][jj], "c_j": pair["cos_j"][idx],
                "d_ref": torch.sqrt(di[idx] * dj[idx]),
                "w": (pair["cos_i"][idx]
                      * pair["cos_j"][idx]) ** 2,
            })
        n_ov = sum(len(b["w"]) for b in ov_blocks)
        if n_ov and PRIMARY_LAMBDA > 0:
            w_sum = float(sum(float(b["w"].sum())
                              for b in ov_blocks))
            overlap_scale = math.sqrt(PRIMARY_LAMBDA * n_ground
                                      / w_sum)
        else:
            overlap_scale = 0.0
        rows = n_ground + (n_ov if overlap_scale > 0 else 0)
        design = torch.zeros((rows, 2 * n_view),
                             dtype=torch.float32, device="cuda")
        rhs = torch.zeros(rows, dtype=torch.float32,
                          device="cuda")
        base_w = torch.zeros(rows, dtype=torch.float32,
                             device="cuda")
        pos = 0
        for v, (p, c, t) in enumerate(ground):
            n = len(p)
            if n == 0:
                continue
            design[pos:pos + n, 2 * v] = p / (c * t)
            design[pos:pos + n, 2 * v + 1] = 1.0 / (c * t)
            rhs[pos:pos + n] = 1.0
            base_w[pos:pos + n] = 1.0
            pos += n
        if overlap_scale > 0:
            for b in ov_blocks:
                n = len(b["w"])
                sl = slice(pos, pos + n)
                design[sl, 2 * b["i"]] = \
                    b["p_i"] / (b["c_i"] * b["d_ref"])
                design[sl, 2 * b["i"] + 1] = \
                    1.0 / (b["c_i"] * b["d_ref"])
                design[sl, 2 * b["j"]] = \
                    -b["p_j"] / (b["c_j"] * b["d_ref"])
                design[sl, 2 * b["j"] + 1] = \
                    -1.0 / (b["c_j"] * b["d_ref"])
                base_w[sl] = (overlap_scale ** 2) * b["w"]
                pos += n
        theta0 = torch.tensor(
            [v for pair in indep_params for v in pair],
            dtype=torch.float32, device="cuda")
        theta = theta0.clone()
        scale = torch.tensor(
            [max(abs(a), 0.1) if k % 2 == 0 else 1.0
             for k, a in enumerate(theta0.tolist())],
            dtype=torch.float32, device="cuda")
        prior_weight = 50.0
        prior_diag = prior_weight / scale ** 2
        for _ in range(2):
            resid = design @ theta - rhs
            huber = torch.where(
                resid.abs() <= 0.2, torch.ones_like(resid),
                0.2 / torch.clamp(resid.abs(), min=1e-9))
            w = base_w * huber
            ata = design.T @ (design * w[:, None])
            aty = design.T @ (w * rhs)
            ata[range(len(theta)), range(len(theta))] += prior_diag
            aty = aty + prior_weight * theta0 / scale ** 2
            theta = torch.linalg.solve(ata, aty)
        vals = theta.tolist()
        return [(float(vals[2 * v]), float(vals[2 * v + 1]))
                for v in range(n_view)]

    # --- fused_fast: 누적 float32 ---
    def _fused_gpu(self, frame_dir, name):
        if not self.fused_fast:
            return super()._fused_gpu(frame_dir, name)
        torch = self.torch
        import torch.nn.functional as F
        img = self._img_cache.pop((frame_dir, name), None)
        if img is None:
            img = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png"))
                .convert("RGB"))
        if self.night_tone != "identity":
            img = apply_tone(img, self.night_tone)
        x = torch.from_numpy(np.ascontiguousarray(img)).cuda()
        x = x.permute(2, 0, 1)[None].float()
        small = F.interpolate(x, size=(TARGET_H, TARGET_W),
                              mode="bilinear",
                              align_corners=False,
                              antialias=True)[0]
        self._rgb_small_cache[(frame_dir, name)] = (
            small.permute(1, 2, 0).round().clamp(0, 255)
            .to(torch.uint8).cpu().numpy())
        key = (self.night_tone, frame_dir, name)
        if key not in self._gpu_preds:
            self._batch_predict(frame_dir, [name])
        preds_t = self._gpu_preds[key]
        geoms, pairs = self._geometry(name, img.shape)
        preds = [preds_t[v] for v in range(len(self.views))]
        masks, indep_params, anchor_frac = [], [], []
        for v in range(len(self.views)):
            mask = self._anchor_mask_gpu(
                preds[v], geoms[v]["cos"],
                geoms[v]["ground_t"])
            masks.append(mask)
            anchor_frac.append(float(mask.float().mean()))
            indep_params.append(self._align_gpu(
                preds[v], geoms[v]["cos"],
                geoms[v]["ground_t"], mask))
        params = self._joint_gpu(preds, geoms, masks,
                                 indep_params, pairs)
        acc = torch.zeros(TARGET_H * TARGET_W,
                          dtype=torch.float32, device="cuda")
        wsum = torch.zeros_like(acc)
        for v in range(len(self.views)):
            a, b = params[v]
            depth = ((a * preds[v] + b)
                     / torch.clamp(geoms[v]["cos"], min=0.05))
            valid = ((depth > 0.1) & (depth < 60)).ravel()
            lin = geoms[v]["fuse_lin"][valid]
            weight = geoms[v]["fuse_weight"][valid]
            acc.index_add_(0, lin,
                           weight * torch.log(
                               depth.ravel()[valid]))
            wsum.index_add_(0, lin, weight)
        fused_t = torch.full_like(acc, float("nan"))
        ok = wsum > 0
        fused_t[ok] = torch.exp(acc[ok] / wsum[ok])
        fused = fused_t.reshape(TARGET_H,
                                TARGET_W).cpu().numpy()
        stats = {"anchor_frac_mean": float(np.mean(anchor_frac)),
                 "coverage": float(np.mean(np.isfinite(fused)))}
        return fused, stats


def make_da3(weights_root, variant):
    model = "DA3-SMALL" if variant == "compile_small" \
        else "DA3-BASE"
    return OptDa3(os.path.join(weights_root, model), "geo",
                  eval_gt=False,
                  compile_model=variant in ("compile", "combo",
                                            "compile_small"),
                  fused_fast=variant in ("fused_fast", "combo"))


def run_variant(data_root, weights_root, variant):
    import torch
    da3 = make_da3(weights_root, variant)
    by_anchor = {"geo": da3, "sem": da3}
    t_w = time.perf_counter()
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    # 렌더(Triton 커널 첫 컴파일 포함)까지 워밍업해야 첫 변형
    # elapsed에 컴파일 시간이 섞이지 않는다.
    render(_p, _c, modes=("soft_r2",))
    warmup_s = time.perf_counter() - t_w
    da3.reset_timers()
    rows, imgs = [], {}
    t0 = time.perf_counter()
    for run, idx in PAIRS:
        points, colors, gt, _used, _extra = collect_variant(
            data_root, run, idx, by_anchor, "geo_both")
        img, cov = render(points, colors,
                          modes=("soft_r2",))["soft_r2"]
        m = image_metrics(img, gt, img)
        rows.append({"id": f"{run}_{idx}",
                     "ssim": round(m["ssim_gt"], 4),
                     "coverage": round(cov, 4)})
        imgs[f"{run}_{idx}"] = (gt, img)
    elapsed = time.perf_counter() - t0
    # 고유 프레임 35장(쌍당 5장, 겹침 없음)
    result = {
        "ssim_mean": round(float(np.mean(
            [r["ssim"] for r in rows])), 4),
        "coverage_mean": round(float(np.mean(
            [r["coverage"] for r in rows])), 4),
        "elapsed_7pairs_s": round(elapsed, 1),
        "per_unique_frame_s": round(elapsed / 35, 3),
        "infer_ms_per_frame": round(
            float(np.median(da3.infer_ms)) * 12, 1),
        "preload_ms_per_frame": round(
            float(np.median(da3.timers["preload"])) * 1000, 1),
        "fused_ms_per_frame": round(
            float(np.sum(da3.timers["fused"])) / 35 * 1000, 1),
        "warmup_s": round(warmup_s, 1),
        "rows": rows}
    print(variant, json.dumps(result), flush=True)
    del da3
    torch.cuda.empty_cache()
    return result, imgs


def run_video(data_root, weights_root, out, variant="combo"):
    """town15 맑음 250~298 간격2 25장 GT|결과 ema05 영상."""
    da3 = make_da3(weights_root, variant)
    by_anchor = {"geo": da3, "sem": da3}
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
    render(_p, _c, modes=("soft_r2",))
    da3.reset_timers()
    frames, ssims = [], []
    prev = None
    t0 = time.perf_counter()
    for idx in range(250, 300, 2):
        points, colors, gt, _u, _e = collect_variant(
            data_root, "town15_clear", idx, by_anchor,
            "geo_both")
        img, _cov = render(points, colors,
                           modes=("soft_r2",))["soft_r2"]
        if prev is not None:
            img = (0.5 * img.astype(np.float32)
                   + 0.5 * prev.astype(np.float32)).astype(np.uint8)
        prev = img
        ssims.append(image_metrics(img, gt, img)["ssim_gt"])
        frames.append(np.concatenate([gt, img], axis=1))
    elapsed = time.perf_counter() - t0
    import cv2
    h, w = frames[0].shape[:2]
    path = os.path.join(out, f"town15_clear_gt_vs_{variant}.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    info = {"variant": variant, "frames": len(frames),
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
    ap.add_argument("--video-variant", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    if args.video_variant:
        info = run_video(args.data_root, args.weights_root,
                         args.out, args.video_variant)
        with open(os.path.join(args.out, "video.json"), "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        return
    results, sheets = {}, {}
    for variant in VARIANTS:
        if args.only and variant not in args.only.split(","):
            continue
        results[variant], sheets[variant] = run_variant(
            args.data_root, args.weights_root, variant)
        prev_path = os.path.join(args.out, "metrics.json")
        merged = {}
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                merged = json.load(f)
        merged.update(results)
        merged["peak_vram_mib"] = \
            torch.cuda.max_memory_allocated() // 1048576
        with open(prev_path, "w") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
    if not {"base", "combo"} <= set(sheets):
        print(json.dumps(results, ensure_ascii=False))
        return
    sel = ["town15_clear_260", "town10_rain_320",
           "town12_clear_55"]
    cols = [("GT", None), ("base", "base"), ("combo", "combo")]
    if "compile_small" in sheets:
        cols.append(("compile_small", "compile_small"))
    W, H = 512, 288
    sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (lab, key) in enumerate(cols):
            gt, img = sheets["base"][pid]
            arr = gt if key is None else sheets[key][pid][1]
            sheet.paste(Image.fromarray(arr).resize((W, H)),
                        (c * W, r * (H + 22) + 22))
            draw.text((c * W + 6, r * (H + 22) + 5),
                      f"{pid} {lab}", fill=(255, 255, 0))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
               quality=88)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
