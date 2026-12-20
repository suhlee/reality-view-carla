#!/usr/bin/env python3
"""깊이 합성(fused) GPU화/부분표본화 실험 (2026-12-20, Lee 결정).

현재 기본 batch_base336+gpu_area에서 남은 병목은 깊이 합성
약 416ms/고유 프레임이다. 합성은 카메라마다 가상 핀홀 3뷰의
DA3 깊이를 받아 (1) 기하 지면 앵커 마스크, (2) 뷰별 독립
scale+shift 정렬, (3) 뷰 간 공동 정렬, (4) 어안 640x360으로
log 가중 합성을 한다. 전부 CPU numpy라 프레임마다 반복된다.

변형:
- cpu: 현행 기본 재현 (CPU 합성)
- gpu: 깊이 텐서를 GPU에 둔 채 앵커·정렬·공동 정렬·합성·
  색상 축소본까지 GPU 텐서 연산으로 수행. 겹침 대응 쌍은
  리그 기하 고정이라 카메라별로 한 번만 미리 계산한다.
  지면 샘플은 무작위 대신 결정적 간격 표본을 쓴다.
- cpu_sub2: CPU 합성을 2픽셀 간격 부분표본(320x240)으로 수행.

같은 7쌍(short 0.4초 누적, soft r2, harmonic_fast)에서
SSIM/커버리지와 단계별 시간을 잰다. 영상은 gpu 변형으로
town15 맑음 키프레임 25장 GT|결과 2분할 ema05.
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

import da3_multiview
from da3_depth import CAMERAS
from da3_joint import PRIMARY_LAMBDA, aligned_depth, joint_align
from da3_multiview import (TARGET_H, TARGET_W, VIEWS, align_depth_z,
                           fuse_depths, unfold_view)
from geo_da3 import image_metrics
from geo_ego import draw_ego_default
from geo_inpaint import fill_holes
from geo_night_tone import apply_tone
from geo_nosem import (Da3DepthMode, collect_variant,
                       geometric_anchor_mask, gpu_preprocess)
from geo_splat import splat_soft

PAIRS = [("town12_clear", 55), ("town15_clear", 10),
         ("town15_clear", 260), ("town15_clear", 495),
         ("town10_rain", 10), ("town10_rain", 320),
         ("town10_rain", 495)]
STAGES = ("decode", "unfold_batch", "preprocess", "forward",
          "depth_post", "fused", "collect_rest", "render_splat",
          "render_ego", "render_hole")
VARIANTS = ("cpu", "gpu", "cpu_sub2")


def stride_step(n, max_n):
    """n개를 max_n 이하로 줄이는 결정적 간격."""
    if n <= max_n:
        return 1
    return int(math.ceil(n / max_n))


def overlap_pairs(src_list):
    """뷰별 src_index(2D)에서 겹침 대응 쌍을 미리 계산한다.

    da3_joint.build_equations의 겹침 부분과 같은 규칙이다:
    4픽셀 간격 부분표본, 뷰마다 src 첫 관측만, 쌍마다 공통
    src의 부분표본 평탄 인덱스 (idx_i, idx_j)를 돌려준다.
    기하 고정이라 프레임과 무관하게 재사용할 수 있다.
    """
    per_view = []
    for src in src_list:
        sub = src[::4, ::4].ravel()
        uniq, first = np.unique(sub, return_index=True)
        per_view.append((uniq, first))
    pairs = []
    for i in range(len(src_list)):
        for j in range(i + 1, len(src_list)):
            src_i, first_i = per_view[i]
            src_j, first_j = per_view[j]
            _common, a, b = np.intersect1d(
                src_i, src_j, assume_unique=True,
                return_indices=True)
            pairs.append((i, j, first_i[a], first_j[b]))
    return pairs


class FusedDa3(Da3DepthMode):
    """합성 방식 교체 + 단계별 타이머. 전처리는 gpu_area 고정."""

    def __init__(self, *a, fused_mode="cpu", **kw):
        kw["batch"] = True
        kw["preprocess"] = "gpu_area"
        super().__init__(*a, **kw)
        if fused_mode not in VARIANTS:
            raise ValueError(fused_mode)
        self.fused_mode = fused_mode
        self.timers = {s: [] for s in STAGES}
        self._gpu_preds = {}
        self._geom_gpu = {}
        self._overlap_gpu = {}

    def reset_timers(self):
        self.timers = {s: [] for s in STAGES}
        self.infer_ms.clear()

    # --- 수집 (배치 추론) ---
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
                not in self._batch_preds
                and (self.night_tone, frame_dir, n)
                not in self._gpu_preds]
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
        batch = gpu_preprocess(self.torch, arrs,
                               self.process_res, self.preprocess)
        self.torch.cuda.synchronize()
        self.timers["preprocess"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model(batch, None, None, [], False, False,
                             "saddle_balanced")
        self.torch.cuda.synchronize()
        fwd = time.perf_counter() - t0
        self.timers["forward"].append(fwd)
        self.infer_ms.extend([fwd * 1000 / len(arrs)] * len(arrs))

        t0 = time.perf_counter()
        depth = out["depth"][:, 0].float()
        if self.fused_mode == "gpu":
            # 깊이를 GPU에 둔 채 전개 해상도로 확대한다
            # (CPU PIL 리사이즈 + 호스트 복사 제거).
            import torch.nn.functional as F
            if depth.shape[1:] != (self.unfold_h, self.unfold_w):
                depth = F.interpolate(
                    depth[:, None],
                    size=(self.unfold_h, self.unfold_w),
                    mode="bilinear", align_corners=False)[:, 0]
            depth = depth.contiguous()
            self.torch.cuda.synchronize()
            pos = 0
            for name in names:
                n = len(self.views)
                self._gpu_preds[(self.night_tone, frame_dir, name)] = \
                    depth[pos:pos + n]
                pos += n
        else:
            depth_np = depth.cpu().numpy()
            grouped = {name: [] for name in names}
            for name, arr, d in zip(owners, arrs, depth_np):
                if d.shape != arr.shape[:2]:
                    d = np.asarray(Image.fromarray(d).resize(
                        (arr.shape[1], arr.shape[0]), Image.BILINEAR))
                grouped[name].append(d.astype(np.float32))
            for name, preds in grouped.items():
                self._batch_preds[(self.night_tone, frame_dir,
                                   name)] = preds
        self.timers["depth_post"].append(time.perf_counter() - t0)

    def fused_depth(self, frame_dir, name):
        t0 = time.perf_counter()
        key = (self.anchor_mode, self.night_tone, frame_dir, name)
        if key in self._cache:
            result = self._cache[key]
        elif self.fused_mode == "gpu":
            result = self._fused_gpu(frame_dir, name)
            self._gpu_preds.pop((self.night_tone, frame_dir, name),
                                None)
            self._cache[key] = result
        elif self.fused_mode == "cpu_sub2":
            result = self._fused_cpu_sub2(frame_dir, name)
            self._batch_preds.pop((self.night_tone, frame_dir, name),
                                  None)
            self._cache[key] = result
        else:
            result = super().fused_depth(frame_dir, name)
        self.timers["fused"].append(time.perf_counter() - t0)
        return result

    # --- CPU 부분표본 합성 ---
    def _fused_cpu_sub2(self, frame_dir, name):
        img = self._img_cache.pop((frame_dir, name), None)
        if img is None:
            img = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        if self.night_tone != "identity":
            img = apply_tone(img, self.night_tone)
        self._rgb_small_cache[(frame_dir, name)] = np.asarray(
            Image.fromarray(img).resize((640, 360), Image.BILINEAR))
        view_data, indep_params, entries_meta = [], [], []
        anchor_frac = []
        for view_index, view_name in enumerate(self.views):
            view = unfold_view(img, None, name, *VIEWS[view_name],
                               out_w=self.unfold_w, out_h=self.unfold_h)
            pred = self._predict_view(frame_dir, name, view_index,
                                      view["image"])
            s = (slice(None, None, 2), slice(None, None, 2))
            pred_s = pred[s]
            cos_s = view["cos_axis"][s]
            gt_s = view["ground_t"][s]
            mask = geometric_anchor_mask(pred_s, cos_s, gt_s)
            anchor_frac.append(float(mask.mean()))
            m, aligned_sub = align_depth_z(
                pred_s, cos_s, gt_s, mask,
                eval_metrics=False, aligned_step=4)
            indep_params.append((m["scale"], m["shift"]))
            view_data.append({
                "pred": pred_s, "cos_axis": cos_s, "ground_t": gt_s,
                "ground_mask": mask,
                "src_index": (view["src_v"] * 640
                              + view["src_u"])[s],
                "indep_depth_sub": aligned_sub})
            entries_meta.append({
                "fuse_weight": view["fuse_weight"][s],
                "fuse_lin": view["fuse_lin"].reshape(
                    self.unfold_h, self.unfold_w)[s].ravel()})
        params, _diag = joint_align(view_data, indep_params,
                                    PRIMARY_LAMBDA)
        entries = [(meta, aligned_depth(vd["pred"], vd["cos_axis"], p))
                   for meta, vd, p in zip(entries_meta, view_data,
                                          params)]
        fused, _count = fuse_depths(entries, need_count=False)
        stats = {"anchor_frac_mean": float(np.mean(anchor_frac)),
                 "coverage": float(np.mean(np.isfinite(fused)))}
        return fused, stats

    # --- GPU 합성 ---
    def _geometry(self, name, img_shape):
        """카메라별 기하 텐서와 겹침 쌍 (한 번만 준비)."""
        if name in self._geom_gpu:
            return self._geom_gpu[name]
        torch = self.torch
        h, w = img_shape[:2]
        geoms = []
        for view_name in self.views:
            yaw, pitch = VIEWS[view_name]
            key = (name, yaw, pitch, self.unfold_w, self.unfold_h,
                   90.0, h, w)
            cached = da3_multiview._unfold_geom_cache.get(key)
            if cached is None:
                dummy = np.zeros((h, w, 3), dtype=np.uint8)
                unfold_view(dummy, None, name, yaw, pitch,
                            out_w=self.unfold_w, out_h=self.unfold_h)
                cached = da3_multiview._unfold_geom_cache[key]
            rest = cached[2]
            geoms.append({
                "cos": torch.from_numpy(
                    np.ascontiguousarray(rest["cos_axis"])).cuda(),
                "ground_t": torch.from_numpy(
                    np.ascontiguousarray(rest["ground_t"])).cuda(),
                "fuse_weight": torch.from_numpy(
                    np.ascontiguousarray(
                        rest["fuse_weight"])).cuda().ravel(),
                "fuse_lin": torch.from_numpy(
                    np.ascontiguousarray(
                        rest["fuse_lin"])).cuda(),
                "src_index": rest["src_v"] * 640 + rest["src_u"],
            })
        pairs = []
        for i, j, idx_i, idx_j in overlap_pairs(
                [g["src_index"] for g in geoms]):
            cos_i = geoms[i]["cos"][::4, ::4].ravel()
            cos_j = geoms[j]["cos"][::4, ::4].ravel()
            t_i = torch.from_numpy(idx_i.astype(np.int64)).cuda()
            t_j = torch.from_numpy(idx_j.astype(np.int64)).cuda()
            pairs.append({
                "i": i, "j": j, "idx_i": t_i, "idx_j": t_j,
                "cos_i": cos_i[t_i], "cos_j": cos_j[t_j],
            })
        out = (geoms, pairs)
        self._geom_gpu[name] = out
        return out

    def _anchor_mask_gpu(self, pred, cos_axis, ground_t):
        torch = self.torch
        valid = (torch.isfinite(pred) & torch.isfinite(ground_t)
                 & (pred > 0) & (cos_axis > 0.2)
                 & (ground_t > 2) & (ground_t < 25))
        mask = torch.zeros_like(valid)
        if int(valid.sum()) < 50:
            return mask
        sub = torch.zeros_like(valid)
        sub[::2, ::2] = valid[::2, ::2]
        log_sub = torch.log(ground_t[sub] * cos_axis[sub] / pred[sub])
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
        keep = valid & (ratio > math.exp(center - 0.35)) \
            & (ratio < math.exp(center + 0.35))
        return keep

    def _align_gpu(self, pred, cos_axis, ground_t, mask):
        torch = self.torch
        idx = torch.nonzero(mask.ravel()).ravel()
        if len(idx) > 20000:
            idx = idx[::stride_step(len(idx), 20000)]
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
        sol = torch.linalg.lstsq(A.double(),
                                 g[keep].double()[:, None]).solution
        return float(sol[0]), float(sol[1])

    def _joint_gpu(self, preds, geoms, masks, indep_params, pairs):
        torch = self.torch
        n_view = len(preds)
        ground = []
        for v in range(n_view):
            gt = geoms[v]["ground_t"]
            mask = (masks[v] & torch.isfinite(gt) & (gt > 2)
                    & (gt < 25) & (preds[v] > 0)
                    & (geoms[v]["cos"] > 0.2))
            idx = torch.nonzero(mask.ravel()).ravel()
            if len(idx) > 6000:
                idx = idx[::stride_step(len(idx), 6000)]
            ground.append((preds[v].ravel()[idx],
                           geoms[v]["cos"].ravel()[idx],
                           gt.ravel()[idx]))
        n_ground = sum(len(g[0]) for g in ground)

        # 겹침 항: 미리 계산한 대응 쌍에서 현재 깊이로 거른다.
        pred_sub = [preds[v][::4, ::4].ravel() for v in range(n_view)]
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
                & (di > 0.5) & (di < 40) & (dj > 0.5) & (dj < 40)
            ratio = di / dj
            ok = ok & (ratio >= 0.5) & (ratio <= 2.0)
            if not bool(ok.any()):
                continue
            ov_blocks.append({
                "i": i, "j": j,
                "p_i": pred_sub[i][pair["idx_i"]][ok],
                "c_i": pair["cos_i"][ok],
                "p_j": pred_sub[j][pair["idx_j"]][ok],
                "c_j": pair["cos_j"][ok],
                "d_ref": torch.sqrt(di[ok] * dj[ok]),
                "w": (pair["cos_i"][ok] * pair["cos_j"][ok]) ** 2,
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
        design = torch.zeros((rows, 2 * n_view), dtype=torch.float64,
                             device="cuda")
        rhs = torch.zeros(rows, dtype=torch.float64, device="cuda")
        base_w = torch.zeros(rows, dtype=torch.float64, device="cuda")
        pos = 0
        for v, (p, c, t) in enumerate(ground):
            n = len(p)
            if n == 0:
                continue
            design[pos:pos + n, 2 * v] = (p / (c * t)).double()
            design[pos:pos + n, 2 * v + 1] = (1.0 / (c * t)).double()
            rhs[pos:pos + n] = 1.0
            base_w[pos:pos + n] = 1.0
            pos += n
        if overlap_scale > 0:
            for b in ov_blocks:
                n = len(b["w"])
                sl = slice(pos, pos + n)
                design[sl, 2 * b["i"]] = (
                    b["p_i"] / (b["c_i"] * b["d_ref"])).double()
                design[sl, 2 * b["i"] + 1] = (
                    1.0 / (b["c_i"] * b["d_ref"])).double()
                design[sl, 2 * b["j"]] = (
                    -b["p_j"] / (b["c_j"] * b["d_ref"])).double()
                design[sl, 2 * b["j"] + 1] = (
                    -1.0 / (b["c_j"] * b["d_ref"])).double()
                base_w[sl] = (overlap_scale ** 2) * b["w"].double()
                pos += n

        theta0 = torch.tensor(
            [v for pair in indep_params for v in pair],
            dtype=torch.float64, device="cuda")
        theta = theta0.clone()
        scale = torch.tensor(
            [max(abs(a), 0.1) if k % 2 == 0 else 1.0
             for k, a in enumerate(theta0.tolist())],
            dtype=torch.float64, device="cuda")
        prior_weight = 50.0
        prior_diag = prior_weight / scale ** 2
        for _ in range(4):
            resid = design @ theta - rhs
            huber = torch.where(
                resid.abs() <= 0.2, torch.ones_like(resid),
                0.2 / torch.clamp(resid.abs(), min=1e-9))
            w = base_w * huber
            ata = design.T @ (design * w[:, None])
            aty = design.T @ (w * rhs)
            ata[range(len(theta)), range(len(theta))] += prior_diag
            aty = aty + prior_weight * theta0 / scale ** 2
            theta_new = torch.linalg.solve(ata, aty)
            if float((theta_new - theta).abs().max()) < 1e-10:
                theta = theta_new
                break
            theta = theta_new
        vals = theta.tolist()
        return [(float(vals[2 * v]), float(vals[2 * v + 1]))
                for v in range(n_view)]

    def _fused_gpu(self, frame_dir, name):
        torch = self.torch
        import torch.nn.functional as F
        img = self._img_cache.pop((frame_dir, name), None)
        if img is None:
            img = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        if self.night_tone != "identity":
            img = apply_tone(img, self.night_tone)
        # 색상 축소본도 GPU에서 만든다 (PIL 리사이즈 제거).
        x = torch.from_numpy(np.ascontiguousarray(img)).cuda()
        x = x.permute(2, 0, 1)[None].float()
        small = F.interpolate(x, size=(TARGET_H, TARGET_W),
                              mode="bilinear", align_corners=False,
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
                preds[v], geoms[v]["cos"], geoms[v]["ground_t"])
            masks.append(mask)
            anchor_frac.append(float(mask.float().mean()))
            indep_params.append(self._align_gpu(
                preds[v], geoms[v]["cos"], geoms[v]["ground_t"],
                mask))
        params = self._joint_gpu(preds, geoms, masks, indep_params,
                                 pairs)
        acc = torch.zeros(TARGET_H * TARGET_W, dtype=torch.float64,
                          device="cuda")
        wsum = torch.zeros_like(acc)
        for v in range(len(self.views)):
            a, b = params[v]
            depth = ((a * preds[v] + b)
                     / torch.clamp(geoms[v]["cos"], min=0.05))
            valid = ((depth > 0.1) & (depth < 60)).ravel()
            lin = geoms[v]["fuse_lin"][valid]
            weight = geoms[v]["fuse_weight"][valid].double()
            acc.index_add_(0, lin,
                           weight * torch.log(
                               depth.ravel()[valid].double()))
            wsum.index_add_(0, lin, weight)
        fused_t = torch.full_like(acc, float("nan"))
        ok = wsum > 0
        fused_t[ok] = torch.exp(acc[ok] / wsum[ok])
        fused = fused_t.reshape(TARGET_H, TARGET_W).cpu().numpy()
        stats = {"anchor_frac_mean": float(np.mean(anchor_frac)),
                 "coverage": float(np.mean(np.isfinite(fused)))}
        return fused, stats


def render_timed(da3, points, colors):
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
    da3 = FusedDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                   eval_gt=False, process_res=336, fused_mode=label)
    by_anchor = {"geo": da3, "sem": da3}
    t_w = time.perf_counter()
    _p, _c, _g, _u, _e = collect_variant(
        data_root, "town15_clear", 100, by_anchor, "geo_both")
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
        img, cov = render_timed(da3, points, colors)
        m = image_metrics(img, gt, img)
        rows.append({"id": f"{run}_{idx}",
                     "ssim": round(m["ssim_gt"], 4),
                     "coverage": round(cov, 4),
                     "collect_s": round(collect_s, 3)})
        imgs[f"{run}_{idx}"] = (gt, img)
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
    """같은 프레임 합성 깊이 차이 (cpu vs gpu / cpu_sub2)."""
    import torch
    frame_dir = os.path.join(data_root, "town15_clear",
                             "frame_000260")
    fused = {}
    for label in VARIANTS:
        da3 = FusedDa3(os.path.join(weights_root, "DA3-BASE"),
                       "geo", eval_gt=False, process_res=336,
                       fused_mode=label)
        da3.preload_frame(frame_dir)
        fused[label] = {n: da3.fused_depth(frame_dir, n)[0]
                        for n in CAMERAS}
        del da3
        torch.cuda.empty_cache()
    out = {}
    for label in ("gpu", "cpu_sub2"):
        rels, covs = [], []
        for n in CAMERAS:
            a, b = fused["cpu"][n], fused[label][n]
            both = np.isfinite(a) & np.isfinite(b)
            rels.append(np.abs(a[both] - b[both])
                        / np.maximum(np.abs(a[both]), 1e-6))
            covs.append((float(np.mean(np.isfinite(a))),
                         float(np.mean(np.isfinite(b)))))
        rel = np.concatenate(rels)
        out[label] = {
            "depth_rel_mean": round(float(rel.mean()), 5),
            "depth_rel_p99": round(float(np.percentile(rel, 99)), 5),
            "coverage_cpu": round(float(np.mean(
                [c[0] for c in covs])), 4),
            "coverage_variant": round(float(np.mean(
                [c[1] for c in covs])), 4)}
    print("equivalence", json.dumps(out), flush=True)
    return out


def run_video(data_root, weights_root, out, label="gpu"):
    da3 = FusedDa3(os.path.join(weights_root, "DA3-BASE"), "geo",
                   eval_gt=False, process_res=336, fused_mode=label)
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
    path = os.path.join(out, f"town15_clear_gt_vs_{label}_fused.mp4")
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
    for label in VARIANTS:
        if args.only and label not in args.only.split(","):
            continue
        results[label], sheets[label] = run_variant(
            args.data_root, args.weights_root, label)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    if set(VARIANTS) <= set(sheets):
        sel = ["town15_clear_260", "town10_rain_320",
               "town12_clear_55"]
        cols = [("GT", None), ("cpu", "cpu"), ("gpu", "gpu"),
                ("cpu_sub2", "cpu_sub2")]
        W, H = 512, 288
        sheet = Image.new("RGB", (W * len(cols), (H + 22) * len(sel)),
                          (15, 15, 15))
        draw = ImageDraw.Draw(sheet)
        for r, pid in enumerate(sel):
            for c, (lab, key) in enumerate(cols):
                gt, img = sheets["cpu"][pid]
                arr = gt if key is None else sheets[key][pid][1]
                x, y = c * W, r * (H + 22)
                sheet.paste(Image.fromarray(arr).resize((W, H)),
                            (x, y + 22))
                draw.text((x + 6, y + 5), f"{pid} {lab}",
                          fill=(255, 255, 255))
        sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
                   quality=88)

    results["video"] = run_video(args.data_root, args.weights_root,
                                 args.out, "gpu")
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
