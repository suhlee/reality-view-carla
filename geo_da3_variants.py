#!/usr/bin/env python3
"""DA3 수집 변형 측정 (2026-12-20): 전개 해상도/process_res/뷰 수/
half precision의 속도와 기준선 대비 합성 깊이 차이.

기준선: 전개 640x480, process_res 504(당시 기본, 명시), 뷰
center/left/right. 이후 2026-12-20 Lee 결정으로 기본값은
336으로 확정됐고, 이 스크립트는 당시 비교 재현을 위해
504를 명시한다.
"""
import argparse
import json
import logging
import os
import time

import numpy as np
from PIL import Image

logging.disable(logging.WARNING)

from da3_depth import CAMERAS
from da3_joint import PRIMARY_LAMBDA, aligned_depth, joint_align
from da3_multiview import VIEWS, align_depth_z, fuse_depths, unfold_view
from geo_da3 import LSS_VIEWS
from geo_nosem import Da3DepthMode, geometric_anchor_mask


class VariantDa3(Da3DepthMode):
    def __init__(self, model_path, unfold_w=640, unfold_h=480,
                 process_res=504, views=None):
        super().__init__(model_path, "geo", eval_gt=False)
        self.unfold_w, self.unfold_h = unfold_w, unfold_h
        self.process_res = process_res
        self.views = views or LSS_VIEWS

    def _run(self, arr):
        self.torch.cuda.synchronize()
        t0 = time.time()
        with self.torch.no_grad():
            pred = self.model.inference([arr],
                                        process_res=self.process_res)
        self.torch.cuda.synchronize()
        self.infer_ms.append((time.time() - t0) * 1000)
        d = np.asarray(pred.depth[0], dtype=np.float32)
        if d.shape != arr.shape[:2]:
            d = np.asarray(Image.fromarray(d).resize(
                (arr.shape[1], arr.shape[0]), Image.BILINEAR))
        return d

    def fused_one(self, frame_dir, name):
        img = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        view_data, indep_params, views = [], [], []
        for view_name in self.views:
            view = unfold_view(img, None, name, *VIEWS[view_name],
                               out_w=self.unfold_w, out_h=self.unfold_h)
            pred = self._run(view["image"])
            cos_axis = view["cos_axis"]
            mask = geometric_anchor_mask(pred, cos_axis,
                                         view["ground_t"])
            m, aligned = align_depth_z(pred, cos_axis,
                                       view["ground_t"], mask,
                                       eval_metrics=False)
            indep_params.append((m["scale"], m["shift"]))
            view_data.append({
                "pred": pred, "cos_axis": cos_axis,
                "ground_t": view["ground_t"], "ground_mask": mask,
                "src_index": view["src_v"] * 640 + view["src_u"],
                "indep_depth": aligned})
            views.append(view)
        params, _ = joint_align(view_data, indep_params, PRIMARY_LAMBDA)
        entries = [(view, aligned_depth(vd["pred"], vd["cos_axis"], p))
                   for view, vd, p in zip(views, view_data, params)]
        fused, _ = fuse_depths(entries, need_count=False)
        return fused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work/geo-nosem-data"))
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    frames = [("town15_clear", 260), ("town10_rain", 320),
              ("town12_clear", 55)]
    variants = [
        ("base_640x480_p504_v3", {"process_res": 504}),
        ("unfold504x378", {"unfold_w": 504, "unfold_h": 378}),
        ("unfold448x336", {"unfold_w": 448, "unfold_h": 336}),
        ("process392", {"process_res": 392}),
        ("process336", {"process_res": 336}),
        ("views_left_right", {"views": ["left", "right"]}),
        ("views_center", {"views": ["center"]}),
    ]
    results = {}
    base_depths = None
    for label, kw in variants:
        da3 = VariantDa3(args.model, **kw)
        # 워밍업
        run, idx = frames[0]
        da3.fused_one(os.path.join(args.data_root, run,
                                   f"frame_{idx:06d}"), "front")
        depths, times = {}, []
        for run, idx in frames:
            t0 = time.perf_counter()
            for name in CAMERAS:
                depths[(run, idx, name)] = da3.fused_one(
                    os.path.join(args.data_root, run,
                                 f"frame_{idx:06d}"), name)
            times.append(time.perf_counter() - t0)
        entry = {"mean_frame_s": round(float(np.mean(times)), 3),
                 "per_frame_s": [round(t, 3) for t in times]}
        if base_depths is None:
            base_depths = depths
        else:
            rel, cov = [], []
            for k, d in depths.items():
                b = base_depths[k]
                ok = np.isfinite(d) & np.isfinite(b) & (b > 0.5) & (b < 40)
                rel.append(np.median(np.abs(d[ok] - b[ok]) / b[ok]))
                cov.append(float(np.mean(np.isfinite(d))))
            entry["depth_median_rel_diff_vs_base"] = round(
                float(np.mean(rel)), 4)
            entry["coverage"] = round(float(np.mean(cov)), 4)
        results[label] = entry
        print(label, json.dumps(entry), flush=True)
        del da3
        import torch
        torch.cuda.empty_cache()
    # half precision (모델 가중치 fp16)
    da3 = VariantDa3(args.model)
    da3.model = da3.model.half()
    run, idx = frames[0]
    da3.fused_one(os.path.join(args.data_root, run,
                               f"frame_{idx:06d}"), "front")
    depths, times = {}, []
    for run, idx in frames:
        t0 = time.perf_counter()
        for name in CAMERAS:
            depths[(run, idx, name)] = da3.fused_one(
                os.path.join(args.data_root, run, f"frame_{idx:06d}"),
                name)
        times.append(time.perf_counter() - t0)
    rel = []
    for k, d in depths.items():
        b = base_depths[k]
        ok = np.isfinite(d) & np.isfinite(b) & (b > 0.5) & (b < 40)
        rel.append(np.median(np.abs(d[ok] - b[ok]) / b[ok]))
    results["half_fp16"] = {
        "mean_frame_s": round(float(np.mean(times)), 3),
        "depth_median_rel_diff_vs_base": round(float(np.mean(rel)), 4)}
    print("half_fp16", json.dumps(results["half_fp16"]), flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
