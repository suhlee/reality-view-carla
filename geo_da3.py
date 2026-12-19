#!/usr/bin/env python3
"""기하 재투영 DA3 추정 깊이 검증 (2026-12-19, Lee 결정).

기하 재투영(2026-12-18)은 CARLA 정답 깊이라 상한이었다. 여기서는
같은 7쌍 구성으로 재수집한 프레임에서 정답 깊이를 DA3(Depth
Anything 3) 추정 깊이로 교체해 하락폭을 잰다.

- 깊이 추정: 카메라당 가상 핀홀 3뷰(중앙/좌-55/우+55, A안 기본값)
  전개 -> DA3-BASE -> 뷰별 지면 앵커 독립 정렬 -> 공동 정렬
  lambda=0.3 (da3_joint 기본값) -> 어안 640x360 합성.
- 지면 앵커와 동적 물체 제외에는 CARLA 시맨틱을 쓴다. 실차에서는
  분할 모델이 필요하므로 이 부분은 아직 상한 요소다.
- 재투영/평활/지표는 geo_reproject와 같은 방식 (시간 누적
  0,-5,-10,-15,-20, median5). 정답 깊이 버전도 같은 재수집
  프레임으로 다시 렌더해 직접 비교한다.
- 옛 LoRA 수치는 같은 쌍 재평가값(0.435)을 인용한다. 재수집
  프레임이 이전과 다르면 그만큼 비교가 흔들리므로 GT 이미지
  해시를 기록한다.

사용법 (서버 venv-da3):
    python geo_da3.py --data-root ~/carla-work/geo-da3-data \
        --pairs town15_clear:10,260,495 --out ~/carla-work/geo-da3-out
"""

import argparse
import json
import math
import os
import sys
import time
import types

import numpy as np
from PIL import Image

# geo_reproject가 sdxl_lora_train(diffusers 필요)을 import하므로
# 지표 함수만 로컬 구현으로 대체한 스텁을 먼저 넣는다.
INFER_RES = (768, 432)


def _box_blur(x, win=7):
    pad = win // 2
    xp = np.pad(x, pad, mode="reflect")
    c = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = x.shape
    return (c[win:win + h, win:win + w] - c[0:h, win:win + w]
            - c[win:win + h, 0:w] + c[0:h, 0:w]) / (win * win)


def _ssim_gray(a, b):
    # sdxl_lora_train.ssim_gray와 동일 구현 (지표 비교 가능성 유지)
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = _box_blur(a), _box_blur(b)
    var_a = np.maximum(_box_blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(_box_blur(b * b) - mu_b ** 2, 0)
    cov = _box_blur(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def image_metrics(gen, gt, bev):
    def gray(x):
        return x.mean(axis=-1)
    mse = float(np.mean((gen.astype(np.float64) - gt.astype(np.float64)) ** 2))
    psnr = 99.0 if mse <= 0 else 10 * math.log10(255 ** 2 / mse)
    return {"ssim_gt": round(_ssim_gray(gray(gen), gray(gt)), 4),
            "psnr_gt": round(psnr, 2)}


_stub = types.ModuleType("sdxl_lora_train")
_stub.INFER_RES = INFER_RES
_stub.NEGATIVE = ""
_stub.image_metrics = image_metrics
sys.modules.setdefault("sdxl_lora_train", _stub)

from da3_depth import CAMERAS, GROUND_TAGS, RIG, ground_range  # noqa: E402
from da3_joint import PRIMARY_LAMBDA, aligned_depth, joint_align  # noqa: E402
from da3_multiview import (TARGET_H, TARGET_W, VIEWS, align_depth_z,  # noqa: E402
                           decode_carla_depth, eval_depth, fuse_depths,
                           unfold_view)
from geo_reproject import (DYNAMIC_TAGS, EGO_HALF, draw_ego,  # noqa: E402
                           fill_holes_nearest, frame_points, load_meta,
                           splat, transform_points)

LSS_VIEWS = ["center", "left", "right"]  # A안 기본값 (yaw3)

# DA3 내부 처리 해상도 상한 기본값 (2026-12-20 Lee 결정: 336 확정).
# 같은 7쌍 short 누적에서 기존 504 대비 SSIM(이미지 유사도)
# 0.5023 vs 0.5020 동급, 커버리지(관측 픽셀 비율) 0.9843 vs
# 0.9879 소폭 하락, 7쌍 소요 42.6초 vs 52.6초(약 20% 빠름).
# 기존 504는 process_res=504 명시로 비교용으로 쓸 수 있다.
DEFAULT_PROCESS_RES = 336


def median_filter(img, k=5):
    """cv2 없이 median 평활 (geo-post의 cv2.medianBlur와 같은 커널)."""
    try:
        import cv2
        return cv2.medianBlur(img, k)
    except ImportError:
        pad = k // 2
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        windows = np.stack(
            [padded[i:i + img.shape[0], j:j + img.shape[1]]
             for i in range(k) for j in range(k)], axis=-1)
        return np.median(windows, axis=-1).astype(np.uint8)


class Da3Depth:
    """프레임 1개 -> 카메라별 합성 추정 깊이(640x360 광선 거리)."""

    def __init__(self, model_path, process_res=DEFAULT_PROCESS_RES):
        import torch
        from depth_anything_3.api import DepthAnything3
        self.torch = torch
        # cudnn benchmark는 같은 입력 반복에서는 빨랐지만 실제 뷰
        # 수집에서는 추론이 0.65->0.72초/프레임으로 느려져 미채택
        # (2026-12-20 실측).
        self.model = DepthAnything3.from_pretrained(model_path) \
            .to("cuda").eval()
        self.infer_ms = []
        self.process_res = process_res

    def _run(self, arr):
        # 배열 직접 입력 (임시 PNG 인코딩/디코딩 왕복 제거,
        # 뷰당 약 0.1초 절약). API가 list[np.ndarray]를 받는다.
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

    def fused_depth(self, frame_dir, name):
        """카메라 1대 추정 깊이 합성 + 깊이 평가 통계."""
        img = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        sem = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_semantic.png")))
        sem = sem[:, :, 0] if sem.ndim == 3 else sem
        sem_full = np.asarray(Image.fromarray(sem).resize(
            (img.shape[1], img.shape[0]), Image.NEAREST))
        view_data, indep_params, views = [], [], []
        for view_name in LSS_VIEWS:
            view = unfold_view(img, sem_full, name, *VIEWS[view_name])
            pred = self._run(view["image"])
            cos_axis = view["cos_axis"]
            mask = (np.isin(view["sem"], GROUND_TAGS)
                    & np.isfinite(view["ground_t"])
                    & (view["ground_t"] > 2) & (view["ground_t"] < 25))
            m, aligned = align_depth_z(pred, cos_axis,
                                       view["ground_t"], mask,
                                       aligned_step=4)
            indep_params.append((m["scale"], m["shift"]))
            view_data.append({
                "pred": pred, "cos_axis": cos_axis,
                "ground_t": view["ground_t"], "ground_mask": mask,
                "src_index": view["src_v"] * TARGET_W + view["src_u"],
                "indep_depth_sub": aligned})
            views.append(view)
        params, diag = joint_align(view_data, indep_params,
                                   PRIMARY_LAMBDA)
        entries = [(view, aligned_depth(vd["pred"], vd["cos_axis"], p))
                   for view, vd, p in zip(views, view_data, params)]
        fused, _count = fuse_depths(entries)
        stats = {"joint_diag": {k: diag[k] for k in
                                ("lambda_overlap", "n_ground_samples",
                                 "n_overlap_pairs")},
                 "coverage": float(np.mean(np.isfinite(fused)))}
        depth_path = os.path.join(frame_dir, f"{name}_depth.png")
        if os.path.exists(depth_path):
            gt = decode_carla_depth(np.asarray(
                Image.open(depth_path).convert("RGB")))
            valid = np.isfinite(gt) & (gt > 0.5) & (gt < 25)
            stats["gt_all"] = eval_depth(fused, gt, valid)
            stats["gt_nonground"] = eval_depth(
                fused, gt, valid & ~np.isin(sem, GROUND_TAGS))
        return fused, stats


def frame_points_da3(da3, frame_dir, static_only=False, max_depth=80.0):
    """frame_points와 같되 깊이를 DA3 추정으로 교체한다."""
    all_pts, all_cols, stats = [], [], {}
    for name in CAMERAS:
        rgb = Image.open(os.path.join(frame_dir, f"{name}.png")) \
            .convert("RGB")
        depth, stats[name] = da3.fused_depth(frame_dir, name)
        sem = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_semantic.png")))
        sem = sem[:, :, 0] if sem.ndim == 3 else sem
        h, w = depth.shape
        rgb_small = np.asarray(rgb.resize((w, h), Image.BILINEAR))
        _t, _theta, dirs = ground_range(name, w, h)
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < max_depth)
        if static_only:
            valid &= ~np.isin(sem, DYNAMIC_TAGS)
        pts = (np.array(RIG[name]["pos"])[None, None, :]
               + dirs * depth[..., None])
        valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
                   & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
                   & (pts[..., 2] < EGO_HALF[2]))
        all_pts.append(pts[valid])
        all_cols.append(rgb_small[valid])
    return np.concatenate(all_pts), np.concatenate(all_cols), stats


def render_pair(data_root, run, index, da3,
                temporal_offsets=(0, -5, -10, -15, -20)):
    """정답 깊이 버전과 DA3 버전을 같은 프레임으로 렌더한다."""
    run_dir = os.path.join(data_root, run)
    cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
    cur_meta = load_meta(cur_dir)
    out = {}
    for mode in ("gt", "da3"):
        pts_list, col_list, used, depth_stats = [], [], [], {}
        for off in temporal_offsets:
            idx = index + off
            if idx < 0:
                continue
            frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
            if not os.path.isdir(frame_dir):
                continue
            if mode == "gt":
                pts, cols = frame_points(frame_dir,
                                         static_only=(off != 0))
            else:
                pts, cols, depth_stats[idx] = frame_points_da3(
                    da3, frame_dir, static_only=(off != 0))
            if off != 0:
                pts = transform_points(pts, load_meta(frame_dir), cur_meta)
                keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                         & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                         & (pts[:, 2] < EGO_HALF[2]))
                pts, cols = pts[keep], cols[keep]
            pts_list.append(pts)
            col_list.append(cols)
            used.append(idx)
        points = np.concatenate(pts_list)
        colors = np.concatenate(col_list)
        img, hole, zbuf = splat(points, colors)
        coverage_before_ego = float((~hole).mean())
        img, zbuf = draw_ego(img, zbuf)
        hole = ~np.isfinite(zbuf)
        out[mode] = {"img": img, "hole": hole, "points": int(len(points)),
                     "frames_used": used,
                     "coverage": float((~hole).mean()),
                     "coverage_before_ego": coverage_before_ego,
                     "depth_stats": depth_stats}
    gt_img = np.asarray(Image.open(os.path.join(cur_dir, "gt.png"))
                        .convert("RGB").resize(INFER_RES, Image.LANCZOS))
    return {"id": f"{run}_frame_{index:06d}", "run": run, "index": index,
            "gt_img": gt_img, **out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pairs", required=True, help="run:idx,idx;run:idx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model",
                    default=os.path.expanduser(
                        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    da3 = Da3Depth(args.model)
    print("DA3 loaded", round(time.time() - t_start, 1), "s", flush=True)

    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]

    metrics_path = os.path.join(args.out, "metrics.json")
    rows = []
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            rows = json.load(f)
    done = {r["id"] for r in rows}

    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        if pid in done:
            print("skip done", pid, flush=True)
            continue
        t0 = time.time()
        r = render_pair(args.data_root, run, index, da3)
        Image.fromarray(r["gt_img"]).save(
            os.path.join(args.out, f"{pid}_target.png"))
        row = {"id": pid, "run": run, "index": index}
        for mode in ("gt", "da3"):
            filled = fill_holes_nearest(r[mode]["img"], r[mode]["hole"])
            med5 = median_filter(filled, 5)
            med7 = median_filter(filled, 7)
            Image.fromarray(r[mode]["img"]).save(
                os.path.join(args.out, f"{pid}_{mode}.png"))
            Image.fromarray(filled).save(
                os.path.join(args.out, f"{pid}_{mode}_filled.png"))
            Image.fromarray(med5).save(
                os.path.join(args.out, f"{pid}_{mode}_median5.png"))
            Image.fromarray(med7).save(
                os.path.join(args.out, f"{pid}_{mode}_median7.png"))
            row[mode] = {
                "points": r[mode]["points"],
                "frames_used": r[mode]["frames_used"],
                "coverage": round(r[mode]["coverage"], 4),
                "hole_frac": round(float(r[mode]["hole"].mean()), 4),
                "filled": image_metrics(filled, r["gt_img"], filled),
                "median5": image_metrics(med5, r["gt_img"], med5),
                "median7": image_metrics(med7, r["gt_img"], med7),
            }
            if mode == "da3":
                # 현재 프레임 깊이 오차만 대표로 기록
                cur = r["da3"]["depth_stats"].get(index, {})
                row["da3_depth_current"] = cur
        row["elapsed_s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps({k: row[k] for k in
                          ("id", "gt", "da3", "elapsed_s")},
                         ensure_ascii=False), flush=True)
        with open(metrics_path, "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    summary = {
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2),
        "da3_view_ms_median": round(float(np.median(da3.infer_ms)), 1)
        if da3.infer_ms else None,
        "da3_views": len(da3.infer_ms),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
