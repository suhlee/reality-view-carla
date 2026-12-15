#!/usr/bin/env python3
"""A안 3단계: 뷰 간 스케일 공동 정렬 (2026-12-15).

다중 가상 핀홀 깊이 합성(da3_multiview.py)의 후속이다. 기존 방식은
뷰마다 시맨틱 지면(Roads/RoadLines) 픽셀만으로 scale+shift를 따로
정했다. 뷰마다 보이는 지면의 거리 범위가 달라(하향 뷰는 근거리,
상향 뷰는 원거리) 건물·식생 같은 비지면에서는 정렬 외삽 오차가
커졌고(비지면 AbsRel 0.42-0.50), 뷰 경계에서 깊이가 어긋났다.

공동 정렬은 카메라 안 5개 뷰의 (scale, shift)를 한 번에 푼다.

- 지면 앵커: 뷰별 지면 픽셀에서 (a*pred+b)/cos = 지면 광선 거리.
  기존 독립 정렬과 같은 기준이라 절대 스케일은 여기서 온다.
- 겹침 일치: 같은 어안 픽셀(src_u/src_v)을 보는 두 뷰는 같은
  광선 깊이를 내야 한다. 비지면 픽셀도 포함하므로, 지면 거리
  범위가 좁은 뷰의 파라미터가 넓은 뷰(중앙)에 묶인다.
- 두 항 모두 (a, b)에 선형이라 가중 최소제곱 + Huber IRLS로 푼다.
  잔차는 상대 오차로 정규화한다. 겹침 항 총 가중치는 lambda로
  지면 항 총 가중치에 맞춰 정규화한다(lambda=1이면 동등).
- 독립 정렬 파라미터를 약한 사전(prior)으로 넣어 겹침이 적은
  뷰가 발산하지 않게 한다.

카메라 간(앞-옆 등) 겹침은 3D 대응이 필요해 이번 단계에서는
제외한다. CARLA와 동시 실행 금지 (순차 실행 원칙).

사용법 (서버 venv-da3):
    python da3_joint.py --frame-dir ~/carla-work/depth-data/frame_000050 \
        --out ~/carla-work/joint-out-f50
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from da3_depth import CAMERAS, GROUND_TAGS, RIG, colorize, ground_range
from da3_multiview import (SUBSETS, TARGET_H, TARGET_W, VEHICLE_TAGS,
                           VIEWS, align_depth_z, bev_height_stats,
                           decode_carla_depth, eval_depth, fuse_depths,
                           render_bev, unfold_view)

LAMBDAS = (0.3, 1.0, 3.0, 10.0)
PRIMARY_LAMBDA = 0.3  # 2026-12-15 sweep: 약한 공동 정렬이 최적 (강하면 절대 스케일에서 이탈)
# 비지면 분해 평가용 태그 그룹 (CARLA 1.0, temporal.py 실측 표)
TAG_GROUPS = {
    "sidewalk_terrain_ground": (2, 10, 25),
    "building_wall_fence": (3, 4, 5),
    "vegetation": (9,),
    "pole_sign_light": (6, 7, 8),
    "vehicle_far": VEHICLE_TAGS,
}


def _sample_idx(mask, max_n, rng):
    idx = np.flatnonzero(mask.ravel())
    if len(idx) > max_n:
        idx = rng.choice(idx, size=max_n, replace=False)
    return idx


def build_equations(view_data, max_ground_per_view=6000, overlap_step=4,
                    seed=0):
    """지면 앵커 방정식과 겹침 일치 방정식을 만든다.

    view_data: 뷰별 dict(pred, cos_axis, ground_t, ground_mask,
    src_index, indep_depth). 반환 dict:
      ground: 뷰별 (p, cos, t) 샘플 배열
      overlap: (i, j, p_i, cos_i, p_j, cos_j, d_ref, w) 배열
    """
    rng = np.random.default_rng(seed)
    ground = []
    for vd in view_data:
        mask = (vd["ground_mask"] & np.isfinite(vd["ground_t"])
                & (vd["ground_t"] > 2) & (vd["ground_t"] < 25)
                & (vd["pred"] > 0) & (vd["cos_axis"] > 0.2))
        idx = _sample_idx(mask, max_ground_per_view, rng)
        ground.append((vd["pred"].ravel()[idx],
                       vd["cos_axis"].ravel()[idx],
                       vd["ground_t"].ravel()[idx]))

    # 뷰별 src 픽셀 -> (pred, cos) 대표값 (겹침 대응)
    per_view = []
    for vd in view_data:
        step = overlap_step
        pred = vd["pred"][::step, ::step].ravel()
        cos_a = vd["cos_axis"][::step, ::step].ravel()
        src = vd["src_index"][::step, ::step].ravel()
        depth = vd["indep_depth"][::step, ::step].ravel()
        ok = ((pred > 0) & (cos_a > 0.5) & np.isfinite(depth)
              & (depth > 0.5) & (depth < 40))
        table = {}
        for s, p, c, d in zip(src[ok].tolist(), pred[ok].tolist(),
                              cos_a[ok].tolist(), depth[ok].tolist()):
            if s not in table:  # 첫 관측만 (중복 src는 양자화 중복)
                table[s] = (p, c, d)
        per_view.append(table)

    pairs = []
    for i in range(len(view_data)):
        for j in range(i + 1, len(view_data)):
            small, big = ((per_view[i], per_view[j])
                          if len(per_view[i]) < len(per_view[j])
                          else (per_view[j], per_view[i]))
            flip = small is per_view[j]
            for s, (p_s, c_s, d_s) in small.items():
                hit = big.get(s)
                if hit is None:
                    continue
                p_b, c_b, d_b = hit
                if flip:
                    p_i, c_i, d_i, p_j, c_j, d_j = p_b, c_b, d_b, p_s, c_s, d_s
                else:
                    p_i, c_i, d_i, p_j, c_j, d_j = p_s, c_s, d_s, p_b, c_b, d_b
                ratio = d_i / d_j
                if ratio < 0.5 or ratio > 2.0:
                    continue  # 가림 경계/심한 불일치는 대응으로 안 씀
                pairs.append((i, j, p_i, c_i, p_j, c_j,
                              math.sqrt(d_i * d_j), (c_i * c_j) ** 2))
    overlap = (np.array(pairs, dtype=float) if pairs
               else np.zeros((0, 8)))
    return {"ground": ground, "overlap": overlap}


def _solve(equations, indep_params, lambda_overlap, prior_weight=50.0,
           huber_k=0.2, iters=4):
    """가중 최소제곱 + Huber IRLS. 파라미터 벡터 [a0,b0,a1,b1,...]."""
    n_view = len(indep_params)
    ground = equations["ground"]
    overlap = equations["overlap"]
    n_ground = sum(len(g[0]) for g in ground)
    if len(overlap) and lambda_overlap > 0:
        # 겹침 항 총 가중치 = lambda * 지면 항 총 가중치
        overlap_scale = math.sqrt(lambda_overlap * n_ground
                                  / float(np.sum(overlap[:, 7])))
    else:
        overlap_scale = 0.0

    theta = np.array([v for pair in indep_params for v in pair], dtype=float)
    for _ in range(iters):
        ata = np.zeros((2 * n_view, 2 * n_view))
        aty = np.zeros(2 * n_view)

        def add(rows_idx, coefs, rhs, weights):
            # rows_idx: (n, k) 파라미터 인덱스, coefs: (n, k)
            for a in range(coefs.shape[1]):
                aty_delta = np.bincount(
                    rows_idx[:, a],
                    weights=weights * coefs[:, a] * rhs,
                    minlength=2 * n_view)
                aty[:] += aty_delta
                for b in range(coefs.shape[1]):
                    flat = rows_idx[:, a] * (2 * n_view) + rows_idx[:, b]
                    ata[:] += np.bincount(
                        flat,
                        weights=weights * coefs[:, a] * coefs[:, b],
                        minlength=(2 * n_view) ** 2).reshape(ata.shape)

        # 지면 앵커: (a*p + b)/(cos*t) = 1
        for i, (p, c, t) in enumerate(ground):
            if len(p) == 0:
                continue
            coefs = np.stack([p / (c * t), 1.0 / (c * t)], axis=1)
            resid = coefs @ theta[2 * i:2 * i + 2] - 1.0
            w = np.where(np.abs(resid) <= huber_k, 1.0,
                         huber_k / np.maximum(np.abs(resid), 1e-9))
            idx = np.tile([2 * i, 2 * i + 1], (len(p), 1))
            add(idx, coefs, np.ones(len(p)), w)

        # 겹침 일치: d_i/d_ref - d_j/d_ref = 0
        if overlap_scale > 0:
            i_idx = overlap[:, 0].astype(int)
            j_idx = overlap[:, 1].astype(int)
            coefs = np.stack([
                overlap[:, 2] / (overlap[:, 3] * overlap[:, 6]),
                1.0 / (overlap[:, 3] * overlap[:, 6]),
                -overlap[:, 4] / (overlap[:, 5] * overlap[:, 6]),
                -1.0 / (overlap[:, 5] * overlap[:, 6]),
            ], axis=1)
            idx = np.stack([2 * i_idx, 2 * i_idx + 1,
                            2 * j_idx, 2 * j_idx + 1], axis=1)
            resid = np.sum(coefs * theta[idx], axis=1)
            w = (overlap_scale ** 2) * overlap[:, 7] * np.where(
                np.abs(resid) <= huber_k, 1.0,
                huber_k / np.maximum(np.abs(resid), 1e-9))
            add(idx, coefs, np.zeros(len(overlap)), w)

        # 약한 사전: 독립 정렬에서 크게 벗어나지 않게
        theta0 = np.array([v for pair in indep_params for v in pair],
                          dtype=float)
        scale = np.array([max(abs(a), 0.1) if k % 2 == 0 else 1.0
                          for k, a in enumerate(theta0)])
        ata += np.diag(prior_weight / scale ** 2)
        aty += prior_weight * theta0 / scale ** 2

        theta_new = np.linalg.solve(ata, aty)
        if np.max(np.abs(theta_new - theta)) < 1e-10:
            theta = theta_new
            break
        theta = theta_new
    return [(float(theta[2 * i]), float(theta[2 * i + 1]))
            for i in range(n_view)]


def overlap_consistency(view_data, params):
    """겹침 쌍에서 두 뷰 깊이 상대 차이 중앙값/평균 (작을수록 일치)."""
    equations = build_equations(view_data)
    ov = equations["overlap"]
    if len(ov) == 0:
        return {"n_pairs": 0}
    a = np.array([p[0] for p in params])
    b = np.array([p[1] for p in params])
    i_idx, j_idx = ov[:, 0].astype(int), ov[:, 1].astype(int)
    d_i = (a[i_idx] * ov[:, 2] + b[i_idx]) / ov[:, 3]
    d_j = (a[j_idx] * ov[:, 4] + b[j_idx]) / ov[:, 5]
    rel = np.abs(d_i - d_j) / np.maximum(ov[:, 6], 1e-9)
    return {"n_pairs": int(len(ov)),
            "rel_diff_median": float(np.median(rel)),
            "rel_diff_mean": float(np.mean(rel)),
            "rel_diff_p90": float(np.percentile(rel, 90))}


def joint_align(view_data, indep_params, lambda_overlap=PRIMARY_LAMBDA):
    """공동 정렬 파라미터와 진단 정보를 반환한다."""
    equations = build_equations(view_data)
    params = _solve(equations, indep_params, lambda_overlap)
    diag = {
        "lambda_overlap": lambda_overlap,
        "n_ground_samples": int(sum(len(g[0])
                                    for g in equations["ground"])),
        "n_overlap_pairs": int(len(equations["overlap"])),
        "indep_params": [list(p) for p in indep_params],
        "joint_params": [list(p) for p in params],
    }
    return params, diag


def aligned_depth(pred, cos_axis, params):
    a, b = params
    return (a * pred + b) / np.maximum(cos_axis, 0.05)


def evaluate_fused(fused, sem, gt, ground_t, theta):
    """합성 깊이 평가 (da3_multiview와 같은 기준 + 태그 그룹 분해)."""
    ground_mask = (np.isin(sem, GROUND_TAGS) & np.isfinite(ground_t)
                   & (ground_t > 2) & (ground_t < 25))
    out = {
        "coverage_pixels": float(np.mean(np.isfinite(fused))),
        "ground_coverage": float(np.mean(np.isfinite(fused[ground_mask]))),
        "ground_eval": eval_depth(fused, ground_t, ground_mask),
    }
    if gt is not None:
        valid = np.isfinite(gt) & (gt > 0.5) & (gt < 25)
        out["gt_coverage"] = float(np.mean(np.isfinite(fused[valid])))
        out["gt_all_excl_ego_near"] = eval_depth(
            fused, gt, valid & ~(np.isin(sem, VEHICLE_TAGS) & (gt < 3)))
        out["gt_nonground"] = eval_depth(
            fused, gt, valid & ~np.isin(sem, GROUND_TAGS))
        # 비지면에는 ego 차체 근거리 픽셀(차량 태그, gt<3m)이 섞여
        # 옆 카메라에서 지표를 크게 왜곡한다(2026-12-15 실측).
        # 비지면 판단은 ego 제외 버전을 기준으로 한다.
        out["gt_nonground_excl_ego_near"] = eval_depth(
            fused, gt, valid & ~np.isin(sem, GROUND_TAGS)
            & ~(np.isin(sem, VEHICLE_TAGS) & (gt < 3)))
        out["tag_groups"] = {}
        for group, tags in TAG_GROUPS.items():
            mask = valid & np.isin(sem, tags)
            if group == "vehicle_far":
                mask &= gt > 5
            out["tag_groups"][group] = eval_depth(fused, gt, mask)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model",
                    default=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    from depth_anything_3.api import DepthAnything3

    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    images, sems, gt_depths = {}, {}, {}
    for name in CAMERAS:
        images[name] = np.asarray(Image.open(
            os.path.join(args.frame_dir, f"{name}.png")).convert("RGB"))
        sem = np.asarray(Image.open(
            os.path.join(args.frame_dir, f"{name}_semantic.png")))
        sems[name] = sem[:, :, 0] if sem.ndim == 3 else sem
        depth_path = os.path.join(args.frame_dir, f"{name}_depth.png")
        if os.path.exists(depth_path):
            gt_depths[name] = decode_carla_depth(np.asarray(
                Image.open(depth_path).convert("RGB")))
    has_gt = len(gt_depths) == len(CAMERAS)

    torch.cuda.reset_peak_memory_stats()
    model = DepthAnything3.from_pretrained(args.model).to("cuda").eval()

    def run(arr):
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        Image.fromarray(arr).save(path)
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            pred = model.inference([path])
        torch.cuda.synchronize()
        elapsed = time.time() - start
        os.unlink(path)
        d = np.asarray(pred.depth[0], dtype=np.float32)
        if d.shape != arr.shape[:2]:
            d = np.asarray(Image.fromarray(d).resize(
                (arr.shape[1], arr.shape[0]), Image.BILINEAR))
        return d, elapsed

    run(images["front"])  # 워밍업

    methods = ["indep"] + [f"joint_l{lam:g}" for lam in LAMBDAS]
    per_cam = {}
    fused_maps = {}  # (method, subset) -> cam -> fused
    bev_points = {(m, s): [] for m in methods for s in SUBSETS}
    bev_ground_z = {(m, s): [] for m in methods for s in SUBSETS}
    times = []

    for name in CAMERAS:
        sem_full = np.asarray(Image.fromarray(sems[name]).resize(
            (images[name].shape[1], images[name].shape[0]), Image.NEAREST))
        view_names = list(VIEWS)
        views, preds, indep_params, view_data = {}, {}, [], []
        for view_name in view_names:
            yaw, pitch = VIEWS[view_name]
            view = unfold_view(images[name], sem_full, name, yaw, pitch)
            pred, elapsed = run(view["image"])
            times.append(elapsed)
            cos_axis = np.cos(view["axis_angle"])
            mask = (np.isin(view["sem"], GROUND_TAGS)
                    & np.isfinite(view["ground_t"])
                    & (view["ground_t"] > 2) & (view["ground_t"] < 25))
            m, aligned = align_depth_z(pred, cos_axis, view["ground_t"], mask)
            indep_params.append((m["scale"], m["shift"]))
            views[view_name] = view
            preds[view_name] = pred
            view_data.append({
                "pred": pred, "cos_axis": cos_axis,
                "ground_t": view["ground_t"], "ground_mask": mask,
                "src_index": view["src_v"] * TARGET_W + view["src_u"],
                "indep_depth": aligned,
            })
            print(f"{name}/{view_name}: indep a={m['scale']:.3f} "
                  f"b={m['shift']:.3f} 지면AbsRel {m['abs_rel']:.3f}",
                  flush=True)

        params_by_method = {"indep": indep_params}
        diag_by_method = {}
        for lam in LAMBDAS:
            params, diag = joint_align(view_data, indep_params, lam)
            params_by_method[f"joint_l{lam:g}"] = params
            diag_by_method[f"joint_l{lam:g}"] = diag
            print(f"{name} joint l={lam:g}: " + ", ".join(
                f"{v} a={p[0]:.3f}/b={p[1]:.3f}"
                for v, p in zip(view_names, params)), flush=True)

        entry = {
            "view_names": view_names,
            "indep_params": [list(p) for p in indep_params],
            "joint_diag": diag_by_method,
            "overlap_consistency": {
                m: overlap_consistency(view_data, params_by_method[m])
                for m in methods},
            "methods": {},
        }
        t_tgt, theta_tgt, _ = ground_range(name, TARGET_W, TARGET_H)
        for method in methods:
            aligned_by_view = {}
            for k, view_name in enumerate(view_names):
                aligned_by_view[view_name] = aligned_depth(
                    preds[view_name],
                    np.cos(views[view_name]["axis_angle"]),
                    params_by_method[method][k])
            entry["methods"][method] = {}
            for subset, subset_views in SUBSETS.items():
                fused, _ = fuse_depths(
                    [(views[v], aligned_by_view[v]) for v in subset_views])
                fused_maps.setdefault((method, subset), {})[name] = fused
                entry["methods"][method][subset] = evaluate_fused(
                    fused, sems[name],
                    gt_depths.get(name) if has_gt else None,
                    t_tgt, theta_tgt)
                for v in subset_views:
                    view = views[v]
                    d = aligned_by_view[v][::2, ::2]
                    dirs = view["dirs"][::2, ::2]
                    sem_v = view["sem"][::2, ::2]
                    pos = np.array(RIG[name]["pos"])
                    pts = pos + dirs * d[..., None]
                    ego_body = ((np.abs(pts[..., 0]) < 2.6)
                                & (np.abs(pts[..., 1]) < 1.1)
                                & (pts[..., 2] < 1.6)
                                & np.isin(sem_v, VEHICLE_TAGS))
                    ok = ((d > 0.5) & (d < 25) & ~ego_body
                          & (np.abs(pts[..., 0]) < 15)
                          & (np.abs(pts[..., 1]) < 15)
                          & (pts[..., 2] > -1) & (pts[..., 2] < 8))
                    bev_points[(method, subset)].append(pts[ok])
                    gok = ok & np.isin(sem_v, GROUND_TAGS)
                    bev_ground_z[(method, subset)].append(pts[gok][:, 2])
        per_cam[name] = entry

    def avg(fn):
        vals = [fn(per_cam[c]) for c in CAMERAS]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    summary = {}
    for method in methods:
        summary[method] = {
            "overlap_rel_diff_median": avg(
                lambda e, m=method:
                e["overlap_consistency"][m].get("rel_diff_median")),
            "overlap_rel_diff_mean": avg(
                lambda e, m=method:
                e["overlap_consistency"][m].get("rel_diff_mean")),
        }
        for subset in SUBSETS:
            s = {
                "ground_abs_rel": avg(lambda e, m=method, s=subset:
                                      e["methods"][m][s]["ground_eval"]["abs_rel"]),
                "ground_coverage": avg(lambda e, m=method, s=subset:
                                       e["methods"][m][s]["ground_coverage"]),
            }
            if has_gt:
                for key in ("gt_all_excl_ego_near", "gt_nonground",
                            "gt_nonground_excl_ego_near"):
                    s[f"{key}_abs_rel"] = avg(
                        lambda e, m=method, s=subset, k=key:
                        e["methods"][m][s][k]["abs_rel"]
                        if e["methods"][m][s][k] else None)
                    s[f"{key}_delta"] = avg(
                        lambda e, m=method, s=subset, k=key:
                        e["methods"][m][s][k]["delta_1_25"]
                        if e["methods"][m][s][k] else None)
                for group in TAG_GROUPS:
                    s[f"tag_{group}_abs_rel"] = avg(
                        lambda e, m=method, s=subset, g=group:
                        e["methods"][m][s]["tag_groups"][g]["abs_rel"]
                        if e["methods"][m][s]["tag_groups"][g] else None)
                    s[f"tag_{group}_n_cams"] = int(sum(
                        1 for c in CAMERAS
                        if per_cam[c]["methods"][method][subset]
                        ["tag_groups"][group]))
            summary[method][subset] = s

    # BEV 높이 지도: indep vs primary joint (all5, yaw3)
    bev_stats, bev_imgs = {}, {}
    for method in ("indep", f"joint_l{PRIMARY_LAMBDA:g}"):
        for subset in ("yaw3", "all5"):
            pts = np.concatenate(bev_points[(method, subset)])
            height, stats = bev_height_stats(pts)
            gz = np.concatenate(bev_ground_z[(method, subset)])
            stats["ground_z_mad"] = float(
                np.median(np.abs(gz - np.median(gz))))
            stats["points"] = int(len(pts))
            bev_stats[f"{method}_{subset}"] = stats
            bev_imgs[f"{method}_{subset}"] = render_bev(height)

    report = {
        "frame_dir": args.frame_dir, "model": args.model,
        "has_depth_gt": has_gt, "lambdas": list(LAMBDAS),
        "primary_lambda": PRIMARY_LAMBDA,
        "per_camera": per_cam, "summary_avg": summary,
        "bev": bev_stats,
        "view_inference_ms_median": float(np.median(times) * 1000),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated() / 1024 ** 2),
    }

    labels = list(bev_imgs)
    sheet = Image.new("RGB", (720 * len(labels), 720 + 28), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(labels):
        sheet.paste(Image.fromarray(bev_imgs[label]), (i * 720, 28))
        draw.text((i * 720 + 8, 8),
                  f"BEV height {label} coverage "
                  f"{bev_stats[label]['coverage']:.1%} "
                  f"groundMAD {bev_stats[label]['ground_z_mad']:.3f}m",
                  fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "bev_joint_compare.jpg"), quality=88)

    # front 깊이/오차 비교: indep all5 vs joint all5 vs GT
    primary = f"joint_l{PRIMARY_LAMBDA:g}"
    panels = [("front RGB", np.asarray(Image.fromarray(images["front"])
                                       .resize((640, 360))))]
    for method in ("indep", primary):
        panels.append((f"fused depth all5 {method}",
                       colorize(fused_maps[(method, "all5")]["front"])))
    if has_gt:
        gt = gt_depths["front"]
        panels.append(("GT depth", colorize(np.where(gt < 60, gt, np.nan))))
        for method in ("indep", primary):
            err = np.abs(fused_maps[(method, "all5")]["front"] - gt) \
                / np.where(gt > 0, gt, np.nan)
            panels.append((f"all5 rel error {method} (red=100%+)",
                           colorize(np.clip(1.0 - err, 0.01, 1.0),
                                    max_m=1.0)))
    cols = 3
    rows = math.ceil(len(panels) / cols)
    sheet = Image.new("RGB", (640 * cols, (360 + 24) * rows), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(panels):
        x, y = (i % cols) * 640, (i // cols) * (360 + 24)
        sheet.paste(Image.fromarray(arr).resize((640, 360)), (x, y + 24))
        draw.text((x + 8, y + 6), label, fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "joint_compare.jpg"), quality=88)

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({"summary_avg": summary, "bev": bev_stats,
                      "view_ms_median": report["view_inference_ms_median"],
                      "peak_vram_mib": report["peak_vram_mib"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
