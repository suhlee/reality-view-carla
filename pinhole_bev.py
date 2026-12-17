#!/usr/bin/env python3
"""어안 4대(190°+가상 핀홀 펼침) vs 핀홀 8/6/4대 BEV 비교 (2026-12-17).

dual_collect.py 데이터에서 각 리그를 같은 A안 파이프라인
(DINOv2 ViT-S/14 동결 + DA3-BASE 깊이 + LSS BEV ±15m/0.25m +
SAM2.1 게이팅 @0.05 Lee 고정)으로 평가한다. GT 라벨은 각 수집의
어안 시맨틱/깊이 점구름 투표(bev_label_map).

리그:
- fisheye4: 어안 190° 4대, 카메라당 가상 핀홀 3뷰 = 12뷰 (본선)
- pin8: 핀홀 120° 8대 전방위 (주 비교, pin_rigs.py)
- pin6: 핀홀 140° 6대 (참고)
- pin4: 핀홀 140° 4대 surface 위치 (참고, 어안과 동시 수집)

차이(plain하게):
- 핀홀 DINO 입력 종횡비 유지 504x280(패치 36x20), DA3/SAM 640x360.
- DA3 깊이 정렬 지면 마스크: 어안은 시맨틱 GT 지면, 핀홀은
  기하 지면 광선 마스크 + robust 정렬(이상치 제거 의존).
  핀홀에 불리할 수 있는 조건이라 해석에 명시한다.
- PCA64는 리그별로 따로 적합한다.
- pin8/pin6은 어안 RGB 없이 같은 seed/spawn/tick 순서로 재수집한
  장면이다. 라벨 차량 셀 수와 ego 궤적으로 동일성을 대조한다.

지표: BEV 커버리지/빈 셀, 근거리 0-3m 커버리지, 차량
IoU/precision/recall/오탐(게이팅 전/후, 분모 own/all),
카메라/뷰 수와 처리 시간.

CARLA와 동시 실행 금지. venv-da3 + PYTHONPATH=venv-sam2.
"""

import argparse
import json
import math
import os
import tempfile
import time

import numpy as np
from PIL import Image

from bev_depth_empty import (build_candidate_bev, fill_empty,
                             process_frame as process_fisheye_frame)
from da3_depth import CAMERAS, RIG, camera_axes
from da3_multiview import align_depth_z
from dinov2_lss import (BEV_EXTENT, BEV_N, BEV_RES, CLASS_NAMES,
                        DEFAULT_SAM_GATE_THRESHOLD, GAUSS_SIGMA_LOG,
                        bev_label_map, build_dinov2, coverage_stats,
                        depth_distribution, load_frame, merge_bev,
                        pca_project, pca_rgb, ridge_probe, sample_grid,
                        splat_bev)
from pin_rigs import PIN_RIGS

FRAMES = [30, 40, 50, 60, 70, 80, 90, 100, 110]
TARGET_IDX = 4
GATE_THRESHOLD = DEFAULT_SAM_GATE_THRESHOLD
PIN_W, PIN_H = 640, 360
PIN_GRID_W, PIN_GRID_H = 36, 20


def pinhole_dirs(pos, pitch, yaw, fov, w=PIN_W, h=PIN_H):
    f, r, u = camera_axes(pitch, yaw)
    fx = (w / 2.0) / math.tan(math.radians(fov) / 2.0)
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    du, dv = (us - w / 2.0) / fx, (h / 2.0 - vs) / fx
    norm = np.sqrt(1 + du ** 2 + dv ** 2)
    local = np.stack([np.ones_like(du), du, dv], axis=-1) / norm[..., None]
    dirs = (local[..., 0:1] * f + local[..., 1:2] * r
            + local[..., 2:3] * u)
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        ground_t = np.where(dz < -1e-6,
                            -pos[2] / np.where(dz < -1e-6, dz, -1), np.inf)
    return dirs, local[..., 0], ground_t


def dino_features_pin(model, img, device="cuda"):
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    resized = np.asarray(Image.fromarray(img).resize(
        (PIN_GRID_W * 14, PIN_GRID_H * 14), Image.BILINEAR))
    x = torch.from_numpy(resized).to(device).permute(2, 0, 1)[None]
    x = (x.float() / 255.0 - mean) / std
    with torch.no_grad():
        tok = model(x)[0]
    return tok.reshape(PIN_GRID_H, PIN_GRID_W, tok.shape[1]) \
        .float().cpu().numpy()


def process_pinhole_frame(frame_dir, rig_name, dino, da3, sam):
    import torch
    from sam2_busy13 import sam_masks, select_grid_masks

    records = []
    for prefix, pos, pitch, yaw, fov in PIN_RIGS[rig_name]:
        img = np.asarray(Image.open(
            os.path.join(frame_dir, f"{prefix}.png")).convert("RGB"))
        img640 = np.asarray(Image.fromarray(img).resize(
            (PIN_W, PIN_H), Image.BILINEAR))
        feat = dino_features_pin(dino, img)
        dirs, cos_axis, ground_t = pinhole_dirs(pos, pitch, yaw, fov)
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        Image.fromarray(img640).save(path)
        with torch.no_grad():
            pred = da3.inference([path])
        os.unlink(path)
        d = np.asarray(pred.depth[0], dtype=np.float32)
        if d.shape != (PIN_H, PIN_W):
            d = np.asarray(Image.fromarray(d).resize(
                (PIN_W, PIN_H), Image.BILINEAR))
        mask = np.isfinite(ground_t) & (ground_t > 2) & (ground_t < 25)
        _m, aligned = align_depth_z(d, cos_axis, ground_t, mask)
        da3_depth = sample_grid(aligned, PIN_GRID_H, PIN_GRID_W).ravel()
        gx = np.linspace(20, 620, 24)
        gy = np.linspace(12, 348, 18)
        grid_pts = [(float(x), float(y)) for y in gy for x in gx]
        gmasks, gscores = sam_masks(sam, img640, grid_pts)
        da3_full = np.asarray(Image.fromarray(
            da3_depth.reshape(PIN_GRID_H, PIN_GRID_W).astype(np.float32)
        ).resize((PIN_W, PIN_H), Image.BILINEAR))
        height_full = pos[2] + dirs[..., 2] * da3_full
        heights = []
        for m in gmasks:
            hv = height_full[m & np.isfinite(height_full)]
            heights.append((float(np.median(hv)) if len(hv) else -9,
                            float(np.percentile(hv, 90)) if len(hv) else -9))
        grid_object, _kept = select_grid_masks(gmasks, gscores, heights)
        sam_frac = sample_grid(grid_object.astype(np.float32),
                               PIN_GRID_H, PIN_GRID_W).ravel()
        records.append({
            "cam": prefix, "pos": pos,
            "feat": feat.reshape(-1, feat.shape[2]),
            "dirs": sample_grid(dirs, PIN_GRID_H, PIN_GRID_W).reshape(-1, 3),
            "da3_depth": da3_depth,
            "cos_axis": sample_grid(cos_axis, PIN_GRID_H,
                                    PIN_GRID_W).ravel(),
            "sam_frac": sam_frac,
        })
        print(f"{os.path.basename(frame_dir)} {rig_name}/{prefix}",
              flush=True)
    return records


def build_bev_records(records, mode="da3_gauss", sigma=GAUSS_SIGMA_LOG,
                      do_fill=True):
    """기록 목록 -> BEV. cam 위치는 기록의 pos 또는 어안 RIG."""
    parts = []
    for r in records:
        prob = depth_distribution(r["da3_depth"], mode, sigma_log=sigma)
        vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
        prob = prob * vw[:, None]
        pos = r.get("pos") or RIG[r["cam"]]["pos"]
        parts.append(splat_bev(r["feat64"], r["dirs"], np.array(pos), prob))
    feat, weight = merge_bev(parts)
    if do_fill:
        feat, weight = fill_empty(feat, weight)
    return feat, weight


def sam_score_map(records, do_fill=True):
    parts = []
    for r in records:
        prob = depth_distribution(r["da3_depth"], "da3_gauss")
        vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
        prob = prob * vw[:, None]
        pos = r.get("pos") or RIG[r["cam"]]["pos"]
        parts.append(splat_bev(r["sam_frac"][:, None].astype(np.float32),
                               r["dirs"], np.array(pos), prob))
    score, score_w = merge_bev(parts)
    if do_fill:
        score, _ = fill_empty(score, score_w)
    return score[:, :, 0]


def near_coverage(weight, label):
    cols = (np.arange(BEV_N) + 0.5) * BEV_RES - BEV_EXTENT
    rows = BEV_EXTENT - (np.arange(BEV_N) + 0.5) * BEV_RES
    yy, xx = np.meshgrid(cols, rows)
    near = (np.hypot(xx, yy) <= 3.0) \
        & ~((np.abs(xx) < 2.347) & (np.abs(yy) < 0.925))
    covered = weight > 0.01
    veh = (label == CLASS_NAMES.index("vehicle")) & near
    return {
        "near_0_3m_coverage_pct": round(100 * float(covered[near].mean()), 1),
        "near_vehicle_cells": int(veh.sum()),
        "near_vehicle_coverage_pct": round(
            100 * float(covered[veh].mean()), 1) if veh.any() else None,
    }


def evaluate(results):
    """results: [{label, records}] -> 변형별 지표. pred/bev를 기록에 남긴다."""
    from sam2_busy13 import add_counts, metric, ridge_fit_predict
    veh_idx = CLASS_NAMES.index("vehicle")
    groups = [[i for i in range(len(results)) if i % 2 == 0],
              [i for i in range(len(results)) if i % 2 == 1]]
    out = {}
    for variant, do_fill in (("sigma010", False), ("sigma010_fill", True)):
        for res in results:
            res.setdefault("bev", {})[variant] = build_bev_records(
                res["records"], "da3_gauss", 0.10, do_fill)
            res.setdefault("sam_score", {})[variant] = sam_score_map(
                res["records"], do_fill)

        def dataset(idxs, variant=variant):
            xs, ys = [], []
            for i in idxs:
                lab = results[i]["label"]
                feat, weight = results[i]["bev"][variant]
                mask = (lab >= 0) & (weight > 0.01)
                xs.append(feat[mask]); ys.append(lab[mask])
            return np.concatenate(xs), np.concatenate(ys)

        both = [ridge_probe(*dataset(groups[tr]), *dataset(groups[te]))
                for tr, te in ((0, 1), (1, 0))]
        veh = [b for b in both if b and "vehicle" in b["per_class_ridge"]]
        covs = [coverage_stats(res["bev"][variant][1], res["label"])
                for res in results]
        nears = [near_coverage(res["bev"][variant][1], res["label"])
                 for res in results]
        counts = {}

        def add(key, pred, gt, valid):
            counts.setdefault(key, [0, 0, 0])
            add_counts(counts[key], pred, gt, valid)

        for te_g in (0, 1):
            x_tr, y_tr = dataset(groups[1 - te_g])
            classes = [c for c in sorted(set(y_tr.tolist()))
                       if (y_tr == c).sum() >= 30]
            for i in groups[te_g]:
                feat, weight = results[i]["bev"][variant]
                pred = ridge_fit_predict(
                    x_tr, y_tr, feat.reshape(-1, feat.shape[2]), classes)
                pred_map = pred.reshape(BEV_N, BEV_N) == veh_idx
                results[i].setdefault("pred", {})[variant] = pred_map
                lab = results[i]["label"]
                gt = lab == veh_idx
                gated = pred_map & (results[i]["sam_score"][variant]
                                    > GATE_THRESHOLD)
                own = (lab >= 0) & (weight > 0.01)
                add("own_baseline", pred_map, gt, own)
                add("own_gated@0.05", gated, gt, own)
                add("all_baseline", pred_map, gt, lab >= 0)
                add("all_gated@0.05", gated, gt, lab >= 0)
        entry = {
            "probe_vehicle_iou_mean": float(np.mean(
                [b["per_class_iou"]["vehicle"] for b in veh])) if veh else None,
            "probe_balanced_mean": float(np.mean(
                [b["ridge_balanced_acc"] for b in both if b])),
            "coverage_mean": {k: float(np.mean([c[k] for c in covs]))
                              for k in ("bev_coverage_pct",
                                        "vehicle_cell_coverage_pct")},
            "near_mean": {
                "near_0_3m_coverage_pct": float(np.mean(
                    [n["near_0_3m_coverage_pct"] for n in nears])),
                "near_vehicle_cells_total": int(sum(
                    n["near_vehicle_cells"] for n in nears)),
                "near_vehicle_coverage_pct_mean": float(np.mean(
                    [n["near_vehicle_coverage_pct"] for n in nears
                     if n["near_vehicle_coverage_pct"] is not None]))
                if any(n["near_vehicle_coverage_pct"] is not None
                       for n in nears) else None,
            },
            "counts": {k: metric(*v) for k, v in sorted(counts.items())},
        }
        entry["coverage_mean"]["empty_pct"] = (
            100.0 - entry["coverage_mean"]["bev_coverage_pct"])
        out[variant] = entry
        print(variant, "cov",
              round(entry["coverage_mean"]["bev_coverage_pct"], 1),
              "near", round(entry["near_mean"]["near_0_3m_coverage_pct"], 1),
              "own_gated", entry["counts"]["own_gated@0.05"],
              "all_gated", entry["counts"]["all_gated@0.05"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual-dir", default="~/carla-work/dual-data",
                    help="어안4+pin4 동시 수집")
    ap.add_argument("--pin8-dir", default="~/carla-work/pin8-data")
    ap.add_argument("--pin6-dir", default="~/carla-work/pin6-data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint",
                    default="~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt")
    ap.add_argument("--da3-model", default="~/carla-work/da3-weights/DA3-BASE")
    ap.add_argument("--dino-weights",
                    default="~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    from depth_anything_3.api import DepthAnything3
    from sam2_busy13 import load_sam2
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    dino, load_info = build_dinov2(os.path.expanduser(args.dino_weights),
                                   "vits14")
    assert not load_info["missing"], load_info
    sam, sam_info = load_sam2(os.path.expanduser(args.checkpoint))
    da3 = DepthAnything3.from_pretrained(
        os.path.expanduser(args.da3_model)).to("cuda").eval()
    print("모델 로드 완료", flush=True)

    rig_dirs = {"fisheye4": args.dual_dir, "pin4": args.dual_dir,
                "pin8": args.pin8_dir, "pin6": args.pin6_dir}
    rig_views = {"fisheye4": 12, "pin4": 4, "pin8": 8, "pin6": 6}
    rig_cams = {"fisheye4": 4, "pin4": 4, "pin8": 8, "pin6": 6}
    all_results = {}
    metrics = {"frames": [f"frame_{i:06d}" for i in FRAMES],
               "gate_threshold": GATE_THRESHOLD, "sam": sam_info,
               "rigs": {}}
    target_images = None
    for rig in ("fisheye4", "pin8", "pin6", "pin4"):
        data = os.path.expanduser(rig_dirs[rig])
        if not os.path.isdir(data):
            print(rig, "데이터 없음, 건너뜀:", data, flush=True)
            continue
        frame_dirs = [os.path.join(data, f"frame_{i:06d}") for i in FRAMES]
        t0 = time.time()
        results = []
        for fd in frame_dirs:
            if rig == "fisheye4":
                fish = process_fisheye_frame(fd, dino, da3, sam)
                results.append({"label": fish["label"],
                                "records": fish["view_records"]})
                if fd == frame_dirs[TARGET_IDX]:
                    target_images = fish["images"]
            else:
                _images, sems, gt_depths = load_frame(fd) \
                    if os.path.exists(os.path.join(fd, "front.png")) \
                    else (None, *load_sem_depth(fd))
                label, _p, _v = bev_label_map(sems, gt_depths)
                records = process_pinhole_frame(fd, rig, dino, da3, sam)
                results.append({"label": label, "records": records})
        # 리그별 pooled PCA64
        all_feat = np.concatenate(
            [r["feat"] for res in results for r in res["records"]], axis=0)
        proj, _m, _c, _e = pca_project(all_feat)
        offset = 0
        for res in results:
            for r in res["records"]:
                n = len(r["feat"])
                r["feat64"] = proj[offset:offset + n]
                offset += n
        veh_idx = CLASS_NAMES.index("vehicle")
        print("==", rig, flush=True)
        metrics["rigs"][rig] = {
            "cameras": rig_cams[rig], "views_per_frame": rig_views[rig],
            "process_s_for_9_frames": round(time.time() - t0, 1),
            "label_vehicle_cells_per_frame": [
                int((res["label"] == veh_idx).sum()) for res in results],
            "label_vehicle_cells_total": int(sum(
                (res["label"] == veh_idx).sum() for res in results)),
            "variants": evaluate(results),
        }
        all_results[rig] = results

    metrics["vram_peak_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
    metrics["elapsed_s"] = round(time.time() - t_start, 1)

    # frame_000070 렌더 데이터
    if target_images is not None:
        import bev as bev_mod
        cams = bev_mod.load_rig(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
        bev_img, _c, _x, _y, _f = bev_mod.make_bev(
            target_images, cams, extent=15.0, res=0.05, body_render=True)
        Image.fromarray(bev_img).save(os.path.join(args.out, "bev_body.png"))
    save = {}
    for rig, results in all_results.items():
        target = results[TARGET_IDX]
        if "gt_vehicle" not in save:
            save["gt_vehicle"] = target["label"] == CLASS_NAMES.index("vehicle")
            save["label"] = target["label"]
        save[f"gt_vehicle_{rig}"] = \
            target["label"] == CLASS_NAMES.index("vehicle")
        for variant in ("sigma010", "sigma010_fill"):
            feat, weight = target["bev"][variant]
            pred = target["pred"][variant]
            gated = pred & (target["sam_score"][variant] > GATE_THRESHOLD)
            save[f"pred_{rig}_{variant}"] = pred
            save[f"gated_{rig}_{variant}"] = gated
            save[f"weight_{rig}_{variant}"] = weight
            Image.fromarray(pca_rgb(feat, weight)).save(
                os.path.join(args.out, f"pca_{rig}_{variant}.png"))
    np.savez_compressed(os.path.join(args.out, "masks.npz"), **save)
    # 카메라 뷰 샘플 frame_000070
    dual = os.path.expanduser(args.dual_dir)
    pin8 = os.path.expanduser(args.pin8_dir)
    for src_dir, src, dst in (
            (dual, "front.png", "view_fisheye_front.png"),
            (dual, "pin_front.png", "view_pin4_front.png"),
            (pin8, "pin_0.png", "view_pin8_front.png"),
            (pin8, "pin_1.png", "view_pin8_diag.png"),
            (dual, "gt.png", "view_gt.png")):
        p = os.path.join(src_dir, f"frame_{FRAMES[TARGET_IDX]:06d}", src)
        if os.path.exists(p):
            Image.open(p).save(os.path.join(args.out, dst))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps({"elapsed_s": metrics["elapsed_s"],
                      "vram_peak_mib": metrics["vram_peak_mib"]},
                     indent=2), flush=True)


def load_sem_depth(frame_dir):
    """어안 RGB 없이 시맨틱/깊이만 있는 프레임 로드."""
    from da3_multiview import decode_carla_depth
    sems, gt_depths = {}, {}
    for name in CAMERAS:
        sem = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_semantic.png")))
        sems[name] = sem[:, :, 0] if sem.ndim == 3 else sem
        gt_depths[name] = decode_carla_depth(np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_depth.png")).convert("RGB")))
    return sems, gt_depths


if __name__ == "__main__":
    main()
