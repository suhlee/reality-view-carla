#!/usr/bin/env python3
"""A안 BEV 깊이 분포 번짐 + 빈 셀 개선 비교 (2026-12-17).

Lee 선택 "A안 BEV 깊이·빈 셀부터"에 따른 실험. 본선 인코더
DINOv2 ViT-S/14, busy13 frame 30..110 9프레임, 어안 4대 x 가상
핀홀 3뷰=12뷰, DA3-BASE 깊이, LSS BEV ±15m/0.25m 셀,
SAM2.1 격자 객체 게이팅 임계값 0.05(Lee 고정)는 기존과 동일하게
유지하고, 깊이 분포와 빈 셀 처리만 바꾼 후보 5개를 비교한다.

후보:
- point: DA3 깊이 한 점(one-hot). 번짐 최소, 빈 셀 최대 예상.
- sigma005: log 가우시안 sigma=0.05 (기준선의 절반 폭)
- sigma010: log 가우시안 sigma=0.10 (기존 기준선, 수치 재현 확인용)
- sigma020: log 가우시안 sigma=0.20 (기준선의 2배 폭, 빈 셀 감소)
- sigma010_fill: sigma=0.10 + 빈 셀 1칸(0.25m) 이웃 채움(학습 없음)

SAM 게이팅 점수 맵은 모든 후보에서 기존 sigma=0.10 분포로 splat해
고정한다(게이트를 바꾸지 않고 특징 BEV 변화만 분리).

지표 분모를 세 가지로 나눠 보고한다.
- own: 후보 자기 커버리지(weight>0.01) 안의 라벨 셀 (기존 방식,
  기준선 재현 확인용). 재현율 분모는 커버된 차량 셀.
- common: 전 후보가 모두 커버한 라벨 셀 (같은 분모 비교).
- all: 라벨 있는 모든 셀 (빈 셀까지 분모에 포함, 채움 효과 확인).

CARLA와 동시 실행 금지. 실행 환경: venv-da3 python +
PYTHONPATH=venv-sam2 site-packages (transformers).
"""

import argparse
import json
import os
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

from da3_depth import CAMERAS, GROUND_TAGS, RIG
from da3_multiview import VIEWS, align_depth_z, unfold_view
from dinov2_lss import (BEV_N, CLASS_NAMES, GRID_H, GRID_W, LSS_VIEWS,
                        TAG_TO_CLASS, bev_label_map, build_dinov2,
                        coverage_stats, depth_distribution, dino_features,
                        load_frame, merge_bev, pca_project, pca_rgb,
                        ridge_probe, sample_grid, splat_bev)

FRAMES = [30, 40, 50, 60, 70, 80, 90, 100, 110]
TARGET_IDX = 4                     # frame_000070
GATE_THRESHOLD = 0.05              # Lee 고정값
# 후보: 이름 -> (깊이 모드, sigma_log, 빈 셀 채움 여부)
CANDIDATES = {
    "point": ("da3_point", None, False),
    "sigma005": ("da3_gauss", 0.05, False),
    "sigma010": ("da3_gauss", 0.10, False),
    "sigma020": ("da3_gauss", 0.20, False),
    "sigma010_fill": ("da3_gauss", 0.10, True),
}
BASELINE = "sigma010"
# 기존 기준선 수치 (2026-12-16/17, own 분모, 9프레임 합산)
EXPECTED_BASELINE = {
    "baseline": {"tp": 875, "fp": 3240, "fn": 40},
    "gated@0.05": {"tp": 825, "fp": 1066, "fn": 90},
}


def fill_empty(feat, weight, thresh=0.01):
    """빈 셀(weight<=thresh)을 3x3 이웃 가중평균 특징으로 1칸 채운다.

    학습 없는 최근접 확산 1회. 채워진 셀의 weight는 이웃 평균
    weight의 절반으로 둬 원래 관측 셀보다 신뢰도를 낮게 표시한다.
    이웃에 관측 셀이 없는 빈 셀은 그대로 둔다.
    """
    feat = feat.copy()
    weight = weight.copy()
    empty = weight <= thresh
    if not empty.any():
        return feat, weight
    pad_f = np.pad(feat * weight[..., None], ((1, 1), (1, 1), (0, 0)))
    pad_w = np.pad(weight, 1)
    acc = np.zeros_like(feat)
    wacc = np.zeros_like(weight)
    cnt = np.zeros_like(weight)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            acc += pad_f[dy:dy + BEV_N, dx:dx + BEV_N]
            w = pad_w[dy:dy + BEV_N, dx:dx + BEV_N]
            wacc += w
            cnt += (w > thresh)
    fillable = empty & (wacc > thresh) & (cnt > 0)
    feat[fillable] = (acc[fillable]
                      / np.maximum(wacc[fillable], 1e-9)[:, None])
    weight[fillable] = 0.5 * wacc[fillable] / np.maximum(cnt[fillable], 1)
    return feat, weight


def build_candidate_bev(records, mode, sigma, do_fill):
    """뷰 기록(feat64 포함) -> 후보 BEV (특징, 가중치)."""
    parts = []
    for r in records:
        if mode == "da3_gauss":
            prob = depth_distribution(r["da3_depth"], mode, sigma_log=sigma)
        else:
            prob = depth_distribution(r["da3_depth"], mode)
        vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
        prob = prob * vw[:, None]
        parts.append(splat_bev(r["feat64"], r["dirs"],
                               np.array(RIG[r["cam"]]["pos"]), prob))
    feat, weight = merge_bev(parts)
    if do_fill:
        feat, weight = fill_empty(feat, weight)
    return feat, weight


def process_frame(frame_dir, dino, da3, sam):
    """한 프레임: 뷰마다 DINO-S/DA3/SAM 격자 (vitb_bev와 동일 절차)."""
    import torch
    from sam2_busy13 import mask_fraction_grid, sam_masks, select_grid_masks

    images, sems, gt_depths = load_frame(frame_dir)
    label, _purity, _votes = bev_label_map(sems, gt_depths)
    records = []
    for name in CAMERAS:
        sem_full = np.asarray(Image.fromarray(sems[name]).resize(
            (images[name].shape[1], images[name].shape[0]), Image.NEAREST))
        for view_name in LSS_VIEWS:
            yaw, pitch = VIEWS[view_name]
            view = unfold_view(images[name], sem_full, name, yaw, pitch)
            feat = dino_features(dino, [view["image"]])[0]
            fd, path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            Image.fromarray(view["image"]).save(path)
            with torch.no_grad():
                pred = da3.inference([path])
            os.unlink(path)
            d = np.asarray(pred.depth[0], dtype=np.float32)
            if d.shape != view["image"].shape[:2]:
                d = np.asarray(Image.fromarray(d).resize(
                    (view["image"].shape[1], view["image"].shape[0]),
                    Image.BILINEAR))
            mask = (np.isin(view["sem"], GROUND_TAGS)
                    & np.isfinite(view["ground_t"])
                    & (view["ground_t"] > 2) & (view["ground_t"] < 25))
            _m, aligned = align_depth_z(
                d, np.cos(view["axis_angle"]), view["ground_t"], mask)
            da3_depth = sample_grid(aligned).ravel()
            gx = np.linspace(20, 620, 24)
            gy = np.linspace(15, 465, 18)
            grid_pts = [(float(x), float(y)) for y in gy for x in gx]
            gmasks, gscores = sam_masks(sam, view["image"], grid_pts)
            da3_full = np.asarray(Image.fromarray(
                da3_depth.reshape(GRID_H, GRID_W).astype(np.float32)).resize(
                (640, 480), Image.BILINEAR))
            height_full = RIG[name]["pos"][2] \
                + view["dirs"][..., 2] * da3_full
            heights = []
            for m in gmasks:
                hv = height_full[m & np.isfinite(height_full)]
                heights.append((float(np.median(hv)) if len(hv) else -9,
                                float(np.percentile(hv, 90))
                                if len(hv) else -9))
            grid_object, _kept = select_grid_masks(gmasks, gscores, heights)
            sem_grid = sample_grid(view["sem"]).ravel()
            patch_cls = np.full(len(sem_grid), -1)
            for tag, ci in TAG_TO_CLASS.items():
                patch_cls[sem_grid == tag] = ci
            records.append({
                "cam": name, "view": view_name,
                "feat": feat.reshape(-1, feat.shape[2]),
                "patch_cls": patch_cls,
                "dirs": sample_grid(view["dirs"]).reshape(-1, 3),
                "da3_depth": da3_depth,
                "cos_axis": sample_grid(np.cos(view["axis_angle"])).ravel(),
                "sam_frac": mask_fraction_grid(grid_object).ravel(),
            })
            print(f"{os.path.basename(frame_dir)} {name}/{view_name}",
                  flush=True)
    import bev as bev_mod
    cams = bev_mod.load_rig(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    rgb_bev, _cov, _xx, _yy, _fp = bev_mod.make_bev(
        images, cams, extent=15.0, res=0.25, body_render=False)
    return {"label": label, "view_records": records, "rgb_bev": rgb_bev,
            "images": images}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",
                    default="~/carla-work/busy13-data/async-default")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint",
                    default="~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt")
    ap.add_argument("--da3-model", default="~/carla-work/da3-weights/DA3-BASE")
    ap.add_argument("--dino-weights",
                    default="~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = os.path.expanduser(args.data_dir)
    frame_dirs = [os.path.join(data, f"frame_{i:06d}") for i in FRAMES]

    import torch
    from depth_anything_3.api import DepthAnything3
    from sam2_busy13 import add_counts, load_sam2, metric, ridge_fit_predict
    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    dino, load_info = build_dinov2(os.path.expanduser(args.dino_weights),
                                   "vits14")
    print("DINO 로드:", load_info, flush=True)
    assert not load_info["missing"], load_info
    sam, sam_info = load_sam2(os.path.expanduser(args.checkpoint))
    da3 = DepthAnything3.from_pretrained(
        os.path.expanduser(args.da3_model)).to("cuda").eval()
    print("SAM/DA3 로드 완료", flush=True)

    results = [process_frame(fd, dino, da3, sam) for fd in frame_dirs]
    peak_mib = torch.cuda.max_memory_allocated() / 1024 ** 2

    # pooled PCA64 (기존과 동일)
    all_feat = np.concatenate(
        [r["feat"] for res in results for r in res["view_records"]], axis=0)
    proj, _m, _c, eig = pca_project(all_feat)
    offset = 0
    for res in results:
        for r in res["view_records"]:
            n = len(r["feat"])
            r["feat64"] = proj[offset:offset + n]
            offset += n

    # 후보별 BEV + SAM 게이팅 점수(기준선 분포 고정)
    for res in results:
        res["bev"] = {name: build_candidate_bev(res["view_records"], *cfg)
                      for name, cfg in CANDIDATES.items()}
        parts = []
        for r in res["view_records"]:
            prob = depth_distribution(r["da3_depth"], "da3_gauss",
                                      sigma_log=0.10)
            vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
            prob = prob * vw[:, None]
            parts.append(splat_bev(
                r["sam_frac"][:, None].astype(np.float32), r["dirs"],
                np.array(RIG[r["cam"]]["pos"]), prob))
        score, score_w = merge_bev(parts)
        res["sam_score"] = score[:, :, 0]
        # 게이트 점수 맵도 같은 splat 희소성을 가지므로 빈 셀 채움 변형
        filled, _fw = fill_empty(score, score_w)
        res["sam_score_fill"] = filled[:, :, 0]

    groups = [[i for i in range(len(results)) if i % 2 == 0],
              [i for i in range(len(results)) if i % 2 == 1]]
    veh_idx = CLASS_NAMES.index("vehicle")

    # 공통 마스크: 전 후보 커버 + 라벨
    for res in results:
        common = res["label"] >= 0
        for name in CANDIDATES:
            common &= res["bev"][name][1] > 0.01
        res["common_valid"] = common

    metrics = {
        "frames": [f"frame_{i:06d}" for i in FRAMES],
        "gate_threshold": GATE_THRESHOLD,
        "candidates": {k: {"mode": v[0], "sigma_log": v[1], "fill": v[2]}
                       for k, v in CANDIDATES.items()},
        "sam": sam_info,
        "pca64_var_ratio": float(eig[:64].sum() / eig.sum()),
        "vram_peak_mib": peak_mib,
        "label_vehicle_cells_per_frame": [
            int((res["label"] == veh_idx).sum()) for res in results],
        "label_vehicle_cells_total": int(sum(
            (res["label"] == veh_idx).sum() for res in results)),
        "common_vehicle_cells_total": int(sum(
            ((res["label"] == veh_idx) & res["common_valid"]).sum()
            for res in results)),
        "results": {},
    }

    for name in CANDIDATES:
        def dataset(idxs, name=name):
            xs, ys = [], []
            for i in idxs:
                lab = results[i]["label"]
                feat, weight = results[i]["bev"][name]
                mask = (lab >= 0) & (weight > 0.01)
                xs.append(feat[mask]); ys.append(lab[mask])
            return np.concatenate(xs), np.concatenate(ys)

        # BEV 프로브 (교차 패리티, 자기 커버리지)
        both = [ridge_probe(*dataset(groups[tr]), *dataset(groups[te]))
                for tr, te in ((0, 1), (1, 0))]
        veh = [b for b in both if b and "vehicle" in b["per_class_ridge"]]
        probe = {
            "balanced_acc_mean": float(np.mean(
                [b["ridge_balanced_acc"] for b in both if b])),
            "vehicle_recall_mean": float(np.mean(
                [b["per_class_ridge"]["vehicle"] for b in veh])),
            "vehicle_precision_mean": float(np.mean(
                [b["per_class_precision"]["vehicle"] for b in veh])),
            "vehicle_iou_mean": float(np.mean(
                [b["per_class_iou"]["vehicle"] for b in veh])),
        }
        # 커버리지 (9프레임 평균)
        covs = [coverage_stats(res["bev"][name][1], res["label"])
                for res in results]
        coverage = {k: float(np.mean([c[k] for c in covs]))
                    for k in ("bev_coverage_pct",
                              "labeled_cell_coverage_pct",
                              "vehicle_cell_coverage_pct")}
        coverage["empty_pct"] = 100.0 - coverage["bev_coverage_pct"]

        # 차량 예측 + 게이팅 합산 (분모 3종)
        counts = {}
        def add(key, pred, gt, valid):
            counts.setdefault(key, [0, 0, 0])
            add_counts(counts[key], pred, gt, valid)
        for te_g in (0, 1):
            tr_g = 1 - te_g
            x_tr, y_tr = dataset(groups[tr_g])
            classes = [c for c in sorted(set(y_tr.tolist()))
                       if (y_tr == c).sum() >= 30]
            for i in groups[te_g]:
                feat, weight = results[i]["bev"][name]
                pred = ridge_fit_predict(
                    x_tr, y_tr, feat.reshape(-1, feat.shape[2]), classes)
                pred_map = pred.reshape(BEV_N, BEV_N) == veh_idx
                results[i].setdefault("pred", {})[name] = pred_map
                lab = results[i]["label"]
                gt = lab == veh_idx
                gated = pred_map & (results[i]["sam_score"] > GATE_THRESHOLD)
                gated_fill = pred_map & (
                    results[i]["sam_score_fill"] > GATE_THRESHOLD)
                own = (lab >= 0) & (weight > 0.01)
                add("own_baseline", pred_map, gt, own)
                add("own_gated@0.05", gated, gt, own)
                add("common_gated@0.05", gated, gt,
                    results[i]["common_valid"])
                add("all_gated@0.05", gated, gt, lab >= 0)
                add("all_baseline", pred_map, gt, lab >= 0)
                add("own_gated_fillscore@0.05", gated_fill, gt, own)
                add("all_gated_fillscore@0.05", gated_fill, gt, lab >= 0)
        entry = {"probe": probe, "coverage_mean": coverage,
                 "counts": {k: metric(*v) for k, v in sorted(counts.items())}}
        metrics["results"][name] = entry
        print(name, "cov", {k: round(v, 1) for k, v in coverage.items()},
              "own_gated", entry["counts"]["own_gated@0.05"],
              "all_gated", entry["counts"]["all_gated@0.05"], flush=True)

    # 기준선 재현 확인
    base = metrics["results"][BASELINE]["counts"]
    repro = {}
    for key, exp in (("own_baseline", EXPECTED_BASELINE["baseline"]),
                     ("own_gated@0.05", EXPECTED_BASELINE["gated@0.05"])):
        got = {k: base[key][k] for k in ("tp", "fp", "fn")}
        repro[key] = {"expected": exp, "got": got, "match": got == exp}
    metrics["baseline_reproduction"] = repro
    print("기준선 재현:", repro, flush=True)

    # 최선 후보: all 분모 게이팅 IoU (고정 분모, 빈 셀 페널티 포함)
    best = max(CANDIDATES, key=lambda n: metrics["results"][n]["counts"]
               ["all_gated@0.05"]["iou"])
    metrics["best_by_all_gated_iou"] = best
    metrics["elapsed_s"] = round(time.time() - t_start, 1)

    # frame_000070 렌더 데이터 (최선 + 기준선)
    import bev as bev_mod
    target = results[TARGET_IDX]
    cams = bev_mod.load_rig(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    bev_img, _c, _x, _y, _f = bev_mod.make_bev(
        target["images"], cams, extent=15.0, res=0.05, body_render=True)
    Image.fromarray(bev_img).save(os.path.join(args.out, "bev_body.png"))
    lab = target["label"]
    gt_vehicle = lab == veh_idx
    save = {"gt_vehicle": gt_vehicle, "sam_score": target["sam_score"],
            "label": lab}
    frame70 = {"gt_vehicle_cells": int(gt_vehicle.sum())}
    for name in CANDIDATES:
        feat, weight = target["bev"][name]
        pred = target["pred"][name]
        gated = pred & (target["sam_score"] > GATE_THRESHOLD)
        save[f"pred_{name}"] = pred
        save[f"gated_{name}"] = gated
        save[f"gated_fill_{name}"] = pred & (
            target["sam_score_fill"] > GATE_THRESHOLD)
        save[f"weight_{name}"] = weight
        Image.fromarray(pca_rgb(feat, weight)).save(
            os.path.join(args.out, f"pca_{name}.png"))
        own = (lab >= 0) & (weight > 0.01)
        frame70[name] = {
            "own_gated@0.05": metric(
                int((gated & gt_vehicle & own).sum()),
                int((gated & ~gt_vehicle & own).sum()),
                int((~gated & gt_vehicle & own).sum())),
            "all_gated@0.05": metric(
                int((gated & gt_vehicle & (lab >= 0)).sum()),
                int((gated & ~gt_vehicle & (lab >= 0)).sum()),
                int((~gated & gt_vehicle & (lab >= 0)).sum())),
        }
    # a_bev_render compose 호환 키 (최선 후보 기준)
    feat, weight = target["bev"][best]
    Image.fromarray(pca_rgb(feat, weight)).save(
        os.path.join(args.out, "pca.png"))
    save["dino_pred"] = save[f"pred_{best}"]
    save["gated_005"] = save[f"gated_{best}"]
    save["weight"] = weight
    save["valid"] = (lab >= 0) & (weight > 0.01)
    np.savez_compressed(os.path.join(args.out, "masks.npz"), **save)
    metrics["frame_000070"] = frame70

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "repro": repro,
                      "elapsed_s": metrics["elapsed_s"],
                      "vram_peak_mib": peak_mib},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
