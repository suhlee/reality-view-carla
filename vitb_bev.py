#!/usr/bin/env python3
"""DINOv2 ViT-B/14 vs ViT-S/14 BEV 비교 + SAM 게이팅 @0.05 렌더 데이터
(2026-12-17).

busy13 frame 30..110 9프레임에서 기존 파이프라인(어안 4대 x 가상
핀홀 3뷰=12뷰, 동결 특징 pooled PCA64, DA3-BASE gauss 깊이 분포,
LSS BEV ±15m/0.25m 셀)을 그대로 유지하고 인코더만 바꾼다.
DA3 깊이와 SAM2.1 격자 객체 마스크는 한 번만 계산해 두 인코더가
공유하므로, 차이는 인코더뿐이다.

산출물 (--out):
- metrics.json: 뷰/BEV/공통 마스크 프로브, SAM 게이팅 @0.05/@0.3,
  속도(뷰당 ms), VRAM 피크, 가중치 SHA-256
- bev_body.png, pca_vits14.png, pca_vitb14.png (frame_000070)
- masks.npz: gt/dino_pred/gated_005/gated_03 (인코더별), sam_score
  -> a_bev_render.py compose 입력과 호환되는 키(gt_vehicle,
     dino_pred, gated_005, gated_03)는 ViT-S 기준으로 함께 저장

CARLA와 동시 실행 금지. 실행 환경: venv-da3 python +
PYTHONPATH=venv-sam2 site-packages (transformers).
"""

import argparse
import hashlib
import json
import os
import tempfile
import time

import numpy as np
from PIL import Image

from da3_depth import CAMERAS, GROUND_TAGS, RIG
from da3_multiview import VIEWS, align_depth_z, unfold_view
from dinov2_lss import (BEV_N, CLASS_NAMES, GRID_H, GRID_W, LSS_VIEWS,
                        MODES, TAG_TO_CLASS, bev_label_map, build_bev_modes,
                        build_dinov2, coverage_stats, depth_distribution,
                        dino_features, fill_empty, load_frame, merge_bev, pca_project,
                        pca_rgb, ridge_probe, sample_grid, splat_bev)
from sam2_busy13 import (add_counts, load_sam2, mask_fraction_grid, metric,
                         ridge_fit_predict, sam_masks, select_grid_masks)

FRAMES = [30, 40, 50, 60, 70, 80, 90, 100, 110]
TARGET_IDX = 4                     # frame_000070
ENCODERS = ("vits14", "vitb14")
THRESHOLDS = (0.05, 0.3)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def process_frame_both(frame_dir, dinos, da3, sam):
    """한 프레임: 뷰마다 DA3/SAM 1회 + 인코더 2종 특징."""
    import torch

    images, sems, gt_depths = load_frame(frame_dir)
    label, _purity, _votes = bev_label_map(sems, gt_depths)
    records = []
    ms = {e: [] for e in ENCODERS}
    da3_ms, sam_ms = [], []
    for name in CAMERAS:
        sem_full = np.asarray(Image.fromarray(sems[name]).resize(
            (images[name].shape[1], images[name].shape[0]), Image.NEAREST))
        for view_name in LSS_VIEWS:
            yaw, pitch = VIEWS[view_name]
            view = unfold_view(images[name], sem_full, name, yaw, pitch)
            rec = {"cam": name, "view": view_name}
            for enc in ENCODERS:
                torch.cuda.synchronize()
                t0 = time.time()
                feat = dino_features(dinos[enc], [view["image"]])[0]
                torch.cuda.synchronize()
                ms[enc].append((time.time() - t0) * 1000)
                rec[f"feat_{enc}"] = feat.reshape(-1, feat.shape[2])
            # DA3 깊이 (process_frame과 동일)
            fd, path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            Image.fromarray(view["image"]).save(path)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                pred = da3.inference([path])
            torch.cuda.synchronize()
            da3_ms.append((time.time() - t0) * 1000)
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
            # SAM 격자 객체 마스크 (sam2_busy13 grid와 동일)
            gx = np.linspace(20, 620, 24)
            gy = np.linspace(15, 465, 18)
            grid_pts = [(float(x), float(y)) for y in gy for x in gx]
            t0 = time.time()
            gmasks, gscores = sam_masks(sam, view["image"], grid_pts)
            torch.cuda.synchronize()
            sam_ms.append((time.time() - t0) * 1000)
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
            gt_view = gt_depths[name][view["src_v"], view["src_u"]]
            sem_grid = sample_grid(view["sem"]).ravel()
            patch_cls = np.full(len(sem_grid), -1)
            for tag, ci in TAG_TO_CLASS.items():
                patch_cls[sem_grid == tag] = ci
            rec.update({
                "rgb": sample_grid(view["image"]).reshape(-1, 3)
                       .astype(np.float32) / 255.0,
                "patch_cls": patch_cls,
                "dirs": sample_grid(view["dirs"]).reshape(-1, 3),
                "da3_depth": da3_depth,
                "gt_depth": sample_grid(gt_view).ravel(),
                "ground_depth": sample_grid(view["ground_t"]).ravel(),
                "cos_axis": sample_grid(np.cos(view["axis_angle"])).ravel(),
                "sam_frac": mask_fraction_grid(grid_object).ravel(),
            })
            records.append(rec)
            print(f"{os.path.basename(frame_dir)} {name}/{view_name} "
                  + " ".join(f"{e} {ms[e][-1]:.0f}ms" for e in ENCODERS)
                  + f" da3 {da3_ms[-1]:.0f}ms sam {sam_ms[-1]:.0f}ms",
                  flush=True)
    import bev as bev_mod
    cams = bev_mod.load_rig(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    rgb_bev, _cov, _xx, _yy, _fp = bev_mod.make_bev(
        images, cams, extent=15.0, res=0.25, body_render=False)
    return {"label": label, "view_records": records, "rgb_bev": rgb_bev,
            "images": images, "ms": ms, "da3_ms": da3_ms, "sam_ms": sam_ms}


def probe_summary(both):
    valid = [b for b in both if b]
    veh = [b for b in valid if "vehicle" in b["per_class_ridge"]]
    out = {
        "balanced_acc_mean": float(np.mean(
            [b["ridge_balanced_acc"] for b in valid])),
        "classes": valid[0]["classes"],
        "directions": both,
    }
    if veh:
        out["vehicle"] = {
            "recall_mean": float(np.mean(
                [b["per_class_ridge"]["vehicle"] for b in veh])),
            "precision_mean": float(np.mean(
                [b["per_class_precision"]["vehicle"] for b in veh])),
            "iou_mean": float(np.mean(
                [b["per_class_iou"]["vehicle"] for b in veh])),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",
                    default="~/carla-work/busy13-data/async-default")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint",
                    default="~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt")
    ap.add_argument("--da3-model", default="~/carla-work/da3-weights/DA3-BASE")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = os.path.expanduser(args.data_dir)
    frame_dirs = [os.path.join(data, f"frame_{i:06d}") for i in FRAMES]

    import torch
    from depth_anything_3.api import DepthAnything3
    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    weights, dinos, load_info = {}, {}, {}
    for enc in ENCODERS:
        weights[enc] = os.path.expanduser(
            f"~/carla-work/dinov2-weights/dinov2_{enc}_pretrain.pth")
        dinos[enc], load_info[enc] = build_dinov2(weights[enc], enc)
        print(enc, "로드:", load_info[enc], flush=True)
        assert not load_info[enc]["missing"], load_info[enc]
    sam, sam_info = load_sam2(os.path.expanduser(args.checkpoint))
    da3 = DepthAnything3.from_pretrained(
        os.path.expanduser(args.da3_model)).to("cuda").eval()
    print("SAM/DA3 로드 완료", flush=True)

    results = [process_frame_both(fd, dinos, da3, sam) for fd in frame_dirs]
    peak_mib = torch.cuda.max_memory_allocated() / 1024 ** 2

    # 인코더별 pooled PCA64 -> 모드별 BEV (기존 build_bev_modes 재사용)
    pca_var = {}
    for enc in ENCODERS:
        all_feat = np.concatenate(
            [r[f"feat_{enc}"] for res in results
             for r in res["view_records"]], axis=0)
        proj, _m, _c, eig = pca_project(all_feat)
        pca_var[enc] = float(eig[:64].sum() / eig.sum())
        offset = 0
        for res in results:
            for r in res["view_records"]:
                n = len(r[f"feat_{enc}"])
                r[f"feat64_{enc}"] = proj[offset:offset + n]
                offset += n
    for enc in ENCODERS:
        for res in results:
            for r in res["view_records"]:
                r["feat64"] = r[f"feat64_{enc}"]
            res[f"bev_{enc}"] = build_bev_modes(res["view_records"])

    # SAM BEV 점수 맵 (인코더 무관, 한 번만)
    for res in results:
        parts = []
        for r in res["view_records"]:
            prob = depth_distribution(r["da3_depth"], "da3_gauss")
            vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
            prob = prob * vw[:, None]
            parts.append(splat_bev(
                r["sam_frac"][:, None].astype(np.float32), r["dirs"],
                np.array(RIG[r["cam"]]["pos"]), prob))
        score, _w = merge_bev(parts)
        score, _w = fill_empty(score, _w)  # A안 기본: 점수 맵도 채움
        res["sam_score"] = score[:, :, 0]

    groups = [[i for i in range(len(results)) if i % 2 == 0],
              [i for i in range(len(results)) if i % 2 == 1]]
    veh_idx = CLASS_NAMES.index("vehicle")
    metrics = {
        "frames": [f"frame_{i:06d}" for i in FRAMES],
        "weights": {e: {"path": weights[e], "sha256": sha256(weights[e]),
                        "load": load_info[e]} for e in ENCODERS},
        "sam": sam_info,
        "pca64_var_ratio": pca_var,
        "vram_peak_mib": peak_mib,
        "elapsed_s": round(time.time() - t_start, 1),
        "speed_ms_per_view_median": {
            **{e: float(np.median([v for res in results
                                   for v in res["ms"][e]]))
               for e in ENCODERS},
            "da3": float(np.median([v for res in results
                                    for v in res["da3_ms"]])),
            "sam_grid": float(np.median([v for res in results
                                         for v in res["sam_ms"]])),
        },
        "label_vehicle_cells_per_frame": [
            int((res["label"] == veh_idx).sum()) for res in results],
        "encoders": {},
    }

    for enc in ENCODERS:
        def bev_dataset(idxs, name, enc=enc):
            xs, ys = [], []
            for i in idxs:
                lab = results[i]["label"]
                if name == "rgb_ipm":
                    feat = results[i]["rgb_bev"].astype(np.float32) / 255.0
                    mask = lab >= 0
                else:
                    feat, weight = results[i][f"bev_{enc}"][name]
                    mask = (lab >= 0) & (weight > 0.01)
                xs.append(feat[mask]); ys.append(lab[mask])
            return np.concatenate(xs), np.concatenate(ys)

        def common_dataset(idxs, name, enc=enc):
            xs, ys = [], []
            for i in idxs:
                lab = results[i]["label"]
                mask = lab >= 0
                for m in MODES:
                    mask &= results[i][f"bev_{enc}"][m][1] > 0.01
                feat = (results[i]["rgb_bev"].astype(np.float32) / 255.0
                        if name == "rgb_ipm"
                        else results[i][f"bev_{enc}"][name][0])
                xs.append(feat[mask]); ys.append(lab[mask])
            return np.concatenate(xs), np.concatenate(ys)

        def patch_dataset(idxs, enc=enc):
            xs, ys = [], []
            for i in idxs:
                for r in results[i]["view_records"]:
                    ok = r["patch_cls"] >= 0
                    xs.append(r[f"feat64_{enc}"][ok])
                    ys.append(r["patch_cls"][ok])
            return np.concatenate(xs), np.concatenate(ys)

        entry = {"coverage_da3_gauss": [
            coverage_stats(res[f"bev_{enc}"]["da3_gauss"][1], res["label"])
            for res in results]}
        entry["bev_probe"] = {}
        for name in MODES + ["rgb_lss_da3_gauss", "dino_rgb_da3_gauss",
                             "rgb_ipm"]:
            both = [ridge_probe(*bev_dataset(groups[tr], name),
                                *bev_dataset(groups[te], name))
                    for tr, te in ((0, 1), (1, 0))]
            entry["bev_probe"][name] = probe_summary(both)
        entry["common_mask_probe"] = {}
        for name in MODES + ["rgb_lss_da3_gauss", "dino_rgb_da3_gauss",
                             "rgb_ipm"]:
            both = [ridge_probe(*common_dataset(groups[tr], name),
                                *common_dataset(groups[te], name))
                    for tr, te in ((0, 1), (1, 0))]
            entry["common_mask_probe"][name] = probe_summary(both)
        entry["view_probe"] = probe_summary(
            [ridge_probe(*patch_dataset(groups[tr]),
                         *patch_dataset(groups[te]), min_cells=50)
             for tr, te in ((0, 1), (1, 0))])

        # BEV 차량 예측 (반대 패리티 학습) + SAM 게이팅 합산 (sam2 방식)
        counts = {}
        def add(key, pred, gt, valid):
            counts.setdefault(key, [0, 0, 0])
            add_counts(counts[key], pred, gt, valid)
        for te_g in (0, 1):
            tr_g = 1 - te_g
            x_tr, y_tr = bev_dataset(groups[tr_g], "da3_gauss")
            classes = [c for c in sorted(set(y_tr.tolist()))
                       if (y_tr == c).sum() >= 30]
            for i in groups[te_g]:
                feat, weight = results[i][f"bev_{enc}"]["da3_gauss"]
                pred = ridge_fit_predict(
                    x_tr, y_tr, feat.reshape(-1, feat.shape[2]), classes)
                pred_map = pred.reshape(BEV_N, BEV_N) == veh_idx
                results[i][f"pred_{enc}"] = pred_map
                lab = results[i]["label"]
                valid = (lab >= 0) & (weight > 0.01)
                gt = lab == veh_idx
                add("baseline", pred_map, gt, valid)
                for thr in THRESHOLDS:
                    add(f"gated@{thr}",
                        pred_map & (results[i]["sam_score"] > thr),
                        gt, valid)
        entry["bev_vehicle_counts"] = {k: metric(*v)
                                       for k, v in sorted(counts.items())}
        metrics["encoders"][enc] = entry
        print(enc, "view balanced",
              round(entry["view_probe"]["balanced_acc_mean"], 3),
              "bev da3_gauss", entry["bev_probe"]["da3_gauss"].get("vehicle"),
              "counts", entry["bev_vehicle_counts"], flush=True)

    # frame_000070 렌더 데이터
    import bev as bev_mod
    target = results[TARGET_IDX]
    cams = bev_mod.load_rig(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    bev_img, _c, _x, _y, _f = bev_mod.make_bev(
        target["images"], cams, extent=15.0, res=0.05, body_render=True)
    Image.fromarray(bev_img).save(os.path.join(args.out, "bev_body.png"))
    lab = target["label"]
    gt_vehicle = lab == veh_idx
    _feat_s, weight_s = target["bev_vits14"]["da3_gauss"]
    valid = (lab >= 0) & (weight_s > 0.01)
    save = {"gt_vehicle": gt_vehicle, "sam_score": target["sam_score"],
            "label": lab, "weight": weight_s, "valid": valid}
    frame70 = {"gt_vehicle_cells": int(gt_vehicle.sum()),
               "gt_vehicle_cells_valid": int((gt_vehicle & valid).sum())}
    for enc in ENCODERS:
        feat, weight = target[f"bev_{enc}"]["da3_gauss"]
        Image.fromarray(pca_rgb(feat, weight)).save(
            os.path.join(args.out, f"pca_{enc}.png"))
        if enc == "vits14":  # a_bev_render compose 호환
            Image.fromarray(pca_rgb(feat, weight)).save(
                os.path.join(args.out, "pca.png"))
        pred = target[f"pred_{enc}"]
        save[f"dino_pred_{enc}"] = pred
        frame70[enc] = {}
        for thr in THRESHOLDS:
            gated = pred & (target["sam_score"] > thr)
            save[f"gated_{thr}_{enc}"] = gated
            frame70[enc][f"gated@{thr}"] = metric(
                int((gated & gt_vehicle & valid).sum()),
                int((gated & ~gt_vehicle & valid).sum()),
                int((~gated & gt_vehicle & valid).sum()))
        frame70[enc]["baseline"] = metric(
            int((pred & gt_vehicle & valid).sum()),
            int((pred & ~gt_vehicle & valid).sum()),
            int((~pred & gt_vehicle & valid).sum()))
    # a_bev_render compose 호환 키 (ViT-S 기준)
    save["dino_pred"] = save["dino_pred_vits14"]
    save["gated_005"] = save["gated_0.05_vits14"]
    save["gated_03"] = save["gated_0.3_vits14"]
    np.savez_compressed(os.path.join(args.out, "masks.npz"), **save)
    metrics["frame_000070"] = frame70
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: metrics[k] for k in
                      ("speed_ms_per_view_median", "vram_peak_mib",
                       "pca64_var_ratio", "frame_000070")},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
