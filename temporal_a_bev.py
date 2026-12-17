#!/usr/bin/env python3
"""A안 특징 BEV + 시간 누적 결합 (2026-12-17, Lee 승인 순서 2번).

오늘 확정한 A안 기본값(A_PATH_DEFAULTS: 어안4, DINOv2 ViT-S,
sigma_log=0.10, 빈 셀 1칸 채움 특징+SAM 게이트, SAM 임계값 0.05)
위에 시간 누적(temporal accumulation)과 시맨틱 마스크 잔상 제거를
결합한다. 기존 검증은 RGB 지면 BEV 기준이었다(차 밑 0%->100%,
잔상 0.75m2->0, 2026-12-15). 여기서는 같은 원리를 A안의
의미 특징 BEV(0.25m 셀, PCA64)에 적용한다.

결합 규칙 (지면 레이어와 차량 탐지를 동시에 지키기 위해):
- 현재 관측 셀(weight>0.01)은 항상 현재 특징을 쓴다. 현재 차량
  셀도 그대로 유지되므로 차량 탐지는 현재 프레임 기준이다.
- 과거 누적은 현재 못 보는 셀만 채운다(차 밑 footprint, 빈 셀).
- 과거를 저장할 때는 동적 셀(시맨틱 마스크 기반 dynamic 우세 셀)을
  제외한다. 떠난 차량의 특징이 과거에서 되살아나는 잔상(ghost)을
  막기 위해서다. 마스킹을 끈 변형도 병행해 잔상을 정량 비교한다.
- SAM 게이트 점수와 RGB IPM BEV도 같은 규칙으로 누적한다.

평가 (busy13 frame 30..110 9프레임, 기존 실험과 동일):
- 프로브(ridge)는 현재 프레임만 BEV로 학습해 세 변형(현재만 /
  시간 누적+마스킹 / 시간 누적 마스킹 없음)에 같은 분류기를 적용한다.
  분류기를 고정해야 시간 누적 자체의 효과만 분리된다.
- 차량 지표는 전체 분모(라벨 있는 모든 셀) 게이팅 @0.05 합산.
- 커버리지는 footprint/근거리/전체 구역별로 전후 비교한다.

주의: 동적 마스크는 CARLA GT 시맨틱에서 온다. 실차에서는 분할
모델 추론이 필요하고 그 오류 영향은 미검증이다(기존 잔상 제거와
같은 한계). 자세도 CARLA GT 자세다.

CARLA와 동시 실행 금지. 실행 환경: venv-da3 python +
PYTHONPATH=venv-sam2 site-packages (transformers).
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw

import bev as bev_mod
import temporal
from bev_depth_empty import FRAMES, build_candidate_bev, process_frame
from dinov2_lss import (BEV_EXTENT, BEV_N, BEV_RES, CLASS_NAMES,
                        DEFAULT_SAM_GATE_THRESHOLD, build_dinov2,
                        build_gate_score_map, coverage_stats, label_rgb,
                        pca_project)

GATE_THRESHOLD = DEFAULT_SAM_GATE_THRESHOLD
WEIGHT_THRESH = 0.01
DYNAMIC_FRAC_THRESH = 0.5     # temporal.py 잔상 제거와 같은 기준
DYNAMIC_DILATE_CELLS = 1      # 0.25m 셀 1칸 팽창 (번짐 경계)


# ------------------------------------------------------------------ warp
def warp_float(arr, prev_pos, prev_basis, cur_pos, cur_basis,
               extent=BEV_EXTENT, res=BEV_RES):
    """이전 ego 좌표계 float 배열 (n,n) 또는 (n,n,c)을 현재로 warp.

    temporal.warp_to_current의 float 버전 (특징/점수/가중치용).
    반환: warp된 배열, 유효 마스크 (n,n).
    """
    arr = np.asarray(arr, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[:, :, None]
    n = arr.shape[0]
    cols = (np.arange(n) + 0.5) * res - extent
    rows = extent - (np.arange(n) + 0.5) * res
    yy, xx = np.meshgrid(cols, rows)
    ego_xy = np.stack([xx.ravel(), yy.ravel()], axis=1)
    world = cur_pos + ego_xy @ cur_basis.T
    prev_xy = (world - prev_pos) @ prev_basis
    col = (prev_xy[:, 1] + extent) / res - 0.5
    row = (extent - prev_xy[:, 0]) / res - 0.5
    valid = (col >= 0) & (col <= n - 1) & (row >= 0) & (row <= n - 1)
    c0 = np.clip(np.floor(col).astype(int), 0, n - 2)
    r0 = np.clip(np.floor(row).astype(int), 0, n - 2)
    dc = np.clip(col - c0, 0, 1)[:, None]
    dr = np.clip(row - r0, 0, 1)[:, None]
    flat = arr.reshape(n * n, -1)
    idx = lambda r, c: r * n + c  # noqa: E731
    out = (flat[idx(r0, c0)] * (1 - dr) * (1 - dc)
           + flat[idx(r0, c0 + 1)] * (1 - dr) * dc
           + flat[idx(r0 + 1, c0)] * dr * (1 - dc)
           + flat[idx(r0 + 1, c0 + 1)] * dr * dc)
    out = out.reshape(n, n, -1)
    if squeeze:
        out = out[:, :, 0]
    return out, valid.reshape(n, n)


def cell_grid(extent=BEV_EXTENT, res=BEV_RES):
    """셀 중심 x(전방)/y(오른쪽) 그리드와 footprint 마스크."""
    n = int(round(2 * extent / res))
    cols = (np.arange(n) + 0.5) * res - extent
    rows = extent - (np.arange(n) + 0.5) * res
    yy, xx = np.meshgrid(cols, rows)
    footprint = ((np.abs(xx) < 2.347) & (np.abs(yy) < 0.925))
    return xx, yy, footprint


# -------------------------------------------------------------- 누적기
class FeatureTemporalAccumulator:
    """A안 특징 BEV 시간 누적기.

    현재 관측 셀은 현재 값, 못 보는 셀은 과거 정적 관측으로 채운다.
    저장 단계에서 동적 셀을 제외(mask_dynamic=True)해 잔상을 막는다.
    """

    def __init__(self, mask_dynamic=True, extent=BEV_EXTENT, res=BEV_RES,
                 weight_thresh=WEIGHT_THRESH):
        self.mask_dynamic = mask_dynamic
        self.extent, self.res = extent, res
        self.weight_thresh = weight_thresh
        self.stored = None       # dict: feat/weight/gate/gate_w/rgb
        self.observed = None     # 저장된 정적 관측 여부
        self.age = None          # 저장 셀 관측 나이 (프레임 수)
        self.contaminated = None  # 동적에서 온 저장 셀 (마스킹 없을 때)
        self.pos = self.basis = None
        self.frames = 0

    def _warp_state(self, pos, basis):
        w = {}
        for key in ("feat", "weight", "gate", "gate_w", "rgb"):
            w[key], valid = warp_float(self.stored[key], self.pos,
                                       self.basis, pos, basis,
                                       self.extent, self.res)
        obs, _ = warp_float(self.observed.astype(float), self.pos,
                            self.basis, pos, basis, self.extent, self.res)
        age, _ = warp_float(np.maximum(self.age, 0).astype(float),
                            self.pos, self.basis, pos, basis,
                            self.extent, self.res)
        cont, _ = warp_float(self.contaminated.astype(float), self.pos,
                             self.basis, pos, basis, self.extent, self.res)
        w["past"] = valid & (obs > 0.5)
        w["age"] = age
        w["contaminated"] = valid & (cont > 0.5)
        return w

    def update(self, feat, weight, gate, gate_w, rgb, dynamic, pos, basis):
        """한 프레임 반영. 반환: 출력 BEV dict + 지표 dict."""
        cur_obs = weight > self.weight_thresh
        gate_obs = gate_w > self.weight_thresh
        metrics = {"frame": self.frames,
                   "dynamic_cells": int(dynamic.sum())}
        if self.stored is None:
            out = {"feat": feat.copy(), "weight": weight.copy(),
                   "gate": gate.copy(), "gate_w": gate_w.copy(),
                   "rgb": rgb.copy()}
            filled = np.zeros_like(cur_obs)
            ghost = np.zeros_like(cur_obs)
            past = np.zeros_like(cur_obs)
            past_age = np.zeros_like(weight, dtype=float)
            past_cont = np.zeros_like(cur_obs)
            warped = None
        else:
            warped = self._warp_state(pos, basis)
            past = warped["past"]
            past_age = warped["age"]
            past_cont = warped["contaminated"]
            filled = ~cur_obs & past
            ghost = filled & past_cont
            out = {"feat": feat.copy(), "weight": weight.copy(),
                   "gate": gate.copy(), "gate_w": gate_w.copy(),
                   "rgb": rgb.copy()}
            out["feat"][filled] = warped["feat"][filled]
            out["weight"][filled] = warped["weight"][filled]
            out["rgb"][filled] = warped["rgb"][filled]
            filled_gate = ~gate_obs & past
            out["gate"][filled_gate] = warped["gate"][filled_gate]
            out["gate_w"][filled_gate] = warped["gate_w"][filled_gate]
            metrics["filled_gate_cells"] = int(filled_gate.sum())
        metrics.update(
            filled_cells=int(filled.sum()),
            filled_age_mean=(round(float(past_age[filled].mean()), 2)
                             if filled.any() else None),
            ghost_cells=int(ghost.sum()),
            ghost_area_m2=round(float(ghost.sum()) * self.res ** 2, 2),
        )
        # 다음 프레임을 위한 저장: 정적 관측만 남긴다.
        static_obs = cur_obs & ~dynamic if self.mask_dynamic else cur_obs
        keep_past = past & ~static_obs
        if self.mask_dynamic:
            # 현재 동적 셀은 과거 정적 관측이 있으면 그걸 유지, 없으면 빈칸
            keep_past = past & ~static_obs
        stored = {}
        for key, cur in (("feat", feat), ("weight", weight),
                         ("gate", gate), ("gate_w", gate_w), ("rgb", rgb)):
            arr = np.zeros_like(cur, dtype=float)
            arr[static_obs] = cur[static_obs]
            if warped is not None:
                arr[keep_past] = warped[key][keep_past]
            stored[key] = arr
        self.stored = stored
        self.observed = static_obs | keep_past
        self.age = np.where(static_obs, 0,
                            np.where(keep_past,
                                     np.round(past_age).astype(int) + 1, -1))
        if self.mask_dynamic:
            self.contaminated = np.zeros_like(cur_obs)
        else:
            self.contaminated = ((past_cont & keep_past)
                                 | (cur_obs & dynamic))
        metrics["stored_contaminated_cells"] = int(self.contaminated.sum())
        metrics["stored_observed_cells"] = int(self.observed.sum())
        self.pos, self.basis = pos, basis
        self.frames += 1
        return out, filled, metrics


def zone_coverage(weight, extent=BEV_EXTENT, res=BEV_RES):
    """구역별 커버리지 % (weight>0.01 셀 비율)."""
    xx, yy, footprint = cell_grid(extent, res)
    radius = np.hypot(xx, yy)
    covered = weight > WEIGHT_THRESH
    zones = {
        "footprint_under_body": footprint,
        "near_0-3m_excl_footprint": ~footprint & (radius < 3),
        "radius_0-15m": radius <= extent,
        "radius_0-15m_excl_footprint": ~footprint & (radius <= extent),
    }
    return {k: round(100 * float(covered[z].mean()), 1)
            for k, z in zones.items() if z.any()}


def dynamic_cells(images_sems, cams):
    """시맨틱 마스크 -> BEV 동적 우세 셀 (0.25m 격자).

    bev.make_bev의 dynamic_weight_frac>0.5 기준(temporal.py와 동일)에
    1칸 팽창. RGB BEV도 함께 반환한다(렌더/누적용, 차체 렌더 없음).
    """
    images, sems = images_sems
    masks = {name: temporal.dynamic_mask_from_semantic(sems[name])
             for name in sems}
    rgb_bev, _cov, _x, _y, _fp, dyn = bev_mod.make_bev(
        images, cams, extent=BEV_EXTENT, res=BEV_RES,
        body_render=False, dynamic_masks=masks, return_dynamic=True)
    dynamic = dyn["dynamic_weight_frac"] > DYNAMIC_FRAC_THRESH
    dynamic = bev_mod.dilate_mask(dynamic, DYNAMIC_DILATE_CELLS)
    return dynamic, rgb_bev.astype(float)


# ------------------------------------------------------------------ 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",
                    default="~/carla-work/busy13-data/async-default")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint",
                    default="~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt")
    ap.add_argument("--da3-model",
                    default="~/carla-work/da3-weights/DA3-BASE")
    ap.add_argument("--dino-weights",
                    default="~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = os.path.expanduser(args.data_dir)
    frame_dirs = [os.path.join(data, f"frame_{i:06d}") for i in FRAMES]

    import torch
    from depth_anything_3.api import DepthAnything3
    from dinov2_lss import load_frame
    from sam2_busy13 import add_counts, load_sam2, metric, ridge_fit_predict
    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    dino, load_info = build_dinov2(os.path.expanduser(args.dino_weights),
                                   "vits14")
    assert not load_info["missing"], load_info
    sam, sam_info = load_sam2(os.path.expanduser(args.checkpoint))
    da3 = DepthAnything3.from_pretrained(
        os.path.expanduser(args.da3_model)).to("cuda").eval()
    print("모델 로드 완료", flush=True)

    results = [process_frame(fd, dino, da3, sam) for fd in frame_dirs]
    peak_mib = torch.cuda.max_memory_allocated() / 1024 ** 2

    # pooled PCA64 (기존 실험과 동일)
    all_feat = np.concatenate(
        [r["feat"] for res in results for r in res["view_records"]], axis=0)
    proj, _m, _c, eig = pca_project(all_feat)
    offset = 0
    for res in results:
        for r in res["view_records"]:
            n = len(r["feat"])
            r["feat64"] = proj[offset:offset + n]
            offset += n

    # 프레임별 A안 기본값 BEV + 게이트 + 동적 셀 + 자세
    cams = bev_mod.load_rig(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    for fd, res in zip(frame_dirs, results):
        feat, weight = build_candidate_bev(
            res["view_records"], "da3_gauss", 0.10, True)
        gate, gate_w = build_gate_score_map(res["view_records"],
                                            fill_empty_cells=True)
        images, sems, _gt = load_frame(fd)
        dynamic, rgb_bev = dynamic_cells((images, sems), cams)
        with open(os.path.join(fd, "meta.json")) as f:
            meta = json.load(f)
        pos, basis = temporal.pose_from_meta(meta)
        res.update(feat=feat, weight=weight, gate=gate, gate_w=gate_w,
                   dynamic=dynamic, rgb=rgb_bev, pos=pos, basis=basis)

    # 시간 누적 두 변형 (마스킹 / 마스킹 없음)
    variants = {"current": [], "temporal_masked": [], "temporal_nomask": []}
    accs = {"temporal_masked": FeatureTemporalAccumulator(True),
            "temporal_nomask": FeatureTemporalAccumulator(False)}
    series = {k: [] for k in accs}
    filled_maps = {}
    for i, res in enumerate(results):
        variants["current"].append(
            {"feat": res["feat"], "weight": res["weight"],
             "gate": res["gate"], "gate_w": res["gate_w"],
             "rgb": res["rgb"]})
        for name, acc in accs.items():
            out, filled, m = acc.update(
                res["feat"], res["weight"], res["gate"], res["gate_w"],
                res["rgb"], res["dynamic"], res["pos"], res["basis"])
            variants[name].append(out)
            series[name].append(m)
            if name == "temporal_masked":
                filled_maps[i] = filled

    # 차량 지표: 프로브는 현재만 BEV로 학습, 같은 분류기를 전 변형에 적용
    groups = [[i for i in range(len(results)) if i % 2 == 0],
              [i for i in range(len(results)) if i % 2 == 1]]
    veh_idx = CLASS_NAMES.index("vehicle")

    def dataset(idxs):
        xs, ys = [], []
        for i in idxs:
            lab = results[i]["label"]
            mask = (lab >= 0) & (results[i]["weight"] > WEIGHT_THRESH)
            xs.append(results[i]["feat"][mask])
            ys.append(lab[mask])
        return np.concatenate(xs), np.concatenate(ys)

    counts = {name: {"all": [0, 0, 0], "from_frame40": [0, 0, 0]}
              for name in variants}
    preds = {name: {} for name in variants}
    for te_g in (0, 1):
        x_tr, y_tr = dataset(groups[1 - te_g])
        classes = [c for c in sorted(set(y_tr.tolist()))
                   if (y_tr == c).sum() >= 30]
        for i in groups[te_g]:
            lab = results[i]["label"]
            gt = lab == veh_idx
            for name in variants:
                feat = variants[name][i]["feat"]
                pred = ridge_fit_predict(
                    x_tr, y_tr, feat.reshape(-1, feat.shape[2]), classes)
                pred_map = (pred.reshape(BEV_N, BEV_N) == veh_idx) & (
                    variants[name][i]["gate"] > GATE_THRESHOLD)
                preds[name][i] = pred_map
                add_counts(counts[name]["all"], pred_map, gt, lab >= 0)
                if i > 0:   # 첫 프레임은 과거가 없어 변형이 동일
                    add_counts(counts[name]["from_frame40"], pred_map, gt,
                               lab >= 0)

    # 커버리지 전후 (프레임 평균 + 마지막 프레임)
    coverage = {}
    for name in variants:
        per_frame = [zone_coverage(variants[name][i]["weight"])
                     for i in range(len(results))]
        coverage[name] = {
            "mean": {k: round(float(np.mean([c[k] for c in per_frame])), 1)
                     for k in per_frame[0]},
            "last_frame": per_frame[-1],
            "per_frame_footprint": [c["footprint_under_body"]
                                    for c in per_frame],
        }

    # 채워진 셀에서의 예측 (마스킹 변형): 채움이 오탐을 만드는지
    filled_pred = {"filled_cells_labeled": 0, "filled_pred_vehicle": 0,
                   "filled_gt_vehicle": 0}
    for i in range(1, len(results)):
        lab = results[i]["label"]
        f = filled_maps[i] & (lab >= 0)
        filled_pred["filled_cells_labeled"] += int(f.sum())
        filled_pred["filled_pred_vehicle"] += int(
            (preds["temporal_masked"][i] & f).sum())
        filled_pred["filled_gt_vehicle"] += int(
            ((lab == veh_idx) & f).sum())

    metrics = {
        "frames": [f"frame_{i:06d}" for i in FRAMES],
        "gate_threshold": GATE_THRESHOLD,
        "dynamic_frac_thresh": DYNAMIC_FRAC_THRESH,
        "dynamic_dilate_cells": DYNAMIC_DILATE_CELLS,
        "probe_training": "current-only BEV, same classifier for all variants",
        "vehicle_counts": {name: {k: metric(*v) for k, v in c.items()}
                           for name, c in counts.items()},
        "coverage_pct": coverage,
        "temporal_series": series,
        "filled_cell_prediction_masked": filled_pred,
        "label_vehicle_cells_total": int(sum(
            (res["label"] == veh_idx).sum() for res in results)),
        "sam": sam_info,
        "pca64_var_ratio": float(eig[:64].sum() / eig.sum()),
        "vram_peak_mib": peak_mib,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps({"vehicle": metrics["vehicle_counts"],
                      "coverage_mean": {k: v["mean"]
                                        for k, v in coverage.items()},
                      "elapsed_s": metrics["elapsed_s"]},
                     indent=2, ensure_ascii=False), flush=True)

    # 렌더: frame_000070 (index 4)
    ti = 4
    render(results[ti], variants, preds, filled_maps[ti], ti,
           os.path.join(args.out, "temporal_a_bev_frame_000070.jpg"))
    np.savez_compressed(
        os.path.join(args.out, "masks.npz"),
        label=results[ti]["label"],
        filled=filled_maps[ti],
        dynamic=results[ti]["dynamic"],
        **{f"pred_{name}": preds[name][ti] for name in variants},
        **{f"weight_{name}": variants[name][ti]["weight"]
           for name in variants})


def _pca_rgb_shared(feat, weight, proj3):
    """공유 PCA 투영으로 특징 BEV를 RGB로 (전후 색 비교 가능하게)."""
    mean, comps, lo, hi = proj3
    flat = feat.reshape(-1, feat.shape[2])
    p = (flat - mean) @ comps.T
    rgb = np.clip((p - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    img = (rgb * 255).astype(np.uint8).reshape(*weight.shape, 3)
    img[weight <= WEIGHT_THRESH] = (15, 15, 15)
    return img


def render(res, variants, preds, filled, ti, out_path):
    """frame_000070 전후 비교 시트 (2행 4열)."""
    veh_idx = CLASS_NAMES.index("vehicle")
    cur = variants["current"][ti]
    tmp = variants["temporal_masked"][ti]
    # 공유 PCA3 (현재 프레임 특징 기준)
    mask = cur["weight"] > WEIGHT_THRESH
    _p, mean, comps, _v = pca_project(cur["feat"][mask], dim=3)
    p_cur = (cur["feat"][mask] - mean) @ comps.T
    proj3 = (mean, comps, np.percentile(p_cur, 2, axis=0),
             np.percentile(p_cur, 98, axis=0))

    _xx, _yy, footprint = cell_grid()
    filled_img = np.full((BEV_N, BEV_N, 3), 40, dtype=np.uint8)
    filled_img[cur["weight"] > WEIGHT_THRESH] = (90, 90, 90)
    filled_img[filled] = (40, 220, 80)
    filled_img[res["dynamic"]] = (220, 60, 60)
    filled_img[footprint] = (240, 220, 60)

    def pred_img(name):
        img = np.full((BEV_N, BEV_N, 3), 25, dtype=np.uint8)
        gt = res["label"] == veh_idx
        img[gt] = (40, 180, 60)
        img[preds[name][ti]] = (230, 50, 50)
        img[preds[name][ti] & gt] = (250, 200, 40)
        return img

    tiles = [
        ("RGB IPM BEV current", np.clip(cur["rgb"], 0, 255).astype(np.uint8)),
        ("RGB BEV temporal+mask", np.clip(tmp["rgb"], 0, 255).astype(np.uint8)),
        ("DINO feat current", _pca_rgb_shared(cur["feat"], cur["weight"], proj3)),
        ("DINO feat temporal", _pca_rgb_shared(tmp["feat"], tmp["weight"], proj3)),
        ("filled(green) dynamic(red) footprint(yellow)", filled_img),
        ("GT label", label_rgb(res["label"])),
        ("vehicle pred current (red) GT(green) TP(yellow)",
         pred_img("current")),
        ("vehicle pred temporal+mask", pred_img("temporal_masked")),
    ]
    tile, cols = 360, 4
    rows = 2
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 24)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, (title, img) in enumerate(tiles):
        x, y = (i % cols) * tile, (i // cols) * (tile + 24)
        sheet.paste(Image.fromarray(img).resize((tile, tile), Image.NEAREST),
                    (x, y + 24))
        draw.text((x + 6, y + 6), title, fill=(255, 255, 0))
        cx = cy = tile / 2
        draw.rectangle([x + cx - 0.925 / BEV_EXTENT * cx,
                        y + 24 + cy - 2.347 / BEV_EXTENT * cy,
                        x + cx + 0.925 / BEV_EXTENT * cx,
                        y + 24 + cy + 2.347 / BEV_EXTENT * cy],
                       outline=(255, 255, 255), width=1)
    sheet.save(out_path, quality=90)


if __name__ == "__main__":
    main()
