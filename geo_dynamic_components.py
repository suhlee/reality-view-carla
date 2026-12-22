#!/usr/bin/env python3
"""메인 트랙: 동적/차량 부품 큐 직렬 검토 (2026-12-23 Lee 지시).

본선은 가상 핀홀 펼치기 + DA3 깊이 + 가우시안 헤드다. 어안 직접
입력 계열은 실패로 닫혔다. 다음 큐를 같은 평가(town10_day 표시
50장, 키프레임 13장, 자차 분리, slerp2+ema0.5)에서 직렬로 본다.

1) 동적 물체 검출 후 분리 렌더
   기하 규칙으로 차량형 클러스터를 찾고, 과거 프레임과 겹침이
   낮은 클러스터를 움직이는 물체로 본다. 후보 점만 가우시안
   크기/불투명도/오프셋을 따로 바꿔 렌더한다.
2) 깊이 경계 점 제거
   복셀 높이 범위와 이웃 복셀 거리 점프로 경계 혼합 후보를
   찾고, 임계값별로 점을 제거해 렌더한다.
3) 헤드 손실 차량 가중
   학습 구간 시맨틱 차량 점을 GT 시점에 투영한 가중 지도로
   헤드를 다시 학습한다. 같은 데이터/스텝의 무가중 재학습과
   비교한다(가중 지도 제작에만 시맨틱 사용, 추론에는 미사용).
4) DINO 부품
   DINOv2 특징 차량 프로브(학습 구간 시맨틱으로 학습)를
   동적 마스크로 써서 분리 렌더한다. 지면/비지면 분류 품질도
   함께 잰다. 누적 만료는 현재 프레임만 쓰는 3DGS 본선에서는
   적용 대상이 없고, SDXL 의미 가이드는 기존 증분 실패를
   반복하지 않는다(보고서에 명시).
5) 기하 규칙 + SAM
   SAM2.1 격자 객체 마스크(어안 이미지, GT 미사용)와 기하
   차량형 클러스터의 교집합/합집합을 후보로 분리 렌더한다.
   SAM은 핀홀 이미지로 학습된 모델이라 어안 직접 입력은
   분포 불일치가 있다. 결과는 그 조건을 붙여 해석한다.

게이트: 베이스 점구름 0.5753+0.01, 키 엣지 유지 80% 이상,
커버리지 0.85 이상. 부품 채택은 현재 최고 헤드 대비 증분과
사진을 함께 본다. 시맨틱 라벨은 진단(후보 품질)과 학습
가중/프로브 학습에만 쓰고, 평가 후보 생성에는 쓰지 않는다
(SAM/기하/DINO 프로브 추론은 입력만 사용).
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from da3_depth import CAMERAS
from geo_3dgs_render import build_gaussians, gt_camera
from geo_ego_separated import ego_pixel_mask, filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import (INDICES, KEYS, evaluate_sequence,
                                  grad_loss, render_gt_view,
                                  render_torch)
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_nosem import ego_matrix, load_meta, warmup_splat_kernel
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta

EVAL_RUN = "geo-night-ped-data/town10_day"
VEHICLE_TAGS = (14, 15, 16, 18, 19)
DYNAMIC_TAGS = (12, 13, 14, 15, 16, 18, 19)
GROUND_TAGS = (1, 2, 10, 24, 25)
TW, TH = 512, 288
# 분리 렌더 튜닝 격자: 모든 후보 생성 방식에 같은 격자를 쓴다.
RENDER_GRID = [
    ("s08_o05", 0.8, 0.5, 1.0),
    ("s06_o10", 0.6, 1.0, 1.0),
    ("s08_o10_off15", 0.8, 1.0, 1.5),
    ("s12_o05", 1.2, 0.5, 1.0),
]


# ---------------------------------------------------------------- 라벨
def label_points(run, index, pts):
    """점을 어안 시맨틱 이미지에 투영해 라벨을 붙인다(진단/학습용).

    가장 중심에 가까운 카메라의 라벨을 쓴다. 투영이 어긋나면
    라벨이 틀릴 수 있어 진단 지표는 근사로 읽는다."""
    best_theta = np.full(len(pts), 1e9)
    best = np.full(len(pts), -1, np.int32)
    for cam in CAMERAS:
        path = os.path.join(ROOT, run, f"frame_{index:06d}",
                            f"{cam}_semantic.png")
        if not os.path.exists(path):
            continue
        sem = np.asarray(Image.open(path))
        if sem.ndim == 3:
            sem = sem[:, :, 0]
        uv, valid, theta = head2.project_fisheye(
            pts, cam, width=sem.shape[1], height=sem.shape[0])
        gx = np.clip(uv[:, 0].astype(int), 0, sem.shape[1] - 1)
        gy = np.clip(uv[:, 1].astype(int), 0, sem.shape[0] - 1)
        take = valid & (theta < best_theta)
        best[take] = sem[gy[take], gx[take]].astype(np.int32)
        best_theta[take] = theta[take]
    return best


def mask_quality(pred, label, tags):
    gt = np.isin(label, tags)
    valid = label >= 0
    tp = int((pred & gt & valid).sum())
    fp = int((pred & ~gt & valid).sum())
    fn = int((~pred & gt & valid).sum())
    return {
        "pred_frac": round(float(pred.mean()), 4),
        "gt_frac": round(float(gt[valid].mean()), 4) if valid.any() else 0,
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "iou": round(tp / max(tp + fp + fn, 1), 4),
    }


def agg_quality(rows):
    if not rows:
        return {}
    return {k: round(statistics.mean([r[k] for r in rows]), 4)
            for k in rows[0]}


# ---------------------------------------------------------------- 기하 후보
def geom_candidates(pts, past_pts=None):
    """차량형 클러스터와 움직이는 클러스터 마스크.

    단순 비지면 연결요소는 건물·나무·깊이 번짐과 한 덩어리가
    된다(실측: 프레임당 거대 요소 1개). 그래서 BEV 열(column)
    높이 프로파일을 먼저 본다. 차량 열은 지면 근처부터 지붕
    높이(0.8~2.4m)까지만 점이 있고 그 위에는 없어야 한다.
    건물/나무 열은 위쪽 점 때문에 제외된다. 후보 열만으로
    연결요소를 만들고 차량 크기 범위를 적용한다. 과거 점유와
    겹침이 35% 미만이면 움직이는 것으로 본다."""
    import cv2
    cell = 0.25
    ij = np.floor(pts[:, :2] / cell).astype(np.int64)
    lo = ij.min(0) - 2
    hi = ij.max(0) + 2
    shape = (hi - lo + 1).tolist()
    q = ij - lo
    flat = q[:, 0] * shape[1] + q[:, 1]
    ncell = shape[0] * shape[1]
    zmax = np.full(ncell, -np.inf, np.float32)
    zmin = np.full(ncell, np.inf, np.float32)
    np.maximum.at(zmax, flat, pts[:, 2])
    np.minimum.at(zmin, flat, pts[:, 2])
    dist = np.linalg.norm(pts[:, :2], axis=1)
    cand_cell = ((zmax >= 0.8) & (zmax <= 2.4) & (zmin <= 0.6))
    cand_cell_grid = cand_cell.reshape(shape[0], shape[1]).T  # (y,x)
    occ = cand_cell_grid.astype(np.uint8)
    n_lab, lab = cv2.connectedComponents(occ, connectivity=8)
    point_lab = lab[q[:, 1], q[:, 0]]
    in_cand = cand_cell[flat] & (pts[:, 2] >= 0.2) & (pts[:, 2] <= 2.4) \
        & (dist <= 25.0)
    past_occ = None
    if past_pts is not None and len(past_pts):
        pij = np.floor(past_pts[:, :2] / cell).astype(np.int64) - lo
        inside = ((pij[:, 0] >= 0) & (pij[:, 0] < shape[0])
                  & (pij[:, 1] >= 0) & (pij[:, 1] < shape[1])
                  & (past_pts[:, 2] >= 0.25) & (past_pts[:, 2] <= 2.3))
        past_occ = np.zeros_like(occ)
        past_occ[pij[inside, 1], pij[inside, 0]] = 1
    vehicle = np.zeros(len(pts), bool)
    moving = np.zeros(len(pts), bool)
    comps = []
    for c in range(1, n_lab):
        idx = np.where(in_cand & (point_lab == c))[0]
        if len(idx) < 80:
            continue
        p = pts[idx]
        ext = p[:, :2].max(0) - p[:, :2].min(0)
        area = float((lab == c).sum() * cell * cell)
        z90 = float(np.percentile(p[:, 2], 90))
        dmed = float(np.median(np.linalg.norm(p[:, :2], axis=1)))
        ok = (0.8 <= area <= 22.0 and 1.2 <= ext.max() <= 8.5
              and 0.6 <= ext.min() <= 3.8 and z90 <= 2.4
              and dmed <= 25.0)
        if not ok:
            continue
        vehicle[idx] = True
        overlap = None
        if past_occ is not None:
            cells = lab == c
            overlap = float((past_occ[cells] > 0).mean())
            if overlap < 0.35:
                moving[idx] = True
        comps.append({"n": int(len(idx)), "area": round(area, 2),
                      "ext": [round(float(x), 2) for x in ext],
                      "z90": round(z90, 2), "dist": round(dmed, 2),
                      "past_overlap": None if overlap is None
                      else round(overlap, 3)})
    return vehicle, moving, comps


def boundary_score(pts):
    """깊이 경계 혼합 후보 점수(클수록 경계).

    0.25m BEV 복셀 안 높이 범위와, 이웃 복셀 평균 거리 점프를
    합친다. 전경/배경이 한 복셀에 섞인 곳과 거리 단차가 큰
    곳이 높게 나온다."""
    cell = 0.25
    ij = np.floor(pts[:, :2] / cell).astype(np.int64)
    lo = ij.min(0) - 1
    hi = ij.max(0) + 1
    shape = (hi - lo + 1).tolist()
    q = ij - lo
    flat = q[:, 0] * shape[1] + q[:, 1]
    ncell = shape[0] * shape[1]
    zmin_f = np.full(ncell, np.inf, np.float32)
    zmax_f = np.full(ncell, -np.inf, np.float32)
    np.minimum.at(zmin_f, flat, pts[:, 2])
    np.maximum.at(zmax_f, flat, pts[:, 2])
    dist = np.linalg.norm(pts[:, :2], axis=1).astype(np.float32)
    counts = np.bincount(flat, minlength=ncell).astype(np.float32)
    dsum = np.bincount(flat, weights=dist, minlength=ncell)
    zmin = zmin_f.reshape(shape)
    zmax = zmax_f.reshape(shape)
    dmean = np.where(counts > 0, dsum / np.maximum(counts, 1), 0) \
        .reshape(shape).astype(np.float32)
    zrange = np.where(np.isfinite(zmax - zmin), zmax - zmin, 0)
    jump = np.zeros(shape, np.float32)
    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shifted = np.roll(dmean, (da, db), axis=(0, 1))
        valid = (dmean > 0) & (shifted > 0)
        jump = np.maximum(jump, np.where(valid, np.abs(dmean - shifted), 0))
    score_grid = zrange + 0.5 * jump
    return score_grid[q[:, 0], q[:, 1]].astype(np.float32)


# ---------------------------------------------------------------- 수집
def collect_eval(cache, dino, probe):
    items = []
    for index in KEYS:
        pts_t, cols_t = filter_ego_points(
            *cache.collect_gpu(ROOT, EVAL_RUN, index, offsets=(0,)))
        pts = pts_t.detach().cpu().numpy().astype(np.float32)
        cols = np.clip(cols_t.detach().cpu().numpy(), 0, 255) \
            .astype(np.uint8)
        # 과거 프레임 점(움직임 판정용)을 현재 좌표로 변환
        past = None
        pidx = index - 4
        pdir = os.path.join(ROOT, EVAL_RUN, f"frame_{pidx:06d}")
        if os.path.isdir(pdir):
            ppts, _ = cache.frame_points_gpu(pdir)
            ppts = ppts.detach().cpu().numpy().astype(np.float64)
            r_from, t_from = ego_matrix(load_meta(pdir))
            r_to, t_to = ego_matrix(load_meta(os.path.join(
                ROOT, EVAL_RUN, f"frame_{index:06d}")))
            past = (ppts @ (r_from.T @ r_to).T
                    + (t_from - t_to) @ r_to).astype(np.float32)
        g = build_gaussians(pts, cols, scale_mode="iso_dist",
                            opacity=0.15, dist_coef=0.009,
                            max_gaussians=1500000)
        assert len(g["means"]) == len(pts), "gaussian/point 수 불일치"
        raw = dino.point_features_raw(EVAL_RUN, index, pts)
        dino_score = probe(raw) if probe is not None else \
            np.zeros(len(pts), np.float32)
        item = {
            "index": index, "g": g,
            "base": base_features(g["means"], g["colors"] * 255,
                                  g["scales"]),
            "geom": head2.geom_features(g["means"]),
            "dino_raw": dino.transform(raw),
            "dino_score": dino_score,
            "label": label_points(EVAL_RUN, index, pts),
        }
        veh, mov, comps = geom_candidates(pts, past)
        item["geom_vehicle"] = veh
        item["geom_moving"] = mov
        # 기하 단독은 깊이 번짐으로 차량과 주변이 붙어 재현율이
        # 낮다. 실용 후보는 DINO 차량 점수 + 높이/거리 기하
        # 조건을 결합하고, 움직임은 과거 점유와의 차이로 본다.
        dist = np.linalg.norm(pts[:, :2], axis=1)
        combined = (dino_score > 0.5) & (pts[:, 2] >= 0.2) \
            & (pts[:, 2] <= 2.4) & (dist <= 25.0)
        item["combined_vehicle"] = combined
        moving_combined = np.zeros(len(pts), bool)
        if past is not None and len(past):
            cell = 0.5
            pij = np.floor(past[:, :2] / cell).astype(np.int64)
            past_keys = set(map(tuple, pij[
                (past[:, 2] >= 0.2) & (past[:, 2] <= 2.4)]))
            cij = np.floor(pts[:, :2] / cell).astype(np.int64)
            # 이웃 1칸까지 과거 점유가 있으면 정적으로 본다
            hit = np.zeros(len(pts), bool)
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    keys = list(map(tuple, cij + [da, db]))
                    hit |= np.array([k in past_keys for k in keys])
            moving_combined = combined & ~hit
        item["combined_moving"] = moving_combined
        item["components"] = comps
        item["boundary"] = boundary_score(pts)
        items.append(item)
        print("eval collected", index, "pts", len(pts),
              "veh", round(float(veh.mean()), 4),
              "mov", round(float(mov.mean()), 4), flush=True)
    return items


def train_dino_probe(cache, dino):
    """학습 구간 점의 DINO 특징 -> 차량 확률 프로브(ridge).

    점 표본만 모아 학습한다. 평가 구간 라벨은 쓰지 않는다."""
    xs, ys = [], []
    rng = np.random.default_rng(0)
    runs = [("geo-nosem-data/town15_clear", list(range(40, 461, 20))),
            ("geo-nosem-data/town12_clear", list(range(10, 71, 6)))]
    for run, indices in runs:
        for index in indices:
            if not os.path.isdir(os.path.join(
                    ROOT, run, f"frame_{index:06d}")):
                continue
            pts_t, _ = filter_ego_points(
                *cache.collect_gpu(ROOT, run, index, offsets=(0,)))
            pts = pts_t.detach().cpu().numpy().astype(np.float32)
            raw = dino.point_features_raw(run, index, pts)
            label = label_points(run, index, pts)
            veh = np.isin(label, VEHICLE_TAGS)
            ground = np.isin(label, GROUND_TAGS)
            keep = (label >= 0)
            # 차량 전부 + 비차량 표본(지면/기타 균형)
            idx_veh = np.where(keep & veh)[0]
            if len(idx_veh) > 3000:
                idx_veh = rng.choice(idx_veh, 3000, replace=False)
            idx_oth = np.where(keep & ~veh)[0]
            if len(idx_oth) > max(len(idx_veh) * 3, 2000):
                idx_oth = rng.choice(
                    idx_oth, max(len(idx_veh) * 3, 2000), replace=False)
            idx = np.concatenate([idx_veh, idx_oth])
            xs.append(raw[idx])
            ys.append(np.stack([veh[idx].astype(np.float32),
                                ground[idx].astype(np.float32)], axis=1))
            print("probe sample", run, index, len(idx),
                  "veh", int(veh[idx].sum()), flush=True)
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    mean, std = x.mean(0), x.std(0) + 1e-6
    xz = (x - mean) / std
    lam = 10.0
    w = np.linalg.solve(xz.T @ xz + lam * np.eye(x.shape[1]),
                        xz.T @ (y - y.mean(0)))
    bias = y.mean(0)
    pred = xz @ w + bias
    info = {"samples": int(len(x)),
            "vehicle_frac": round(float(y[:, 0].mean()), 4)}
    for j, name in enumerate(("vehicle", "ground")):
        p = pred[:, j] > 0.5
        gt = y[:, j] > 0.5
        info[name + "_train_iou"] = round(
            float((p & gt).sum() / max((p | gt).sum(), 1)), 4)

    def probe(raw):
        return (((raw.astype(np.float64) - mean) / std) @ w[:, 0]
                + bias[0]).astype(np.float32)

    def probe_ground(raw):
        return (((raw.astype(np.float64) - mean) / std) @ w[:, 1]
                + bias[1]).astype(np.float32)

    return probe, probe_ground, info


# ---------------------------------------------------------------- 렌더
def subset_item(item, keep):
    g = {k: (v[keep] if isinstance(v, np.ndarray)
             and len(v) == len(keep) else v)
         for k, v in item["g"].items()}
    return {"g": g, "base": item["base"][keep],
            "geom": item["geom"][keep],
            "dino_raw": item["dino_raw"][keep]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-weights", default=os.path.expanduser(
        "~/carla-work/sidecar-rescue-out/"
        "head_exp2400_amp025_reg003.pt"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--parts", default="dynamic,boundary,weighted,"
                    "dino,sam")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    import torch
    from geo_nosem import PointCacheGpu
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    if dino.ok:
        # 기존 최고 헤드(sidecar 확대본)와 같은 PCA 맞춤 조건
        dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                               list(range(0, 501, 25)))
    probe, probe_ground, probe_info = (None, None, {})
    if dino.ok:
        probe, probe_ground, probe_info = train_dino_probe(cache, dino)
    print("probe", probe_info, flush=True)
    eval_items = collect_eval(cache, dino, probe)
    # DINO 지면 점수는 평가 수집 때 저장하지 않았으므로 프로브
    # 품질은 차량만 진단하고, 지면은 학습 구간 수치로 보고한다.
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    summary = {"probe": probe_info, "variants": {}, "quality": {}}
    images = {}

    # 후보 품질 진단(시맨틱 라벨은 진단에만)
    for name, key, tags in [
            ("geom_vehicle", "geom_vehicle", VEHICLE_TAGS),
            ("geom_moving", "geom_moving", DYNAMIC_TAGS),
            ("combined_vehicle", "combined_vehicle", VEHICLE_TAGS),
            ("combined_moving", "combined_moving", DYNAMIC_TAGS)]:
        summary["quality"][name] = agg_quality([
            mask_quality(it[key], it["label"], tags)
            for it in eval_items])
    for thr in (0.3, 0.5, 0.7):
        summary["quality"][f"dino_vehicle_{thr}"] = agg_quality([
            mask_quality(it["dino_score"] > thr, it["label"],
                         VEHICLE_TAGS) for it in eval_items])
    summary["components_per_frame"] = round(statistics.mean(
        [len(it["components"]) for it in eval_items]), 2)
    print("quality", json.dumps(summary["quality"]), flush=True)

    head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                       offset_amp=0.25)
    head.net.load_state_dict(torch.load(args.head_weights))

    def save_summary():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def evaluate(name, renders, ms):
        elapsed = [121 + x for x in ms]
        m, imgs = evaluate_sequence(name, renders, gts, metas, elapsed)
        m["sidecar_diag"] = sidecar_diag(imgs, gts)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        summary["variants"][name] = m
        images[name] = imgs
        print("record", name, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"],
              m["sidecar_diag"], flush=True)
        save_summary()
        return m

    def render_variant(name, cand_key=None, scale=1.0, op=0.0,
                       off=1.0, keep_fn=None, use_head=True,
                       head_obj=None, cand_fn=None):
        renders, ms = [], []
        for item in eval_items:
            t0 = time.perf_counter()
            it = item
            cand = None
            if cand_fn is not None:
                cand = cand_fn(item)
            elif cand_key is not None:
                cand = item[cand_key]
            if keep_fn is not None:
                keep = keep_fn(item)
                it = subset_item(item, keep)
                if cand is not None:
                    cand = cand[keep]
            gs, feat = head2.make_gs(it, "offset", dino, torch)
            h = head_obj if head_obj is not None else head
            if use_head:
                with torch.no_grad():
                    h.apply(gs, feat)
            if cand is not None and cand.any():
                c = torch.tensor(cand, device="cuda")
                with torch.no_grad():
                    if scale != 1.0:
                        gs.log_scales[c] += math.log(scale)
                    if op != 0.0:
                        gs.op_logit[c] += op
                    if off != 1.0:
                        gs.means[c] = gs.means0[c] + \
                            (gs.means[c] - gs.means0[c]) * off
            renders.append(render_gt_view(gs, torch))
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat
            torch.cuda.empty_cache()
        return evaluate(name, renders, ms)

    # 기준선 재현
    render_variant("rule", use_head=False)
    base_head = render_variant("head_best")
    summary["base_head_ssim"] = base_head["ssim_mean"]
    save_summary()

    def grid_for(prefix, cand_key=None, cand_fn=None):
        best = None
        for gname, scale, op, off in RENDER_GRID:
            m = render_variant(f"{prefix}_{gname}", cand_key=cand_key,
                               cand_fn=cand_fn, scale=scale, op=op,
                               off=off)
            if best is None or m["ssim_mean"] > best[1]["ssim_mean"]:
                best = (gname, m)
        return best

    # 1) 동적 분리 렌더
    if "dynamic" in parts:
        grid_for("dyn_vehicle", cand_key="geom_vehicle")
        grid_for("dyn_moving", cand_key="geom_moving")
        grid_for("dyn_combined", cand_key="combined_vehicle")
        grid_for("dyn_combined_moving", cand_key="combined_moving")
        # 후보 점 제거 대조군(분리 렌더가 제거보다 나은지)
        render_variant("dyn_vehicle_remove",
                       keep_fn=lambda it: ~it["geom_vehicle"])
        render_variant("dyn_moving_remove",
                       keep_fn=lambda it: ~it["geom_moving"])
        render_variant("dyn_combined_remove",
                       keep_fn=lambda it: ~it["combined_vehicle"])

    # 2) 깊이 경계 점 제거
    if "boundary" in parts:
        for thr in (0.8, 1.2, 1.8, 2.5):
            frac = statistics.mean([
                float((it["boundary"] > thr).mean())
                for it in eval_items])
            m = render_variant(
                f"boundary_rm{thr}",
                keep_fn=lambda it, t=thr: it["boundary"] <= t)
            m["removed_frac"] = round(frac, 4)
            save_summary()
        # 경계 점만 축소하는 대안(제거 대신)
        grid_for("boundary_shrink",
                 cand_fn=lambda it: it["boundary"] > 1.2)

    # 4) DINO 부품 (순서상 가중 학습 전에 마스크 계열을 끝낸다.
    #    보고서에서는 큐 순서대로 재배열해 설명한다.)
    if "dino" in parts:
        for thr in (0.3, 0.5, 0.7):
            grid_for(f"dino{thr}",
                     cand_fn=lambda it, t=thr: it["dino_score"] > t)
        render_variant("dino05_remove",
                       keep_fn=lambda it: it["dino_score"] <= 0.5)

    # 5) 기하 규칙 + SAM
    if "sam" in parts:
        sam_scores = sam_point_scores(eval_items)
        for item, score in zip(eval_items, sam_scores):
            item["sam"] = score
        summary["quality"]["sam_object"] = agg_quality([
            mask_quality(it["sam"] > 0.5, it["label"], DYNAMIC_TAGS)
            for it in eval_items])
        summary["quality"]["geom_and_sam"] = agg_quality([
            mask_quality(it["geom_vehicle"] & (it["sam"] > 0.5),
                         it["label"], VEHICLE_TAGS)
            for it in eval_items])
        summary["quality"]["geom_or_sam_nonground"] = agg_quality([
            mask_quality(
                it["geom_vehicle"]
                | ((it["sam"] > 0.5) & (it["g"]["means"][:, 2] >= 0.25)
                   & (it["g"]["means"][:, 2] <= 2.3)),
                it["label"], VEHICLE_TAGS) for it in eval_items])
        print("sam quality", json.dumps(
            {k: summary["quality"][k] for k in summary["quality"]
             if "sam" in k}), flush=True)
        save_summary()
        grid_for("sam_only", cand_fn=lambda it: it["sam"] > 0.5)
        grid_for("geom_and_sam",
                 cand_fn=lambda it: it["geom_vehicle"]
                 & (it["sam"] > 0.5))
        grid_for("geom_or_sam",
                 cand_fn=lambda it: it["geom_vehicle"]
                 | ((it["sam"] > 0.5)
                    & (it["g"]["means"][:, 2] >= 0.25)
                    & (it["g"]["means"][:, 2] <= 2.3)))

    # 3) 헤드 손실 차량 가중 (학습이 길어 마지막에 실행하되
    #    큐 순서 보고는 유지한다)
    if "weighted" in parts:
        train_data = []
        for run, idx in head2.TRAIN_RUNS:
            train_data += head2.collect(cache, run, idx, dino)
        cache.clear()
        torch.cuda.empty_cache()
        # collect 순서와 같은 기존 프레임 목록으로 라벨/가중 지도 제작
        frames = []
        for run, idx in head2.TRAIN_RUNS:
            for i in idx:
                if os.path.isdir(os.path.join(
                        ROOT, run, f"frame_{i:06d}")):
                    frames.append((run, i))
        assert len(frames) == len(train_data)
        for item, (run, i) in zip(train_data, frames):
            label = label_points(run, i, item["g"]["means"])
            item["veh_weight"] = vehicle_weight_map(
                item["g"]["means"], np.isin(label, VEHICLE_TAGS))
        summary["weighted_train_frames"] = len(train_data)
        summary["veh_weight_frac"] = round(statistics.mean([
            float((it["veh_weight"] > 1).mean())
            for it in train_data]), 4)
        save_summary()
        for name, wmax in (("head_retrain_plain", 1.0),
                           ("head_veh_w3", 3.0),
                           ("head_veh_w6", 6.0)):
            h = head2.Head2(torch, head2.FEAT_DIMS["offset"],
                            offset=True, offset_amp=0.15)
            losses = train_weighted(h, train_data, dino, args.steps,
                                    torch, wmax=wmax)
            m = render_variant(name, head_obj=h)
            m["steps"] = args.steps
            m["veh_wmax"] = wmax
            m["loss_first100"] = round(
                statistics.mean(losses[:100]), 5)
            m["loss_last100"] = round(
                statistics.mean(losses[-100:]), 5)
            torch.save(h.net.state_dict(),
                       os.path.join(args.out, f"{name}.pt"))
            save_summary()
            del h
            torch.cuda.empty_cache()

    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    # 사진/영상: 기준선 + 각 계열 최고 + 전체 최고
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main dynamic {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    best = max(images, key=lambda k: summary["variants"][k]["ssim_mean"])
    picks = {"head_best", best}
    for prefix in ("dyn_combined_", "dyn_vehicle_", "boundary_rm",
                   "dino0", "geom_and_sam_", "head_veh_"):
        cand = [k for k in images if k.startswith(prefix)]
        if cand:
            picks.add(max(cand, key=lambda k:
                          summary["variants"][k]["ssim_mean"]))
    for name in sorted(picks):
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main dynamic {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE best", best, flush=True)


def vehicle_weight_map(pts, is_vehicle):
    """차량 점을 GT 시점(512x288)에 투영해 가중 지도를 만든다."""
    import cv2
    viewmat, k = gt_camera(TW, TH)
    cam = pts @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = cam[:, 2]
    valid = is_vehicle & (z > 0.5)
    u = (k[0, 0] * cam[:, 0] / np.maximum(z, 1e-6) + k[0, 2])
    v = (k[1, 1] * cam[:, 1] / np.maximum(z, 1e-6) + k[1, 2])
    valid &= (u >= 0) & (u < TW) & (v >= 0) & (v < TH)
    mask = np.zeros((TH, TW), np.uint8)
    mask[v[valid].astype(int), u[valid].astype(int)] = 1
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    return mask.astype(np.float32)


def train_weighted(head, data, dino, steps, torch, wmax=1.0,
                   lr=1e-3, grad_w=2.0, offset_reg=0.01):
    """head2.train과 같되 픽셀 손실을 차량 가중 지도로 가중한다."""
    opt = torch.optim.Adam(head.net.parameters(), lr=lr)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    ego_mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                            device="cuda")[None]
    rng = np.random.default_rng(0)
    losses = []
    for step in range(1, steps + 1):
        item = data[rng.integers(len(data))]
        gs, feat = head2.make_gs(item, "offset", dino, torch)
        d = head.apply(gs, feat)
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        wmap = torch.tensor(item["veh_weight"], device="cuda")[None]
        weight = ego_mask * (1.0 + (wmax - 1.0) * wmap)
        l1 = ((rgb - tgt).abs().mean(-1) * weight).sum() / weight.sum()
        l_alpha = ((1.0 - alpha) * ego_mask).sum() / ego_mask.sum()
        loss = l1 + grad_w * grad_loss(rgb, tgt, weight) \
            + 0.05 * l_alpha
        if head.offset:
            loss = loss + offset_reg * (torch.tanh(d[:, 2:5]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print("weighted", wmax, "step", step, "loss",
                  round(statistics.mean(losses[-100:]), 5), flush=True)
        del gs, feat, rgb, alpha
        torch.cuda.empty_cache()
    return losses


def sam_point_scores(eval_items):
    """SAM2.1 격자 객체 마스크를 점 점수로 바꾼다.

    어안 4장에 24x18 격자 프롬프트를 주고, 기존 선택 규칙
    (예측 IoU>=0.75, 면적 비율, 중앙 높이>0.25m, 중복 제거)으로
    객체 마스크 합집합을 만든 뒤 점을 투영해 샘플링한다.
    높이는 점 높이로 근사한다. GT는 쓰지 않는다."""
    sys.path.insert(0, os.path.expanduser(
        "~/carla-work/venv-sam2/lib/python3.12/site-packages"))
    from sam2_busy13 import load_sam2, sam_masks, select_grid_masks
    import torch
    sam, info = load_sam2(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    print("sam loaded", info, flush=True)
    scores = []
    for item in eval_items:
        pts = item["g"]["means"]
        best_theta = np.full(len(pts), 1e9)
        score = np.zeros(len(pts), np.float32)
        for cam in CAMERAS:
            path = os.path.join(ROOT, EVAL_RUN,
                                f"frame_{item['index']:06d}",
                                f"{cam}.png")
            img = np.asarray(Image.open(path).convert("RGB")
                             .resize((640, 360)))
            gx, gy = np.meshgrid(np.linspace(20, 620, 24),
                                 np.linspace(15, 345, 18))
            prompts = np.stack([gx.ravel(), gy.ravel()], axis=1)
            masks, mscores = sam_masks(sam, img, prompts)
            uv, valid, theta = head2.project_fisheye(
                pts, cam, width=640, height=360)
            # 마스크별 중앙 높이: 표본 점으로 근사
            rng = np.random.default_rng(0)
            sample = rng.choice(len(pts), min(20000, len(pts)),
                                replace=False)
            su = np.clip(uv[sample, 0].astype(int), 0, 639)
            sv = np.clip(uv[sample, 1].astype(int), 0, 359)
            inside = masks[:, sv, su]  # (n_masks, n_sample)
            heights = []
            for mi in range(len(masks)):
                sel = inside[mi] & valid[sample]
                if sel.sum() >= 5:
                    z = pts[sample[sel], 2]
                    heights.append((float(np.median(z)),
                                    float(np.percentile(z, 90))))
                else:
                    heights.append((0.0, 0.0))
            union, kept = select_grid_masks(masks, mscores, heights)
            pu = np.clip(uv[:, 0].astype(int), 0, 639)
            pv = np.clip(uv[:, 1].astype(int), 0, 359)
            take = valid & (theta < best_theta)
            score[take] = union[pv[take], pu[take]].astype(np.float32)
            best_theta[take] = theta[take]
            print("sam", item["index"], cam, "kept", len(kept),
                  "union_frac", round(float(union.mean()), 4),
                  flush=True)
            del masks
            torch.cuda.empty_cache()
        scores.append(score)
    del sam
    torch.cuda.empty_cache()
    return scores


if __name__ == "__main__":
    main()
