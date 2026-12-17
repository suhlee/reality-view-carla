#!/usr/bin/env python3
"""A안 4단계: DINOv2 동결 인코더 + LSS BEV 특징 (2026-12-15).

가상 핀홀 뷰(yaw3: 중앙/좌-55/우+55, 카메라 4대 = 12뷰)에서
DINOv2 ViT-S/14(Apache-2.0, 동결) 패치 특징을 뽑고, LSS
(Lift-Splat-Shoot) 방식으로 깊이 분포를 따라 광선 위에 올려
BEV 격자에 splat한다.

학습된 깊이 헤드가 아직 없으므로 깊이 분포 소스를 바꿔 비교한다.
- da3_gauss: DA3-BASE 정렬 깊이를 중심으로 log 가우시안 분포
- da3_point: DA3 깊이 한 점 (분포 없음)
- uniform: 균일 분포 (깊이 정보 없음 — LSS가 깊이 없이는 번지는지)
- gt_point: CARLA depth GT 한 점 (상한 기준)
- ipm_ground: 지면 평면 깊이 한 점 (기존 IPM BEV의 특징 버전)

평가: BEV 셀 시맨틱 라벨(depth GT 점구름 투표)을 frame10<->50
교차 선형 프로브(ridge)와 클래스 중심 코사인으로 맞혀, 특징 BEV가
기존 기하 BEV(RGB IPM 색상)보다 의미를 얼마나 담는지 잰다.
특징은 splat 전에 PCA 64차원으로 줄인다(채널 축소, LSS 관례).

ViT 구현은 DINOv2 공식 가중치(state dict)를 직접 로드하는 최소
구현이다(외부 코드 의존 없음). 가중치:
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
  sha256 b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9

A안 기본 설정 (2026-12-17 Lee 승인으로 확정, A_PATH_DEFAULTS):
어안4 본선(카메라당 가상 핀홀 3뷰) + DINOv2 ViT-S/14 동결 +
DA3 가우시안 깊이 분포 sigma_log=0.10 + 빈 셀 1칸(0.25m) 이웃
평균 채움(특징 BEV와 SAM 게이트 점수 맵 둘 다) + SAM2.1 게이팅
임계값 0.05. 근거: results/2026-12-17_bev_depth_empty/report.md
(커버리지 51.4%->92.7%, 전체 분모 IoU 0.310->0.414). 비교 실험은
build_bev_modes(..., fill_empty_cells=False)처럼 명시적으로 끈다.

CARLA와 동시 실행 금지 (순차 실행 원칙).

사용법 (서버 venv-da3):
    python dinov2_lss.py \
        --frame-dirs ~/carla-work/depth-data/frame_000050,~/carla-work/depth-data/frame_000010 \
        --out ~/carla-work/dinov2-lss-out
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from da3_depth import CAMERAS, GROUND_TAGS, RIG, ground_range
from da3_multiview import VIEWS, align_depth_z, decode_carla_depth, unfold_view

# 가상 핀홀 뷰: yaw3가 가성비 지점 (2026-12-15 다중뷰 실험)
LSS_VIEWS = ["center", "left", "right"]
INPUT_W, INPUT_H = 504, 378        # 패치 14의 배수 (36x27 그리드)
PATCH = 14
GRID_W, GRID_H = INPUT_W // PATCH, INPUT_H // PATCH
EMBED_DIM = 384                    # ViT-S (기본값, 하위 호환)
# 인코더별 (임베딩 차원, attention head 수). 둘 다 depth 12, patch 14.
ENCODERS = {"vits14": {"embed_dim": 384, "heads": 6},
            "vitb14": {"embed_dim": 768, "heads": 12}}
PCA_DIM = 64
BEV_EXTENT = 15.0
BEV_RES = 0.25
BEV_N = int(round(2 * BEV_EXTENT / BEV_RES))
DEPTH_BINS = np.geomspace(1.0, 30.0, 24)   # LSS 깊이 bin 중심 (m)
GAUSS_SIGMA_LOG = 0.10
MODES = ["da3_gauss", "da3_point", "uniform", "gt_point", "ipm_ground"]
# A안 기본 설정 (2026-12-17 Lee 승인). 실험 스크립트는 이 값을
# import해 쓰고, 각자 숫자를 다시 적지 않는다.
DEFAULT_ENCODER = "vits14"         # DINOv2 ViT-S/14 (ViT-B와 동급, 2배 빠름)
DEFAULT_DEPTH_MODE = "da3_gauss"
DEFAULT_FILL_EMPTY_CELLS = True    # 빈 셀 1칸 이웃 평균 채움
FILL_RADIUS_CELLS = 1              # 1칸 = BEV_RES 0.25m
DEFAULT_SAM_GATE_THRESHOLD = 0.05  # Lee 고정 (2026-12-16 균형형)
DEFAULT_CAMERA_RIG = "fisheye4"    # 어안4 본선 (핀홀8은 백로그)
A_PATH_DEFAULTS = {
    "camera_rig": DEFAULT_CAMERA_RIG,
    "encoder": DEFAULT_ENCODER,
    "depth_mode": DEFAULT_DEPTH_MODE,
    "sigma_log": GAUSS_SIGMA_LOG,
    "fill_empty_cells": DEFAULT_FILL_EMPTY_CELLS,
    "fill_radius_cells": FILL_RADIUS_CELLS,
    "sam_gate_threshold": DEFAULT_SAM_GATE_THRESHOLD,
}

# BEV 시맨틱 클래스 (CARLA 1.0 태그, temporal.py 실측 표 기준)
CLASS_TAGS = {
    "road": (1, 24),
    "sidewalk_ground": (2, 10, 25),
    "building": (3, 4, 5),
    "vegetation": (9,),
    "vehicle": (14, 15, 16, 18, 19),
    "pole_sign": (6, 7, 8, 28),
}
TAG_TO_CLASS = {t: i for i, tags in enumerate(CLASS_TAGS.values())
                for t in tags}
CLASS_NAMES = list(CLASS_TAGS)


# ---------------------------------------------------------------- LSS 기하
def depth_distribution(depth, mode, sigma_log=GAUSS_SIGMA_LOG):
    """깊이 배열 (N,) -> bin 확률 (N, len(DEPTH_BINS)).

    da3_gauss/uniform만 분포를 만들고, point 모드는 가장 가까운 bin
    one-hot이다. 무효 깊이(nan/범위 밖)는 전부 0 행.
    sigma_log는 da3_gauss의 log 깊이 가우시안 폭 (기본 0.10).
    """
    depth = np.asarray(depth, dtype=float)
    n_bins = len(DEPTH_BINS)
    prob = np.zeros((len(depth), n_bins))
    valid = np.isfinite(depth) & (depth >= DEPTH_BINS[0] * 0.8) \
        & (depth <= DEPTH_BINS[-1] * 1.2)
    if mode == "uniform":
        prob[:] = 1.0 / n_bins
        return prob
    if not valid.any():
        return prob
    log_d = np.log(np.clip(depth[valid], DEPTH_BINS[0], DEPTH_BINS[-1]))
    log_bins = np.log(DEPTH_BINS)
    if mode == "da3_gauss":
        z = (log_bins[None, :] - log_d[:, None]) / sigma_log
        p = np.exp(-0.5 * z ** 2)
        prob[valid] = p / p.sum(axis=1, keepdims=True)
    else:  # point 모드들
        idx = np.argmin(np.abs(log_bins[None, :] - log_d[:, None]), axis=1)
        prob[np.where(valid)[0], idx] = 1.0
    return prob


def splat_bev(features, dirs, cam_pos, prob, view_weight=1.0):
    """특징 (N,C)을 광선 dirs (N,3)와 깊이 분포 prob (N,B)로 BEV에 splat.

    반환: (BEV 특징 (BEV_N,BEV_N,C) 가중평균, 가중치 합 (BEV_N,BEV_N)).
    셀 좌표는 bev.make_bev와 동일: 행=x 전방 내림차순, 열=y 오른쪽.
    """
    n, c = features.shape
    # 점: cam_pos + dir * bin
    pts = cam_pos[None, None, :] + dirs[:, None, :] * DEPTH_BINS[None, :, None]
    w = prob * view_weight                       # (N,B)
    ix = ((pts[..., 1] + BEV_EXTENT) / BEV_RES).astype(int)   # y -> 열
    iy = ((BEV_EXTENT - pts[..., 0]) / BEV_RES).astype(int)   # x -> 행
    ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N) & (w > 1e-4)
    cell = (iy * BEV_N + ix)[ok]
    weights = w[ok]
    feats = np.repeat(features, len(DEPTH_BINS), axis=0)[ok.ravel()]
    # 셀 정렬 후 구간합 (np.add.at의 고차원 느린 경로 회피)
    order = np.argsort(cell, kind="stable")
    cell_s, w_s, f_s = cell[order], weights[order], feats[order]
    uniq, starts = np.unique(cell_s, return_index=True)
    acc = np.add.reduceat(f_s * w_s[:, None], starts, axis=0)
    wsum = np.add.reduceat(w_s, starts)
    bev = np.zeros((BEV_N * BEV_N, c), dtype=np.float32)
    wmap = np.zeros(BEV_N * BEV_N, dtype=np.float32)
    bev[uniq] = acc / np.maximum(wsum, 1e-9)[:, None]
    wmap[uniq] = wsum
    return bev.reshape(BEV_N, BEV_N, c), wmap.reshape(BEV_N, BEV_N)


def merge_bev(parts):
    """뷰별 (특징, 가중치) 목록을 가중평균으로 합친다."""
    wsum = sum(w for _, w in parts)
    acc = sum(f * w[..., None] for f, w in parts)
    bev = acc / np.maximum(wsum, 1e-9)[..., None]
    bev[wsum <= 0] = 0
    return bev.astype(np.float32), wsum.astype(np.float32)


def fill_empty(feat, weight, thresh=0.01):
    """빈 셀(weight<=thresh)을 3x3 이웃 가중평균 특징으로 1칸 채운다.

    A안 기본 설정의 일부 (2026-12-17 확정). 학습 없는 최근접 확산
    1회라 채움 반경은 1칸(0.25m)이다. 채워진 셀의 weight는 이웃
    평균 weight의 절반으로 둬 원래 관측 셀보다 신뢰도를 낮게
    표시한다. 이웃에 관측 셀이 없는 빈 셀은 그대로 둔다.
    특징 BEV뿐 아니라 SAM 게이트 점수 맵에도 같은 채움을 적용해야
    한다(점수 맵 빈 셀이 게이트에서 예측을 전부 지우기 때문).
    """
    feat = feat.copy()
    weight = weight.copy()
    empty = weight <= thresh
    if not empty.any():
        return feat, weight
    h, w = weight.shape
    pad_f = np.pad(feat * weight[..., None], ((1, 1), (1, 1), (0, 0)))
    pad_w = np.pad(weight, 1)
    acc = np.zeros_like(feat)
    wacc = np.zeros_like(weight)
    cnt = np.zeros_like(weight)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            acc += pad_f[dy:dy + h, dx:dx + w]
            nb_w = pad_w[dy:dy + h, dx:dx + w]
            wacc += nb_w
            cnt += (nb_w > thresh)
    fillable = empty & (wacc > thresh) & (cnt > 0)
    feat[fillable] = (acc[fillable]
                      / np.maximum(wacc[fillable], 1e-9)[:, None])
    weight[fillable] = 0.5 * wacc[fillable] / np.maximum(cnt[fillable], 1)
    return feat, weight


def build_gate_score_map(view_records, fill_empty_cells=DEFAULT_FILL_EMPTY_CELLS):
    """SAM 격자 객체 비율(sam_frac)을 BEV 게이트 점수 맵으로 splat한다.

    기본 설정(sigma_log=0.10 + 빈 셀 1칸 채움)을 그대로 따른다.
    비교 실험에서 채움 전 점수 맵이 필요하면 fill_empty_cells=False.
    반환: (점수 맵 (BEV_N,BEV_N), 가중치 맵).
    """
    parts = []
    for r in view_records:
        prob = depth_distribution(r["da3_depth"], DEFAULT_DEPTH_MODE)
        vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
        prob = prob * vw[:, None]
        pos = r.get("pos") or RIG[r["cam"]]["pos"]
        parts.append(splat_bev(
            r["sam_frac"][:, None].astype(np.float32), r["dirs"],
            np.array(pos), prob))
    score, score_w = merge_bev(parts)
    if fill_empty_cells:
        score, score_w = fill_empty(score, score_w)
    return score[:, :, 0], score_w


def pca_project(features, dim=PCA_DIM):
    """특징 (N,C) -> PCA dim 투영. 반환 (투영, 평균, 성분 (dim,C))."""
    mean = features.mean(axis=0, keepdims=True)
    centered = features - mean
    # 공분산 고유분해 (C=384라 저렴)
    cov = centered.T @ centered / max(len(features) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    comps = vecs[:, ::-1][:, :dim].T.copy()
    # 부호 고정 (재현성)
    sign = np.sign(comps[np.arange(dim), np.argmax(np.abs(comps), axis=1)])
    comps *= sign[:, None]
    return (centered @ comps.T).astype(np.float32), mean, comps, vals[::-1]


def bev_label_map(sems, gt_depths):
    """depth GT 점구름 투표로 BEV 셀 시맨틱 라벨을 만든다.

    반환: label (BEV_N,BEV_N) int (-1 무효), purity, votes.
    ego footprint와 반경 밖, 투표 부족/순도 낮은 셀은 무효.
    """
    votes = np.zeros((BEV_N, BEV_N, len(CLASS_NAMES)), dtype=np.int32)
    for name in CAMERAS:
        sem, gt = sems[name], gt_depths[name]
        _t, _theta, dirs = ground_range(name, gt.shape[1], gt.shape[0])
        valid = np.isfinite(gt) & (gt > 0.5) & (gt < 30)
        cls = np.full(sem.shape, -1)
        for tag, ci in TAG_TO_CLASS.items():
            cls[sem == tag] = ci
        valid &= cls >= 0
        pts = np.array(RIG[name]["pos"])[None, None, :] \
            + dirs * gt[..., None]
        # ego 차체 자체(footprint 확장 영역) 제외
        valid &= ~((np.abs(pts[..., 0]) < 2.6) & (np.abs(pts[..., 1]) < 1.2)
                   & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + BEV_EXTENT) / BEV_RES).astype(int)
        iy = ((BEV_EXTENT - pts[..., 0]) / BEV_RES).astype(int)
        ok = valid & (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
        np.add.at(votes, (iy[ok], ix[ok], cls[ok]), 1)
    total = votes.sum(axis=2)
    label = np.argmax(votes, axis=2)
    purity = np.where(total > 0,
                      votes.max(axis=2) / np.maximum(total, 1), 0.0)
    # 셀 중심 반경/ footprint 마스크
    cols = (np.arange(BEV_N) + 0.5) * BEV_RES - BEV_EXTENT
    rows = BEV_EXTENT - (np.arange(BEV_N) + 0.5) * BEV_RES
    yy, xx = np.meshgrid(cols, rows)
    ok = (total >= 5) & (purity >= 0.5) & (np.hypot(xx, yy) <= BEV_EXTENT) \
        & ~((np.abs(xx) < 2.347) & (np.abs(yy) < 0.925))
    return np.where(ok, label, -1), purity, total


def ridge_probe(x_train, y_train, x_test, y_test, lam=10.0, min_cells=30):
    """클래스 가중 선형 프로브와 중심 코사인.

    BEV 라벨은 road가 90% 가까이라 전체 정확도는 다수 클래스에
    지배된다. 클래스 역빈도 가중 ridge를 쓰고 balanced accuracy
    (클래스별 재현율 평균)를 주 지표로 한다. 양쪽 모두 min_cells
    이상인 클래스만 평가한다.
    """
    classes = [c for c in sorted(set(y_train.tolist()) & set(y_test.tolist()))
               if (y_train == c).sum() >= min_cells
               and (y_test == c).sum() >= min_cells]
    if len(classes) < 2:
        return None
    tr = np.isin(y_train, classes)
    te = np.isin(y_test, classes)
    x_tr, y_tr, x_te, y_te = x_train[tr], y_train[tr], x_test[te], y_test[te]
    mean, std = x_tr.mean(0), x_tr.std(0) + 1e-6
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std
    # 클래스 가중 ridge
    y_onehot = np.zeros((len(y_tr), len(classes)))
    sample_w = np.zeros(len(y_tr))
    for i, c in enumerate(classes):
        y_onehot[y_tr == c, i] = 1.0
        sample_w[y_tr == c] = len(y_tr) / (len(classes) * (y_tr == c).sum())
    xw = x_tr * np.sqrt(sample_w)[:, None]
    yw = y_onehot * np.sqrt(sample_w)[:, None]
    w = np.linalg.solve(xw.T @ xw + lam * np.eye(x_tr.shape[1]),
                        xw.T @ yw)
    pred = np.array(classes)[np.argmax(x_te @ w, axis=1)]
    per_class = {CLASS_NAMES[c]: float(np.mean(pred[y_te == c] == c))
                 for c in classes}
    # 재현율만으로는 오탐을 볼 수 없어 클래스별 precision/IoU/F1도 낸다.
    per_class_precision, per_class_iou, per_class_f1 = {}, {}, {}
    for c in classes:
        tp = int(((pred == c) & (y_te == c)).sum())
        fp = int(((pred == c) & (y_te != c)).sum())
        fn = int(((pred != c) & (y_te == c)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        per_class_precision[CLASS_NAMES[c]] = float(precision)
        per_class_iou[CLASS_NAMES[c]] = float(tp / max(tp + fp + fn, 1))
        per_class_f1[CLASS_NAMES[c]] = float(
            2 * precision * recall / max(precision + recall, 1e-9))
    # 중심 코사인
    cents = np.stack([x_tr[y_tr == c].mean(0) for c in classes])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
    xn = x_te / (np.linalg.norm(x_te, axis=1, keepdims=True) + 1e-9)
    pred_c = np.array(classes)[np.argmax(xn @ cents.T, axis=1)]
    per_class_c = [float(np.mean(pred_c[y_te == c] == c)) for c in classes]
    return {
        "ridge_acc": float(np.mean(pred == y_te)),
        "ridge_balanced_acc": float(np.mean(list(per_class.values()))),
        "centroid_cosine_acc": float(np.mean(pred_c == y_te)),
        "centroid_balanced_acc": float(np.mean(per_class_c)),
        "per_class_ridge": per_class,
        "per_class_precision": per_class_precision,
        "per_class_iou": per_class_iou,
        "per_class_f1": per_class_f1,
        "mean_iou": float(np.mean(list(per_class_iou.values()))),
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "classes": [CLASS_NAMES[c] for c in classes],
        "test_class_cells": {CLASS_NAMES[c]: int((y_te == c).sum())
                             for c in classes},
        "majority_baseline": float(max(np.mean(y_te == c) for c in classes)),
        "chance_balanced": 1.0 / len(classes),
    }


def pca_rgb(bev_feat, weight):
    """BEV 특징 -> PCA 3채널 RGB 시각화 (가중치 없는 셀 검정)."""
    mask = weight > 0
    img = np.zeros((*weight.shape, 3), dtype=np.uint8)
    if mask.sum() < 10:
        return img
    proj, _m, _c, _v = pca_project(bev_feat[mask], dim=3)
    lo = np.percentile(proj, 2, axis=0)
    hi = np.percentile(proj, 98, axis=0)
    rgb = np.clip((proj - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    img[mask] = (rgb * 255).astype(np.uint8)
    return img


# ---------------------------------------------------------------- DINOv2 ViT
def build_dinov2(weights_path, encoder=DEFAULT_ENCODER, device="cuda"):
    """DINOv2 ViT-S/B/14 최소 구현으로 공식 가중치를 로드한다 (동결)."""
    if encoder not in ENCODERS:
        raise ValueError(f"알 수 없는 인코더: {encoder}")
    embed_dim = ENCODERS[encoder]["embed_dim"]
    heads = ENCODERS[encoder]["heads"]
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Attention(nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.qkv = nn.Linear(dim, dim * 3, bias=True)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            b, n, c = x.shape
            qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            x = F.scaled_dot_product_attention(q, k, v)
            return self.proj(x.transpose(1, 2).reshape(b, n, c))

    class Block(nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = Attention(dim, heads)
            self.ls1 = nn.Parameter(torch.ones(dim))
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 4), nn.GELU(),
                nn.Linear(dim * 4, dim))
            self.ls2 = nn.Parameter(torch.ones(dim))
            # 공식 키 이름(mlp.fc1/fc2, ls1.gamma)에 맞추기 위한 별칭은
            # 로드 시 키 변환으로 처리한다.

        def forward(self, x):
            x = x + self.ls1 * self.attn(self.norm1(x))
            x = x + self.ls2 * self.mlp(self.norm2(x))
            return x

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, embed_dim, PATCH, PATCH)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1370, embed_dim))
            self.blocks = nn.ModuleList(
                [Block(embed_dim, heads) for _ in range(12)])
            self.norm = nn.LayerNorm(embed_dim)

        def forward(self, x):
            b = x.shape[0]
            x = self.patch_embed(x)                    # (B,C,gh,gw)
            gh, gw = x.shape[2], x.shape[3]
            x = x.flatten(2).transpose(1, 2)           # (B,N,C)
            cls = self.cls_token.expand(b, -1, -1)
            # 위치 임베딩 보간 (cls 분리)
            pos_cls, pos_patch = self.pos_embed[:, :1], self.pos_embed[:, 1:]
            side = int(math.sqrt(pos_patch.shape[1]))
            pos_patch = pos_patch.reshape(1, side, side, -1).permute(0, 3, 1, 2)
            pos_patch = F.interpolate(pos_patch, size=(gh, gw),
                                      mode="bicubic", align_corners=False)
            pos_patch = pos_patch.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)
            x = torch.cat([cls, x], dim=1) \
                + torch.cat([pos_cls, pos_patch], dim=1)
            for blk in self.blocks:
                x = blk(x)
            return self.norm(x)[:, 1:]                 # 패치 토큰만

    model = ViT()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    renamed = {}
    for k, v in state.items():
        nk = k.replace("patch_embed.proj.", "patch_embed.") \
              .replace(".ls1.gamma", ".ls1").replace(".ls2.gamma", ".ls2") \
              .replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.2.")
        renamed[nk] = v
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {"missing": list(missing), "unexpected": list(unexpected)}


def build_dinov2_vits14(weights_path, device="cuda"):
    """하위 호환 래퍼 (기존 스크립트들이 사용)."""
    return build_dinov2(weights_path, "vits14", device)


def dino_features(model, images_rgb, device="cuda"):
    """RGB 이미지 목록 -> 패치 특징 목록 (GRID_H,GRID_W,C) float32."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    outs = []
    with torch.no_grad():
        for img in images_rgb:
            resized = np.asarray(Image.fromarray(img).resize(
                (INPUT_W, INPUT_H), Image.BILINEAR))
            x = torch.from_numpy(resized).to(device).permute(2, 0, 1)[None]
            x = (x.float() / 255.0 - mean) / std
            tok = model(x)[0]                          # (N,384)
            outs.append(tok.reshape(GRID_H, GRID_W, tok.shape[1])
                        .float().cpu().numpy())
    return outs


def sample_grid(arr, out_h=GRID_H, out_w=GRID_W):
    """(H,W,...) 배열을 특징 그리드 셀 중심에서 샘플링한다."""
    h, w = arr.shape[:2]
    ys = np.clip(((np.arange(out_h) + 0.5) * h / out_h).astype(int), 0, h - 1)
    xs = np.clip(((np.arange(out_w) + 0.5) * w / out_w).astype(int), 0, w - 1)
    return arr[np.ix_(ys, xs)] if arr.ndim == 2 else arr[ys[:, None], xs[None, :]]


# ---------------------------------------------------------------- 실행
def load_frame(frame_dir):
    images, sems, gt_depths = {}, {}, {}
    for name in CAMERAS:
        images[name] = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        sem = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_semantic.png")))
        sems[name] = sem[:, :, 0] if sem.ndim == 3 else sem
        gt_depths[name] = decode_carla_depth(np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_depth.png")).convert("RGB")))
    return images, sems, gt_depths


def process_frame(frame_dir, dino, da3, device="cuda"):
    """한 프레임: 뷰 특징/깊이 수집 -> 모드별 BEV 특징 + 라벨 + RGB IPM."""
    import torch

    images, sems, gt_depths = load_frame(frame_dir)
    label, purity, votes = bev_label_map(sems, gt_depths)

    view_records = []
    dino_ms, da3_ms = [], []
    for name in CAMERAS:
        sem_full = np.asarray(Image.fromarray(sems[name]).resize(
            (images[name].shape[1], images[name].shape[0]), Image.NEAREST))
        for view_name in LSS_VIEWS:
            yaw, pitch = VIEWS[view_name]
            view = unfold_view(images[name], sem_full, name, yaw, pitch)

            torch.cuda.synchronize()
            t0 = time.time()
            feat = dino_features(dino, [view["image"]], device)[0]
            torch.cuda.synchronize()
            dino_ms.append((time.time() - t0) * 1000)

            # DA3 깊이 (같은 전개 뷰)
            import tempfile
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

            # GT 깊이: 전개 픽셀 -> 어안 src (640x360 기준)
            gt_view = gt_depths[name][view["src_v"], view["src_u"]]
            # 뷰 레벨 프로브용 패치 시맨틱 클래스
            sem_grid = sample_grid(view["sem"]).ravel()
            patch_cls = np.full(len(sem_grid), -1)
            for tag, ci in TAG_TO_CLASS.items():
                patch_cls[sem_grid == tag] = ci
            view_records.append({
                "cam": name, "view": view_name,
                "feat": feat.reshape(-1, feat.shape[2]),
                "rgb": sample_grid(view["image"]).reshape(-1, 3)
                       .astype(np.float32) / 255.0,
                "patch_cls": patch_cls,
                "dirs": sample_grid(view["dirs"]).reshape(-1, 3),
                "da3_depth": sample_grid(aligned).ravel(),
                "gt_depth": sample_grid(gt_view).ravel(),
                "ground_depth": sample_grid(view["ground_t"]).ravel(),
                "cos_axis": sample_grid(np.cos(view["axis_angle"])).ravel(),
            })
            print(f"{os.path.basename(frame_dir)} {name}/{view_name} "
                  f"dino {dino_ms[-1]:.0f}ms da3 {da3_ms[-1]:.0f}ms",
                  flush=True)

    # 기존 기하 BEV (RGB IPM) — 같은 격자
    import bev as bev_mod
    cams = bev_mod.load_rig(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    rgb_bev, _cov, _xx, _yy, _fp = bev_mod.make_bev(
        images, cams, extent=BEV_EXTENT, res=BEV_RES, body_render=False)

    return {
        "label": label, "purity": purity, "votes": votes,
        "view_records": view_records, "rgb_bev": rgb_bev,
        "dino_ms": dino_ms, "da3_ms": da3_ms,
    }


def build_bev_modes(view_records,
                    fill_empty_cells=DEFAULT_FILL_EMPTY_CELLS):
    """feat64가 채워진 뷰 기록 -> 모드별 BEV 특징 (+RGB LSS 대조군).

    기본 설정에서는 본선 모드 da3_gauss(sigma_log=0.10)와 그 RGB
    대조군에 빈 셀 1칸 채움을 적용한다. 나머지 모드는 깊이 소스
    비교용 대조군이라 채우지 않는다. 채움 전 기준선이 필요하면
    fill_empty_cells=False를 명시한다.
    """
    bev_by_mode = {}
    for mode in MODES:
        depth_key = {"da3_gauss": "da3_depth", "da3_point": "da3_depth",
                     "uniform": "da3_depth", "gt_point": "gt_depth",
                     "ipm_ground": "ground_depth"}[mode]
        # 기록에 해당 깊이가 없으면 그 모드는 생략 (예: bev_depth_empty
        # 기록은 da3_depth만 있어 본선 da3_gauss만 만들어진다)
        if any(depth_key not in r for r in view_records):
            continue
        parts, rgb_parts = [], []
        for r in view_records:
            prob = depth_distribution(r[depth_key], mode)
            # 뷰 광축에 가까울수록 신뢰 (기존 BEV 가중과 같은 취지)
            vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
            prob = prob * vw[:, None]
            parts.append(splat_bev(r["feat64"], r["dirs"],
                                   np.array(RIG[r["cam"]]["pos"]), prob))
            if mode == "da3_gauss" and "rgb" in r:
                rgb_parts.append(splat_bev(
                    r["rgb"], r["dirs"], np.array(RIG[r["cam"]]["pos"]), prob))
        bev_by_mode[mode] = merge_bev(parts)
        if mode == "da3_gauss":
            if rgb_parts:
                bev_by_mode["rgb_lss_da3_gauss"] = merge_bev(rgb_parts)
            if fill_empty_cells:
                bev_by_mode[mode] = fill_empty(*bev_by_mode[mode])
                if rgb_parts:
                    bev_by_mode["rgb_lss_da3_gauss"] = fill_empty(
                        *bev_by_mode["rgb_lss_da3_gauss"])
    # DINO+RGB 결합 (같은 가중치). rgb 없는 기록(bev_depth_empty 등)은 생략.
    if "rgb_lss_da3_gauss" in bev_by_mode:
        feat, weight = bev_by_mode["da3_gauss"]
        rgb_feat, _ = bev_by_mode["rgb_lss_da3_gauss"]
        bev_by_mode["dino_rgb_da3_gauss"] = (
            np.concatenate([feat, rgb_feat], axis=2), weight)
    return bev_by_mode


def coverage_stats(weight, label):
    """BEV 특징 커버리지와 라벨 셀/차량 셀 커버리지."""
    covered = weight > 0.01
    cols = (np.arange(BEV_N) + 0.5) * BEV_RES - BEV_EXTENT
    rows = BEV_EXTENT - (np.arange(BEV_N) + 0.5) * BEV_RES
    yy, xx = np.meshgrid(cols, rows)
    zone = (np.hypot(xx, yy) <= BEV_EXTENT) \
        & ~((np.abs(xx) < 2.347) & (np.abs(yy) < 0.925))
    vehicle = label == CLASS_NAMES.index("vehicle")
    return {
        "bev_coverage_pct": round(100 * float(covered[zone].mean()), 1),
        "labeled_cell_coverage_pct": round(
            100 * float(covered[label >= 0].mean()), 1)
        if (label >= 0).any() else None,
        "vehicle_cell_coverage_pct": round(
            100 * float(covered[vehicle].mean()), 1)
        if vehicle.any() else None,
        "vehicle_cells": int(vehicle.sum()),
    }


def label_rgb(label):
    palette = np.array([[70, 70, 80], [150, 150, 140], [180, 90, 60],
                        [60, 160, 70], [230, 50, 50], [240, 200, 60]],
                       dtype=np.uint8)
    img = np.full((*label.shape, 3), 15, dtype=np.uint8)
    ok = label >= 0
    img[ok] = palette[label[ok]]
    return img


def contact_sheet(frame_result, out_path):
    """IPM RGB / 라벨 / 모드별 PCA 특징 BEV 비교 시트."""
    tiles = [("RGB IPM BEV (geometry)", frame_result["rgb_bev"]),
             ("semantic label (GT)", label_rgb(frame_result["label"]))]
    for mode in MODES:
        feat, weight = frame_result["bev_by_mode"][mode]
        tiles.append((f"DINOv2 LSS {mode}", pca_rgb(feat, weight)))
    tile = 360
    cols = 4
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 24)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, (title, img) in enumerate(tiles):
        x, y = (i % cols) * tile, (i // cols) * (tile + 24)
        sheet.paste(Image.fromarray(img).resize((tile, tile), Image.NEAREST),
                    (x, y + 24))
        draw.text((x + 6, y + 6), title, fill=(255, 255, 0))
        # ego footprint 표시
        cx = cy = tile / 2
        draw.rectangle([x + cx - 0.925 / BEV_EXTENT * cx,
                        y + 24 + cy - 2.347 / BEV_EXTENT * cy,
                        x + cx + 0.925 / BEV_EXTENT * cx,
                        y + 24 + cy + 2.347 / BEV_EXTENT * cy],
                       outline=(255, 255, 255), width=1)
    sheet.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-dirs", required=True,
                    help="쉼표 구분 프레임 디렉터리 (프로브 교차 평가용 2개)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", choices=sorted(ENCODERS),
                    default=DEFAULT_ENCODER)
    ap.add_argument("--dino-weights", default=None,
                    help="미지정 시 인코더별 기본 경로")
    ap.add_argument("--da3-model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frame_dirs = [os.path.expanduser(p) for p in args.frame_dirs.split(",")]

    import torch
    from depth_anything_3.api import DepthAnything3

    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    weights = args.dino_weights or os.path.expanduser(
        f"~/carla-work/dinov2-weights/dinov2_{args.encoder}_pretrain.pth")
    dino, load_info = build_dinov2(weights, args.encoder)
    dino_load_s = time.time() - t0
    print("DINOv2 로드:", load_info, flush=True)
    t0 = time.time()
    da3 = DepthAnything3.from_pretrained(args.da3_model).to("cuda").eval()
    da3_load_s = time.time() - t0

    results = [process_frame(fd, dino, da3) for fd in frame_dirs]
    peak_mib = torch.cuda.max_memory_allocated() / 1024 ** 2

    # PCA는 전 프레임 pooled로 맞춘다. 프레임별로 따로 맞추면 성분
    # 순서/부호가 달라 교차 프레임 프로브가 불리해진다 (1차 실행 교훈).
    all_feat = np.concatenate(
        [r["feat"] for res in results for r in res["view_records"]], axis=0)
    proj_all, _mean, _comps, eigvals = pca_project(all_feat)
    pca_var_ratio = float(eigvals[:PCA_DIM].sum() / eigvals.sum())
    offset = 0
    for res in results:
        for r in res["view_records"]:
            n = len(r["feat"])
            r["feat64"] = proj_all[offset:offset + n]
            offset += n
        res["bev_by_mode"] = build_bev_modes(res["view_records"])

    report = {
        "encoder": args.encoder, "dino_weights": weights,
        "frame_dirs": frame_dirs,
        "views_per_camera": LSS_VIEWS,
        "input": [INPUT_W, INPUT_H], "feature_grid": [GRID_W, GRID_H],
        "pca_dim": PCA_DIM, "bev_extent_m": BEV_EXTENT, "bev_res_m": BEV_RES,
        "depth_bins_m": [round(float(b), 2) for b in DEPTH_BINS],
        "dino_load": load_info, "dino_load_s": dino_load_s,
        "da3_load_s": da3_load_s, "vram_peak_mib": peak_mib,
        "frames": [],
    }
    for fd, res in zip(frame_dirs, results):
        entry = {
            "frame": os.path.basename(fd),
            "dino_ms_per_view_median": float(np.median(res["dino_ms"])),
            "da3_ms_per_view_median": float(np.median(res["da3_ms"])),
            "pca64_var_ratio_pooled": pca_var_ratio,
            "label_cells": int((res["label"] >= 0).sum()),
            "label_class_cells": {
                CLASS_NAMES[c]: int((res["label"] == c).sum())
                for c in range(len(CLASS_NAMES))},
            "coverage": {mode: coverage_stats(res["bev_by_mode"][mode][1],
                                              res["label"])
                         for mode in MODES},
        }
        report["frames"].append(entry)
        contact_sheet(res, os.path.join(
            args.out, f"lss_compare_{os.path.basename(fd)}.jpg"))
        print(entry["frame"], "coverage",
              {m: entry["coverage"][m]["bev_coverage_pct"] for m in MODES},
              flush=True)

    # 교차 프로브: 짝수 인덱스 프레임 학습 <-> 홀수 인덱스 평가
    if len(results) >= 2:
        groups = [[i for i in range(len(results)) if i % 2 == 0],
                  [i for i in range(len(results)) if i % 2 == 1]]

        def bev_dataset(idxs, name):
            xs, ys = [], []
            for i in idxs:
                lab = results[i]["label"]
                if name == "rgb_ipm":
                    feat = results[i]["rgb_bev"].astype(np.float32) / 255.0
                    mask = lab >= 0
                else:
                    feat, weight = results[i]["bev_by_mode"][name]
                    mask = (lab >= 0) & (weight > 0.01)
                xs.append(feat[mask])
                ys.append(lab[mask])
            return np.concatenate(xs), np.concatenate(ys)

        def patch_dataset(idxs, kind):
            xs, ys = [], []
            for i in idxs:
                for r in results[i]["view_records"]:
                    ok = r["patch_cls"] >= 0
                    xs.append((r["feat64"] if kind == "dino"
                               else r["rgb"])[ok])
                    ys.append(r["patch_cls"][ok])
            return np.concatenate(xs), np.concatenate(ys)

        probes = {}
        names = MODES + ["rgb_lss_da3_gauss", "dino_rgb_da3_gauss",
                         "rgb_ipm"]
        for name in names:
            both = []
            for tr_g, te_g in ((0, 1), (1, 0)):
                x_tr, y_tr = bev_dataset(groups[tr_g], name)
                x_te, y_te = bev_dataset(groups[te_g], name)
                both.append(ridge_probe(x_tr, y_tr, x_te, y_te))
            valid = [b for b in both if b]
            probes[name] = {
                "directions": both,
                "ridge_balanced_acc_mean": float(np.mean(
                    [b["ridge_balanced_acc"] for b in valid])),
                "ridge_acc_mean": float(np.mean(
                    [b["ridge_acc"] for b in valid])),
                "centroid_balanced_acc_mean": float(np.mean(
                    [b["centroid_balanced_acc"] for b in valid])),
            }
            print(name, "balanced",
                  round(probes[name]["ridge_balanced_acc_mean"], 3),
                  "acc", round(probes[name]["ridge_acc_mean"], 3),
                  flush=True)
        report["cross_frame_probe"] = probes

        # 공통 마스크 프로브: 전 모드가 커버한 같은 셀에서만 평가해
        # 모드별 평가 집합 차이(커버리지 편향)를 제거한다.
        def common_dataset(idxs, name):
            xs, ys = [], []
            for i in idxs:
                lab = results[i]["label"]
                mask = lab >= 0
                for m in MODES:
                    mask &= results[i]["bev_by_mode"][m][1] > 0.01
                feat = (results[i]["rgb_bev"].astype(np.float32) / 255.0
                        if name == "rgb_ipm"
                        else results[i]["bev_by_mode"][name][0])
                xs.append(feat[mask])
                ys.append(lab[mask])
            return np.concatenate(xs), np.concatenate(ys)

        common = {}
        for name in names:
            both = []
            for tr_g, te_g in ((0, 1), (1, 0)):
                x_tr, y_tr = common_dataset(groups[tr_g], name)
                x_te, y_te = common_dataset(groups[te_g], name)
                both.append(ridge_probe(x_tr, y_tr, x_te, y_te))
            valid = [b for b in both if b]
            common[name] = {
                "directions": both,
                "ridge_balanced_acc_mean": float(np.mean(
                    [b["ridge_balanced_acc"] for b in valid])),
            }
            print("common-mask", name, "balanced",
                  round(common[name]["ridge_balanced_acc_mean"], 3),
                  valid[0]["classes"] if valid else None, flush=True)
        report["common_mask_probe"] = common

        # 뷰 레벨 프로브: 인코더 자체의 의미 분리 (BEV 이전 단계)
        view_probes = {}
        for kind in ("dino", "rgb"):
            both = []
            for tr_g, te_g in ((0, 1), (1, 0)):
                x_tr, y_tr = patch_dataset(groups[tr_g], kind)
                x_te, y_te = patch_dataset(groups[te_g], kind)
                both.append(ridge_probe(x_tr, y_tr, x_te, y_te,
                                        min_cells=50))
            valid = [b for b in both if b]
            view_probes[kind] = {
                "directions": both,
                "ridge_balanced_acc_mean": float(np.mean(
                    [b["ridge_balanced_acc"] for b in valid])),
            }
            print("view-level", kind, "balanced",
                  round(view_probes[kind]["ridge_balanced_acc_mean"], 3),
                  flush=True)
        report["view_level_probe"] = view_probes

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"VRAM 피크 {peak_mib:.0f}MiB, 보고서 {args.out}/report.json",
          flush=True)


if __name__ == "__main__":
    main()
