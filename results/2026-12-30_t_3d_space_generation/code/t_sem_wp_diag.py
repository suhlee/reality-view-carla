#!/usr/bin/env python3
"""T안 시맨틱·웨이포인트 진단 입력 (Lee 2026-12-30 17:16 KST).

질문: CARLA 지도에서 받은 위치 정보(차선 종류/표시/횡단보도/교차로
= 시맨틱, 차선 중심선/경계/방향 = 웨이포인트)를 T안 아틀라스 완성
UNet 입력 채널로 더하면, 미관측 지면 채움의 차선 위치가 좋아지는가?

입력 위치: 어안4 RGB+깊이로 만든 관측 아틀라스(768, +-15m)와 같은
좌표계의 추가 채널이다. 기존 9채널 뒤에 붙인다.
  base9: 기존 9채널
  sem:   + 시맨틱 7채널 (주행도로/비주행포장/기타차선/횡단보도/
         흰 표시/노란·기타 표시/교차로)
  wp:    + 웨이포인트 6채널 (중심선/경계선/중심선 거리/경계선 거리/
         진행방향 x/y)
  both:  + 13채널 전부

기존 수집은 semantic=false라 의미 카메라 원본이 없다. 대신 같은
프레임 자차 위치에 CARLA 지도(OpenDRIVE) 기하를 정렬했다. 동적
차량·건물 라벨은 없고, 실차 입력이 아닌 진단 상한/정보 가치 확인용이다.
학습/홀드아웃/평가 분리와 1,500스텝/팔 조건은 위치 신호 진단과 같다.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
from PIL import Image, ImageDraw

import t_stage1 as S
import t_stage2_flux as T2
import t_stage3_unet as U
from t_position_diag import build_model

RES = U.RES
CFG = {}
MAP_FILES = {
    "Carla/Maps/Town10HD_Opt": "Town10HD_Opt",
    "Carla/Maps/Town12/Town12": "Town12",
    "Carla/Maps/Town15/Town15": "Town15",
}
SEM_NAMES = ["road_driving", "paved_nondriving", "other_lane",
             "crosswalk", "marking_white", "marking_yellow_other",
             "junction"]
WP_NAMES = ["centerline", "boundary", "dist_center", "dist_boundary",
            "dir_x", "dir_y"]
ARMS = ("base9", "sem", "wp", "both")


class MapGeometry:
    def __init__(self, geom_dir, map_name):
        stem = MAP_FILES[map_name]
        d = np.load(os.path.join(geom_dir, stem + ".npz"))
        meta = json.load(open(os.path.join(geom_dir, stem + ".json")))
        pts = d["points"]
        self.meta = meta
        self.lane_values = meta["lane_type_values"]
        self.mark_type_values = meta["marking_type_values"]
        self.mark_color_values = meta["marking_color_values"]
        # 연속 점 -> 구간. 같은 road/section/lane, s 간격과 거리 확인.
        same = ((pts[1:, 5] == pts[:-1, 5])
                & (pts[1:, 6] == pts[:-1, 6])
                & (pts[1:, 7] == pts[:-1, 7]))
        ds = pts[1:, 8] - pts[:-1, 8]
        dist = np.hypot(pts[1:, 0] - pts[:-1, 0],
                        pts[1:, 1] - pts[:-1, 1])
        keep = same & (ds > 0.05) & (ds < 1.05) & (dist > 0.05) \
            & (dist < 1.3)
        i0 = np.flatnonzero(keep)
        i1 = i0 + 1
        self.p0 = pts[i0, :2]
        self.p1 = pts[i1, :2]
        self.width = 0.5 * (pts[i0, 4] + pts[i1, 4])
        self.s_mid = 0.5 * (pts[i0, 8] + pts[i1, 8])
        self.junction = (pts[i0, 9] > 0) | (pts[i1, 9] > 0)
        self.lane_type = pts[i0, 10].astype(int)
        self.left_mark = np.stack([
            pts[i0, 11], pts[i0, 12],
            0.5 * (pts[i0, 13] + pts[i1, 13])], 1)
        self.right_mark = np.stack([
            pts[i0, 14], pts[i0, 15],
            0.5 * (pts[i0, 16] + pts[i1, 16])], 1)
        self.mid = 0.5 * (self.p0 + self.p1)
        self.grid = defaultdict(list)
        for i, (x, y) in enumerate(self.mid):
            self.grid[(int(math.floor(x / 30.0)),
                       int(math.floor(y / 30.0)))].append(i)
        starts = d["crosswalk_starts"]
        cpts = d["crosswalk_points"]
        self.crosswalks = [cpts[starts[i]:starts[i + 1], :2]
                           for i in range(len(starts) - 1)]
        self.cw_mid = np.asarray([p.mean(0) for p in self.crosswalks]) \
            if self.crosswalks else np.zeros((0, 2))
        self.cw_grid = defaultdict(list)
        for i, (x, y) in enumerate(self.cw_mid):
            self.cw_grid[(int(math.floor(x / 30.0)),
                          int(math.floor(y / 30.0)))].append(i)

    def nearby(self, center, radius=27.0):
        gx0 = int(math.floor((center[0] - radius) / 30.0))
        gx1 = int(math.floor((center[0] + radius) / 30.0))
        gy0 = int(math.floor((center[1] - radius) / 30.0))
        gy1 = int(math.floor((center[1] + radius) / 30.0))
        idx = []
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                idx.extend(self.grid.get((gx, gy), ()))
        if not idx:
            return np.zeros(0, dtype=int)
        idx = np.asarray(idx, dtype=int)
        d = np.hypot(self.mid[idx, 0] - center[0],
                     self.mid[idx, 1] - center[1])
        return idx[d <= radius]

    def nearby_crosswalks(self, center, radius=27.0):
        gx0 = int(math.floor((center[0] - radius) / 30.0))
        gx1 = int(math.floor((center[0] + radius) / 30.0))
        gy0 = int(math.floor((center[1] - radius) / 30.0))
        gy1 = int(math.floor((center[1] + radius) / 30.0))
        out = []
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for i in self.cw_grid.get((gx, gy), ()):
                    if np.hypot(*(self.cw_mid[i] - center)) <= radius:
                        out.append(self.crosswalks[i])
        return out


_GEOMS = {}


def get_geom(geom_dir, map_name):
    key = (geom_dir, map_name)
    if key not in _GEOMS:
        _GEOMS[key] = MapGeometry(geom_dir, map_name)
    return _GEOMS[key]


def to_pixels(ego_xy):
    cell = 2 * S.ATLAS_HALF / RES
    col = (ego_xy[..., 0] + S.ATLAS_HALF) / cell - 0.5
    row = (ego_xy[..., 1] + S.ATLAS_HALF) / cell - 0.5
    return np.stack([col, row], -1)


def make_extra_channels(data_root, geom_dir, run, idx):
    """(768,768,13) float32. 앞 7=시맨틱, 뒤 6=웨이포인트."""
    meta_path = os.path.join(data_root, run, f"frame_{idx:06d}",
                             "meta.json")
    meta = json.load(open(meta_path))
    geom = get_geom(geom_dir, meta["map"])
    R = S.rot_carla(meta["ego_rotation"]["pitch"],
                    meta["ego_rotation"]["yaw"],
                    meta["ego_rotation"]["roll"])
    t = np.asarray([meta["ego_location"][k] for k in "xyz"], float)
    center = t[:2]
    seg = geom.nearby(center)
    if len(seg) == 0:
        raise RuntimeError(f"no map segments near {run} {idx}")
    # 월드 -> 자차: 행벡터 기준 (p-t) @ R (R의 열이 자차 축)
    p0 = (np.concatenate([geom.p0[seg], np.zeros((len(seg), 1))], 1)
          - t) @ R
    p1 = (np.concatenate([geom.p1[seg], np.zeros((len(seg), 1))], 1)
          - t) @ R
    p0, p1 = p0[:, :2], p1[:, :2]
    direction = p1 - p0
    norm = np.maximum(np.hypot(direction[:, 0], direction[:, 1]), 1e-9)
    direction = direction / norm[:, None]
    right = np.stack([-direction[:, 1], direction[:, 0]], 1)
    half = 0.5 * geom.width[seg]
    quad = np.stack([p0 - right * half[:, None],
                     p1 - right * half[:, None],
                     p1 + right * half[:, None],
                     p0 + right * half[:, None]], 1)
    quad_px = np.rint(to_pixels(quad)).astype(np.int32)
    lv = geom.lane_values
    lane_type = geom.lane_type[seg]
    driving_types = [lv[k] for k in
                     ("Driving", "Entry", "Exit", "OnRamp", "OffRamp",
                      "Bidirectional") if k in lv]
    paved_types = [lv[k] for k in
                   ("Sidewalk", "Shoulder", "Parking", "Biking")
                   if k in lv]
    other_types = [lv[k] for k in
                   ("Median", "Border", "Restricted", "Stop", "Tram",
                    "Rail", "RoadWorks", "Special1", "Special2",
                    "Special3") if k in lv]
    is_driving = np.isin(lane_type, driving_types)
    is_paved = np.isin(lane_type, paved_types)
    is_other = np.isin(lane_type, other_types)
    sem = np.zeros((RES, RES, 7), np.float32)
    # 겹침 순서: 기타 -> 비주행 포장 -> 주행도로 -> 교차로
    for ch, mask in ((2, is_other), (1, is_paved), (0, is_driving)):
        if mask.any():
            canvas = np.zeros((RES, RES), np.uint8)
            cv2.fillPoly(canvas, list(quad_px[mask]), 1)
            sem[..., ch] = canvas
    jmask = is_driving & geom.junction[seg]
    if jmask.any():
        canvas = np.zeros((RES, RES), np.uint8)
        cv2.fillPoly(canvas, list(quad_px[jmask]), 1)
        sem[..., 6] = canvas
    # 횡단보도
    cw_polys = []
    for poly in geom.nearby_crosswalks(center):
        ego = (np.concatenate([poly, np.zeros((len(poly), 1))], 1)
               - t) @ R
        cw_polys.append(np.rint(to_pixels(ego[:, :2])).astype(np.int32))
    if cw_polys:
        canvas = np.zeros((RES, RES), np.uint8)
        cv2.fillPoly(canvas, cw_polys, 1)
        sem[..., 3] = canvas
    # 차선 표시: 경계선, 색상 분리, 점선은 s 기준 3m 켜짐/3m 꺼짐 근사
    mt = geom.mark_type_values
    mc = geom.mark_color_values
    broken_types = [mt[k] for k in
                    ("Broken", "BrokenBroken", "BrokenSolid",
                     "SolidBroken") if k in mt]
    skip_types = [mt[k] for k in ("NONE", "Grass", "Curb") if k in mt]
    cell = 2 * S.ATLAS_HALF / RES
    mark_canvas = {4: np.zeros((RES, RES), np.float32),
                   5: np.zeros((RES, RES), np.float32)}
    for side, sign, marks in (("left", -1.0, geom.left_mark[seg]),
                              ("right", 1.0, geom.right_mark[seg])):
        b0 = p0 + sign * right * half[:, None]
        b1 = p1 + sign * right * half[:, None]
        lines = np.stack([to_pixels(b0), to_pixels(b1)], 1)
        for j in range(len(seg)):
            typ, color, width = marks[j]
            if int(typ) in skip_types:
                continue
            if int(typ) in broken_types and \
                    (geom.s_mid[seg[j]] % 6.0) >= 3.0:
                continue
            ch = 4 if int(color) in (mc.get("White", -1),
                                     mc.get("Standard", -2)) else 5
            thick = max(1, int(round(float(width) / cell))) \
                if width > 0 else 3
            thick = min(thick, 6)
            pts = np.rint(lines[j]).astype(np.int32)
            cv2.line(mark_canvas[ch], tuple(pts[0]), tuple(pts[1]),
                     1.0, thick, cv2.LINE_8)
    sem[..., 4] = mark_canvas[4]
    sem[..., 5] = mark_canvas[5]
    # 웨이포인트: 주행 차선 중심선/경계/거리/방향
    wp = np.zeros((RES, RES, 6), np.float32)
    if is_driving.any():
        center_lines = np.rint(np.stack(
            [to_pixels(p0[is_driving]), to_pixels(p1[is_driving])],
            1)).astype(np.int32)
        center_canvas = np.zeros((RES, RES), np.float32)
        boundary_canvas = np.zeros((RES, RES), np.float32)
        cv2.polylines(center_canvas, list(center_lines), False, 1.0, 1,
                      cv2.LINE_8)
        wp[..., 0] = center_canvas
        for sign in (-1.0, 1.0):
            b0 = p0[is_driving] + sign * right[is_driving] \
                * half[is_driving, None]
            b1 = p1[is_driving] + sign * right[is_driving] \
                * half[is_driving, None]
            lines = np.rint(np.stack([to_pixels(b0), to_pixels(b1)],
                                     1)).astype(np.int32)
            cv2.polylines(boundary_canvas, list(lines), False, 1.0, 1,
                          cv2.LINE_8)
        wp[..., 1] = boundary_canvas
        # 방향은 중심선 픽셀에 먼저 쓰고 최근접으로 도로 영역에 퍼뜨린다.
        dirx = np.zeros((RES, RES), np.float32)
        diry = np.zeros((RES, RES), np.float32)
        dirs = direction[is_driving]
        for line, d in zip(center_lines, dirs):
            cv2.line(dirx, tuple(line[0]), tuple(line[1]),
                     float(d[0]), 1, cv2.LINE_8)
            cv2.line(diry, tuple(line[0]), tuple(line[1]),
                     float(d[1]), 1, cv2.LINE_8)
        center_mask = wp[..., 0] > 0
        dist_c, labels = cv2.distanceTransformWithLabels(
            (~center_mask).astype(np.uint8), cv2.DIST_L2, 5,
            labelType=cv2.DIST_LABEL_PIXEL)
        obs_idx = np.flatnonzero(center_mask)
        lab = labels.reshape(-1)
        nearest = np.zeros(len(lab), dtype=int)
        m = lab > 0
        nearest[m] = obs_idx[lab[m] - 1]
        nearest[~m] = np.flatnonzero(~m)
        road_area = cv2.dilate(np.ascontiguousarray(sem[..., 0]),
                               np.ones((9, 9), np.uint8)) > 0
        road_area |= sem[..., 3] > 0
        wp[..., 4] = dirx.reshape(-1)[nearest].reshape(RES, RES) \
            * road_area
        wp[..., 5] = diry.reshape(-1)[nearest].reshape(RES, RES) \
            * road_area
        wp[..., 2] = np.clip(dist_c / 96.0, 0, 1)
        dist_b = cv2.distanceTransform(
            (wp[..., 1] <= 0).astype(np.uint8), cv2.DIST_L2, 5)
        wp[..., 3] = np.clip(dist_b / 96.0, 0, 1)
    return np.concatenate([sem, wp], -1).astype(np.float32)


def channel_path(out, pid):
    return os.path.join(out, "channels", pid + ".npz")


def prep_one(job):
    split, run, idx, data_root, geom_dir, out = job
    pid = f"{run}_frame_{idx:06d}"
    path = channel_path(out, pid)
    if os.path.isfile(path):
        return pid, 0.0, True
    t0 = time.perf_counter()
    extra = make_extra_channels(data_root, geom_dir, run, idx)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, extra=extra.astype(np.float16))
    return pid, time.perf_counter() - t0, False


def prep_channels(jobs, data_root, geom_dir, out, workers=4):
    todo = [(s, r, i, data_root, geom_dir, out) for s, r, i in jobs]
    secs = []
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for n, (pid, sec, cached) in enumerate(
                    pool.imap_unordered(prep_one, todo), 1):
                if not cached:
                    secs.append(sec)
                if n % 25 == 0 or n == len(todo):
                    print("channels", n, "/", len(todo), pid,
                          "mean_sec", round(float(np.mean(secs)), 3)
                          if secs else 0, flush=True)
    else:
        for job in todo:
            pid, sec, cached = prep_one(job)
            if not cached:
                secs.append(sec)
    return float(np.mean(secs)) if secs else 0.0


def arm_slice(x, arm):
    if arm == "base9":
        return x[..., :9]
    if arm == "sem":
        return np.concatenate([x[..., :9], x[..., 9:16]], -1)
    if arm == "wp":
        return np.concatenate([x[..., :9], x[..., 16:22]], -1)
    if arm == "both":
        return x
    raise ValueError(arm)


def load_train_cache(jobs):
    cache = {}
    for split, run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        d = dict(np.load(os.path.join(CFG["median_out"], "train_prep",
                                      pid + ".npz")))
        x9, harm = U.make_input(d["col_a"], d["obs_a"], d["cnt_a"],
                                bool(d["rain"]))
        extra = np.load(channel_path(CFG["out"], pid))["extra"] \
            .astype(np.float32)
        x = np.concatenate([x9, extra], -1).astype(np.float16)
        cache[pid] = (x, (d["col_t"] / 255.0).astype(np.float16),
                      d["obs_t"], d["cnt_t"], d["obs_a"],
                      bool(d["rain"]))
    return cache


def train_arm(torch, arm, jobs, cache, steps=1500, bs=4, lr=2e-4,
              seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs
                 if s == "train"]
    hold_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs
                if s == "holdout"]
    cin = arm_slice(cache[train_ids[0]][0], arm).shape[-1]
    print(arm, "cin", cin, flush=True)
    model = build_model(torch, cin).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    # 방향 채널 위치 (팔 입력 기준)
    dirx_i = diry_i = None
    if arm == "wp":
        dirx_i, diry_i = 13, 14
    elif arm == "both":
        dirx_i, diry_i = 20, 21

    def batch(ids, augment_flip=True):
        xs, ys, ws = [], [], []
        for pid in ids:
            x_full, yt, obs_t, cnt_t, obs_a, rain = cache[pid]
            x = arm_slice(x_full, arm).astype(np.float32)
            yt = yt.astype(np.float32)
            w = np.zeros((RES, RES), np.float32)
            w[obs_t & ~obs_a] = 1.0
            w[obs_t & obs_a] = 0.15
            w[T2.EGO_M & obs_t] = 1.0
            if augment_flip:
                if np.random.rand() < 0.5:
                    x, yt, w = x[:, ::-1].copy(), yt[:, ::-1], w[:, ::-1]
                    x[..., 8] *= -1
                    if diry_i is not None:
                        x[..., diry_i] *= -1
                if np.random.rand() < 0.5:
                    x, yt, w = x[::-1].copy(), yt[::-1], w[::-1]
                    x[..., 7] *= -1
                    if dirx_i is not None:
                        x[..., dirx_i] *= -1
            xs.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
            ys.append(np.ascontiguousarray(yt.transpose(2, 0, 1)))
            ws.append(np.ascontiguousarray(w[None]))
        return (torch.as_tensor(np.stack(xs), device="cuda"),
                torch.as_tensor(np.stack(ys), device="cuda"),
                torch.as_tensor(np.stack(ws), device="cuda"))

    def holdout():
        model.eval()
        num = den = hnum = enum = eden = 0.0
        with torch.no_grad():
            for k in range(0, len(hold_ids), bs):
                x, y, w = batch(hold_ids[k:k + bs], augment_flip=False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x).float()
                m = (w > 0.5).float()
                num += float(((pred - y).abs() * m).sum())
                hnum += float(((x[:, :3] - y).abs() * m).sum())
                den += float(m.sum()) * 3
                pgx = pred[..., 1:] - pred[..., :-1]
                ygx = y[..., 1:] - y[..., :-1]
                pgy = pred[..., 1:, :] - pred[..., :-1, :]
                ygy = y[..., 1:, :] - y[..., :-1, :]
                wx = torch.minimum(m[..., 1:], m[..., :-1])
                wy = torch.minimum(m[..., 1:, :], m[..., :-1, :])
                enum += float(((pgx - ygx).abs() * wx).sum()
                              + ((pgy - ygy).abs() * wy).sum())
                eden += float(wx.sum() + wy.sum()) * 3
        model.train()
        return {"holdout_l1_unobs": round(num / max(den, 1), 5),
                "harmonic_l1_unobs": round(hnum / max(den, 1), 5),
                "holdout_grad_l1_unobs": round(enum / max(eden, 1), 5)}

    rng = np.random.default_rng(seed)
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        ids = [train_ids[i] for i in rng.integers(0, len(train_ids), bs)]
        x, y, w = batch(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
            l1 = ((pred.float() - y).abs() * w).sum() / (w.sum() * 3)
            gx = (pred.float()[..., 1:] - pred.float()[..., :-1]
                  - (y[..., 1:] - y[..., :-1])).abs()
            gy = (pred.float()[..., 1:, :] - pred.float()[..., :-1, :]
                  - (y[..., 1:, :] - y[..., :-1, :])).abs()
            wx = torch.minimum(w[..., 1:], w[..., :-1])
            wy = torch.minimum(w[..., 1:, :], w[..., :-1, :])
            grad = (gx * wx).sum() / (wx.sum() * 3 + 1e-6) \
                + (gy * wy).sum() / (wy.sum() * 3 + 1e-6)
            loss = l1 + 0.5 * grad
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            free, _ = torch.cuda.mem_get_info()
            if free < 6144 * 1024 * 1024:
                raise RuntimeError(f"VRAM guard free {free//2**20}MiB")
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1), **holdout()}
            hist.append(row)
            print(arm, row, flush=True)
    torch.save({"model": model.state_dict(), "arm": arm, "cin": cin,
                "steps": steps, "hist": hist},
               os.path.join(CFG["out"], f"{arm}.pt"))
    return model, hist


def predict_atlas(model, torch, arm, prep, extra):
    x9, harm = U.make_input(prep["col_a"], prep["obs_a"], prep["cnt_a"],
                            bool(prep["rain"]))
    x = arm_slice(np.concatenate([x9, extra], -1), arm)
    diry_i = 14 if arm == "wp" else 21 if arm == "both" else None
    with torch.no_grad():
        xt = torch.as_tensor(x.transpose(2, 0, 1)[None], device="cuda")
        xf = torch.flip(xt, [3]).clone()
        xf[:, 8] *= -1
        if diry_i is not None:
            xf[:, diry_i] *= -1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p1 = model(xt).float()
            p2 = torch.flip(model(xf).float(), [3])
        pred = ((p1 + p2) / 2)[0].cpu().numpy().transpose(1, 2, 0)
    return np.clip(pred * 255.0, 0, 255), harm


def evaluate_all(models, torch):
    T2.CFG.update(CFG)
    jobs = S.EVAL15 + S.DISP
    rows = []
    finals_primary = {arm: {} for arm in ARMS}
    infer = {arm: [] for arm in ARMS}
    coverage = []
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        prep = dict(np.load(os.path.join(CFG["stage2_out"], "prep",
                                         pid + ".npz")))
        extra = np.load(channel_path(CFG["out"], pid))["extra"] \
            .astype(np.float32)
        coverage.append({
            "id": pid,
            **{SEM_NAMES[i]: round(float(extra[..., i].mean()), 4)
               for i in range(7)},
            "centerline": round(float(extra[..., 7].mean()), 4),
            "boundary": round(float(extra[..., 8].mean()), 4),
        })
        gt = S.load_gt(run, idx)
        arms = {}
        base_final = T2.apply_ego_fast(prep["base"].copy())
        arms["base_harmonic"] = S.metrics(base_final, gt, prep["hole"])
        for arm in ARMS:
            t0 = time.perf_counter()
            pred, harm = predict_atlas(models[arm], torch, arm, prep,
                                       extra)
            infer[arm].append(time.perf_counter() - t0)
            for variant, atlas in U.composite(prep, pred, harm).items():
                name = f"{arm}_{variant}"
                img = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                    prep["gy"], prep["gvalid"])
                final = T2.apply_ego_fast(img)
                arms[name] = S.metrics(final, gt, prep["hole"])
                if variant == "unet_fixed_rainfb" and \
                        (pid in S.REP or run == "town10_disp"):
                    finals_primary[arm][pid] = final
                if variant == "unet_fixed":
                    near = prep["gvalid"] & \
                        (np.hypot(prep["gx"], prep["gy"]) <= 10.0)
                    img_n = S.apply_atlas(prep["base"], atlas,
                                          prep["gx"], prep["gy"], near)
                    arms[name + "_near10"] = S.metrics(
                        T2.apply_ego_fast(img_n), gt, prep["hole"])
                    fb = base_final if bool(prep["rain"]) else final
                    arms[arm + "_unet_fixed_rainfb"] = S.metrics(
                        fb, gt, prep["hole"])
                    if pid in S.REP or run == "town10_disp":
                        finals_primary[arm][pid] = fb
        rows.append({"id": pid, "run": run, "index": idx,
                     "rain": bool(prep["rain"]), "arms": arms})
        print("eval", pid,
              {a: arms[a + "_unet_fixed_rainfb"]["ssim_gt"]
               for a in ARMS}, flush=True)
    agg = T2.aggregate(rows)

    def motion(seq):
        return float(np.mean([np.abs(seq[i + 1] - seq[i]).mean()
                              for i in range(len(seq) - 1)]))

    gt_seq = [S.load_gt(r, i).astype(np.float32) for r, i in S.DISP]
    media = {}
    for arm in ARMS:
        seq = [finals_primary[arm][f"{r}_frame_{i:06d}"]
               .astype(np.float32) for r, i in S.DISP]
        media[arm] = {
            "bg_motion_ratio": round(motion(seq) /
                                     max(motion(gt_seq), 1e-9), 4),
            "infer_sec": round(float(np.mean(infer[arm])), 4),
        }
    return rows, agg, finals_primary, media, coverage


def sem_rgb(extra):
    img = np.full((RES, RES, 3), 35, np.uint8)
    img[extra[..., 2] > 0] = (110, 80, 50)
    img[extra[..., 1] > 0] = (70, 150, 80)
    img[extra[..., 0] > 0] = (90, 90, 90)
    img[extra[..., 6] > 0] = (120, 70, 160)
    img[extra[..., 3] > 0] = (0, 210, 220)
    img[extra[..., 4] > 0] = (255, 255, 255)
    img[extra[..., 5] > 0] = (255, 210, 0)
    return img


def wp_rgb(extra):
    img = np.full((RES, RES, 3), 25, np.uint8)
    img[extra[..., 0] > 0] = (70, 70, 70)
    img[extra[..., 8] > 0] = (40, 90, 255)
    img[extra[..., 7] > 0] = (255, 50, 50)
    # 방향 화살표: 48셀 간격, 도로 영역만
    for r in range(24, RES, 48):
        for c in range(24, RES, 48):
            dx, dy = extra[r, c, 11], extra[r, c, 12]
            if abs(dx) + abs(dy) < 0.1:
                continue
            end = (int(c + dx * 18), int(r + dy * 18))
            cv2.arrowedLine(img, (c, r), end, (255, 255, 0), 2,
                            cv2.LINE_AA, tipLength=0.35)
    return img


def label_img(img, text):
    out = Image.fromarray(img).copy()
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, min(out.width, 8 + 7 * len(text)), 22],
                fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(out)


def make_media(finals_primary, best_arm):
    os.makedirs(CFG["out"], exist_ok=True)
    rows = []
    for pid in S.REP:
        run, idx = pid.rsplit("_frame_", 1)
        idx = int(idx)
        gt = S.load_gt(run, idx)
        prep = dict(np.load(os.path.join(CFG["stage2_out"], "prep",
                                         pid + ".npz")))
        base = T2.apply_ego_fast(prep["base"].copy())
        cells = []
        for im, tag in ((gt, "GT"), (base, "base_harmonic"),
                        (finals_primary[best_arm][pid],
                         best_arm + " fixed_rainfb")):
            im = np.asarray(Image.fromarray(im).resize(
                (512, 288), Image.LANCZOS))
            cells.append(S.label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    contact = os.path.join(CFG["out"], f"contact_{best_arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    # 입력 채널 정렬 확인 그림
    rows = []
    for pid in S.REP[:3]:
        run, idx = pid.rsplit("_frame_", 1)
        idx = int(idx)
        prep = dict(np.load(os.path.join(CFG["stage2_out"], "prep",
                                         pid + ".npz")))
        extra = np.load(channel_path(CFG["out"], pid))["extra"] \
            .astype(np.float32)
        harm = T2.fast_atlas_harmonic(prep["col_a"], prep["obs_a"])
        cells = []
        for im, tag in ((np.clip(harm, 0, 255).astype(np.uint8),
                         "observed atlas harmonic"),
                        (sem_rgb(extra), "semantic map"),
                        (wp_rgb(extra), "waypoint center/boundary/dir")):
            im = np.asarray(Image.fromarray(im).resize(
                (384, 384), Image.LANCZOS))
            cells.append(label_img(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    atlas_contact = os.path.join(CFG["out"], "contact_input_channels.jpg")
    Image.fromarray(np.vstack(rows)).save(atlas_contact, quality=88)
    # GT|결과 영상 50프레임
    fdir = os.path.join(CFG["out"], "frames_best")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = S.load_gt(run, idx)
        im = finals_primary[best_arm][pid]
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(gt).resize((512, 288))),
                    "GT"),
            S.label(np.asarray(Image.fromarray(im).resize((512, 288))),
                    best_arm)])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(CFG["out"], f"gt_vs_{best_arm}.mp4")
    subprocess.run([CFG["ffmpeg"], "-y", "-framerate", "10", "-i",
                    os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=False, capture_output=True)
    return {"contact": contact, "atlas_contact": atlas_contact,
            "video": video}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--median-out", required=True)
    ap.add_argument("--stage2-out", required=True)
    ap.add_argument("--geom-dir", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out),
           "median_out": os.path.abspath(args.median_out),
           "stage2_out": os.path.abspath(args.stage2_out),
           "ffmpeg": args.ffmpeg, "g_img": ""}
    U._init(cfg)
    CFG.update(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    jobs = U.select_frames()
    eval_jobs = [("eval", r, i) for r, i in S.EVAL15 + S.DISP]
    print("train/holdout jobs", len(jobs), "eval", len(eval_jobs),
          flush=True)
    sec_train = prep_channels(jobs, args.data, args.geom_dir,
                              cfg["out"], args.workers)
    sec_eval = prep_channels(eval_jobs, args.eval_data, args.geom_dir,
                             cfg["out"], args.workers)
    print("channel sec/frame train", sec_train, "eval", sec_eval,
          flush=True)
    if args.prep_only:
        # 정렬 확인 그림만 먼저 만든다.
        cfg["data"] = os.path.abspath(args.eval_data)
        U._init(cfg)
        CFG.update(cfg)
        S._pose_cache.clear()
        dummy = {arm: {} for arm in ARMS}
        # make_media의 입력 그림 부분만 재사용하기 어려워 별도 저장
        rows = []
        for pid in S.REP[:3]:
            prep = dict(np.load(os.path.join(
                cfg["stage2_out"], "prep", pid + ".npz")))
            extra = np.load(channel_path(cfg["out"], pid))["extra"] \
                .astype(np.float32)
            harm = T2.fast_atlas_harmonic(prep["col_a"], prep["obs_a"])
            cells = []
            for im, tag in (
                    (np.clip(harm, 0, 255).astype(np.uint8),
                     "observed atlas harmonic"),
                    (sem_rgb(extra), "semantic map"),
                    (wp_rgb(extra), "waypoint center/boundary/dir")):
                im = np.asarray(Image.fromarray(im).resize(
                    (384, 384), Image.LANCZOS))
                cells.append(label_img(im, f"{pid} {tag}"))
            rows.append(np.hstack(cells))
        path = os.path.join(cfg["out"], "contact_input_channels.jpg")
        Image.fromarray(np.vstack(rows)).save(path, quality=88)
        print("PREP_ONLY_DONE", path, flush=True)
        return
    import torch
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "used",
          (total - free) // 2**20, flush=True)
    if free < 29_366 * 1024 * 1024:
        raise RuntimeError("VRAM start rule: free <30%")
    models = {}
    results = {}
    if args.eval_only:
        for arm in ARMS:
            ckpt = torch.load(os.path.join(cfg["out"], arm + ".pt"),
                              map_location="cuda")
            model = build_model(torch, ckpt["cin"]).cuda()
            model.load_state_dict(ckpt["model"])
            model.eval()
            models[arm] = model
            results[arm] = {"hist": ckpt["hist"],
                            "final": ckpt["hist"][-1]}
            print("loaded", arm, ckpt["cin"], flush=True)
    else:
        cache = load_train_cache(jobs)
        print("cache", len(cache), flush=True)
        for arm in ARMS:
            model, hist = train_arm(torch, arm, jobs, cache,
                                    steps=args.steps)
            models[arm] = model
            results[arm] = {"hist": hist, "final": hist[-1]}
        del cache
    cfg["data"] = os.path.abspath(args.eval_data)
    U._init(cfg)
    CFG.update(cfg)
    S._pose_cache.clear()
    rows, agg, finals, media, coverage = evaluate_all(models, torch)
    primary = {arm: agg["eval15"]["arms"]
               [arm + "_unet_fixed_rainfb"] for arm in ARMS}
    best_arm = max(("sem", "wp", "both"),
                   key=lambda a: primary[a]["ssim_gt"])
    media_files = make_media(finals, best_arm)
    summary = {
        "experiment": "T semantic+waypoint diagnostic input",
        "condition": "median target, UNet base32, 1500 steps/arm, "
                     "same train/holdout/eval split as position diag; "
                     "semantic/waypoint from CARLA map geometry aligned "
                     "by ego pose, diagnostic only, no dynamic labels",
        "steps": args.steps,
        "channel_names": {"semantic": SEM_NAMES, "waypoint": WP_NAMES},
        "channel_sec_per_frame": {"train": sec_train, "eval": sec_eval},
        "results": results,
        "primary_variant": "unet_fixed_rainfb",
        "primary_eval15": primary,
        "best_diag_arm": best_arm,
        "agg": agg,
        "media": media,
        "media_files": media_files,
        "coverage_eval": coverage,
        "rows": rows,
    }
    path = os.path.join(cfg["out"], "summary_sem_wp_diag.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for arm in ARMS:
        print(arm, results[arm]["final"], "eval15",
              primary[arm], "disp50",
              agg["disp50"]["arms"][arm + "_unet_fixed_rainfb"],
              media[arm], flush=True)
    print("BEST_DIAG", best_arm, media_files, flush=True)
    print("DONE", path, flush=True)


if __name__ == "__main__":
    main()
