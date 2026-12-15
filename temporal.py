#!/usr/bin/env python3
"""시간 누적(temporal accumulation) BEV — 리얼리티뷰 2단계.

순서 (2026-12-15 Lee 결정): 카메라 위치(surface rig, 완료)
→ 시간 누적(완료) → 동적 물체 잔상 제거(이번) → 생성 모델(최종 목표).

동적 잔상 제거 (2026-12-15): 시맨틱 세그멘테이션(sensor.camera.
semantic_segmentation_fisheye, RGB 어안과 같은 자세)으로 차량/보행자
픽셀을 마스크해 (1) BEV 합성에서 그 카메라 기여를 제외하고
(bev.make_bev dynamic_masks), (2) 남은 동적 셀(dynamic_only)은 현재
관측으로 세지 않아 누적에 들어가지 않으며 과거 지면 관측으로 채워진다.
마스킹을 끈 누적기도 병행해 잔상(오염 셀) 전/후를 정량 비교한다.
오염 추적: 동적 샘플에서 온 색이 누적기에 남아 있는 셀(contaminated).
현재 깨끗한 관측으로 덮이면 해제되고, 차 밑 등으로 들어가면 잔상이 된다.

원리: ego가 움직이면 이전 프레임에서 보였던 지면이 현재 프레임의
차체 아래/가림 영역으로 들어온다. 이전 BEV를 ego 이동량(위치+방향)으로
현재 ego 좌표계에 변환(warp)해 누적하면, 현재 프레임만으로는 못 보는
지면(차 밑, 가림 띠)을 과거 관측으로 채울 수 있다.

구현:
- 자세(pose)는 meta.json의 카메라 월드 위치에서 유도한다.
  전방 벡터 = front-rear 카메라 위치 차, 오른쪽 벡터 = right-left 차.
  CARLA yaw 부호 관례에 의존하지 않기 위해서다.
- seen 마스크: bev.project 기하 커버리지에서 차체 2-box 가림
  (광선-박스 교차, results/2026-12-15_body_occlusion 모델)을 뺀 것.
  footprint(차체 자체)는 현재 프레임 관측으로 세지 않는다.
- 누적기는 이전 누적 BEV를 현재 좌표계로 warp하고 감쇠(decay)시킨 뒤,
  현재 관측이 있는 셀은 현재 값으로, 없는 셀은 과거 값으로 채운다.
  셀마다 관측 나이(age, 프레임 수)를 추적한다.
- 정합 오차: 현재 관측과 warp된 과거 누적이 겹치는 셀의 평균 색 차이.
  자세/투영이 맞을수록 작다. 동적 물체(다른 차량)는 잔상으로 남는 것이
  시간 누적의 한계이며, 감쇠와 현재 관측 우선으로 완화한다.

사용법:
    # collect.py 수집 폴더(프레임별 front.png... + meta.json)에 적용
    python temporal.py --data-dir data/run1 --out results/temporal \
        --stride 2 --decay 0.9
"""

import argparse
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

import bev

# 차체 2-box 근사 (body_occlusion 정량화와 동일): (x_min,x_max,y_min,y_max,z_min,z_max)
BODY_BOXES = [
    (-2.36, 2.36, -0.925, 0.925, 0.0, 0.95),    # 하부
    (-1.25, 0.95, -0.85, 0.85, 0.95, 1.44),     # 캐빈
]

# CARLA 1.0 시맨틱 태그 (carla.CityObjectLabel, 2026-12-15 서버 실측).
# 주의: 0.9.x CityScapes 계열 번호(Vehicle=10, Pedestrian=4)와 다르다.
# semantic PNG는 태그가 R 채널에 들어간다 (probe로 확인).
SEMANTIC_TAGS = {
    0: "NONE", 1: "Roads", 2: "Sidewalks", 3: "Buildings", 4: "Walls",
    5: "Fences", 6: "Poles", 7: "TrafficLight", 8: "TrafficSigns",
    9: "Vegetation", 10: "Terrain", 11: "Sky", 12: "Pedestrians",
    13: "Rider", 14: "Car", 15: "Truck", 16: "Bus", 17: "Train",
    18: "Motorcycle", 19: "Bicycle", 20: "Static", 21: "Dynamic",
    22: "Other", 23: "Water", 24: "RoadLines", 25: "Ground",
    26: "Bridge", 27: "RailTrack", 28: "GuardRail", 29: "Rock",
}
# 시간 누적에서 제외할 동적 클래스: 보행자/라이더/차량류/기타 동적.
# ego 차체도 Car(14)로 태깅돼 함께 마스크된다 (차체 번짐 제거 효과).
DYNAMIC_TAGS = (12, 13, 14, 15, 16, 17, 18, 19, 21)


def dynamic_mask_from_semantic(sem_img, tags=DYNAMIC_TAGS, dilate_px=2):
    """시맨틱 이미지(R 채널=태그, HxWx3 또는 HxW) -> 동적 픽셀 bool 마스크."""
    tag = sem_img[:, :, 0] if sem_img.ndim == 3 else sem_img
    mask = np.isin(tag, list(tags))
    return bev.dilate_mask(mask, dilate_px)


def pose_from_meta(meta):
    """meta -> (ego 위치 xy, basis 2x2). basis 열 = 전방/오른쪽 월드 단위벡터."""
    cams = meta["cameras"]
    def loc(name):
        c = cams[name]["location"]
        return np.array([c["x"], c["y"]], dtype=float)
    fwd = loc("front") - loc("rear")
    right = loc("right") - loc("left")
    fwd /= np.linalg.norm(fwd)
    right /= np.linalg.norm(right)
    # 직교화 (수치 오차 제거): right에서 fwd 성분 제거 후 정규화
    right = right - (right @ fwd) * fwd
    right /= np.linalg.norm(right)
    ego = meta["ego_location"]
    return np.array([ego["x"], ego["y"]], dtype=float), np.stack([fwd, right], axis=1)


def pose_from_yaw(x, y, yaw_deg):
    """합성 테스트용: CARLA 관례(y 오른쪽, yaw는 +x에서 +y 쪽으로) 자세."""
    a = math.radians(yaw_deg)
    fwd = np.array([math.cos(a), math.sin(a)])
    right = np.array([-math.sin(a), math.cos(a)])
    return np.array([x, y], dtype=float), np.stack([fwd, right], axis=1)


def grid(extent=15.0, res=0.05):
    n = int(round(2 * extent / res))
    cols = (np.arange(n) + 0.5) * res - extent
    rows = extent - (np.arange(n) + 0.5) * res
    yy, xx = np.meshgrid(cols, rows)
    footprint = (
        (xx >= bev.FOOTPRINT["x_min"]) & (xx <= bev.FOOTPRINT["x_max"])
        & (yy >= bev.FOOTPRINT["y_min"]) & (yy <= bev.FOOTPRINT["y_max"])
    )
    return xx, yy, footprint


def _segment_hits_box(origin, points, box):
    """origin에서 points(지면, z=0)까지 선분이 box 내부를 지나는지 (slab)."""
    lo = np.array([box[0], box[2], box[4]], dtype=float)
    hi = np.array([box[1], box[3], box[5]], dtype=float)
    d = points - origin
    t_min = np.zeros(len(points))
    t_max = np.ones(len(points))
    for axis in range(3):
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(np.abs(d[:, axis]) > 1e-12, 1.0 / np.where(
                np.abs(d[:, axis]) > 1e-12, d[:, axis], 1.0), np.inf)
        t1 = (lo[axis] - origin[axis]) * inv
        t2 = (hi[axis] - origin[axis]) * inv
        t_near = np.minimum(t1, t2)
        t_far = np.maximum(t1, t2)
        parallel_outside = (np.abs(d[:, axis]) <= 1e-12) & (
            (origin[axis] < lo[axis]) | (origin[axis] > hi[axis]))
        t_near = np.where(parallel_outside, np.inf, t_near)
        t_far = np.where(parallel_outside, -np.inf, t_far)
        t_min = np.maximum(t_min, t_near)
        t_max = np.minimum(t_max, t_far)
    # 선분 내부(끝점 제외)에서 박스를 지날 때만 가림. 카메라가 박스
    # 표면 밖에 있는 surface rig에서는 접촉만으로 가림이 되지 않는다.
    return (t_min < t_max) & (t_max > 1e-6) & (t_min < 1.0 - 1e-6)


def seen_mask(cams, extent=15.0, res=0.05):
    """현재 프레임에서 실제로 보이는 지면 셀. 반환: seen, footprint, xx, yy."""
    xx, yy, footprint = grid(extent, res)
    n = xx.shape[0]
    points = np.stack([xx.ravel(), yy.ravel(), np.zeros(n * n)], axis=1)
    seen = np.zeros(n * n, dtype=bool)
    for name in bev.CAMERA_NAMES:
        cam = cams[name]
        _uv, _depth, valid = bev.project(points, cam)
        if not valid.any():
            continue
        occluded = np.zeros(n * n, dtype=bool)
        for box in BODY_BOXES:
            occluded |= _segment_hits_box(cam["pos"], points, box)
        seen |= valid & ~occluded
    seen = seen.reshape(n, n) & ~footprint
    return seen, footprint, xx, yy


def warp_to_current(img, prev_pos, prev_basis, cur_pos, cur_basis,
                    extent=15.0, res=0.05):
    """이전 ego 좌표계 BEV 이미지를 현재 ego 좌표계로 변환 (bilinear).

    img: (n,n) 또는 (n,n,c). 반환: warp된 이미지, 유효 마스크 (n,n).
    """
    xx, yy, _fp = grid(extent, res)
    ego_xy = np.stack([xx.ravel(), yy.ravel()], axis=1)          # 현재 ego
    world = cur_pos + ego_xy @ cur_basis.T
    prev_xy = (world - prev_pos) @ prev_basis                    # 이전 ego
    col = (prev_xy[:, 1] + extent) / res - 0.5
    row = (extent - prev_xy[:, 0]) / res - 0.5
    n = xx.shape[0]
    eps = 1e-6
    valid = (col >= -eps) & (col <= n - 1 + eps) & (row >= -eps) & (row <= n - 1 + eps)
    uv = np.stack([col, row], axis=1)
    if img.ndim == 2:
        sampled = bev.sample_bilinear(
            np.repeat(img[:, :, None], 3, axis=2).astype(np.uint8), uv)[:, 0]
        return sampled.reshape(n, n), valid.reshape(n, n)
    sampled = bev.sample_bilinear(img.astype(np.uint8), uv)
    return sampled.reshape(n, n, 3), valid.reshape(n, n)


class TemporalAccumulator:
    """이전 BEV를 warp해 누적하고 현재 관측으로 갱신한다."""

    def __init__(self, extent=15.0, res=0.05, decay=0.9, mask_dynamic=True):
        self.extent, self.res, self.decay = extent, res, decay
        self.mask_dynamic = mask_dynamic
        self.acc = None        # float RGB (n,n,3)
        self.observed = None   # 누적 관측 여부 (n,n) bool
        self.age = None        # 마지막 관측 이후 프레임 수 (n,n) int, -1=미관측
        self.contaminated = None  # 동적 샘플에서 온 색이 남은 셀 (잔상)
        self.pos = self.basis = None
        self.frames = 0

    def update(self, bev_img, seen, pos, basis, dynamic=None):
        """한 프레임 반영. 반환: 지표 dict (채움/정합 오차/잔상 등).

        dynamic: 동적 셀(dynamic_only) bool 마스크. mask_dynamic=True면
        그 셀을 현재 관측에서 제외해 누적에 넣지 않고 과거로 채운다.
        False면 기존처럼 넣되 오염(contaminated)으로 추적만 한다(전/후 비교용).
        """
        metrics = {"frame": self.frames}
        if dynamic is None:
            dynamic = np.zeros_like(seen)
        eff_seen = seen & ~dynamic if self.mask_dynamic else seen
        metrics["dynamic_cells"] = int(dynamic.sum())
        metrics["dynamic_area_m2"] = round(float(dynamic.sum()) * self.res ** 2, 2)
        if self.acc is None:
            self.acc = bev_img.astype(float).copy()
            self.observed = eff_seen.copy()
            self.age = np.where(eff_seen, 0, -1)
            self.contaminated = dynamic & seen & (not self.mask_dynamic)
            metrics.update(filled_cells=0, overlap_mae=None,
                           dynamic_filled_cells=0,
                           contaminated_cells=int(self.contaminated.sum()),
                           ghost_cells=0)
        else:
            warped, valid = warp_to_current(
                np.clip(self.acc, 0, 255), self.pos, self.basis, pos, basis,
                self.extent, self.res)
            warped_obs, _ = warp_to_current(
                (self.observed * 255).astype(np.uint8), self.pos, self.basis,
                pos, basis, self.extent, self.res)
            warped_age, _ = warp_to_current(
                np.clip(self.age + 1, 0, 250).astype(np.uint8), self.pos,
                self.basis, pos, basis, self.extent, self.res)
            warped_cont, _ = warp_to_current(
                (self.contaminated * 255).astype(np.uint8), self.pos, self.basis,
                pos, basis, self.extent, self.res)
            past_contaminated = valid & (warped_cont > 127)
            past = valid & (warped_obs > 127)
            # 정합 오차: 현재 관측 ∩ 과거 누적 셀의 평균 색 차이
            overlap = eff_seen & past & ~past_contaminated
            metrics["overlap_mae"] = (
                round(float(np.abs(bev_img[overlap].astype(float)
                                   - warped[overlap]).mean()), 2)
                if overlap.sum() > 100 else None)
            metrics["overlap_cells"] = int(overlap.sum())
            # 채움: 현재 못 보지만 과거에 본 셀
            filled = ~eff_seen & past
            metrics["filled_cells"] = int(filled.sum())
            metrics["filled_age_mean"] = (
                round(float(warped_age[filled].mean()), 2)
                if filled.any() else None)
            # 동적 셀 중 과거 지면으로 채워진 비율 (마스킹 효과)
            metrics["dynamic_filled_cells"] = int((dynamic & past).sum())
            metrics["dynamic_filled_pct"] = (
                round(100 * float((dynamic & past).sum()) / dynamic.sum(), 1)
                if dynamic.any() else None)
            # 병합: 현재 관측 우선, 나머지는 감쇠된 과거
            new_acc = warped * self.decay + bev_img.astype(float) * (1 - self.decay)
            new_acc[eff_seen] = bev_img[eff_seen].astype(float)
            new_acc[~past & ~eff_seen] = bev_img[~past & ~eff_seen].astype(float)
            self.acc = new_acc
            self.observed = eff_seen | past
            self.age = np.where(eff_seen, 0,
                                np.where(past, np.round(warped_age).astype(int), -1))
            # 오염 추적: 과거 오염은 깨끗한 현재 관측으로 덮일 때만 해제.
            # 마스킹 모드에서는 동적 셀이 애초에 들어가지 않아 오염이 0이다.
            if self.mask_dynamic:
                self.contaminated = np.zeros_like(seen)
            else:
                self.contaminated = (past_contaminated & ~eff_seen) | (dynamic & seen)
                # 동적 셀이 아닌 깨끗한 현재 관측은 오염 해제 (위 ~eff_seen에 포함,
                # 단 dynamic&seen은 eff_seen=seen이라 다시 오염으로 표시됨)
            metrics["contaminated_cells"] = int(self.contaminated.sum())
            metrics["contaminated_area_m2"] = round(
                float(self.contaminated.sum()) * self.res ** 2, 2)
            # 잔상: 동적 물체가 이미 떠난 셀(현재 동적 아님)에 남은 오염
            ghost = self.contaminated & ~dynamic
            metrics["ghost_cells"] = int(ghost.sum())
            metrics["ghost_area_m2"] = round(float(ghost.sum()) * self.res ** 2, 2)
        self.pos, self.basis = pos, basis
        self.frames += 1
        return metrics

    def image(self, footprint, body_render=True, highlight_contaminated=False):
        img = np.clip(self.acc, 0, 255).astype(np.uint8).copy()
        img[~self.observed] = (30, 30, 30)
        if highlight_contaminated and self.contaminated is not None:
            img[self.contaminated] = (255, 40, 40)
        if body_render:
            img[footprint] = (60, 60, 70)
            img = bev.draw_ego_body(img, self.extent, self.res)
        return img


def zone_metrics(seen, observed, footprint, xx, yy):
    """구역별 현재 관측률 vs 누적 관측률 (%)."""
    radius = np.hypot(xx, yy)
    dist_body = np.maximum.reduce([
        bev.FOOTPRINT["x_min"] - xx, xx - bev.FOOTPRINT["x_max"],
        bev.FOOTPRINT["y_min"] - yy, yy - bev.FOOTPRINT["y_max"],
        np.zeros_like(xx)])
    zones = {
        "footprint_under_body": footprint,
        "near_ring_0-0.5m": ~footprint & (dist_body <= 0.5),
        "near_ring_0-1m": ~footprint & (dist_body <= 1.0),
        "radius_0-3m": ~footprint & (radius < 3),
        "radius_0-15m": ~footprint & (radius < 15),
    }
    out = {}
    for label, zone in zones.items():
        if zone.sum() == 0:
            continue
        out[label] = {
            "current_seen_pct": round(100 * float(seen[zone].mean()), 1),
            "accumulated_seen_pct": round(100 * float(observed[zone].mean()), 1),
        }
    return out


def load_frame(frame_dir):
    """meta, RGB 이미지 dict, 시맨틱 이미지 dict(없으면 None) 반환."""
    with open(os.path.join(frame_dir, "meta.json")) as f:
        meta = json.load(f)
    images, semantic = {}, {}
    for name in bev.CAMERA_NAMES:
        for ext in ("png", "jpg", "jpeg"):
            path = os.path.join(frame_dir, f"{name}.{ext}")
            if os.path.exists(path):
                images[name] = np.asarray(Image.open(path).convert("RGB"))
                break
        else:
            raise FileNotFoundError(f"{frame_dir}/{name}.png|jpg 없음")
        sem_path = os.path.join(frame_dir, f"{name}_semantic.png")
        if os.path.exists(sem_path):
            semantic[name] = np.asarray(Image.open(sem_path).convert("RGB"))
    return meta, images, (semantic if len(semantic) == len(bev.CAMERA_NAMES) else None)


def run(data_dir, out_dir, rig_path, rig_section="cameras_surface",
        stride=2, decay=0.9, extent=15.0, res=0.05, max_frames=None,
        dilate_px=2):
    os.makedirs(out_dir, exist_ok=True)
    cams = bev.load_rig(rig_path, rig_section)
    seen, footprint, xx, yy = seen_mask(cams, extent, res)
    frame_dirs = sorted(
        os.path.join(data_dir, d) for d in os.listdir(data_dir)
        if d.startswith("frame_") and os.path.isdir(os.path.join(data_dir, d)))
    frame_dirs = frame_dirs[::stride]
    if max_frames:
        frame_dirs = frame_dirs[:max_frames]
    if len(frame_dirs) < 2:
        raise SystemExit(f"프레임 부족: {data_dir} ({len(frame_dirs)}개)")

    acc = TemporalAccumulator(extent, res, decay, mask_dynamic=True)
    acc_before = TemporalAccumulator(extent, res, decay, mask_dynamic=False)
    series, series_before = [], []
    semantic_frames = 0
    tag_counts = {}
    first_pos = None
    path_len = 0.0
    prev_pos = None
    last = {}
    for i, frame_dir in enumerate(frame_dirs):
        meta, images, semantic = load_frame(frame_dir)
        pos, basis = pose_from_meta(meta)
        if first_pos is None:
            first_pos = pos
        if prev_pos is not None:
            path_len += float(np.linalg.norm(pos - prev_pos))
        prev_pos = pos
        dynamic_masks = None
        if semantic is not None:
            semantic_frames += 1
            dynamic_masks = {}
            for name, sem in semantic.items():
                dynamic_masks[name] = dynamic_mask_from_semantic(sem, dilate_px=dilate_px)
                tags, counts = np.unique(sem[:, :, 0], return_counts=True)
                for t, cn in zip(tags.tolist(), counts.tolist()):
                    tag_counts[int(t)] = tag_counts.get(int(t), 0) + int(cn)
        bev_img, _cov, _x, _y, _fp, dyn = bev.make_bev(
            images, cams, extent, res, body_render=False,
            dynamic_masks=dynamic_masks, return_dynamic=True)
        bev_before, _c2, _x2, _y2, _f2 = bev.make_bev(
            images, cams, extent, res, body_render=False)
        # 동적 우세 셀: 전부 동적이거나 동적 가중치가 절반 초과.
        # (어안 4대 겹침 때문에 dynamic_only만으로는 거의 잡히지 않는다)
        dynamic_cells = ((dyn["dynamic_only"]
                          | (dyn["dynamic_weight_frac"] > 0.5)) & ~footprint)
        metrics_before = acc_before.update(bev_before, seen, pos, basis,
                                           dynamic=dynamic_cells)
        series_before.append(metrics_before)
        metrics = acc.update(bev_img, seen, pos, basis, dynamic=dynamic_cells)
        metrics["index"] = meta.get("index", i * stride)
        metrics["ego_xy"] = [round(float(pos[0]), 2), round(float(pos[1]), 2)]
        metrics["zones"] = zone_metrics(seen, acc.observed, footprint, xx, yy)
        series.append(metrics)
        last = {"bev_img": bev_img, "bev_before": bev_before, "meta": meta,
                "dynamic_cells": dynamic_cells, "dynamic_any": dyn["dynamic_any"]}
        if i == 0:
            bev.annotate(bev.draw_ego_body(bev_img, extent, res),
                         extent, res).save(
                os.path.join(out_dir, "bev_first_current.png"))

    # 마지막 프레임: 현재만 vs 시간 누적 비교 이미지
    cur = bev.draw_ego_body(last["bev_img"], extent, res)
    tmp = acc.image(footprint)
    # 채움 지도: 현재 관측=초록, 과거로 채움=주황, 미관측=빨강, 차체=회색
    fill_map = np.full((*seen.shape, 3), (200, 40, 40), dtype=np.uint8)
    fill_map[acc.observed & ~seen] = (240, 160, 40)
    fill_map[seen] = (60, 200, 90)
    fill_map[footprint & acc.observed] = (240, 160, 40)
    fill_map[footprint & ~acc.observed] = (120, 40, 40)
    panels = [("current frame only", cur), ("temporal accumulated", tmp),
              ("fill map (green=current, orange=past)", fill_map)]
    n = cur.shape[0]
    sheet = Image.new("RGB", (n * 3, n + 28), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (label, panel) in enumerate(panels):
        sheet.paste(Image.fromarray(panel), (i * n, 28))
        draw.text((i * n + 8, 8), label, fill=(0, 0, 0))
    sheet.save(os.path.join(out_dir, "temporal_compare.jpg"), quality=88)
    bev.annotate(tmp, extent, res).save(
        os.path.join(out_dir, "bev_temporal.png"))
    bev.annotate(cur, extent, res).save(
        os.path.join(out_dir, "bev_last_current.png"))
    # 차체 렌더링 없이: 누적된 차 밑 지면이 실제로 드러나는지 확인용.
    # 왼쪽=현재 프레임(footprint 회색 마스크), 오른쪽=시간 누적 지면.
    ground = acc.image(footprint, body_render=False)
    ground[footprint & ~acc.observed] = (30, 30, 30)
    bev.annotate(ground, extent, res).save(
        os.path.join(out_dir, "bev_temporal_ground.png"))
    crop = int(6.0 / res)  # 중심 ±6m 근거리 크롭
    c = n // 2
    near = Image.new("RGB", (crop * 2, crop + 28), (255, 255, 255))
    ndraw = ImageDraw.Draw(near)
    near.paste(Image.fromarray(last["bev_img"][c - crop // 2:c + crop // 2,
                                               c - crop // 2:c + crop // 2]), (0, 28))
    near.paste(Image.fromarray(ground[c - crop // 2:c + crop // 2,
                                      c - crop // 2:c + crop // 2]), (crop, 28))
    ndraw.text((8, 8), "current only", fill=(0, 0, 0))
    ndraw.text((crop + 8, 8), "temporal ground", fill=(0, 0, 0))
    near = near.resize((near.width * 3, near.height * 3), Image.NEAREST)
    near.save(os.path.join(out_dir, "temporal_near_compare.jpg"), quality=90)

    # 동적 잔상 전/후 비교: 마스킹 전 누적(오염=빨강) vs 마스킹 후 누적,
    # 동적 셀 지도(노랑=현재 동적, 빨강=마스킹 전 오염 잔존)
    before_img = acc_before.image(footprint, highlight_contaminated=True)
    ghost_map = np.full((*seen.shape, 3), (40, 40, 40), dtype=np.uint8)
    ghost_map[acc_before.contaminated] = (255, 40, 40)
    ghost_map[last["dynamic_cells"]] = (255, 210, 40)
    ghost_map[footprint] = (90, 90, 100)
    panels_g = [("current BEV (no mask)", bev.draw_ego_body(last["bev_before"], extent, res)),
                ("accumulated BEFORE (red=contaminated)", before_img),
                ("accumulated AFTER semantic mask", tmp),
                ("dynamic map (yellow=dynamic, red=ghost)", ghost_map)]
    sheet_g = Image.new("RGB", (n * 4, n + 28), (255, 255, 255))
    draw_g = ImageDraw.Draw(sheet_g)
    for i, (label, panel) in enumerate(panels_g):
        sheet_g.paste(Image.fromarray(panel), (i * n, 28))
        draw_g.text((i * n + 8, 8), label, fill=(0, 0, 0))
    sheet_g.save(os.path.join(out_dir, "ghost_compare.jpg"), quality=88)
    # 근거리 크롭 전/후 (중심 +-7.5m, 3배 확대)
    crop_g = int(15.0 / res)
    cg = n // 2
    near_g = Image.new("RGB", (crop_g * 3, crop_g + 28), (255, 255, 255))
    nd_g = ImageDraw.Draw(near_g)
    for i, (label, panel) in enumerate(panels_g[:3]):
        near_g.paste(Image.fromarray(
            panel[cg - crop_g // 2:cg + crop_g // 2, cg - crop_g // 2:cg + crop_g // 2]),
            (i * crop_g, 28))
        nd_g.text((i * crop_g + 8, 8), label, fill=(0, 0, 0))
    near_g.save(os.path.join(out_dir, "ghost_near_compare.jpg"), quality=90)

    def _agg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        return {"mean": round(float(np.mean(vals)), 2),
                "median": round(float(np.median(vals)), 2),
                "max": round(float(np.max(vals)), 2),
                "last": vals[-1]}
    ghost_stats = {
        "semantic_frames": semantic_frames,
        "dilate_px": dilate_px,
        "dynamic_tags": {str(t): SEMANTIC_TAGS.get(t, "?") for t in DYNAMIC_TAGS},
        "semantic_tag_pixel_counts": {
            f"{t}:{SEMANTIC_TAGS.get(t, '?')}": tag_counts[t]
            for t in sorted(tag_counts)},
        "dynamic_area_m2_per_frame": _agg(series, "dynamic_area_m2"),
        "dynamic_filled_pct": _agg(series[1:], "dynamic_filled_pct"),
        "before_contaminated_area_m2": _agg(series_before, "contaminated_area_m2"),
        "before_ghost_area_m2": _agg(series_before, "ghost_area_m2"),
        "after_contaminated_area_m2": _agg(series, "contaminated_area_m2"),
        "after_ghost_area_m2": _agg(series, "ghost_area_m2"),
        "before_last": {k: series_before[-1].get(k) for k in
                        ("dynamic_cells", "contaminated_cells", "ghost_cells")},
        "after_last": {k: series[-1].get(k) for k in
                       ("dynamic_cells", "dynamic_filled_cells",
                        "contaminated_cells", "ghost_cells")},
        "footprint_contaminated_before_cells": int(
            (acc_before.contaminated & footprint).sum()),
        "footprint_contaminated_after_cells": int(
            (acc.contaminated & footprint).sum()),
    }

    maes = [m["overlap_mae"] for m in series if m.get("overlap_mae") is not None]
    report = {
        "date": "2026-12-15",
        "method": ("surface rig 어안 4대 BEV를 ego 자세(카메라 월드 위치 유도)로 "
                   "warp해 누적. seen 마스크는 기하 커버리지에서 차체 2-box "
                   "가림을 제외. 현재 관측 우선, 과거는 decay 감쇠. 동적 잔상: "
                   "시맨틱 세그멘테이션 차량/보행자 픽셀을 BEV 합성에서 제외하고 "
                   "동적 셀은 누적에 넣지 않음. 마스킹 전 누적기를 병행해 비교."),
        "params": {"stride": stride, "decay": decay, "extent_m": extent,
                   "res_m_per_px": res, "rig_section": rig_section},
        "frames_used": len(frame_dirs),
        "path_length_m": round(path_len, 1),
        "displacement_m": round(float(np.linalg.norm(prev_pos - first_pos)), 1),
        "overlap_mae_mean": round(float(np.mean(maes)), 2) if maes else None,
        "overlap_mae_median": round(float(np.median(maes)), 2) if maes else None,
        "first_frame_zones": series[0]["zones"],
        "last_frame_zones": series[-1]["zones"],
        "last_frame": {k: series[-1][k] for k in
                       ("index", "filled_cells", "filled_age_mean", "overlap_mae")
                       if k in series[-1]},
        "ghost": ghost_stats,
        "series": [{k: m[k] for k in ("index", "filled_cells", "overlap_mae",
                                      "dynamic_cells", "dynamic_filled_cells",
                                      "contaminated_cells", "ghost_cells")
                    if k in m} for m in series],
        "series_before": [{k: m[k] for k in ("dynamic_cells",
                                             "contaminated_cells", "ghost_cells")
                           if k in m} for m in series_before],
        "unverified": [
            "실물에서는 시맨틱 분할 모델 추론이 필요 (여기서는 CARLA GT 시맨틱 사용)",
            "실물 카메라 자세 추정 오차(여기서는 CARLA GT 자세 사용)",
            "회전이 큰 구간(교차로 회전)에서의 정합 오차 추이",
            "동적 물체를 BEV에 객체로 다시 그리는 단계 (지금은 지면 레이어에서 제거만)",
        ],
    }
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: report[k] for k in
                      ("frames_used", "path_length_m", "overlap_mae_median",
                       "last_frame_zones", "ghost")}, indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="collect.py 출력 폴더")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rig", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    parser.add_argument("--rig-section", default="cameras_surface")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--decay", type=float, default=0.9)
    parser.add_argument("--extent", type=float, default=15.0)
    parser.add_argument("--res", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--dilate-px", type=int, default=2,
                        help="동적 마스크 팽창 px (시맨틱 해상도 기준)")
    args = parser.parse_args()
    run(args.data_dir, args.out, args.rig, args.rig_section,
        args.stride, args.decay, args.extent, args.res, args.max_frames,
        args.dilate_px)


if __name__ == "__main__":
    main()
