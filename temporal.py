#!/usr/bin/env python3
"""시간 누적(temporal accumulation) BEV — 리얼리티뷰 2단계.

순서 (2026-12-15 Lee 결정): 카메라 위치(surface rig, 완료)
→ 시간 누적(이번) → 생성 모델(최종 목표).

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

    def __init__(self, extent=15.0, res=0.05, decay=0.9):
        self.extent, self.res, self.decay = extent, res, decay
        self.acc = None        # float RGB (n,n,3)
        self.observed = None   # 누적 관측 여부 (n,n) bool
        self.age = None        # 마지막 관측 이후 프레임 수 (n,n) int, -1=미관측
        self.pos = self.basis = None
        self.frames = 0

    def update(self, bev_img, seen, pos, basis):
        """한 프레임 반영. 반환: 지표 dict (채움/정합 오차 등)."""
        metrics = {"frame": self.frames}
        if self.acc is None:
            self.acc = bev_img.astype(float).copy()
            self.observed = seen.copy()
            self.age = np.where(seen, 0, -1)
            metrics.update(filled_cells=0, overlap_mae=None)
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
            past = valid & (warped_obs > 127)
            # 정합 오차: 현재 관측 ∩ 과거 누적 셀의 평균 색 차이
            overlap = seen & past
            metrics["overlap_mae"] = (
                round(float(np.abs(bev_img[overlap].astype(float)
                                   - warped[overlap]).mean()), 2)
                if overlap.sum() > 100 else None)
            metrics["overlap_cells"] = int(overlap.sum())
            # 채움: 현재 못 보지만 과거에 본 셀
            filled = ~seen & past
            metrics["filled_cells"] = int(filled.sum())
            metrics["filled_age_mean"] = (
                round(float(warped_age[filled].mean()), 2)
                if filled.any() else None)
            # 병합: 현재 관측 우선, 나머지는 감쇠된 과거
            new_acc = warped * self.decay + bev_img.astype(float) * (1 - self.decay)
            new_acc[seen] = bev_img[seen].astype(float)
            new_acc[~past & ~seen] = bev_img[~past & ~seen].astype(float)
            self.acc = new_acc
            self.observed = seen | past
            self.age = np.where(seen, 0,
                                np.where(past, np.round(warped_age).astype(int), -1))
        self.pos, self.basis = pos, basis
        self.frames += 1
        return metrics

    def image(self, footprint, body_render=True):
        img = np.clip(self.acc, 0, 255).astype(np.uint8).copy()
        img[~self.observed] = (30, 30, 30)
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
    with open(os.path.join(frame_dir, "meta.json")) as f:
        meta = json.load(f)
    images = {}
    for name in bev.CAMERA_NAMES:
        for ext in ("png", "jpg", "jpeg"):
            path = os.path.join(frame_dir, f"{name}.{ext}")
            if os.path.exists(path):
                images[name] = np.asarray(Image.open(path).convert("RGB"))
                break
        else:
            raise FileNotFoundError(f"{frame_dir}/{name}.png|jpg 없음")
    return meta, images


def run(data_dir, out_dir, rig_path, rig_section="cameras_surface",
        stride=2, decay=0.9, extent=15.0, res=0.05, max_frames=None):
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

    acc = TemporalAccumulator(extent, res, decay)
    series = []
    first_pos = None
    path_len = 0.0
    prev_pos = None
    last = {}
    for i, frame_dir in enumerate(frame_dirs):
        meta, images = load_frame(frame_dir)
        pos, basis = pose_from_meta(meta)
        if first_pos is None:
            first_pos = pos
        if prev_pos is not None:
            path_len += float(np.linalg.norm(pos - prev_pos))
        prev_pos = pos
        bev_img, _cov, _x, _y, _fp = bev.make_bev(
            images, cams, extent, res, body_render=False)
        metrics = acc.update(bev_img, seen, pos, basis)
        metrics["index"] = meta.get("index", i * stride)
        metrics["ego_xy"] = [round(float(pos[0]), 2), round(float(pos[1]), 2)]
        metrics["zones"] = zone_metrics(seen, acc.observed, footprint, xx, yy)
        series.append(metrics)
        last = {"bev_img": bev_img, "meta": meta}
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

    maes = [m["overlap_mae"] for m in series if m.get("overlap_mae") is not None]
    report = {
        "date": "2026-12-15",
        "method": ("surface rig 어안 4대 BEV를 ego 자세(카메라 월드 위치 유도)로 "
                   "warp해 누적. seen 마스크는 기하 커버리지에서 차체 2-box "
                   "가림을 제외. 현재 관측 우선, 과거는 decay 감쇠."),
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
        "series": [{k: m[k] for k in ("index", "filled_cells", "overlap_mae")
                    if k in m} for m in series],
        "unverified": [
            "동적 물체(다른 차량·보행자) 잔상 제거 — 감쇠만 적용, 분할 기반 제거 미구현",
            "실물 카메라 자세 추정 오차(여기서는 CARLA GT 자세 사용)",
            "회전이 큰 구간(교차로 회전)에서의 정합 오차 추이",
        ],
    }
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: report[k] for k in
                      ("frames_used", "path_length_m", "overlap_mae_median",
                       "last_frame_zones")}, indent=2, ensure_ascii=False))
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
    args = parser.parse_args()
    run(args.data_dir, args.out, args.rig, args.rig_section,
        args.stride, args.decay, args.extent, args.res, args.max_frames)


if __name__ == "__main__":
    main()
