#!/usr/bin/env python3
"""10번 π³+Fisheye3R+점구름, native 입출력으로 다시 (2026-12-22 Lee 큐).

기존 π³ 실험(로그 114·120)은 depth_along_ray만 뽑아 DA3식
파이프라인에 넣었다. π³는 별도 깊이 헤드가 없고 로컬 점지도
(local_points)에서 깊이·광선을 유도하며, 전역 점지도(points)·
신뢰도(conf)·카메라 자세(camera_poses)를 내놓는다. 여기서는
그 native 출력을 그대로 쓴다.

- 전역 점지도(pts3d), 로컬 점지도(pts3d_cam), 신뢰도(conf),
  예측 카메라 위치(cam_trans)를 버리지 않는다.
- 입력 묶음 비교: 어안4 동시(surround) / 카메라별 시간연속 4장
  (temporal) / 인접 카메라 쌍(pair). 반대쪽 카메라를 한 묶음으로
  넣는 기존 방식이 모델에 불리할 수 있다는 가설 검증이다.
- 점 만드는 방식 비교:
  depth_ray = 깊이+신뢰도를 알려진 어안 광선에 얹기(실차 캘리브레이션 사용)
  pointmap  = 점 지도를 예측 카메라 위치->실제 리그 위치 유사변환
              (배율+회전+이동, Umeyama)으로 자차 좌표계에 정렬
  local_known = 로컬 점지도를 알려진 리그 방향·위치에 얹기
              (예측 자세를 쓰지 않고 실차 캘리브레이션 사용)
- 배율 안정화: 지면 앵커 배율 원본 / 로그 배율 EMA / 최근 5개 중앙값.
- 렌더·누적·평활 튜닝은 상위 후보에 같은 횟수로 준다.
- 자차 분리 합성 기본. 채택 게이트: 자차분리 베이스 0.5753 대비 +0.01, 엣지 유지
  표시·키프레임 모두 80% 이상, 커버리지 0.85 이상.
  엣지가 무너지면(유지율 50% 미만) 그 방향은 중단으로 표시한다.
- π³ 가중치는 CC BY-NC 4.0 비상업이라 격리 실험 전용, 가중치·토큰은
  서버에만 둔다.
"""
import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, os.path.join(ROOT, "vggt-fisheye3r-exp/fisheye3r"))
sys.path.insert(0, ROOT)

from da3_depth import CAMERAS, RIG, camera_axes, ground_range  # noqa: E402
from geo_ego_separated import (composite_ego_opaque,
                               composite_sequence_opaque, coverage_with_ego)
from geo_flicker import ema_sequence, label_frame  # noqa: E402
import geo_nosem  # noqa: E402
from geo_nosem import EGO_HALF, GROUND_Z_MAX, VOXEL, render, warmup_splat_kernel  # noqa: E402
from geo_night_gap import sequence_metrics  # noqa: E402
from geo_reproject import ego_matrix, load_meta  # noqa: E402
from geo_slerp import display_sequence  # noqa: E402
from geo_splat import edge_f1  # noqa: E402
from geo_video import _load_gt, _load_meta, is_keyframe  # noqa: E402
from geo_pi3_fisheye3r import ground_scale  # noqa: E402

for _n, _sc, _tol in (("scale20_tol15", 2.0, 1.5),
                      ("scale40_tol30", 4.0, 3.0),
                      ("scale60_tol50", 6.0, 5.0)):
    geo_nosem._SPLAT_MODE_PARAMS[_n] = (
        geo_nosem.DEFAULT_SPLAT_CAP, geo_nosem.DEFAULT_SPLAT_PREAGG,
        geo_nosem.DEFAULT_SPLAT_KERNEL, _sc, _tol)
    if _n not in geo_nosem.SPLAT_MODE_CHOICES:
        geo_nosem.SPLAT_MODE_CHOICES += (_n,)

W, H = 392, 224
RUN = "geo-night-ped-data/town10_day"
INDICES = list(range(20, 119, 2))          # 표시 50프레임
KEYS = [INDICES[n] for n in range(len(INDICES))
        if is_keyframe(n, len(INDICES))]   # 키프레임 26장
ACCUM = {"cur": (0,), "a04": (0, -4, -8),
         "a08": (0, -4, -8, -12, -16)}
NEEDED = sorted({k + o for k in KEYS for offs in ACCUM.values()
                 for o in offs if k + o >= 0})
BASE = {"ssim": 0.5753, "edge_disp": 0.1064, "edge_key": 0.1782,
        "coverage": 0.9025}
COV_FLOOR = 0.85
PAIRS = [("front", "left"), ("left", "rear"),
         ("rear", "right"), ("right", "front")]
DIRS = {c: ground_range(c, W, H)[2].astype(np.float32) for c in CAMERAS}
GROUND_T = {c: ground_range(c, W, H)[0] for c in CAMERAS}
RIG_POS = np.array([RIG[c]["pos"] for c in CAMERAS], dtype=np.float64)


def frame_dir(idx):
    return os.path.join(ROOT, RUN, f"frame_{idx:06d}")


def load_rgb(idx, cam):
    im = Image.open(os.path.join(frame_dir(idx), f"{cam}.png")).convert("RGB")
    return np.asarray(im.resize((W, H), Image.BILINEAR))


RGB = {(i, c): load_rgb(i, c) for i in range(119) for c in CAMERAS}
META = {i: load_meta(frame_dir(i)) for i in range(119)}


class Pi3Native:
    """π³+Fisheye3R native 출력. 토큰 교체 가능."""

    def __init__(self):
        import torch
        self.torch = torch
        from inference import load_model
        t0 = time.perf_counter()
        self.model, self.cfg = load_model(
            "pi3", os.path.join(ROOT, "vggt-fisheye3r-exp/model/pi3"),
            torch.device("cuda"))
        try:
            self.model.dtype = torch.float32
        except AttributeError:
            pass
        self.load_s = round(time.perf_counter() - t0, 1)
        self.token = "orig"
        self.infer_ms = []
        self.peak_mib = 0

    def set_token(self, token):
        if token == self.token:
            return
        torch = self.torch
        path = (os.path.join(ROOT, "vggt-fisheye3r-exp/model/pi3",
                             "calibration_tokens_pi3.pth")
                if token == "orig" else
                os.path.join(ROOT, "pi3-token-ft1000",
                             "calibration_tokens_pi3_ft.pth"))
        ckpt = torch.load(path, map_location="cuda", weights_only=True)
        self.model.calib_tokens.load_state_dict(
            {k.removeprefix("calib_tokens."): v
             for k, v in ckpt.items()}, strict=True)
        self.token = token
        print("token ->", token, flush=True)

    def infer(self, views):
        """views: [(frame_idx, cam), ...] -> 뷰별 native 출력 dict 목록."""
        torch = self.torch
        vlist = []
        for idx, cam in views:
            arr = RGB[(idx, cam)].astype(np.float32) / 255.0
            vlist.append({
                "img": torch.from_numpy(
                    np.ascontiguousarray(arr.transpose(2, 0, 1)))[None].cuda(),
                "data_norm_type": [self.cfg.model.data_norm_type],
                "camera_model": ["OPENCV_FISHEYE"],
            })
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            preds = self.model(vlist, memory_efficient_inference=True)
        torch.cuda.synchronize()
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        self.peak_mib = max(
            self.peak_mib,
            torch.cuda.max_memory_allocated() // 1048576)
        out = []
        for p in preds:
            conf = p["conf"][0].float().cpu().numpy()
            if conf.ndim == 3:
                conf = conf[:, :, 0]
            out.append({
                "along": p["depth_along_ray"][0, :, :, 0].float()
                         .cpu().numpy(),
                "conf": conf,
                "pts": p["pts3d"][0].float().cpu().numpy(),
                "pts_cam": p["pts3d_cam"][0].float().cpu().numpy(),
                "ray_dirs": p["ray_directions"][0].float().cpu().numpy(),
                "cam_trans": p["cam_trans"][0].float().cpu().numpy()
                             .astype(np.float64),
            })
        return out


def umeyama(src, dst):
    """src -> dst 유사변환 (배율 s, 회전 R, 이동 t), 잔차 RMS."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.sign(np.linalg.det(u @ vt)) or 1.0
    rot = u @ np.diag([1, 1, sign]) @ vt
    var = (xs ** 2).sum() / len(src)
    scale = (d[0] + d[1] + sign * d[2]) / max(var, 1e-12)
    trans = md - scale * (rot @ ms)
    resid = np.linalg.norm(scale * (src @ rot.T) + trans - dst, axis=1)
    return scale, rot, trans, float(np.sqrt((resid ** 2).mean()))


def smooth_scales(raw, mode):
    """프레임 순서 배율 목록 -> 안정화 배율. 인과적(과거만 사용)."""
    logs = np.log(np.maximum(np.asarray(raw, dtype=np.float64), 1e-6))
    if mode == "raw":
        return np.exp(logs)
    out = []
    if mode == "ema":
        cur = logs[0]
        for v in logs:
            cur = 0.5 * v + 0.5 * cur
            out.append(cur)
    elif mode == "median5":
        for i in range(len(logs)):
            out.append(np.median(logs[max(0, i - 4):i + 1]))
    else:
        raise ValueError(mode)
    return np.exp(np.array(out))


class Cache:
    """그룹핑·토큰별 프레임 출력 캐시."""

    def __init__(self, net):
        self.net = net
        self.data = {}      # (grouping, token, idx) -> dict
        self.infer_count = {}

    def get(self, grouping, token, idx):
        key = (grouping, token, idx)
        if key in self.data:
            return self.data[key]
        self.net.set_token(token)
        t0 = time.perf_counter()
        if grouping == "surround":
            views = [(idx, c) for c in CAMERAS]
            res = self.net.infer(views)
            entry = {"cams": {c: res[i] for i, c in enumerate(CAMERAS)}}
            scale, anchor = ground_scale(
                [res[i]["along"] for i in range(4)],
                [GROUND_T[c] for c in CAMERAS])
            entry["ground_scale"] = scale
            entry["anchor_frac"] = anchor
            centers = np.array([r["cam_trans"] for r in res])
            s, rot, trans, resid = umeyama(centers, RIG_POS)
            entry["align"] = (s, rot, trans)
            entry["align_resid_m"] = resid
        elif grouping == "temporal":
            entry = {"cams": {}, "ground_scale": {}, "align": {},
                     "align_resid_m": {}}
            for cam in CAMERAS:
                times = [idx, idx - 4, idx - 8, idx - 12]
                views = [(max(t, 0), cam) for t in times]
                res = self.net.infer(views)
                entry["cams"][cam] = res[0]
                scale, _ = ground_scale([res[0]["along"]],
                                        [GROUND_T[cam]])
                entry["ground_scale"][cam] = scale
                # 예측 카메라 중심 -> 현재 자차 좌표계의 실제 카메라 위치
                r_cur, t_cur = ego_matrix(META[idx])
                targets = []
                for t in times:
                    tt = max(t, 0)
                    r_off, t_off = ego_matrix(META[tt])
                    world = r_off @ np.array(RIG[cam]["pos"]) + t_off
                    targets.append((world - t_cur) @ r_cur)
                centers = np.array([r["cam_trans"] for r in res])
                s, rot, trans, resid = umeyama(centers, np.array(targets))
                entry["align"][cam] = (s, rot, trans)
                entry["align_resid_m"][cam] = resid
        elif grouping == "pair":
            per_cam = {c: [] for c in CAMERAS}
            for a, b in PAIRS:
                res = self.net.infer([(idx, a), (idx, b)])
                scale, _ = ground_scale(
                    [res[0]["along"], res[1]["along"]],
                    [GROUND_T[a], GROUND_T[b]])
                for cam, r in zip((a, b), res):
                    per_cam[cam].append((r["along"] * scale,
                                         r["conf"]))
            entry = {"cams": {}, "ground_scale": 1.0}
            for cam in CAMERAS:
                along = np.mean([p[0] for p in per_cam[cam]], axis=0)
                conf = np.mean([p[1] for p in per_cam[cam]], axis=0)
                entry["cams"][cam] = {"along": along.astype(np.float32),
                                      "conf": conf}
        else:
            raise ValueError(grouping)
        entry["infer_ms"] = (time.perf_counter() - t0) * 1000
        self.data[key] = entry
        k = (grouping, token)
        self.infer_count[k] = self.infer_count.get(k, 0) + 1
        return entry

    def prefetch(self, grouping, token):
        for idx in NEEDED:
            self.get(grouping, token, idx)
        print("prefetch", grouping, token, "frames", len(NEEDED),
              "infer median ms",
              round(statistics.median(
                  [self.data[(grouping, token, i)]["infer_ms"]
                   for i in NEEDED]), 1), flush=True)


def conf_keep_mask(conf, keep_frac):
    # 신뢰도가 1.0 근처에 몰려 있어 임계값 방식은 전부 통과한다.
    # 순위 기준 상위 비율만 남긴다.
    if keep_frac >= 1.0:
        return np.ones(conf.shape, dtype=bool)
    flat = conf.ravel()
    k = max(1, int(round(len(flat) * keep_frac)))
    idx = np.argpartition(-flat, k - 1)[:k]
    mask = np.zeros(len(flat), dtype=bool)
    mask[idx] = True
    return mask.reshape(conf.shape)


def frame_points(cache, grouping, token, source, idx, conf_keep,
                 scale_map):
    """한 프레임의 자차 좌표계 점구름 (points float32, colors uint8)."""
    entry = cache.get(grouping, token, idx)
    pts_list, col_list = [], []
    for cam in CAMERAS:
        r = entry["cams"][cam]
        rgb = RGB[(idx, cam)]
        if source == "depth_ray":
            if grouping == "temporal":
                scale = scale_map[(idx, cam)]
            elif grouping == "pair":
                scale = scale_map[idx]  # pair는 이미 미터, 배율 1 기준
            else:
                scale = scale_map[idx]
            depth = r["along"] * scale
            valid = (np.isfinite(depth) & (depth > 0.3) & (depth < 80.0)
                     & conf_keep_mask(r["conf"], conf_keep))
            pts = (np.array(RIG[cam]["pos"], dtype=np.float32)[None, :]
                   + DIRS[cam][valid] * depth[valid, None])
            cols = rgb[valid]
        elif source == "local_known":
            if grouping == "temporal":
                scale = scale_map[(idx, cam)]
            else:
                scale = scale_map[idx]
            f, rr, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
            loc = r["pts_cam"].astype(np.float64) * scale
            pts_all = (np.array(RIG[cam]["pos"], dtype=np.float64)
                       + loc[..., 2:3] * f + loc[..., 0:1] * rr
                       - loc[..., 1:2] * u)
            norm = np.linalg.norm(pts_all, axis=-1)
            valid = (np.isfinite(norm) & (norm > 0.3) & (norm < 80.0)
                     & conf_keep_mask(r["conf"], conf_keep))
            pts = pts_all[valid].astype(np.float32)
            cols = rgb[valid]
        elif source == "pointmap":
            raw = r["pts"]
            conf = r["conf"]
            if grouping == "temporal":
                s0, rot, trans = entry["align"][cam]
                scale = scale_map[(idx, cam)] / s0
            else:
                s0, rot, trans = entry["align"]
                scale = scale_map[idx] / s0
            pts_all = (scale * s0) * (raw.reshape(-1, 3) @ rot.T) + trans
            pts_all = pts_all.reshape(H, W, 3)
            norm = np.linalg.norm(pts_all, axis=-1)
            valid = (np.isfinite(norm) & (norm > 0.3) & (norm < 80.0)
                     & conf_keep_mask(conf, conf_keep))
            pts = pts_all[valid].astype(np.float32)
            cols = rgb[valid]
        else:
            raise ValueError(source)
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        pts_list.append(pts[keep])
        col_list.append(cols[keep])
    return np.concatenate(pts_list), np.concatenate(col_list)


def scale_map_for(cache, grouping, token, source, mode):
    """프레임(또는 프레임·카메라)별 적용 배율. 시간 안정화 포함."""
    if grouping == "temporal":
        out = {}
        for cam in CAMERAS:
            if source in ("depth_ray", "local_known"):
                raw = [cache.get(grouping, token, i)["ground_scale"][cam]
                       for i in NEEDED]
            else:
                raw = [cache.get(grouping, token, i)["align"][cam][0]
                       for i in NEEDED]
            for i, v in zip(NEEDED, smooth_scales(raw, mode)):
                out[(i, cam)] = float(v)
        return out
    if grouping == "pair":
        return {i: 1.0 for i in NEEDED}
    if source in ("depth_ray", "local_known"):
        raw = [cache.get(grouping, token, i)["ground_scale"]
               for i in NEEDED]
    else:
        raw = [cache.get(grouping, token, i)["align"][0] for i in NEEDED]
    return {i: float(v) for i, v in zip(NEEDED, smooth_scales(raw, mode))}


def collect(cache, grouping, token, source, conf_keep, scale_mode,
            accum_name):
    """키프레임별 누적 점구름 (과거 점 변환+동적 제외는 기존 규칙)."""
    import torch
    smap = scale_map_for(cache, grouping, token, source, scale_mode)
    frame_cache = {}

    def fp(idx):
        if idx not in frame_cache:
            p, c = frame_points(cache, grouping, token, source, idx,
                                conf_keep, smap)
            frame_cache[idx] = (
                torch.as_tensor(np.ascontiguousarray(p), device="cuda"),
                torch.as_tensor(np.ascontiguousarray(c), device="cuda"))
        return frame_cache[idx]

    key_points, collect_ms = [], []
    for index in KEYS:
        t0 = time.perf_counter()
        cur_pts, cur_cols = fp(index)
        if len(cur_pts) == 0:
            cur_pts = torch.zeros((1, 3), device="cuda")
            cur_cols = torch.zeros((1, 3), dtype=torch.uint8,
                                   device="cuda")
        pts_list, col_list = [cur_pts], [cur_cols]
        # 현재 점 복셀 격자 팽창 (동적 객체 과거 점 제외용, 기존 방식)
        cell = torch.clamp(torch.floor(cur_pts / VOXEL).long() + 256,
                           0, 511)
        lo = torch.clamp(cell.amin(0) - 1, 0, 511)
        hi = torch.clamp(cell.amax(0) + 1, 0, 511)
        dims = (hi - lo + 1).tolist()
        grid = torch.zeros(dims, dtype=torch.bool, device="cuda")
        q = cell - lo
        grid[q[:, 0], q[:, 1], q[:, 2]] = True
        import torch.nn.functional as F
        dilated = F.max_pool3d(grid.float()[None, None], 3, stride=1,
                               padding=1)[0, 0] > 0
        r_to, t_to = ego_matrix(META[index])
        for off in ACCUM[accum_name][1:]:
            idx = index + off
            if idx < 0 or idx not in META:
                continue
            pts, cols = fp(idx)
            r_from, t_from = ego_matrix(META[idx])
            matrix = torch.as_tensor((r_from.T @ r_to).astype(np.float32),
                                     device="cuda")
            offset = torch.as_tensor(
                ((t_from - t_to) @ r_to).astype(np.float32), device="cuda")
            pts = pts @ matrix + offset
            ego_keep = ~((pts[:, 0].abs() < EGO_HALF[0] + 0.25)
                         & (pts[:, 1].abs() < EGO_HALF[1] + 0.25)
                         & (pts[:, 2] < EGO_HALF[2]))
            cell = torch.clamp(torch.floor(pts / VOXEL).long() + 256,
                               0, 511)
            inside = ((cell >= lo) & (cell <= hi)).all(dim=1)
            hit = torch.zeros(len(pts), dtype=torch.bool, device="cuda")
            qq = cell[inside] - lo
            hit[inside] = dilated[qq[:, 0], qq[:, 1], qq[:, 2]]
            keep = ego_keep & ((pts[:, 2] < GROUND_Z_MAX) | hit)
            pts_list.append(pts[keep])
            col_list.append(cols[keep])
        torch.cuda.synchronize()
        key_points.append((torch.cat(pts_list), torch.cat(col_list)))
        collect_ms.append((time.perf_counter() - t0) * 1000)
    return key_points, collect_ms


def evaluate(name, key_points, collect_ms, gts, metas, splat_mode, alpha):
    renders, zbufs, covs = [None] * len(INDICES), [None] * len(INDICES), \
        [None] * len(INDICES)
    render_ms, f1s = [], []
    ki = 0
    for n, index in enumerate(INDICES):
        if not is_keyframe(n, len(INDICES)):
            continue
        points, colors = key_points[ki]
        ki += 1
        t0 = time.perf_counter()
        img, cov, zbuf = render(
            points, colors, modes=("soft_r2",), return_zbuf=True,
            ego_brightness=1.0, splat_mode=splat_mode, ego=False)["soft_r2"]
        render_ms.append((time.perf_counter() - t0) * 1000)
        renders[n], zbufs[n], covs[n] = img, zbuf, cov
        f1s.append(edge_f1(composite_ego_opaque(img), gts[n]))
    seq, holes = display_sequence(renders, zbufs, metas, "slerp2")
    imgs = seq if alpha >= 1.0 else ema_sequence(seq, alpha)
    imgs = composite_sequence_opaque(imgs)
    coverages = list(covs)
    hole_iter = iter(holes)
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            coverages[n] = 1.0 - next(hole_iter)
    coverages = [coverage_with_ego(c) for c in coverages]
    elapsed = [c + r for c, r in zip(collect_ms, render_ms)]
    m = sequence_metrics(imgs, gts, coverages, elapsed)
    m.pop("rows", None)
    m["edge_f1"] = round(float(np.mean(
        [edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
    m["edge_f1_key"] = round(float(np.mean(f1s)), 4)
    m["edge_retention_disp"] = round(m["edge_f1"] / BASE["edge_disp"], 4)
    m["edge_retention_key"] = round(m["edge_f1_key"] / BASE["edge_key"], 4)
    m["delta_ssim_vs_base"] = round(m["ssim_mean"] - BASE["ssim"], 4)
    m["gate_pass"] = bool(
        m["delta_ssim_vs_base"] >= 0.01
        and m["edge_retention_disp"] >= 0.8
        and m["edge_retention_key"] >= 0.8
        and m["coverage_mean"] >= COV_FLOOR)
    m["edge_collapsed"] = bool(m["edge_retention_key"] < 0.5)
    print(name, json.dumps(m), flush=True)
    return m, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    net = Pi3Native()
    print("model load s", net.load_s, flush=True)
    cache = Cache(net)
    results, images = {}, {}

    def run_variant(name, grouping, token, source, conf_keep, scale_mode,
                    accum="a04", splat="scale30_tol15", alpha=0.5):
        cache.prefetch(grouping, token)
        key_points, collect_ms = collect(
            cache, grouping, token, source, conf_keep, scale_mode, accum)
        m, imgs = evaluate(name, key_points, collect_ms, gts, metas,
                           splat, alpha)
        m.update({"grouping": grouping, "token": token, "source": source,
                  "conf_keep": conf_keep, "scale_mode": scale_mode,
                  "accum": accum, "splat": splat, "ema_alpha": alpha})
        results[name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary_partial.json"),
                  "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        return m

    # ---- 1단계: 입력 묶음 x native 출력 방식 (설정 고정) ----
    stage1 = [
        # 기존 방식 재현에 가까움: 어안4 동시, 깊이만, 신뢰도 미사용, 배율 원본
        ("s1_surround_orig_depth_old", "surround", "orig", "depth_ray",
         1.0, "raw"),
        ("s1_surround_orig_depth_conf", "surround", "orig", "depth_ray",
         0.7, "ema"),
        ("s1_surround_ft_depth_conf", "surround", "ft", "depth_ray",
         0.7, "ema"),
        ("s1_surround_orig_pointmap", "surround", "orig", "pointmap",
         0.7, "ema"),
        ("s1_surround_ft_pointmap", "surround", "ft", "pointmap",
         0.7, "ema"),
        ("s1_surround_orig_localknown", "surround", "orig", "local_known",
         0.7, "ema"),
        ("s1_surround_ft_localknown", "surround", "ft", "local_known",
         0.7, "ema"),
        ("s1_temporal_orig_depth", "temporal", "orig", "depth_ray",
         0.7, "ema"),
        ("s1_temporal_ft_depth", "temporal", "ft", "depth_ray",
         0.7, "ema"),
        ("s1_temporal_orig_pointmap", "temporal", "orig", "pointmap",
         0.7, "ema"),
        ("s1_pair_orig_depth", "pair", "orig", "depth_ray", 0.7, "raw"),
        ("s1_pair_ft_depth", "pair", "ft", "depth_ray", 0.7, "raw"),
    ]
    for spec in stage1:
        run_variant(*spec)

    # 정렬 잔차·배율 흔들림 진단
    diag = {}
    for grouping, token in sorted({(s[1], s[2]) for s in stage1}):
        entries = [cache.data[(grouping, token, i)] for i in NEEDED]
        d = {"infer_ms_median": round(statistics.median(
            [e["infer_ms"] for e in entries]), 1)}
        if grouping == "surround":
            d["align_resid_m_median"] = round(float(np.median(
                [e["align_resid_m"] for e in entries])), 3)
            scales = [e["ground_scale"] for e in entries]
            d["ground_scale_min_max"] = [round(min(scales), 3),
                                         round(max(scales), 3)]
            d["anchor_frac_median"] = round(float(np.median(
                [e["anchor_frac"] for e in entries])), 4)
        if grouping == "temporal":
            d["align_resid_m_median"] = round(float(np.median(
                [v for e in entries
                 for v in e["align_resid_m"].values()])), 3)
        diag[f"{grouping}_{token}"] = d
    # 신뢰도 분포 (상수인지 확인)
    e0 = cache.data[("surround", "orig", NEEDED[len(NEEDED) // 2])]
    for kind in ("conf",):
        vals = np.concatenate([e0["cams"][c][kind].ravel()
                               for c in CAMERAS])
        diag[kind] = {"min": round(float(vals.min()), 4),
                      "median": round(float(np.median(vals)), 4),
                      "max": round(float(vals.max()), 4)}
    print("DIAG", json.dumps(diag), flush=True)

    # ---- 2단계: 상위 2개 후보에 같은 튜닝 횟수 ----
    def rank_key(name):
        m = results[name]
        # 엣지 붕괴·커버리지 붕괴(빈곳 채움 회색 함정) 후보는 뒤로
        return (m["edge_retention_key"] >= 0.5
                and m["coverage_mean"] >= COV_FLOOR, m["ssim_mean"])

    top2 = sorted([s[0] for s in stage1], key=rank_key, reverse=True)[:2]
    print("TOP2", top2, flush=True)
    for base_name in top2:
        b = results[base_name]
        # 2a: 신뢰도 유지율 x 배율 안정화 (9종)
        for conf_keep, scale_mode in itertools.product(
                (1.0, 0.7, 0.5), ("raw", "ema", "median5")):
            if b["grouping"] == "pair" and scale_mode != "raw":
                continue  # pair는 쌍별 배율이라 시간 안정화 대상 아님
            name = f"s2a_{base_name}_conf{conf_keep}_{scale_mode}"
            run_variant(name, b["grouping"], b["token"], b["source"],
                        conf_keep, scale_mode)
        cand = [n for n in results if n.startswith(f"s2a_{base_name}")]
        best_a = max(cand, key=rank_key)
        ba = results[best_a]
        # 2b: 렌더 반경 x 누적 x 평활 (27종)
        for splat, accum, alpha in itertools.product(
                ("scale30_tol15", "scale40_tol30", "scale60_tol50"),
                ("cur", "a04", "a08"), (1.0, 0.5, 0.2)):
            name = (f"s2b_{base_name}_{splat}_{accum}_ema{alpha}")
            cache.prefetch(b["grouping"], b["token"])
            key_points, collect_ms = collect(
                cache, b["grouping"], b["token"], b["source"],
                ba["conf_keep"], ba["scale_mode"], accum)
            m, imgs = evaluate(name, key_points, collect_ms, gts, metas,
                               splat, alpha)
            m.update({"grouping": b["grouping"], "token": b["token"],
                      "source": b["source"],
                      "conf_keep": ba["conf_keep"],
                      "scale_mode": ba["scale_mode"], "accum": accum,
                      "splat": splat, "ema_alpha": alpha})
            results[name] = m
            images[name] = imgs

    gated = [n for n, m in results.items()
             if m["edge_retention_disp"] >= 0.8
             and m["edge_retention_key"] >= 0.8
             and m["coverage_mean"] >= COV_FLOOR]
    best_gated = max(gated, key=lambda n: results[n]["ssim_mean"]) \
        if gated else None
    best_ssim = max(results, key=lambda n: results[n]["ssim_mean"])
    summary = {
        "base_da3_ego_separated": BASE, "coverage_floor": COV_FLOOR,
        "diag": diag, "top2_stage1": top2,
        "best_gated": best_gated, "best_ssim": best_ssim,
        "gate_pass_any": any(m["gate_pass"] for m in results.values()),
        "model_load_s": net.load_s, "peak_vram_mib": int(net.peak_mib),
        "infer_calls": len(net.infer_ms),
        "infer_ms_median": round(statistics.median(net.infer_ms), 1),
        "variants": results,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST_GATED", best_gated,
          results[best_gated]["ssim_mean"] if best_gated else None,
          flush=True)
    print("BEST_SSIM", best_ssim, results[best_ssim]["ssim_mean"],
          "edge_key_ret", results[best_ssim]["edge_retention_key"],
          flush=True)

    # 미디어: 게이트 통과 후보 우선, 없으면 엣지 유지 후보 중 최고
    media_name = best_gated or max(
        [n for n in results if results[n]["edge_retention_key"] >= 0.5],
        key=lambda n: results[n]["ssim_mean"])
    imgs = images[media_name]
    mid = len(INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"10 pi3-native {media_name} SSIM "
        f"{results[media_name]['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames")
    os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"10 pi3-native frame {INDICES[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10",
         "-i", os.path.join(seg, "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(args.out, "gt_vs_pi3_native_best.mp4")],
        check=True, capture_output=True)
    with open(os.path.join(args.out, "media_name.txt"), "w") as f:
        f.write(media_name + "\n")
    print("MEDIA", media_name, flush=True)


if __name__ == "__main__":
    main()
