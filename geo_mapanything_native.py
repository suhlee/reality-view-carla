#!/usr/bin/env python3
"""7번 MapAnything+Fisheye3R+점구름, native 입출력으로 다시 (2026-12-22 Lee 큐).

기존 실험(로그 111·120)은 깊이(depth_along_ray)만 뽑아 DA3식
파이프라인에 넣었다. MapAnything은 원래 알려진 카메라 자세와
광선 방향(내부 파라미터)을 입력으로 받을 수 있고, 점 지도
(pts3d)·신뢰도(conf)·미터 배율을 내놓는다. 여기서는 그 native
입출력을 그대로 쓴다.

- 입력: 없음 / 광선 방향만 / 알려진 리그 자세만 / 둘 다.
  자세는 자차 좌표계 리그 위치·방향(OpenCV 카메라 프레임),
  광선은 어안 190도 등거리 모델의 픽셀별 광선이다.
- 출력: 깊이를 알려진 어안 광선에 얹기(depth_ray) /
  점 지도를 예측 카메라 위치->실제 리그 유사변환으로 정렬(pointmap).
  신뢰도는 순위 기준 상위 비율만 남긴다.
- 배율: 미터 그대로(metric) / 지면 앵커(raw·EMA·중앙값).
- 입력 묶음: 어안4 동시 / 시간연속 / 인접 쌍.
- 자차 분리 합성 기본(자차 영역 점 제거, 평활은 주변만,
  자차는 평활 이후 불투명 합성).
- 게이트: 자차분리 베이스 SSIM 0.5753 대비 +0.01 이상,
  엣지 유지 표시·키 모두 80% 이상, 커버리지 0.85 이상.
- MapAnything Apache 체크포인트·코드는 Apache-2.0이라 상업
  사용이 가능한 후보다. 가중치·토큰은 서버에만 둔다.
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

from da3_depth import CAMERAS, RIG, camera_axes, fisheye_rays, ground_range  # noqa: E402
from geo_ego_separated import (composite_ego_opaque,  # noqa: E402
                               composite_sequence_opaque, coverage_with_ego)
from geo_flicker import ema_sequence, label_frame  # noqa: E402
import geo_nosem  # noqa: E402
from geo_nosem import EGO_HALF, GROUND_Z_MAX, VOXEL, render, warmup_splat_kernel  # noqa: E402
from geo_night_gap import sequence_metrics  # noqa: E402
from geo_reproject import ego_matrix, load_meta  # noqa: E402
from geo_slerp import display_sequence  # noqa: E402
from geo_splat import edge_f1  # noqa: E402
from geo_video import _load_gt, _load_meta, is_keyframe  # noqa: E402
from geo_mapanything_fisheye3r import ground_scale  # noqa: E402
from geo_mapanything_probe import cam_pose, quat_from_rot, ray_dirs_cam  # noqa: E402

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
INDICES = list(range(20, 119, 2))
KEYS = [INDICES[n] for n in range(len(INDICES))
        if is_keyframe(n, len(INDICES))]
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


class MapNative:
    """MapAnything+Fisheye3R, native 기하 입력 가능. 토큰 교체 가능."""

    def __init__(self):
        import torch
        self.torch = torch
        from inference import load_model
        t0 = time.perf_counter()
        self.model, self.cfg = load_model(
            "mapanything",
            os.path.join(ROOT, "vggt-fisheye3r-exp/model/mapanything"),
            torch.device("cuda"))
        try:
            self.model.dtype = torch.float32
        except AttributeError:
            pass
        self.load_s = round(time.perf_counter() - t0, 1)
        self.token = "orig"
        self.infer_ms = []
        self.peak_mib = 0
        self.rays = torch.from_numpy(ray_dirs_cam())[None].cuda()

    def set_token(self, token):
        if token == self.token:
            return
        torch = self.torch
        path = (os.path.join(ROOT, "vggt-fisheye3r-exp/model/mapanything",
                             "calibration_tokens_ma.pth")
                if token == "orig" else
                os.path.join(ROOT, "mapanything-token-ft1000",
                             "calibration_tokens_mapanything_ft.pth"))
        ckpt = torch.load(path, map_location="cuda", weights_only=True)
        self.model.calib_tokens.load_state_dict(
            {k.removeprefix("calib_tokens."): v
             for k, v in ckpt.items()}, strict=True)
        self.token = token
        print("token ->", token, flush=True)

    def infer(self, views, input_mode):
        """views: [(frame_idx, cam, pose_R, pose_t), ...] ego 좌표계 자세."""
        torch = self.torch
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        vlist = []
        for idx, cam, rot, trans in views:
            arr = RGB[(idx, cam)].astype(np.float32) / 255.0
            arr = (arr - mean) / std
            v = {"img": torch.from_numpy(
                    np.ascontiguousarray(arr.transpose(2, 0, 1)))[None].cuda(),
                 "data_norm_type": [self.cfg.model.data_norm_type],
                 "camera_model": ["OPENCV_FISHEYE"]}
            if "rays" in input_mode:
                v["ray_directions_cam"] = self.rays
            if "pose" in input_mode:
                v["camera_pose_quats"] = torch.from_numpy(
                    quat_from_rot(rot).astype(np.float32))[None].cuda()
                v["camera_pose_trans"] = torch.from_numpy(
                    trans.astype(np.float32))[None].cuda()
                v["is_metric_scale"] = torch.ones(
                    1, dtype=torch.bool).cuda()
            vlist.append(v)
        self.model._configure_geometric_input_config(
            use_calibration="rays" in input_mode, use_depth=False,
            use_pose="pose" in input_mode, use_depth_scale=False,
            use_pose_scale=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            preds = self.model(vlist, memory_efficient_inference=True)
        torch.cuda.synchronize()
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        self.model._restore_original_geometric_input_config()
        self.peak_mib = max(self.peak_mib,
                            torch.cuda.max_memory_allocated() // 1048576)
        out = []
        for p in preds:
            out.append({
                "along": p["depth_along_ray"][0, :, :, 0].float()
                         .cpu().numpy(),
                "conf": p["conf"][0].float().cpu().numpy(),
                "pts": p["pts3d"][0].float().cpu().numpy(),
                "cam_trans": p["cam_trans"][0].float().cpu().numpy()
                             .astype(np.float64),
                "metric_factor": float(
                    p["metric_scaling_factor"].float().cpu().numpy()
                    .ravel()[0]),
            })
        return out


def umeyama(src, dst):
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
    if mode == "metric":
        return np.ones(len(raw))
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


def rig_view(idx, cam):
    rot, trans = cam_pose(cam)
    return (idx, cam, rot, trans)


class Cache:
    def __init__(self, net):
        self.net = net
        self.data = {}

    def get(self, grouping, token, input_mode, idx):
        key = (grouping, token, input_mode, idx)
        if key in self.data:
            return self.data[key]
        self.net.set_token(token)
        t0 = time.perf_counter()
        if grouping == "surround":
            views = [rig_view(idx, c) for c in CAMERAS]
            res = self.net.infer(views, input_mode)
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
            entry["metric_factor"] = res[0]["metric_factor"]
        elif grouping == "temporal":
            entry = {"cams": {}, "ground_scale": {}, "align": {},
                     "align_resid_m": {}}
            r_cur, t_cur = ego_matrix(META[idx])
            for cam in CAMERAS:
                times = [idx, idx - 4, idx - 8, idx - 12]
                views, targets = [], []
                rot0, _ = cam_pose(cam)
                for t in times:
                    tt = max(t, 0)
                    r_off, t_off = ego_matrix(META[tt])
                    # 과거 카메라 자세를 현재 자차 좌표계로
                    world_pos = r_off @ np.array(RIG[cam]["pos"]) + t_off
                    pos_cur = (world_pos - t_cur) @ r_cur
                    rot_cur = r_cur.T @ r_off @ rot0
                    views.append((tt, cam, rot_cur, pos_cur))
                    targets.append(pos_cur)
                res = self.net.infer(views, input_mode)
                entry["cams"][cam] = res[0]
                scale, _ = ground_scale([res[0]["along"]],
                                        [GROUND_T[cam]])
                entry["ground_scale"][cam] = scale
                centers = np.array([r["cam_trans"] for r in res])
                s, rot, trans, resid = umeyama(centers, np.array(targets))
                entry["align"][cam] = (s, rot, trans)
                entry["align_resid_m"][cam] = resid
        elif grouping == "pair":
            per_cam = {c: [] for c in CAMERAS}
            for a, b in PAIRS:
                res = self.net.infer([rig_view(idx, a), rig_view(idx, b)],
                                     input_mode)
                scale, _ = ground_scale(
                    [res[0]["along"], res[1]["along"]],
                    [GROUND_T[a], GROUND_T[b]])
                for cam, r in zip((a, b), res):
                    per_cam[cam].append((r["along"] * scale, r["conf"],
                                         r["pts"], r["cam_trans"]))
            entry = {"cams": {}, "ground_scale": 1.0}
            for cam in CAMERAS:
                along = np.mean([p[0] for p in per_cam[cam]], axis=0)
                conf = np.mean([p[1] for p in per_cam[cam]], axis=0)
                entry["cams"][cam] = {"along": along.astype(np.float32),
                                      "conf": conf,
                                      "pts": per_cam[cam][0][2],
                                      "cam_trans": per_cam[cam][0][3]}
            centers = np.array([entry["cams"][c]["cam_trans"]
                                for c in CAMERAS])
            s, rot, trans, resid = umeyama(centers, RIG_POS)
            entry["align"] = (s, rot, trans)
            entry["align_resid_m"] = resid
        else:
            raise ValueError(grouping)
        entry["infer_ms"] = (time.perf_counter() - t0) * 1000
        self.data[key] = entry
        return entry

    def prefetch(self, grouping, token, input_mode):
        for idx in NEEDED:
            self.get(grouping, token, input_mode, idx)
        print("prefetch", grouping, token, input_mode, "frames",
              len(NEEDED), "infer median ms",
              round(statistics.median(
                  [self.data[(grouping, token, input_mode, i)]["infer_ms"]
                   for i in NEEDED]), 1), flush=True)


def conf_keep_mask(conf, keep_frac):
    if keep_frac >= 1.0:
        return np.ones(conf.shape, dtype=bool)
    flat = conf.ravel()
    k = max(1, int(round(len(flat) * keep_frac)))
    idx = np.argpartition(-flat, k - 1)[:k]
    mask = np.zeros(len(flat), dtype=bool)
    mask[idx] = True
    return mask.reshape(conf.shape)


def frame_points(cache, grouping, token, input_mode, source, idx,
                 conf_keep, scale_map):
    entry = cache.get(grouping, token, input_mode, idx)
    pts_list, col_list = [], []
    for cam in CAMERAS:
        r = entry["cams"][cam]
        rgb = RGB[(idx, cam)]
        if source == "depth_ray":
            scale = scale_map[(idx, cam)] if grouping == "temporal" \
                else scale_map[idx]
            depth = r["along"] * scale
            valid = (np.isfinite(depth) & (depth > 0.3) & (depth < 80.0)
                     & conf_keep_mask(r["conf"], conf_keep))
            pts = (np.array(RIG[cam]["pos"], dtype=np.float32)[None, :]
                   + DIRS[cam][valid] * depth[valid, None])
            cols = rgb[valid]
        elif source == "pointmap":
            if grouping == "temporal":
                s0, rot, trans = entry["align"][cam]
                scale = scale_map[(idx, cam)]
            else:
                s0, rot, trans = entry["align"]
                scale = scale_map[idx]
            # scale_map은 지면 배율 기준; 정렬 배율 s0와 비율로 조정
            eff = s0 if scale == 1.0 else scale
            pts_all = eff * (r["pts"].reshape(-1, 3) @ rot.T) + trans
            pts_all = pts_all.reshape(H, W, 3)
            norm = np.linalg.norm(pts_all, axis=-1)
            valid = (np.isfinite(norm) & (norm > 0.3) & (norm < 80.0)
                     & conf_keep_mask(r["conf"], conf_keep))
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


def scale_map_for(cache, grouping, token, input_mode, source, mode):
    if grouping == "temporal":
        out = {}
        for cam in CAMERAS:
            if source == "depth_ray":
                raw = [cache.get(grouping, token, input_mode, i)
                       ["ground_scale"][cam] for i in NEEDED]
            else:
                raw = [cache.get(grouping, token, input_mode, i)
                       ["align"][cam][0] for i in NEEDED]
            for i, v in zip(NEEDED, smooth_scales(raw, mode)):
                out[(i, cam)] = float(v)
        return out
    if grouping == "pair" and source == "depth_ray":
        return {i: 1.0 for i in NEEDED}
    if source == "depth_ray":
        raw = [cache.get(grouping, token, input_mode, i)["ground_scale"]
               for i in NEEDED]
    else:
        raw = [cache.get(grouping, token, input_mode, i)["align"][0]
               for i in NEEDED]
    return {i: float(v) for i, v in zip(NEEDED, smooth_scales(raw, mode))}


def collect(cache, grouping, token, input_mode, source, conf_keep,
            scale_mode, accum_name):
    import torch
    smap = scale_map_for(cache, grouping, token, input_mode, source,
                         scale_mode)
    frame_cache = {}

    def fp(idx):
        if idx not in frame_cache:
            p, c = frame_points(cache, grouping, token, input_mode,
                                source, idx, conf_keep, smap)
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
            cur_cols = torch.zeros((1, 3), dtype=torch.uint8, device="cuda")
        pts_list, col_list = [cur_pts], [cur_cols]
        cell = torch.clamp(torch.floor(cur_pts / VOXEL).long() + 256, 0, 511)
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
            cell = torch.clamp(torch.floor(pts / VOXEL).long() + 256, 0, 511)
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
    net = MapNative()
    print("model load s", net.load_s, flush=True)
    cache = Cache(net)
    results, images = {}, {}

    def run_variant(name, grouping, token, input_mode, source, conf_keep,
                    scale_mode, accum="a04", splat="scale30_tol15",
                    alpha=0.5):
        cache.prefetch(grouping, token, input_mode)
        key_points, collect_ms = collect(
            cache, grouping, token, input_mode, source, conf_keep,
            scale_mode, accum)
        m, imgs = evaluate(name, key_points, collect_ms, gts, metas,
                           splat, alpha)
        m.update({"grouping": grouping, "token": token,
                  "input_mode": input_mode, "source": source,
                  "conf_keep": conf_keep, "scale_mode": scale_mode,
                  "accum": accum, "splat": splat, "ema_alpha": alpha})
        results[name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary_partial.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        return m

    # ---- 1단계: 토큰 x native 입력 x 출력 방식 ----
    stage1 = [
        ("s1_orig_none_depth_old", "surround", "orig", "none",
         "depth_ray", 1.0, "raw"),
        ("s1_ft_none_depth_conf", "surround", "ft", "none",
         "depth_ray", 0.7, "ema"),
        ("s1_ft_rays_depth", "surround", "ft", "rays",
         "depth_ray", 0.7, "ema"),
        ("s1_ft_pose_depth", "surround", "ft", "pose",
         "depth_ray", 0.7, "ema"),
        ("s1_ft_rayspose_depth", "surround", "ft", "rays_pose",
         "depth_ray", 0.7, "ema"),
        ("s1_orig_rayspose_depth", "surround", "orig", "rays_pose",
         "depth_ray", 0.7, "ema"),
        ("s1_ft_rayspose_depth_metric", "surround", "ft", "rays_pose",
         "depth_ray", 0.7, "metric"),
        ("s1_ft_rayspose_depth_conf100", "surround", "ft", "rays_pose",
         "depth_ray", 1.0, "ema"),
        ("s1_ft_rayspose_depth_conf50", "surround", "ft", "rays_pose",
         "depth_ray", 0.5, "ema"),
        ("s1_ft_rayspose_pointmap", "surround", "ft", "rays_pose",
         "pointmap", 0.7, "ema"),
        ("s1_ft_none_pointmap", "surround", "ft", "none",
         "pointmap", 0.7, "ema"),
        ("s1_temporal_ft_rayspose_depth", "temporal", "ft", "rays_pose",
         "depth_ray", 0.7, "ema"),
        ("s1_pair_ft_rayspose_depth", "pair", "ft", "rays_pose",
         "depth_ray", 0.7, "raw"),
    ]
    for spec in stage1:
        run_variant(*spec)

    diag = {}
    for grouping, token, input_mode in sorted(
            {(s[1], s[2], s[3]) for s in stage1}):
        entries = [cache.data[(grouping, token, input_mode, i)]
                   for i in NEEDED]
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
            d["metric_factor_median"] = round(float(np.median(
                [e["metric_factor"] for e in entries])), 3)
        diag[f"{grouping}_{token}_{input_mode}"] = d
    e0 = cache.data[("surround", "ft", "rays_pose",
                     NEEDED[len(NEEDED) // 2])]
    vals = np.concatenate([e0["cams"][c]["conf"].ravel() for c in CAMERAS])
    diag["conf"] = {"min": round(float(vals.min()), 4),
                    "median": round(float(np.median(vals)), 4),
                    "p90": round(float(np.percentile(vals, 90)), 4),
                    "max": round(float(vals.max()), 4)}
    print("DIAG", json.dumps(diag), flush=True)

    def rank_key(name):
        m = results[name]
        return (m["edge_retention_key"] >= 0.5
                and m["coverage_mean"] >= COV_FLOOR, m["ssim_mean"])

    top2 = sorted([s[0] for s in stage1], key=rank_key, reverse=True)[:2]
    print("TOP2", top2, flush=True)
    for base_name in top2:
        b = results[base_name]
        for conf_keep, scale_mode in itertools.product(
                (1.0, 0.7, 0.5), ("metric", "raw", "ema", "median5")):
            if b["grouping"] == "pair" and scale_mode != "raw":
                continue
            name = f"s2a_{base_name}_conf{conf_keep}_{scale_mode}"
            run_variant(name, b["grouping"], b["token"], b["input_mode"],
                        b["source"], conf_keep, scale_mode)
        cand = [n for n in results if n.startswith(f"s2a_{base_name}")]
        best_a = max(cand, key=rank_key)
        ba = results[best_a]
        for splat, accum, alpha in itertools.product(
                ("scale20_tol15", "scale30_tol15", "scale40_tol30",
                 "scale60_tol50"),
                ("cur", "a04", "a08"), (1.0, 0.5, 0.2)):
            name = f"s2b_{base_name}_{splat}_{accum}_ema{alpha}"
            cache.prefetch(b["grouping"], b["token"], b["input_mode"])
            key_points, collect_ms = collect(
                cache, b["grouping"], b["token"], b["input_mode"],
                b["source"], ba["conf_keep"], ba["scale_mode"], accum)
            m, imgs = evaluate(name, key_points, collect_ms, gts, metas,
                               splat, alpha)
            m.update({"grouping": b["grouping"], "token": b["token"],
                      "input_mode": b["input_mode"], "source": b["source"],
                      "conf_keep": ba["conf_keep"],
                      "scale_mode": ba["scale_mode"], "accum": accum,
                      "splat": splat, "ema_alpha": alpha})
            results[name] = m
            images[name] = imgs
            with open(os.path.join(args.out, "summary_partial.json"),
                      "w") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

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

    media_name = best_gated or max(
        [n for n in results if results[n]["edge_retention_key"] >= 0.5],
        key=lambda n: results[n]["ssim_mean"])
    imgs = images[media_name]
    mid = len(INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"7 mapanything-native {media_name} SSIM "
        f"{results[media_name]['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames")
    os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"7 mapanything-native frame {INDICES[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10",
         "-i", os.path.join(seg, "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(args.out, "gt_vs_mapanything_native_best.mp4")],
        check=True, capture_output=True)
    with open(os.path.join(args.out, "media_name.txt"), "w") as f:
        f.write(media_name + "\n")
    print("MEDIA", media_name, flush=True)


if __name__ == "__main__":
    main()
