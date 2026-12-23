#!/usr/bin/env python3
"""메인 트랙: 입력 분포 맞춘 깊이 모델 비교 (2026-12-23).

맥락: VGGT/MapAnything/pi3는 지금까지 어안 190도를 직접 입력받고
Fisheye3R 캘리브레이션 토큰(원본/미세조정)으로 버텼다(#4/#7/#10).
DA3 본선은 어안을 가상 핀홀 뷰로 펼쳐 입력 분포를 맞춘다.
Lee 원칙(2026-12-22): 각 도구의 본래 입출력을 쓰고, 입력 분포를
맞춰 비교한다. 이번에는 세 모델 모두에 펼친 핀홀 뷰
(center/left/right/down, 카메라당 4뷰)를 PINHOLE로 입력한다.
PINHOLE 표시는 Fisheye3R 토큰을 끈다(어안용 토큰이 핀홀 입력에
섞이지 않음). MapAnything은 본래 입력인 알려진 자세+광선도
함께 주는 변형을 포함한다. 출력은 깊이+신뢰도를 그대로 쓰고,
신뢰도 순위 거르기를 적용한다.

묶음: all16(16뷰 동시) / percamera(카메라별 4뷰) /
center4(중앙 뷰 4장만, 커버리지 대조).
배율: 지면 앵커(호출 단위 공통). 합성: DA3와 같은 log 가중
합성으로 어안 640x360 깊이 지도를 만들고 점구름으로 그린다.
튜닝 동등성: 모델마다 같은 격자(신뢰도 x 누적 x 렌더 x 평활).
비교 기준: 자차분리 DA3 점구름 베이스 0.5753, 어안 직접 입력
최고(#4 VGGT 0.5914, #7 MapAnything 0.5706, #10 pi3 0.5897).
가우시안 헤드는 DA3 점 분포로 학습된 것이라 여기서는 적용하지
않는다(점구름끼리 비교). VGGT/pi3 가중치는 비상업 격리,
MapAnything은 Apache-2.0 상업 후보.
"""
import argparse, itertools, json, math, os, statistics, subprocess
import sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, os.path.join(ROOT, "vggt-fisheye3r-exp/fisheye3r"))
sys.path.insert(0, ROOT)

from da3_depth import CAMERAS, RIG, camera_axes, ground_range
from da3_multiview import VIEWS, unfold_view, decode_carla_depth
from geo_ego_separated import composite_ego_opaque, \
    composite_sequence_opaque, coverage_with_ego
from geo_flicker import ema_sequence, label_frame
import geo_nosem
from geo_nosem import EGO_HALF, GROUND_Z_MAX, VOXEL, render, \
    warmup_splat_kernel
from geo_night_gap import sequence_metrics
from geo_reproject import ego_matrix, load_meta
from geo_slerp import display_sequence
from geo_splat import edge_f1
from geo_video import _load_gt, _load_meta, is_keyframe
from geo_mapanything_fisheye3r import ground_scale
from geo_mapanything_probe import quat_from_rot
from geo_dynamic_components import VEHICLE_TAGS

for _n, _sc, _tol in (("scale40_tol30", 4.0, 3.0),
                      ("scale60_tol50", 6.0, 5.0)):
    geo_nosem._SPLAT_MODE_PARAMS[_n] = (
        geo_nosem.DEFAULT_SPLAT_CAP, geo_nosem.DEFAULT_SPLAT_PREAGG,
        geo_nosem.DEFAULT_SPLAT_KERNEL, _sc, _tol)
    if _n not in geo_nosem.SPLAT_MODE_CHOICES:
        geo_nosem.SPLAT_MODE_CHOICES += (_n,)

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
DIRECT_BEST = {"vggt": 0.5914, "mapanything": 0.5706, "pi3": 0.5897}
VIEW_NAMES = ["center", "left", "right", "down"]
VW, VH = 392, 294  # 펼친 뷰 입력 해상도 (패치 14 배수)
DIRS = {c: ground_range(c, 640, 360)[2].astype(np.float32)
        for c in CAMERAS}
META = {i: load_meta(os.path.join(ROOT, RUN, f"frame_{i:06d}"))
        for i in range(119)}


def load_fisheye(run, idx, cam):
    return np.asarray(Image.open(os.path.join(
        ROOT, run, f"frame_{idx:06d}", f"{cam}.png")).convert("RGB"))


def view_pose(cam, view_name):
    """펼친 뷰의 OpenCV 프레임 자세 (R, t), ego 좌표계."""
    from da3_multiview import view_axes
    yaw, pitch = VIEWS[view_name]
    vf, vr, vu, _ = view_axes(cam, yaw, pitch)
    rot = np.stack([vr, -vu, vf], axis=1)
    return rot, np.array(RIG[cam]["pos"], dtype=np.float64)


def pinhole_rays():
    """펼친 뷰 픽셀 광선 (OpenCV x=오른쪽 y=아래 z=전방)."""
    fx = (VW / 2.0) / math.tan(math.radians(90.0) / 2.0)
    us, vs = np.meshgrid(np.arange(VW), np.arange(VH))
    du, dv = (us - VW / 2.0) / fx, (vs - VH / 2.0) / fx
    norm = np.sqrt(1 + du ** 2 + dv ** 2)
    return np.stack([du / norm, dv / norm, 1.0 / norm],
                    axis=-1).astype(np.float32)


class UnfoldNet:
    def __init__(self, model_name):
        import torch
        self.torch = torch
        self.name = model_name
        from inference import load_model
        t0 = time.perf_counter()
        self.model, self.cfg = load_model(
            model_name,
            os.path.join(ROOT, "vggt-fisheye3r-exp/model", model_name),
            torch.device("cuda"))
        if model_name == "vggt" and hasattr(self.model.model,
                                            "track_head"):
            del self.model.model.track_head
            torch.cuda.empty_cache()
        try:
            self.model.dtype = torch.float32
        except AttributeError:
            pass
        self.load_s = round(time.perf_counter() - t0, 1)
        self.infer_ms = []
        self.peak_mib = 0
        self.rays = torch.from_numpy(pinhole_rays())[None].cuda()

    def infer_views(self, views, input_mode="none"):
        """views: [(image HxWx3 uint8, cam, view_name)] PINHOLE 입력.

        반환: [{along, conf}] 뷰별 광선 거리 깊이+신뢰도.
        """
        torch = self.torch
        if self.name == "vggt":
            imgs = []
            for img, _, _ in views:
                arr = img.astype(np.float32) / 255.0
                imgs.append(torch.from_numpy(
                    np.ascontiguousarray(arr.transpose(2, 0, 1))))
            images = torch.stack(imgs)[None].cuda()
            # 직접 aggregator 호출은 pre-hook을 안 타므로 PINHOLE
            # 마스크를 직접 넣는다 (어안 토큰 끔).
            self.model.calib_tokens.is_fisheye = torch.zeros(
                (1, len(views)), dtype=torch.bool)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                tokens, ps_idx = self.model.model.aggregator(images)
                depth, depth_conf = self.model.model.depth_head(
                    tokens, images, ps_idx)
            torch.cuda.synchronize()
            self.infer_ms.append((time.perf_counter() - t0) * 1000)
            self.peak_mib = max(
                self.peak_mib,
                torch.cuda.max_memory_allocated() // 1048576)
            fx = (VW / 2.0) / math.tan(math.radians(90.0) / 2.0)
            us, vs = np.meshgrid(np.arange(VW), np.arange(VH))
            ray_len = np.sqrt(1 + ((us - VW / 2.0) / fx) ** 2
                              + ((vs - VH / 2.0) / fx) ** 2)
            out = []
            for i in range(len(views)):
                z = depth[0, i, :, :, 0].float().cpu().numpy()
                out.append({
                    "along": (z * ray_len).astype(np.float32),
                    "conf": depth_conf[0, i].float().cpu().numpy()})
            return out
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        vlist = []
        for img, cam, view_name in views:
            arr = img.astype(np.float32) / 255.0
            if self.name == "mapanything":
                arr = (arr - mean) / std
            v = {"img": torch.from_numpy(
                    np.ascontiguousarray(arr.transpose(2, 0, 1)))[None]
                 .cuda(),
                 "data_norm_type": [self.cfg.model.data_norm_type],
                 "camera_model": ["PINHOLE"]}
            if self.name == "mapanything" and input_mode == "rays_pose":
                rot, trans = view_pose(cam, view_name)
                v["ray_directions_cam"] = self.rays
                v["camera_pose_quats"] = torch.from_numpy(
                    quat_from_rot(rot).astype(np.float32))[None].cuda()
                v["camera_pose_trans"] = torch.from_numpy(
                    trans.astype(np.float32))[None].cuda()
                v["is_metric_scale"] = torch.ones(
                    1, dtype=torch.bool).cuda()
            vlist.append(v)
        if self.name == "mapanything":
            self.model._configure_geometric_input_config(
                use_calibration=input_mode == "rays_pose",
                use_depth=False,
                use_pose=input_mode == "rays_pose",
                use_depth_scale=False, use_pose_scale=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            preds = self.model(vlist, memory_efficient_inference=True)
        torch.cuda.synchronize()
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        self.peak_mib = max(
            self.peak_mib,
            torch.cuda.max_memory_allocated() // 1048576)
        if self.name == "mapanything":
            self.model._restore_original_geometric_input_config()
        out = []
        for p in preds:
            conf = p["conf"][0].float().cpu().numpy()
            if conf.ndim == 3:
                conf = conf[:, :, 0]
            out.append({
                "along": p["depth_along_ray"][0, :, :, 0].float()
                         .cpu().numpy(),
                "conf": conf})
        return out


def fuse_frame(net, run, idx, grouping, input_mode):
    """한 프레임: 펼친 뷰 깊이 -> 카메라별 어안 640x360 깊이+신뢰도."""
    views_meta = []  # (cam, view_name, unfold dict)
    for cam in CAMERAS:
        img = load_fisheye(run, idx, cam)
        names = ["center"] if grouping == "center4" else VIEW_NAMES
        for vn in names:
            yaw, pitch = VIEWS[vn]
            views_meta.append((cam, vn, unfold_view(
                img, None, cam, yaw, pitch, out_w=VW, out_h=VH)))
    if grouping == "all16" or grouping == "center4":
        groups = [views_meta]
    elif grouping == "percamera":
        groups = [[v for v in views_meta if v[0] == cam]
                  for cam in CAMERAS]
    else:
        raise ValueError(grouping)
    fused = {cam: [np.zeros(640 * 360), np.zeros(640 * 360),
                   np.zeros(640 * 360), np.zeros(640 * 360)]
             for cam in CAMERAS}  # log acc, w, conf acc, conf w
    scales = []
    for group in groups:
        res = net.infer_views(
            [(v[2]["image"], v[0], v[1]) for v in group], input_mode)
        scale, anchor = ground_scale(
            [r["along"] for r in res],
            [v[2]["ground_t"] for v in group])
        scales.append(scale)
        for (cam, vn, view), r in zip(group, res):
            depth = r["along"] * scale
            valid = (np.isfinite(depth) & (depth > 0.1)
                     & (depth < 60)).ravel()
            w = np.where(valid, view["fuse_weight"].ravel(), 0.0)
            lin = view["fuse_lin"].ravel()
            acc = fused[cam]
            np.add.at(acc[0], lin,
                      w * np.log(np.clip(depth, 1e-9, None)).ravel())
            np.add.at(acc[1], lin, w)
            conf = np.nan_to_num(r["conf"].ravel(), nan=-1e9)
            np.add.at(acc[2], lin, w * conf)
            np.add.at(acc[3], lin, w)
    out = {}
    for cam in CAMERAS:
        acc = fused[cam]
        depth = np.full(640 * 360, np.nan, np.float32)
        ok = acc[1] > 0
        depth[ok] = np.exp(acc[0][ok] / acc[1][ok])
        conf = np.full(640 * 360, -1e9, np.float32)
        conf[ok] = acc[2][ok] / acc[3][ok]
        rgb = np.asarray(Image.fromarray(
            load_fisheye(run, idx, cam)).resize((640, 360),
                                                Image.BILINEAR))
        out[cam] = {"depth": depth.reshape(360, 640),
                    "conf": conf.reshape(360, 640), "rgb": rgb}
    return out, scales


def frame_points(fused, conf_keep):
    # 신뢰도 순위: 프레임 전체 풀에서 상위 비율
    confs = np.concatenate([fused[c]["conf"].ravel() for c in CAMERAS])
    finite = confs[np.isfinite(confs) & (confs > -1e8)]
    thr = (np.quantile(finite, 1.0 - conf_keep)
           if conf_keep < 1.0 and len(finite) else -1e18)
    pts_list, col_list = [], []
    for cam in CAMERAS:
        d, conf, rgb = (fused[cam]["depth"], fused[cam]["conf"],
                        fused[cam]["rgb"])
        valid = (np.isfinite(d) & (d > 0.3) & (d < 80.0)
                 & (conf >= thr))
        pts = (np.array(RIG[cam]["pos"], np.float32)[None, :]
               + DIRS[cam][valid] * d[valid, None])
        cols = rgb[valid]
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        pts_list.append(pts[keep])
        col_list.append(cols[keep])
    return np.concatenate(pts_list), np.concatenate(col_list)


def collect(fused_cache, conf_keep, accum_name):
    import torch
    import torch.nn.functional as F
    frame_cache = {}

    def fp(idx):
        if idx not in frame_cache:
            p, c = frame_points(fused_cache[idx], conf_keep)
            frame_cache[idx] = (
                torch.as_tensor(np.ascontiguousarray(p), device="cuda"),
                torch.as_tensor(np.ascontiguousarray(c), device="cuda"))
        return frame_cache[idx]

    key_points, collect_ms = [], []
    for index in KEYS:
        t0 = time.perf_counter()
        cur_pts, cur_cols = fp(index)
        pts_list, col_list = [cur_pts], [cur_cols]
        cell = torch.clamp(torch.floor(cur_pts / VOXEL).long() + 256,
                           0, 511)
        lo = torch.clamp(cell.amin(0) - 1, 0, 511)
        hi = torch.clamp(cell.amax(0) + 1, 0, 511)
        dims = (hi - lo + 1).tolist()
        grid = torch.zeros(dims, dtype=torch.bool, device="cuda")
        q = cell - lo
        grid[q[:, 0], q[:, 1], q[:, 2]] = True
        dilated = F.max_pool3d(grid.float()[None, None], 3, stride=1,
                               padding=1)[0, 0] > 0
        r_to, t_to = ego_matrix(META[index])
        for off in ACCUM[accum_name][1:]:
            idx = index + off
            if idx < 0:
                continue
            pts, cols = fp(idx)
            r_from, t_from = ego_matrix(META[idx])
            matrix = torch.as_tensor(
                (r_from.T @ r_to).astype(np.float32), device="cuda")
            offset = torch.as_tensor(
                ((t_from - t_to) @ r_to).astype(np.float32),
                device="cuda")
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


def evaluate(name, key_points, gts, metas, splat_mode, alpha):
    renders, zbufs, covs = ([None] * len(INDICES),
                            [None] * len(INDICES),
                            [None] * len(INDICES))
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
            ego_brightness=1.0, splat_mode=splat_mode,
            ego=False)["soft_r2"]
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
    m = sequence_metrics(imgs, gts, coverages, render_ms)
    m.pop("rows", None)
    m["edge_f1"] = round(float(np.mean(
        [edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
    m["edge_f1_key"] = round(float(np.mean(f1s)), 4)
    m["edge_retention_disp"] = round(m["edge_f1"] / BASE["edge_disp"], 4)
    m["edge_retention_key"] = round(m["edge_f1_key"] / BASE["edge_key"], 4)
    m["delta_vs_da3_base"] = round(m["ssim_mean"] - BASE["ssim"], 4)
    m["render_median_ms"] = round(statistics.median(render_ms), 1)
    print(name, m["ssim_mean"], "edge_key_ret",
          m["edge_retention_key"], "cov", m["coverage_mean"],
          flush=True)
    return m, imgs


def depth_diag(net, grouping, input_mode, frames=5):
    """town15 정답 깊이 진단 (전체/경계/차량)."""
    sums = {}
    for idx in list(range(0, 501, 100))[:frames]:
        fd = os.path.join(ROOT, "geo-nosem-data/town15_clear",
                          f"frame_{idx:06d}")
        fused, _ = fuse_frame(net, "geo-nosem-data/town15_clear",
                              idx, grouping, input_mode)
        for cam in CAMERAS:
            pred = fused[cam]["depth"]
            gt = decode_carla_depth(np.asarray(Image.open(
                os.path.join(fd, f"{cam}_depth.png")).convert("RGB")))
            sem = np.asarray(Image.open(
                os.path.join(fd, f"{cam}_semantic.png")))
            sem = sem[:, :, 0] if sem.ndim == 3 else sem
            if gt.shape != pred.shape:
                gt = np.asarray(Image.fromarray(gt.astype(np.float32))
                                .resize((640, 360), Image.NEAREST))
                sem = np.asarray(Image.fromarray(sem)
                                 .resize((640, 360), Image.NEAREST))
            valid = (np.isfinite(pred) & np.isfinite(gt)
                     & (gt > 0.5) & (gt < 25) & (pred > 0.3))
            log_gt = np.log(np.clip(gt, 0.3, 80))
            band = (np.abs(np.gradient(log_gt, axis=1)) > 0.15) | \
                   (np.abs(np.gradient(log_gt, axis=0)) > 0.15)
            for _ in range(2):
                band = (band | np.roll(band, 1, 0) | np.roll(band, -1, 0)
                        | np.roll(band, 1, 1) | np.roll(band, -1, 1))
            veh = np.isin(sem, VEHICLE_TAGS)
            err = np.abs(np.log(np.clip(pred, 0.3, 80)) - log_gt)
            for key, sel in (("all", valid), ("boundary", valid & band),
                             ("interior", valid & ~band),
                             ("vehicle", valid & veh)):
                s = sums.setdefault(key, [0.0, 0])
                s[0] += float(err[sel].sum())
                s[1] += int(sel.sum())
    return {k: {"log_mae": round(v[0] / max(v[1], 1), 4), "n": v[1]}
            for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True,
                    choices=["vggt", "mapanything", "pi3"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--groupings", default="all16,percamera,center4")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    net = UnfoldNet(args.model)
    print("model", args.model, "load s", net.load_s, flush=True)
    summary = {"model": args.model, "base_da3": BASE,
               "direct_best": DIRECT_BEST[args.model],
               "variants": {}, "depth_diag": {}}

    def save():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    groupings = [g for g in args.groupings.split(",") if g]
    if args.smoke:
        for grouping in groupings:
            t0 = time.perf_counter()
            fused, scales = fuse_frame(net, RUN, KEYS[13], grouping,
                                       "none")
            pts, cols = frame_points(fused, 0.65)
            print("smoke", grouping, "ms",
                  round((time.perf_counter() - t0) * 1000),
                  "scales", [round(s, 3) for s in scales],
                  "pts", len(pts), "peak_mib", net.peak_mib,
                  flush=True)
        if args.model == "mapanything":
            fused, scales = fuse_frame(net, RUN, KEYS[13], "all16",
                                       "rays_pose")
            pts, _ = frame_points(fused, 0.65)
            print("smoke rays_pose pts", len(pts),
                  "scales", [round(s, 3) for s in scales], flush=True)
        print("SMOKE_DONE", flush=True)
        return

    # 1단계: 묶음 x 입력 방식 (고정 설정)
    stage1 = [(g, "none") for g in groupings]
    if args.model == "mapanything":
        stage1 += [(g, "rays_pose") for g in groupings
                   if g in ("all16", "percamera")]
    caches = {}
    images = {}
    for grouping, input_mode in stage1:
        key = (grouping, input_mode)
        t0 = time.perf_counter()
        caches[key] = {}
        all_scales = []
        for idx in NEEDED:
            fused, scales = fuse_frame(net, RUN, idx, grouping,
                                       input_mode)
            caches[key][idx] = fused
            all_scales += scales
        infer_med = round(statistics.median(net.infer_ms), 1)
        name = f"s1_{grouping}_{input_mode}"
        kp, _ = collect(caches[key], 0.65, "a08")
        m, imgs = evaluate(name, kp, gts, metas, "scale40_tol30", 0.5)
        m.update({"grouping": grouping, "input_mode": input_mode,
                  "conf_keep": 0.65, "accum": "a08",
                  "splat": "scale40_tol30", "ema_alpha": 0.5,
                  "scale_min_max": [round(min(all_scales), 3),
                                    round(max(all_scales), 3)],
                  "fuse_total_s": round(time.perf_counter() - t0, 1)})
        summary["variants"][name] = m
        images[name] = imgs
        summary["depth_diag"][name] = depth_diag(net, grouping,
                                                 input_mode)
        print("diag", name, json.dumps(summary["depth_diag"][name]),
              "infer_med_ms", infer_med, flush=True)
        save()

    def rank_key(name):
        # 2단계 튜닝 대상은 엣지가 무너지지 않은 묶음 중 SSIM 최고.
        # 커버리지는 2단계 격자(신뢰도/누적/렌더 크기)로 올릴 수
        # 있는 항목이라 1단계 선택에서 제외한다. (2026-12-23 수정:
        # 커버리지 게이트를 넣으면 MapAnything rays_pose 0.594가
        # all16_none 0.5824에 밀려 튜닝을 못 받는 문제 확인)
        m = summary["variants"][name]
        return (m["edge_retention_key"] >= 0.5, m["ssim_mean"])

    best_s1 = max([f"s1_{g}_{i}" for g, i in stage1], key=rank_key)
    b = summary["variants"][best_s1]
    print("BEST_S1", best_s1, b["ssim_mean"], flush=True)
    # 2단계: 같은 격자 (신뢰도 x 누적) x (렌더 x 평활)
    cache = caches[(b["grouping"], b["input_mode"])]
    for conf_keep, accum in itertools.product(
            (0.5, 0.65, 0.8, 1.0), ("cur", "a04", "a08")):
        kp, _ = collect(cache, conf_keep, accum)
        for splat, alpha in itertools.product(
                ("scale30_tol15", "scale40_tol30", "scale60_tol50"),
                (0.2, 0.5)):
            name = (f"s2_{b['grouping']}_{b['input_mode']}"
                    f"_conf{conf_keep}_{accum}_{splat}_ema{alpha}")
            m, imgs = evaluate(name, kp, gts, metas, splat, alpha)
            m.update({"grouping": b["grouping"],
                      "input_mode": b["input_mode"],
                      "conf_keep": conf_keep, "accum": accum,
                      "splat": splat, "ema_alpha": alpha})
            summary["variants"][name] = m
            images[name] = imgs
        save()
    gated = [n for n, m in summary["variants"].items()
             if m["edge_retention_disp"] >= 0.8
             and m["edge_retention_key"] >= 0.8
             and m["coverage_mean"] >= 0.85]
    best_gated = max(gated, key=lambda n:
                     summary["variants"][n]["ssim_mean"]) if gated \
        else None
    best_ssim = max(summary["variants"],
                    key=lambda n: summary["variants"][n]["ssim_mean"])
    summary["best_gated"] = best_gated
    summary["best_ssim"] = best_ssim
    summary["peak_vram_mib"] = int(net.peak_mib)
    summary["infer_ms_median"] = round(
        statistics.median(net.infer_ms), 1)
    summary["infer_calls"] = len(net.infer_ms)
    save()
    print("BEST_GATED", best_gated,
          summary["variants"][best_gated]["ssim_mean"]
          if best_gated else None, flush=True)
    print("BEST_SSIM", best_ssim,
          summary["variants"][best_ssim]["ssim_mean"], flush=True)
    media = best_gated or best_ssim
    imgs = images[media]
    mid = len(INDICES) // 2
    rows = []
    for name in [f"s1_{g}_{i}" for g, i in stage1] + [media]:
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], images[name][mid],
            f"main unfold {args.model} {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    seg = os.path.join(args.out, "frames")
    os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"main unfold {args.model} {media} frame "
                     f"{INDICES[n]}", smoothing="ego_separated")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(args.out, f"gt_vs_unfold_{args.model}_best.mp4")],
        check=True, capture_output=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
