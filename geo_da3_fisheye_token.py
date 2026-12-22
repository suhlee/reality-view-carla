#!/usr/bin/env python3
"""메인 트랙: DA3 전용 어안 토큰 학습 (2026-12-22 Lee 큐).

질문: 가상 핀홀 펼치기(16뷰) 없이 어안 4대를 DA3에 직접 넣고,
DA3 고유 카메라 토큰 슬롯(block alt_start에서 CLS를 교체하는
cam_token)에 어안 전용 학습 토큰을 붙이면 베이스(0.5753)를
넘는가. Fisheye3R 토큰은 백본 전용이라 DA3에 그대로 못 붙으므로
DA3 구조에 맞는 토큰을 새로 학습한다.

입출력 맞춤 (심층 고려):
- DA3 네이티브 입력은 (B,N,3,H,W) 다중 뷰 + 선택적 알려진
  extrinsics/intrinsics(cam_enc가 cam_token 생성). 베이스는 뷰를
  B 차원으로 독립 처리해 다중 뷰 전역 어텐션을 안 쓴다. 여기서는
  N=4 서라운드 동시 입력이 본선, B=4 독립은 대조군.
- 토큰 슬롯은 DA3가 원래 카메라 조건을 받는 자리다. 공유 토큰
  1개(768) vs 카메라별 토큰 4개(리그 정보 암묵 포함) 비교.
- 알려진 자세+핀홀 근사 intrinsics를 cam_enc에 주는 네이티브
  입력도 대조군으로 잰다 (등거리 어안은 핀홀 행렬로 표현 불가라
  근사임을 명시).
- DA3 깊이 출력은 광축 z 성분 규약이다. 어안 가장자리(theta>90)
  에서는 z가 음수가 돼 규약이 깨지므로, 학습 목표는 광선 거리로
  두고 토큰이 출력 의미를 광선 거리로 바꾸게 한다. 정렬은 베이스와
  같은 기하 지면 앵커(프레임 공통 배율)만 쓴다.
- depth_conf(네이티브 신뢰도)도 버리지 않고 상위 유지율 스윕에 쓴다.
- 학습 town15+town12(GT 깊이), 깊이 평가 town10_rain, 화면 평가
  town10_day 표시 50프레임 분리. 자차 분리, 게이트 베이스+0.01,
  엣지 80% 이상, 커버리지 0.85 이상, 사진 병행.
토큰 파일은 서버에만, GitHub 제외.
"""
import argparse, json, math, os, random, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
from da3_depth import CAMERAS, RIG, camera_axes, fisheye_rays, ground_range
from da3_multiview import decode_carla_depth
from geo_ego_separated import composite_ego_opaque, composite_sequence_opaque, coverage_with_ego
from geo_flicker import ema_sequence, label_frame
from geo_night_gap import sequence_metrics
from geo_nosem import (EGO_HALF, GROUND_Z_MAX, VOXEL, cross_correct_depths,
                       ego_matrix, geometric_anchor_mask, load_meta, render,
                       warmup_splat_kernel)
from geo_slerp import display_sequence
from geo_splat import edge_f1
from geo_video import _load_gt, _load_meta, is_keyframe
import geo_nosem
for _name, _scale, _tol in [("scale40_tol30", 4.0, 3.0),
                            ("scale50_tol40", 5.0, 4.0),
                            ("scale60_tol50", 6.0, 5.0)]:
    geo_nosem._SPLAT_MODE_PARAMS[_name] = (
        geo_nosem.DEFAULT_SPLAT_CAP, geo_nosem.DEFAULT_SPLAT_PREAGG,
        geo_nosem.DEFAULT_SPLAT_KERNEL, _scale, _tol)
    if _name not in geo_nosem.SPLAT_MODE_CHOICES:
        geo_nosem.SPLAT_MODE_CHOICES += (_name,)

RUN = "geo-night-ped-data/town10_day"
INDICES = list(range(20, 119, 2))
KEYS = [INDICES[n] for n in range(len(INDICES)) if is_keyframe(n, len(INDICES))]
ACCUM = {"cur": (0,), "a04": (0, -4, -8), "a08": (0, -4, -8, -12, -16)}
NEEDED = sorted({k + o for k in KEYS for offs in ACCUM.values()
                 for o in offs if k + o >= 0})
BASE = {"ssim": 0.5753, "edge_disp": 0.1064, "edge_key": 0.1782}
COV_FLOOR = 0.85
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
W_IN, H_IN = 644, 364          # patch14 배수, 어안 비율 근사
TW, TH = 640, 360              # 점구름 깊이 해상도 (베이스와 동일)


def load_frame(frame_dir, torch, with_gt=False):
    imgs, gts = [], []
    for cam in CAMERAS:
        img = Image.open(os.path.join(frame_dir, f"{cam}.png")).convert("RGB")
        arr = np.asarray(img.resize((W_IN, H_IN), Image.BILINEAR)).astype(np.float32) / 255.0
        imgs.append(((arr - MEAN) / STD).transpose(2, 0, 1))
        if with_gt:
            gt = decode_carla_depth(np.asarray(Image.open(
                os.path.join(frame_dir, f"{cam}_depth.png")).convert("RGB")))
            gt = np.asarray(Image.fromarray(gt.astype(np.float32)).resize(
                (W_IN, H_IN), Image.NEAREST))
            gts.append(gt)
    x = torch.from_numpy(np.stack(imgs))[None].cuda()   # (1,4,3,H,W)
    return x, (torch.from_numpy(np.stack(gts)).cuda() if with_gt else None)


def theta_map():
    _, theta = fisheye_rays(W_IN, H_IN)
    return theta.astype(np.float32)


THETA = theta_map()


def known_pose(torch):
    """알려진 리그 자세 w2c + 등거리 초점 핀홀 근사 intrinsics."""
    exts, ixts = [], []
    f_px = (H_IN / 2.0) / math.radians(95.0)
    for cam in CAMERAS:
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        rot = np.stack([r, -u, f])              # x right, y down, z fwd
        pos = np.array(RIG[cam]["pos"], np.float64)
        ext = np.eye(4); ext[:3, :3] = rot; ext[:3, 3] = -rot @ pos
        exts.append(ext)
        ixts.append([[f_px, 0, W_IN / 2], [0, f_px, H_IN / 2], [0, 0, 1]])
    return (torch.tensor(np.stack(exts)[None], dtype=torch.float32).cuda(),
            torch.tensor(np.stack(ixts)[None], dtype=torch.float32).cuda())


class Da3Token:
    def __init__(self):
        import torch
        from depth_anything_3.api import DepthAnything3
        self.torch = torch
        t0 = time.time()
        self.api = DepthAnything3.from_pretrained(
            os.path.join(ROOT, "da3-weights/DA3-BASE")).cuda()
        self.net = self.api.model
        self.load_s = round(time.time() - t0, 1)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.orig_cam_token = self.net.backbone.pretrained.camera_token.detach().clone()
        self.ext, self.ixt = known_pose(torch)

    def forward(self, x, mode, token=None):
        """mode: none|pose|shared|percam|indep. 반환 depth,conf (4,H,W)."""
        torch = self.torch
        if mode == "indep":
            xx = x[0][:, None]                       # (4,1,3,H,W)
            out = self.net(xx)
            return out["depth"][:, 0], out["depth_conf"][:, 0]
        if mode == "pose":
            out = self.net(x, self.ext, self.ixt)
            return out["depth"][0], out["depth_conf"][0]
        if mode in ("shared", "percam"):
            # 네이티브 cam_token 슬롯에 학습 토큰 주입. backbone이
            # kwargs cam_token을 받아 alt_start에서 CLS와 교체한다.
            # DepthAnything3Net.forward는 extrinsics가 있을 때만
            # cam_token을 만들므로, backbone+head를 직접 호출한다.
            if mode == "shared":
                cam_token = token.expand(1, 4, -1)
            else:
                cam_token = token[None]
            feats, _ = self.net.backbone(x, cam_token=cam_token)
            out = self.net._process_depth_head(feats, H_IN, W_IN)
            return out["depth"][0], out["depth_conf"][0]
        out = self.net(x)
        return out["depth"][0], out["depth_conf"][0]


def depth_loss(pred, gt, torch, grad_w=0.0):
    valid = (gt > 0.5) & (gt < 50) & torch.isfinite(pred) & (pred > 0)
    idx = valid.flatten().nonzero()[:, 0]
    if len(idx) > 80000:
        idx = idx[torch.randperm(len(idx), device=idx.device)[:80000]]
    d = torch.log(pred.flatten()[idx]) - torch.log(gt.flatten()[idx])
    d = d - d.median()
    loss = d.abs().mean()
    if grad_w > 0:
        lp, lg = torch.log(pred.clamp_min(1e-3)), torch.log(gt.clamp_min(1e-3))
        m = valid[:, :-1] & valid[:, 1:]
        loss = loss + grad_w * ((lp[:, 1:] - lp[:, :-1])
                                - (lg[:, 1:] - lg[:, :-1]))[m].abs().mean()
    return loss


def eval_depth(net, mode, token, frames):
    torch = net.torch
    net.net.eval(); rows = []
    with torch.no_grad():
        for fd in frames:
            x, gt = load_frame(fd, torch, with_gt=True)
            pred, _ = net.forward(x, mode, token)
            p, g = pred.cpu().numpy(), gt.cpu().numpy()
            valid = (g > 0.5) & (g < 50) & np.isfinite(p) & (p > 0)
            d = np.log(p[valid]) - np.log(g[valid]); d = d - np.median(d)
            row = {"log_mae": float(np.abs(d).mean())}
            for lo, hi, name in [(0, 60, "c60"), (60, 85, "c85"),
                                 (85, 95, "c95"), (95, 180, "edge")]:
                m = valid & (np.degrees(THETA)[None] >= lo) & (np.degrees(THETA)[None] < hi)
                if m.sum() > 100:
                    dd = np.log(p[m]) - np.log(g[m]); dd = dd - np.median(np.log(p[valid]) - np.log(g[valid]))
                    row[name] = float(np.abs(dd).mean())
            rows.append(row)
    net.net.train()
    return {k: round(statistics.mean([r[k] for r in rows if k in r]), 4)
            for k in rows[0]}


def train_token(net, mode, steps, lr, train_frames, grad_w=0.0, seed=0):
    torch = net.torch
    torch.manual_seed(seed); random.seed(seed)
    init = net.orig_cam_token[0, 1].clone()          # src 토큰에서 시작
    if mode == "shared":
        token = torch.nn.Parameter(init[None].clone())
    else:
        token = torch.nn.Parameter(init[None].repeat(4, 1).clone())
    opt = torch.optim.AdamW([token], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    order = train_frames[:]; random.shuffle(order)
    losses, t0 = [], time.time()
    net.net.train()
    for step in range(1, steps + 1):
        fd = order[(step - 1) % len(order)]
        x, gt = load_frame(fd, torch, with_gt=True)
        pred, _ = net.forward(x, mode, token)
        loss = depth_loss(pred, gt, torch, grad_w)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([token], 1.0)
        opt.step(); sched.step(); losses.append(float(loss))
        if step % 100 == 0:
            print(mode, "lr", lr, "step", step, "loss",
                  round(statistics.mean(losses[-100:]), 4),
                  "peakMiB", torch.cuda.max_memory_allocated() // 1048576,
                  "s", round(time.time() - t0), flush=True)
    return token.detach(), {"loss_first100": round(statistics.mean(losses[:100]), 4),
                             "loss_last100": round(statistics.mean(losses[-100:]), 4),
                             "train_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------ 화면 평가
DIRS = {}
for _cam in CAMERAS:
    _local, _ = fisheye_rays(TW, TH)
    _f, _r, _u = camera_axes(RIG[_cam]["pitch"], RIG[_cam]["yaw"])
    DIRS[_cam] = (_local[..., 0:1] * _f + _local[..., 1:2] * _r
                  + _local[..., 2:3] * _u).reshape(-1, 3).astype(np.float32)
RGB = {}
META = {}


def ground_scale(depths):
    """기하 지면 앵커 프레임 공통 배율 (베이스와 같은 규칙)."""
    ratios = []
    for i, cam in enumerate(CAMERAS):
        gt_t, _, _ = ground_range(cam, TW, TH)
        mask = geometric_anchor_mask(depths[i], np.ones_like(depths[i]), gt_t)
        if mask.sum() > 50:
            ratios.append(np.median(gt_t[mask] / depths[i][mask]))
    return float(np.median(ratios)) if ratios else 1.0


def predict_screen(net, mode, token):
    """필요 프레임 깊이+신뢰도 캐시. 반환 cache, 프레임당 추론 ms."""
    torch = net.torch
    cache, ms = {}, []
    net.net.eval()
    with torch.no_grad():
        for idx in NEEDED:
            fd = os.path.join(ROOT, RUN, f"frame_{idx:06d}")
            x, _ = load_frame(fd, torch)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pred, conf = net.forward(x, mode, token)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
            d = np.stack([np.asarray(Image.fromarray(
                pred[i].cpu().numpy()).resize((TW, TH), Image.BILINEAR))
                for i in range(4)]).astype(np.float32)
            c = np.stack([np.asarray(Image.fromarray(
                conf[i].cpu().numpy()).resize((TW, TH), Image.BILINEAR))
                for i in range(4)]).astype(np.float32)
            scale = ground_scale(d)
            cache[idx] = {"depth": d * scale, "conf": c, "scale": scale}
    return cache, round(statistics.median(ms), 1)


def frame_points(cache, idx, conf_keep=1.0):
    entry = cache[idx]
    depths = {cam: entry["depth"][i] for i, cam in enumerate(CAMERAS)}
    depths, _ = cross_correct_depths(depths, "cross_mean")
    pts_list, col_list = [], []
    for i, cam in enumerate(CAMERAS):
        depth = depths[cam]
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 80.0)
        if conf_keep < 1.0:
            conf = entry["conf"][i]
            thr = np.quantile(conf[np.isfinite(conf)], 1 - conf_keep)
            valid &= conf >= thr
        pts = (np.array(RIG[cam]["pos"], np.float32)[None, :]
               + DIRS[cam][valid.ravel()] * depth[valid, None])
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        pts_list.append(pts[keep])
        col_list.append(RGB[(idx, cam)][valid][keep])
    return np.concatenate(pts_list), np.concatenate(col_list)


def collect(cache, conf_keep, accum_name):
    import torch
    import torch.nn.functional as F
    frame_cache = {}

    def fp(idx):
        if idx not in frame_cache:
            p, c = frame_points(cache, idx, conf_keep)
            frame_cache[idx] = (
                torch.as_tensor(np.ascontiguousarray(p), device="cuda"),
                torch.as_tensor(np.ascontiguousarray(c), device="cuda"))
        return frame_cache[idx]

    key_points, collect_ms = [], []
    for index in KEYS:
        t0 = time.perf_counter()
        cur_pts, cur_cols = fp(index)
        pts_list, col_list = [cur_pts], [cur_cols]
        cell = torch.clamp(torch.floor(cur_pts / VOXEL).long() + 256, 0, 511)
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
            if idx < 0 or idx not in META:
                continue
            pts, cols = fp(idx)
            r_from, t_from = ego_matrix(META[idx])
            matrix = torch.as_tensor((r_from.T @ r_to).astype(np.float32), device="cuda")
            offset = torch.as_tensor(((t_from - t_to) @ r_to).astype(np.float32), device="cuda")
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
            pts_list.append(pts[keep]); col_list.append(cols[keep])
        torch.cuda.synchronize()
        key_points.append((torch.cat(pts_list), torch.cat(col_list)))
        collect_ms.append((time.perf_counter() - t0) * 1000)
    return key_points, collect_ms


def evaluate(name, key_points, collect_ms, infer_ms, gts, metas, splat_mode, alpha):
    renders, zbufs, covs = [None] * len(INDICES), [None] * len(INDICES), [None] * len(INDICES)
    render_ms, f1s, ki = [], [], 0
    for n, index in enumerate(INDICES):
        if not is_keyframe(n, len(INDICES)):
            continue
        points, colors = key_points[ki]; ki += 1
        t0 = time.perf_counter()
        img, cov, zbuf = render(points, colors, modes=("soft_r2",),
                                return_zbuf=True, ego_brightness=1.0,
                                splat_mode=splat_mode, ego=False)["soft_r2"]
        render_ms.append((time.perf_counter() - t0) * 1000)
        renders[n], zbufs[n], covs[n] = img, zbuf, cov
        f1s.append(edge_f1(composite_ego_opaque(img), gts[n]))
    seq, holes = display_sequence(renders, zbufs, metas, "slerp2")
    imgs = composite_sequence_opaque(ema_sequence(seq, alpha))
    coverages = list(covs); hole_iter = iter(holes)
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            coverages[n] = 1.0 - next(hole_iter)
    coverages = [coverage_with_ego(c) for c in coverages]
    # 키프레임 시간 = 새 프레임 깊이 추론 + 구성 + 렌더 (누적 과거는 캐시)
    elapsed = [infer_ms + c + r for c, r in zip(collect_ms, render_ms)]
    m = sequence_metrics(imgs, gts, coverages, elapsed)
    m.pop("rows", None)
    m["edge_f1"] = round(float(np.mean([edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
    m["edge_f1_key"] = round(float(np.mean(f1s)), 4)
    m["edge_retention_disp"] = round(m["edge_f1"] / BASE["edge_disp"], 4)
    m["edge_retention_key"] = round(m["edge_f1_key"] / BASE["edge_key"], 4)
    m["delta_ssim_vs_base"] = round(m["ssim_mean"] - BASE["ssim"], 4)
    m["gate_pass"] = bool(m["delta_ssim_vs_base"] >= 0.01
                          and m["edge_retention_disp"] >= 0.8
                          and m["edge_retention_key"] >= 0.8
                          and m["coverage_mean"] >= COV_FLOOR)
    m["infer_ms"] = infer_ms
    m["keyframe_ms_median"] = round(statistics.median(elapsed), 1)
    print(name, json.dumps(m), flush=True)
    return m, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--tune-only", action="store_true",
                    help="기존 summary/token으로 튜닝·미디어만 재실행")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("splat warmup", warmup_splat_kernel(), flush=True)
    for idx in NEEDED:
        META[idx] = load_meta(os.path.join(ROOT, RUN, f"frame_{idx:06d}"))
        for cam in CAMERAS:
            RGB[(idx, cam)] = np.asarray(Image.open(os.path.join(
                ROOT, RUN, f"frame_{idx:06d}", f"{cam}.png")).convert("RGB")
                .resize((TW, TH), Image.BILINEAR))
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]

    def frames(run, lo, hi, stride):
        base = os.path.join(ROOT, "geo-nosem-data", run)
        return [os.path.join(base, f"frame_{i:06d}")
                for i in range(lo, hi, stride)
                if os.path.isdir(os.path.join(base, f"frame_{i:06d}"))]
    train_frames = frames("town15_clear", 0, 500, 5) + frames("town12_clear", 0, 80, 2)
    eval_frames = frames("town10_rain", 0, 500, 25)
    print("train", len(train_frames), "eval_depth", len(eval_frames), flush=True)

    net = Da3Token()
    print("load_s", net.load_s, "peakMiB",
          net.torch.cuda.max_memory_allocated() // 1048576, flush=True)
    summary = {"base": BASE, "steps": args.steps, "input": [W_IN, H_IN],
               "train_frames": len(train_frames), "variants": {}}
    if args.tune_only:
        with open(os.path.join(args.out, "summary.json")) as fh:
            summary = json.load(fh)
    images = {}

    def run_variant(name, mode, token=None, extra=None):
        cache, infer_ms = predict_screen(net, mode, token)
        scales = [cache[i]["scale"] for i in NEEDED]
        kp, cms = collect(cache, 1.0, "a04")
        m, imgs = evaluate(name, kp, cms, infer_ms, gts, metas,
                           "scale30_tol15", 0.5)
        m["depth_eval"] = eval_depth(net, mode, token, eval_frames)
        m["scale_median"] = round(float(np.median(scales)), 4)
        m["scale_iqr"] = round(float(np.percentile(scales, 75)
                                     - np.percentile(scales, 25)), 4)
        if extra:
            m.update(extra)
        summary["variants"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return cache, m

    if args.tune_only:
        # 미디어용 대조군 재렌더 + 최고 토큰 로드 (재학습 없음)
        run_variant("direct_none", "none")
        run_variant("direct_pose", "pose")
        best_name = "percam_lr1e3"
        token = net.torch.load(os.path.join(
            args.out, f"token_{best_name}.pt")).cuda()
        best_cache, _ = run_variant(best_name, "percam", token)
    else:
        # 대조군: 토큰 없음(서라운드/독립), 알려진 자세 네이티브 입력
        run_variant("direct_none", "none")
        run_variant("direct_indep", "indep")
        run_variant("direct_pose", "pose")
        # 학습 토큰: 공유 vs 카메라별, 같은 스텝. lr은 토큰 768개라
        # VGGT 토큰(3.4M, lr1e-3)보다 크게 3e-3, 대조로 1e-3도.
        best_cache, best_name = None, None
        for name, mode, lr, gw in [("shared_lr3e3", "shared", 3e-3, 0.0),
                                   ("percam_lr3e3", "percam", 3e-3, 0.0),
                                   ("percam_lr1e3", "percam", 1e-3, 0.0),
                                   ("percam_grad", "percam", 3e-3, 0.5)]:
            token, info = train_token(net, mode, args.steps, lr, train_frames, gw)
            net.torch.save(token.cpu(), os.path.join(args.out, f"token_{name}.pt"))
            cache, m = run_variant(name, mode, token,
                                   {"lr": lr, "grad_w": gw, **info})
            if best_name is None or m["ssim_mean"] > summary["variants"][best_name]["ssim_mean"]:
                best_cache, best_name = cache, name

    # 최고 토큰 렌더·누적·평활·신뢰도 튜닝 (모델별 재튜닝 원칙)
    infer_ms = summary["variants"][best_name]["infer_ms"]
    for conf_keep, splat, accum, alpha in [
            (1.0, "scale40_tol30", "a04", 0.5),
            (1.0, "scale50_tol40", "a04", 0.5),
            (1.0, "scale60_tol50", "a08", 0.35),
            (1.0, "scale30_tol15", "cur", 0.5),
            (1.0, "scale30_tol15", "a08", 0.5),
            (1.0, "scale30_tol15", "a04", 0.35),
            (1.0, "scale40_tol30", "a08", 0.35),
            (0.65, "scale30_tol15", "a04", 0.5),
            (0.5, "scale40_tol30", "a08", 0.35),
            (0.8, "scale30_tol15", "a04", 0.5)]:
        name = f"{best_name}_conf{conf_keep}_{splat}_{accum}_ema{alpha}"
        kp, cms = collect(best_cache, conf_keep, accum)
        m, imgs = evaluate(name, kp, cms, infer_ms, gts, metas, splat, alpha)
        summary["variants"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

    summary["best"] = max(summary["variants"],
                          key=lambda k: summary["variants"][k]["ssim_mean"])
    summary["peak_vram_mib"] = int(net.torch.cuda.max_memory_allocated() // 1048576)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v["ssim_mean"] for k, v in
                                 summary["variants"].items()}), flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name in ["direct_none", "direct_pose", best_name, summary["best"]]:
        if name in images and name not in [r[0] for r in rows]:
            m = summary["variants"][name]
            rows.append((name, label_frame(
                gts[mid], images[name][mid],
                f"main da3-fisheye-token {name} SSIM {m['ssim_mean']} "
                f"edge {m['edge_f1']} cov {m['coverage_mean']}",
                smoothing="ego_separated")))
    Image.fromarray(np.vstack([r[1] for r in rows])).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name in {best_name, summary["best"]}:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main da3-token {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(args.out, f"gt_vs_{name}.mp4")],
                       check=True, capture_output=True)
    print("DONE best", summary["best"], flush=True)


if __name__ == "__main__":
    main()
