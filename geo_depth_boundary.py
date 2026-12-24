#!/usr/bin/env python3
"""메인 트랙: 깊이 경계 혼합(de-mixing) 실험 (2026-12-23).

맥락: 본선 어안4 -> 가상 핀홀 펼치기 16뷰 -> DA3 깊이 ->
뷰 합성(log 가중평균) -> 인접 카메라 교차 보정(log 평균) ->
점구름 -> 3DGS 가우시안 헤드, 최고 SSIM 0.6041.
로그 152~157에서 점 선별/분리/위치보정/교차 필터가 전부
무이득이었고, 병목은 깊이가 틀린 점이 3D에서 퍼지는 것이다.

가설: 경계 혼합이 세 곳에서 생긴다.
 1) 뷰 합성: 같은 어안 픽셀에 겹치는 펼친 뷰들의 깊이를
    log 평균하면, 전경/배경이 갈리는 경계에서 중간 깊이
    (어느 표면에도 없는 flying pixel)가 만들어진다.
 2) 교차 보정: 인접 카메라 워핑 깊이와 log 평균하면 같은
    혼합이 카메라 경계에서 반복된다.
 3) DA3 깊이 자체의 경계 번짐(process_res 336 업샘플).

변형(재학습 없음, 기존 최고 헤드 그대로, 추론 전용):
 base_best          기존 최고 재현 (뷰 log평균 + 교차 log평균)
 rule_base          헤드 없음 규칙 렌더 재현
 cross_none         교차 보정 끔
 cross_median       교차 log 중앙값
 cross_gate010/020  인접 깊이가 자기와 log 차이 0.10/0.20
                    이내일 때만 평균에 포함 (경계 보존)
 view_median        뷰 합성을 목표 픽셀별 중앙값으로
 view_gate015       뷰 합성에서 중앙값과 log 차이 0.15 초과
                    기여를 빼고 가중평균
 view_median_cross_gate010  둘 결합
 post_median3       합성+교차 후 log 깊이 3x3 중앙값
 post_bilateral     색+깊이 경계 보존 양방향 필터 5x5
 post_snap_near     깊이 기울기 큰 픽셀을 3x3 최소(전경)로
 post_snap_far      깊이 기울기 큰 픽셀을 3x3 최대(배경)로
 post_snap_bilateral  먼 쪽 스냅 후 양방향 필터 (2026-12-24 조합)
 post_bilateral_snap  양방향 필터 후 먼 쪽 스냅 (순서 대조)

진단: town15_clear 정답 깊이로 전체/경계 띠/내부/차량 픽셀
log MAE·AbsRel을 변형별로 잰다(화면 평가 town10_day와 분리).
게이트: 최고 0.6041 대비 SSIM +0.01, 엣지 유지 80%+,
커버리지 0.85+, 사진 확인.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from da3_depth import CAMERAS
from da3_multiview import decode_carla_depth
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
from geo_nosem import warmup_splat_kernel, points_from_depths_gpu, \
    _cross_geometry, CROSS_NEIGHBORS
from geo_3dgs_render import build_gaussians
from geo_ego_separated import filter_ego_points
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN, VEHICLE_TAGS
from geo_cand_offset_expand import CandHead, make_gs, sample_dino

# (fusion, cross, post, head)
VARIANTS = {
    "rule_base": ("mean", "mean", "none", False),
    "base_best": ("mean", "mean", "none", True),
    "cross_none": ("mean", "none", "none", True),
    "cross_median": ("mean", "median", "none", True),
    "cross_gate010": ("mean", "gate010", "none", True),
    "cross_gate020": ("mean", "gate020", "none", True),
    "view_median": ("median", "mean", "none", True),
    "view_gate015": ("gate015", "mean", "none", True),
    "view_median_cross_gate010": ("median", "gate010", "none", True),
    "post_median3": ("mean", "mean", "median3", True),
    "post_bilateral": ("mean", "mean", "bilateral", True),
    "post_snap_near": ("mean", "mean", "snap_near", True),
    "post_snap_far": ("mean", "mean", "snap_far", True),
    "cross_gate005": ("mean", "gate005", "none", True),
    "cross_gate015": ("mean", "gate015", "none", True),
    "cross_gate030": ("mean", "gate030", "none", True),
    "view_gate015_cross_gate010": ("gate015", "gate010", "none", True),
    "post_bilateral_cross_gate010": ("mean", "gate010",
                                     "bilateral", True),
    "post_median3_cross_gate010": ("mean", "gate010",
                                   "median3", True),
    # 2026-12-24 조합 분리 검증: 단일과 같은 파라미터, 순서만 변수
    "post_snap_bilateral": ("mean", "mean", "snap_bilateral", True),
    "post_bilateral_snap": ("mean", "mean", "bilateral_snap", True),
}


def segment_median(torch, lin, vals, n_target):
    """목표 픽셀별 기여 중앙값. lin/vals는 유효 기여만."""
    order = torch.argsort(lin, stable=True)
    lin_s, val_s = lin[order], vals[order]
    counts = torch.bincount(lin_s, minlength=n_target)
    starts = torch.zeros(n_target, dtype=torch.int64, device="cuda")
    starts[1:] = torch.cumsum(counts, 0)[:-1]
    mid = starts + (counts - 1) // 2
    med = torch.full((n_target,), float("nan"), device="cuda")
    ok = counts > 0
    med[ok] = val_s[mid[ok].clamp(max=len(val_s) - 1)]
    return med, counts


def fused_depth_variant(da3, frame_dir, fusion):
    """Da3DepthMode.fused_depths_batched_tensors와 같되 합성 방식 교체.

    반환 (합성 깊이 (4,360,640), 색상 축소본 (4,360,640,3) uint8).
    """
    torch = da3.torch
    import torch.nn.functional as F
    from da3_multiview import TARGET_H, TARGET_W
    names = list(CAMERAS)
    if hasattr(da3, "preload_frame"):
        da3.preload_frame(frame_dir)
    imgs, img_shape = [], None
    for name in names:
        x = da3._img_gpu_cache.pop((da3.night_tone, frame_dir, name),
                                   None)
        if x is None:
            img = da3._img_cache.pop((frame_dir, name), None)
            if img is None:
                img = np.asarray(Image.open(os.path.join(
                    frame_dir, f"{name}.png")).convert("RGB"))
            x = torch.from_numpy(np.ascontiguousarray(img)).cuda()
        img_shape = tuple(x.shape)
        imgs.append(x)
    batch_img = torch.stack(imgs).permute(0, 3, 1, 2).float()
    small = F.interpolate(batch_img, size=(TARGET_H, TARGET_W),
                          mode="bilinear", align_corners=False,
                          antialias=True)
    small_t = (small.permute(0, 2, 3, 1).round().clamp(0, 255)
               .to(torch.uint8).contiguous())
    todo = [n for n in names
            if (da3.night_tone, frame_dir, n) not in da3._gpu_preds]
    if todo:
        da3._batch_predict(frame_dir, todo)
    preds = torch.cat([da3._gpu_preds.pop((da3.night_tone, frame_dir,
                                            n)) for n in names], dim=0)
    geom = da3._batched_geometry(img_shape)
    masks, indep_a, indep_b = da3._anchor_align_batched(preds, geom)
    theta = da3._joint_batched(preds, geom, masks, indep_a, indep_b)
    n_cam, n_view = len(names), len(da3.views)
    a_all = theta[:, 0::2].reshape(-1)
    b_all = theta[:, 1::2].reshape(-1)
    depth = ((a_all[:, None, None] * preds + b_all[:, None, None])
             / torch.clamp(geom["cos"], min=0.05))
    valid = (depth > 0.1) & (depth < 60) & torch.isfinite(depth)
    weight = torch.where(valid.reshape(n_cam * n_view, -1),
                         geom["fuse_weight"].float(),
                         torch.zeros_like(geom["fuse_weight"],
                                          dtype=torch.float32))
    log_d = torch.where(valid, torch.log(torch.clamp(depth, min=1e-9)),
                        torch.zeros_like(depth)).reshape(
                            n_cam * n_view, -1).float()
    cam_offset = (torch.arange(n_cam, device="cuda")
                  .repeat_interleave(n_view) * (TARGET_H * TARGET_W))
    lin = (geom["fuse_lin"] + cam_offset[:, None]).reshape(-1)
    n_target = n_cam * TARGET_H * TARGET_W
    if fusion == "mean":
        acc = torch.zeros(n_target, device="cuda")
        wsum = torch.zeros(n_target, device="cuda")
        acc.index_add_(0, lin, (weight * log_d).reshape(-1))
        wsum.index_add_(0, lin, weight.reshape(-1))
        fused = torch.full((n_target,), float("nan"), device="cuda")
        ok = wsum > 0
        fused[ok] = torch.exp(acc[ok] / wsum[ok])
    else:
        w_flat = weight.reshape(-1)
        sel = w_flat > 0
        med, _ = segment_median(torch, lin[sel],
                                log_d.reshape(-1)[sel], n_target)
        if fusion == "median":
            fused = torch.exp(med)
        elif fusion == "gate015":
            keep = sel & (torch.abs(log_d.reshape(-1)
                                    - med[lin]) <= 0.15)
            acc = torch.zeros(n_target, device="cuda")
            wsum = torch.zeros(n_target, device="cuda")
            acc.index_add_(0, lin[keep],
                           (w_flat[keep] * log_d.reshape(-1)[keep]))
            wsum.index_add_(0, lin[keep], w_flat[keep])
            fused = torch.full((n_target,), float("nan"),
                               device="cuda")
            ok = wsum > 0
            fused[ok] = torch.exp(acc[ok] / wsum[ok])
            # 게이트로 전부 빠진 픽셀은 중앙값으로 메운다
            miss = ~ok & torch.isfinite(med)
            fused[miss] = torch.exp(med[miss])
        else:
            raise ValueError(fusion)
    return fused.reshape(n_cam, TARGET_H, TARGET_W), small_t


def cross_variant(torch, depth_t, mode):
    """교차 보정 변형. geo_nosem.cross_correct_depths_gpu 확장판."""
    if mode == "none":
        return depth_t, 0.0
    n_cam, h, w = depth_t.shape
    geom = _cross_geometry(h, w)
    cam_index = {name: i for i, name in enumerate(CAMERAS)}
    pairs = [(cam_index[src], cam_index[dst])
             for dst in CAMERAS for src in CROSS_NEIGHBORS[dst]]
    src_idx = torch.tensor([p[0] for p in pairs], device="cuda")
    dst_idx = torch.tensor([p[1] for p in pairs], device="cuda")
    src_depth = depth_t[src_idx].reshape(len(pairs), -1)
    pts = (geom["pos"][src_idx][:, None, :]
           + geom["dirs"][src_idx] * src_depth[:, :, None])
    rel = pts - geom["pos"][dst_idx][:, None, :]
    dist = torch.linalg.norm(rel, dim=2)
    local = torch.einsum(
        "pni,pji->pnj", rel / dist[:, :, None].clamp(min=1e-9),
        geom["axes"][dst_idx])
    theta = torch.acos(local[:, :, 0].clamp(-1, 1))
    f_px = (h / 2.0) / math.radians(190.0 / 2.0)
    rho = f_px * theta
    sin_t = torch.sin(theta)
    scale = torch.where(sin_t > 1e-9,
                        rho / sin_t.clamp(min=1e-9),
                        torch.zeros_like(rho))
    px = torch.round(w / 2.0 + scale * local[:, :, 1]).long()
    py = torch.round(h / 2.0 - scale * local[:, :, 2]).long()
    inside = ((px >= 0) & (px < w) & (py >= 0) & (py < h)
              & torch.isfinite(src_depth)
              & (src_depth > 0.3) & (src_depth < 80.0)
              & (dist > 0.3) & (dist < 80.0))
    buf = torch.full((len(pairs) * h * w,), float("inf"),
                     dtype=torch.float32, device="cuda")
    pair_offset = (torch.arange(len(pairs), device="cuda")
                   * (h * w))[:, None]
    lin = (pair_offset + py * w + px)[inside]
    buf.scatter_reduce_(0, lin, dist[inside], reduce="amin",
                        include_self=True)
    warps = buf.reshape(n_cam, 2, h, w)
    cand = torch.cat([depth_t[:, None], warps], dim=1)  # (4,3,H,W)
    valid = torch.isfinite(cand) & (cand > 0.3) & (cand < 80.0)
    log_cand = torch.where(valid, torch.log(cand.clamp(min=0.3)),
                           torch.full_like(cand, float("nan")))
    if mode == "mean":
        reduced = torch.nanmean(log_cand, dim=1)
    elif mode == "median":
        reduced = torch.nanmedian(log_cand, dim=1).values
    elif mode.startswith("gate"):
        thr = float(mode[4:]) / 100.0
        own = log_cand[:, 0:1]
        keep = valid.clone()
        keep[:, 1:] = valid[:, 1:] & \
            (torch.abs(log_cand[:, 1:] - own) <= thr)
        gated = torch.where(keep, log_cand,
                            torch.full_like(log_cand, float("nan")))
        reduced = torch.nanmean(gated, dim=1)
    else:
        raise ValueError(mode)
    reduced = torch.exp(reduced)
    ok = torch.isfinite(reduced) & torch.isfinite(depth_t)
    out = torch.where(ok, reduced, depth_t)
    return out, float(ok.float().mean())


def post_variant(torch, depth_t, rgb_t, mode):
    """합성+교차 후 깊이 지도 후처리 (4,H,W).

    조합 모드는 단일 모드를 같은 파라미터로 순서만 바꿔 적용한다.
    snap_bilateral: 경계 픽셀을 먼저 배경 쪽으로 붙인 뒤, 색·깊이
    경계를 보존하며 다듬는다. bilateral_snap: 먼저 다듬으면 경계
    기울기가 줄어 스냅 대상 자체가 줄 수 있어 순서 대조로 둔다.
    """
    if mode == "none":
        return depth_t
    if mode == "snap_bilateral":
        return post_variant(torch, post_variant(
            torch, depth_t, rgb_t, "snap_far"), rgb_t, "bilateral")
    if mode == "bilateral_snap":
        return post_variant(torch, post_variant(
            torch, depth_t, rgb_t, "bilateral"), rgb_t, "snap_far")
    import torch.nn.functional as F
    valid = torch.isfinite(depth_t) & (depth_t > 0.3) & (depth_t < 80)
    log_d = torch.where(valid, torch.log(depth_t.clamp(min=0.3)),
                        torch.zeros_like(depth_t))
    x = log_d[:, None]  # (4,1,H,W)
    if mode == "median3":
        patches = F.unfold(F.pad(x, (1, 1, 1, 1), mode="replicate"),
                           3)  # (4,9,HW)
        med = patches.median(dim=1).values.reshape_as(depth_t)
        out = torch.exp(med)
    elif mode in ("snap_near", "snap_far"):
        patches = F.unfold(F.pad(x, (1, 1, 1, 1), mode="replicate"),
                           3)
        lo = patches.min(dim=1).values.reshape_as(depth_t)
        hi = patches.max(dim=1).values.reshape_as(depth_t)
        grad = hi - lo
        target = lo if mode == "snap_near" else hi
        out = torch.exp(torch.where(grad > 0.15, target, log_d))
    elif mode == "bilateral":
        # 5x5 joint bilateral: 공간/깊이/색 가중
        rgb = rgb_t.permute(0, 3, 1, 2).float() / 255.0
        xp = F.pad(x, (2, 2, 2, 2), mode="replicate")
        rp = F.pad(rgb, (2, 2, 2, 2), mode="replicate")
        acc = torch.zeros_like(x)
        wsum = torch.zeros_like(x)
        for dy in range(5):
            for dx in range(5):
                xs = xp[:, :, dy:dy + x.shape[2], dx:dx + x.shape[3]]
                rs = rp[:, :, dy:dy + x.shape[2], dx:dx + x.shape[3]]
                spatial = math.exp(-((dx - 2) ** 2 + (dy - 2) ** 2)
                                   / (2 * 1.5 ** 2))
                wd = torch.exp(-((xs - x) ** 2) / (2 * 0.08 ** 2))
                wc = torch.exp(-((rs - rgb) ** 2).sum(1, keepdim=True)
                               / (2 * 0.15 ** 2))
                wgt = spatial * wd * wc
                acc += wgt * xs
                wsum += wgt
        out = torch.exp(acc / wsum.clamp(min=1e-9))[:, 0]
    else:
        raise ValueError(mode)
    return torch.where(valid, out, depth_t)


def depth_for_variant(da3, torch, frame_dir, spec):
    fusion, cross, post, _ = spec
    depth_t, rgb_t = fused_depth_variant(da3, frame_dir, fusion)
    depth_t, frac = cross_variant(torch, depth_t, cross)
    depth_t = post_variant(torch, depth_t, rgb_t, post)
    return depth_t, rgb_t, frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--depth-diag-frames", type=int, default=13)
    ap.add_argument("--best-weights", default=os.path.expanduser(
        "~/carla-work/sidecar-rescue-out/"
        "head_exp2400_amp025_reg003.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    summary = {"variants": {}, "depth_diag": {}}

    def save_summary():
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    da3 = make_depth_src("da3", A())
    names = [n for n in args.variants.split(",") if n in VARIANTS]
    eval_keys = KEYS[:args.limit_eval] if args.limit_eval else KEYS

    # ---- 진단: town15 정답 깊이 (경계 띠/내부/차량)
    if args.depth_diag_frames > 0:
        diag_idx = list(range(0, 501, 40))[:args.depth_diag_frames]
        agg = {}
        for name in names:
            spec = VARIANTS[name]
            sums = {}
            for idx in diag_idx:
                fd = os.path.join(ROOT, "geo-nosem-data/town15_clear",
                                  f"frame_{idx:06d}")
                if not os.path.isdir(fd):
                    continue
                depth_t, _, _ = depth_for_variant(da3, torch, fd, spec)
                pred = depth_t.cpu().numpy()
                for ci, cam in enumerate(CAMERAS):
                    gt = decode_carla_depth(np.asarray(Image.open(
                        os.path.join(fd, f"{cam}_depth.png"))
                        .convert("RGB")))
                    sem = np.asarray(Image.open(
                        os.path.join(fd, f"{cam}_semantic.png")))
                    sem = sem[:, :, 0] if sem.ndim == 3 else sem
                    if gt.shape != pred[ci].shape:
                        gt = np.asarray(Image.fromarray(
                            gt.astype(np.float32)).resize(
                                (pred.shape[2], pred.shape[1]),
                                Image.NEAREST))
                        sem = np.asarray(Image.fromarray(sem).resize(
                            (pred.shape[2], pred.shape[1]),
                            Image.NEAREST))
                    valid = (np.isfinite(pred[ci])
                             & np.isfinite(gt) & (gt > 0.5)
                             & (gt < 25) & (pred[ci] > 0.3))
                    log_gt = np.log(np.clip(gt, 0.3, 80))
                    gx = np.abs(np.gradient(log_gt, axis=1))
                    gy = np.abs(np.gradient(log_gt, axis=0))
                    boundary = (gx > 0.15) | (gy > 0.15)
                    # 경계 띠 2px 팽창 (간단 shift 합집합)
                    band = boundary.copy()
                    for _ in range(2):
                        band = (band | np.roll(band, 1, 0)
                                | np.roll(band, -1, 0)
                                | np.roll(band, 1, 1)
                                | np.roll(band, -1, 1))
                    veh = np.isin(sem, VEHICLE_TAGS)
                    err = np.abs(np.log(np.clip(pred[ci], 0.3, 80))
                                 - log_gt)
                    absrel = np.abs(pred[ci] - gt) / np.maximum(gt, 1e-6)
                    for key, sel in (("all", valid),
                                     ("boundary", valid & band),
                                     ("interior", valid & ~band),
                                     ("vehicle", valid & veh),
                                     ("veh_boundary",
                                      valid & veh & band)):
                        s = sums.setdefault(key, [0.0, 0.0, 0])
                        s[0] += float(err[sel].sum())
                        s[1] += float(absrel[sel].sum())
                        s[2] += int(sel.sum())
                torch.cuda.empty_cache()
            agg[name] = {k: {"log_mae": round(v[0] / max(v[2], 1), 4),
                             "abs_rel": round(v[1] / max(v[2], 1), 4),
                             "n": v[2]}
                         for k, v in sums.items()}
            print("depth_diag", name,
                  json.dumps(agg[name]), flush=True)
            summary["depth_diag"] = agg
            save_summary()

    # ---- 화면 평가: town10_day, 기존 최고 헤드
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    # DINO 패치 지도는 변형과 무관하므로 키프레임별 1회만
    dino_maps = {i: dino.patch_maps(EVAL_RUN, i) for i in eval_keys}
    head = CandHead(torch, 32)
    head.net.load_state_dict(torch.load(args.best_weights))
    spec_head = {"flag": "none", "amp": (0.25, 0.25),
                 "reg": (0.03, 0.03)}
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    images = {}
    for name in names:
        spec = VARIANTS[name]
        renders, ms, npts, fracs, depth_ms = [], [], [], [], []
        for idx in eval_keys:
            fd = os.path.join(ROOT, EVAL_RUN, f"frame_{idx:06d}")
            t0 = time.perf_counter()
            depth_t, rgb_t, frac = depth_for_variant(
                da3, torch, fd, spec)
            torch.cuda.synchronize()
            depth_ms.append((time.perf_counter() - t0) * 1000)
            fracs.append(frac)
            pts_t, cols_t = points_from_depths_gpu(depth_t, rgb_t)
            pts, cols = filter_ego_points(pts_t, cols_t)
            pts = pts.detach().cpu().numpy().astype(np.float32)
            cols = np.clip(cols.detach().cpu().numpy(), 0, 255) \
                .astype(np.uint8)
            npts.append(len(pts))
            g = build_gaussians(pts, cols, scale_mode="iso_dist",
                                opacity=0.15, dist_coef=0.009,
                                max_gaussians=1500000)
            item = {"g": g,
                    "base": base_features(g["means"],
                                          g["colors"] * 255,
                                          g["scales"]),
                    "geom": head2.geom_features(g["means"]),
                    # 기존 최고 헤드는 거울상 DINO 입력 재현
                    "dino_fixed": sample_dino(dino, dino_maps[idx],
                                              g["means"],
                                              mirror=True),
                    "cand": np.zeros(len(g["means"]), bool),
                    "oracle": np.zeros(len(g["means"]), bool)}
            gs, feat, cand_t = make_gs(item, spec_head, torch)
            if spec[3]:
                with torch.no_grad():
                    head.apply(gs, feat, cand_t, 0.25, 0.25)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat, cand_t, depth_t, rgb_t, pts_t, cols_t
            torch.cuda.empty_cache()
        if args.limit_eval:
            print("smoke", name, "keys", len(renders),
                  "median_ms", round(statistics.median(ms), 1),
                  "npts", int(statistics.median(npts)), flush=True)
            summary["variants"][name] = {
                "smoke_keys": len(renders),
                "median_ms": round(statistics.median(ms), 1),
                "npts_median": int(statistics.median(npts))}
            save_summary()
            continue
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["keyframe_median_ms"] = round(statistics.median(ms), 1)
        m["depth_median_ms"] = round(statistics.median(depth_ms), 1)
        m["npts_median"] = int(statistics.median(npts))
        m["cross_frac_mean"] = round(statistics.mean(fracs), 4)
        m["sidecar"] = sidecar_diag(imgs, gts)
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"],
              "sidecar", m["sidecar"]["mae"], "ms",
              m["keyframe_median_ms"], flush=True)
        save_summary()
    if args.limit_eval:
        print("SMOKE_DONE", flush=True)
        return
    base = summary["variants"].get("base_best", {}).get("ssim_mean")
    if base:
        for name, m in summary["variants"].items():
            m["delta_vs_base_best"] = round(m["ssim_mean"] - base, 4)
    save_summary()
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name in names:
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], images[name][mid],
            f"main depth-boundary {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    # 영상: 기준 + SSIM 상위 3개 변형
    ranked = sorted(names, key=lambda n:
                    -summary["variants"][n]["ssim_mean"])
    video_names = list(dict.fromkeys(
        ["base_best"] + ranked[:3]))[:4]
    for name in video_names:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main depth-boundary {name} frame "
                         f"{INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    summary["video_variants"] = video_names
    save_summary()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
