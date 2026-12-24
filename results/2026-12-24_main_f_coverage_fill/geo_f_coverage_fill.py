#!/usr/bin/env python3
"""메인 F안 1단계: 진짜 커버리지 마스크 저장 + 미관측 전용 학습 채움 검증.

F안 = 기하 렌더(DA3 전개+가우시안 헤드)가 관측 영역을 고정하고,
생성/학습 채움은 미관측 영역에만 넣는다. Cosmos 실패는 대리 마스크
때문이었으므로, 여기서는 헤드 렌더의 알파(커버리지)를 그대로 저장해
진짜 미관측(alpha<0.5, 자차 실루엣 제외)만 채운다.

비교 팔 (town10_day 표시 50프레임, 키 26, slerp2+ema0.5, 자차 분리):
 base_harmonic      현행 (구멍=harmonic_fast)
 oracle_key/all     구멍에 GT (상한 진단, 키만/중간 프레임까지)
 oracle_alpha08     alpha<0.8까지 GT (미관측 정의 확장 상한)
 telea/nearest      고전 채움 대조
 temporal           앞뒤 키프레임 워핑으로 구멍 채움 (시간 메모리 축소판)
 learned            작은 UNet 학습 채움 (학습 town15+town12, 평가 town10 분리)
 learned_alpha08/dilate3/feather, learned_rawinput, learned_temporal
 proxy_flat/random  같은 학습 채움을 대리/무작위 마스크에 적용 (마스크 가치)
관측 영역은 하드 합성으로 픽셀 단위 고정한다 (dilate/feather 제외 명시).
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work"); sys.path.insert(0, ROOT)
_cu = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu):
    os.environ["CUDA_HOME"] = _cu

W, H = 768, 432
EVAL_RUN = "geo-night-ped-data/town10_day"
TRAIN_SETS = [("geo-nosem-data/town15_clear", list(range(0, 400, 3))),
              ("geo-nosem-data/town12_clear", list(range(0, 82, 2)))]
VAL_SETS = [("geo-nosem-data/town15_clear", list(range(402, 501, 3)))]


def render_capture(gs, torch):
    """render_gt_view와 같은 렌더, 구멍 채우기 전 원본/알파/zbuf 반환."""
    from gsplat import rasterization
    from geo_3dgs_render import gt_camera, _finish
    viewmat, k = gt_camera(W, H)
    means, quats, scales, opac, colors = gs.tensors()
    rot = viewmat[:3, :3].astype(np.float64)
    cam_pos = -rot.T @ viewmat[:3, 3].astype(np.float64)
    with torch.no_grad():
        depth = (means.double().cpu().numpy() - cam_pos) @ rot[2]
        colors4 = torch.cat([colors, torch.tensor(
            depth[:, None].astype(np.float32), device="cuda")], dim=1)
        renders, alphas, _ = rasterization(
            means, quats, scales, opac, colors4,
            torch.tensor(viewmat[None], device="cuda"),
            torch.tensor(k[None], device="cuda"),
            W, H, near_plane=0.5, far_plane=200.0)
    img, hole, zbuf, alpha = _finish(
        renders[0].cpu().numpy(), alphas[0].cpu().numpy(), 0.5, True)
    return img, alpha, zbuf


def capture(da3, torch, dino, head, sets, label, out, spec, spec_head):
    """프레임별 (raw, alpha, harmonic, gt[, zbuf]) 수집 + 캐시."""
    cache = os.path.join(out, f"cache_{label}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        print("cache hit", label, z["raw"].shape, flush=True)
        return {k: z[k] for k in z.files}
    from geo_depth_boundary import depth_for_variant
    from geo_nosem import points_from_depths_gpu
    from geo_3dgs_render import build_gaussians
    from geo_ego_separated import filter_ego_points, ego_pixel_mask
    from geo_gaussian_head import features as base_features
    from geo_cand_offset_expand import CandHead, make_gs, sample_dino
    from geo_depth_boundary_retrain import geom_features_gpu
    from geo_video import _load_gt
    from geo_inpaint import fill_holes
    ego = ego_pixel_mask()
    raws, alphas, harms, gts, zbufs, metas_idx = [], [], [], [], [], []
    t0 = time.time()
    for run, indices in sets:
        for idx in indices:
            fd = os.path.join(ROOT, run, f"frame_{idx:06d}")
            if not os.path.isdir(fd):
                continue
            depth_t, rgb_t, _ = depth_for_variant(da3, torch, fd, spec)
            pts_t, cols_t = points_from_depths_gpu(depth_t, rgb_t)
            pts, cols = filter_ego_points(pts_t, cols_t)
            pts = pts.detach().cpu().numpy().astype(np.float32)
            cols = np.clip(cols.detach().cpu().numpy(), 0, 255).astype(np.uint8)
            g = build_gaussians(pts, cols, scale_mode="iso_dist",
                                opacity=0.15, dist_coef=0.009,
                                max_gaussians=1500000)
            maps = dino.patch_maps(run, idx)
            item = {"run": run, "index": idx, "g": g,
                    "gt": _load_gt(ROOT, run, idx),
                    "base": base_features(g["means"], g["colors"] * 255,
                                          g["scales"]),
                    "geom": geom_features_gpu(torch, g["means"]),
                    "dino_fixed": sample_dino(dino, maps, g["means"],
                                              mirror=True),
                    "cand": np.zeros(len(g["means"]), bool),
                    "oracle": np.zeros(len(g["means"]), bool)}
            gs, feat, cand = make_gs(item, spec_head, torch)
            with torch.no_grad():
                head.apply(gs, feat, cand, 0.25, 0.25)
            raw, alpha, zbuf = render_capture(gs, torch)
            hole = (alpha < 0.5)
            harm = fill_holes(raw, hole, "harmonic_fast")
            raws.append(raw); alphas.append(alpha.astype(np.float16))
            harms.append(harm); gts.append(item["gt"])
            if label == "eval":
                zbufs.append(zbuf)
            metas_idx.append(idx)
            del gs, feat, cand, item, depth_t, rgb_t, pts_t, cols_t
            if len(raws) % 25 == 0:
                torch.cuda.empty_cache()
                print("capture", label, len(raws),
                      round(time.time() - t0, 1), "s", flush=True)
    data = {"raw": np.stack(raws), "alpha": np.stack(alphas),
            "harm": np.stack(harms), "gt": np.stack(gts),
            "idx": np.array(metas_idx)}
    if zbufs:
        data["zbuf"] = np.stack(zbufs)
    np.savez_compressed(cache, **data)
    print("captured", label, data["raw"].shape,
          round(time.time() - t0, 1), "s", flush=True)
    return data


# ---------- UNet 학습 채움 ----------
def make_unet(torch, in_ch, base=32):
    nn = torch.nn
    def blk(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b),
                             nn.SiLU(), nn.Conv2d(b, b, 3, padding=1),
                             nn.GroupNorm(8, b), nn.SiLU())
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = blk(in_ch, base); self.e2 = blk(base, base * 2)
            self.e3 = blk(base * 2, base * 4); self.e4 = blk(base * 4, base * 8)
            self.pool = nn.MaxPool2d(2)
            self.d3 = blk(base * 8 + base * 4, base * 4)
            self.d2 = blk(base * 4 + base * 2, base * 2)
            self.d1 = blk(base * 2 + base, base)
            self.out = nn.Conv2d(base, 3, 1)
        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
            up = lambda t, s: torch.nn.functional.interpolate(
                t, size=s.shape[-2:], mode="bilinear", align_corners=False)
            d3 = self.d3(torch.cat([up(e4, e3), e3], 1))
            d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
            d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
            return torch.sigmoid(self.out(d1))
    return UNet().cuda()


def dilate(mask, r):
    if r <= 0:
        return mask
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def train_fill(torch, train, val, ego, mode, steps, seed, out):
    """mode: full(harm+raw+mask+alpha) / raw(raw+mask+alpha)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    in_ch = 8 if mode == "full" else 5
    net = make_unet(torch, in_ch)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(train["raw"])
    def batch(idxs, augment):
        xs, ys, ms = [], [], []
        for i in idxs:
            raw = train["raw"][i].astype(np.float32) / 255
            harm = train["harm"][i].astype(np.float32) / 255
            gt = train["gt"][i].astype(np.float32) / 255
            alpha = train["alpha"][i].astype(np.float32)
            thr = rng.choice([0.3, 0.5, 0.5, 0.8]) if augment else 0.5
            mask = (alpha < thr) & ~ego
            if augment and rng.random() < 0.3:
                mask = dilate(mask, int(rng.integers(1, 3))) & ~ego
            a_ch = alpha.copy()
            if augment and rng.random() < 0.3:
                a_ch = (~mask).astype(np.float32)  # 워핑 프레임 알파 없음 대응
            parts = ([harm, raw] if mode == "full" else [raw]) + \
                [mask[..., None].astype(np.float32), a_ch[..., None]]
            x = np.concatenate(parts, -1)
            if augment and rng.random() < 0.5:
                x, gt, mask = x[:, ::-1], gt[:, ::-1], mask[:, ::-1]
            xs.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
            ys.append(np.ascontiguousarray(gt.transpose(2, 0, 1)))
            ms.append(mask[None].astype(np.float32))
        return (torch.tensor(np.stack(xs), device="cuda"),
                torch.tensor(np.stack(ys), device="cuda"),
                torch.tensor(np.stack(ms), device="cuda"))
    F = torch.nn.functional
    losses = []
    for step in range(steps):
        idxs = rng.integers(0, n, 2)
        x, y, m = batch(idxs, True)
        pred = net(x)
        hole_l1 = (pred - y).abs().mul(m).sum() / (m.sum() * 3).clamp_min(1)
        gx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs()
        gy = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
        mx = m[:, :, :, 1:]
        grad = (gx - gy).abs().mul(mx).sum() / (mx.sum() * 3).clamp_min(1)
        obs_l1 = (pred - y).abs().mul(1 - m).mean()
        loss = hole_l1 + 0.5 * grad + 0.05 * obs_l1
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 500 == 0:
            print(f"train {mode} seed{seed} {step+1}/{steps} "
                  f"loss {np.mean(losses[-100:]):.4f}", flush=True)
    # val: 구멍 MAE (harmonic 대비)
    net.eval(); vh, vl = [], []
    with torch.no_grad():
        for i in range(len(val["raw"])):
            alpha = val["alpha"][i].astype(np.float32)
            mask = (alpha < 0.5) & ~ego
            filled = predict_fill(torch, net, val["harm"][i], val["raw"][i],
                                  mask, alpha, mode)
            gt = val["gt"][i].astype(np.float32)
            vh.append(np.abs(val["harm"][i].astype(np.float32) - gt)[mask].mean())
            vl.append(np.abs(filled.astype(np.float32) - gt)[mask].mean())
    info = {"mode": mode, "seed": seed, "steps": steps,
            "loss_first100": round(float(np.mean(losses[:100])), 4),
            "loss_last100": round(float(np.mean(losses[-100:])), 4),
            "val_hole_mae_harmonic": round(float(np.mean(vh)), 2),
            "val_hole_mae_learned": round(float(np.mean(vl)), 2),
            "params": sum(p.numel() for p in net.parameters())}
    torch.save(net.state_dict(), os.path.join(out, f"fill_{mode}_{seed}.pt"))
    print("trained", json.dumps(info), flush=True)
    return net, info


def predict_fill(torch, net, harm, raw, mask, alpha, mode):
    """학습 채움 예측을 mask 영역에만 합성 (관측 고정)."""
    parts = ([harm, raw] if mode == "full" else [raw])
    x = np.concatenate([p.astype(np.float32) / 255 for p in parts] +
                       [mask[..., None].astype(np.float32),
                        alpha[..., None].astype(np.float32)], -1)
    xt = torch.tensor(np.ascontiguousarray(x.transpose(2, 0, 1))[None],
                      device="cuda")
    with torch.no_grad():
        pred = net(xt)[0].cpu().numpy().transpose(1, 2, 0)
    out = harm.copy()
    out[mask] = np.clip(pred[mask] * 255, 0, 255).astype(np.uint8)
    return out


def forward_warp_raw(frame, zbuf, meta_from, pose_to):
    """geo_slerp.forward_warp의 원본+채워짐 마스크 반환판 (채움 없음)."""
    from geo_slerp import pose_rt, W as SW, H as SH
    from geo_warp import EGO_BOX, unproject_gt
    from geo_reproject import project_gt
    points, valid, _ = unproject_gt(zbuf)
    flat = points.reshape(-1, 3)
    colors = frame.reshape(-1, 3).astype(np.float64)
    r_from, t_from = pose_rt(meta_from)
    r_to, t_to = pose_to
    world = flat @ r_from.T + t_from
    local = (world - t_to) @ r_to
    uv, depth, proj_valid = project_gt(local, SW, SH)
    ego = ((np.abs(flat[:, 0]) < EGO_BOX[0]) & (np.abs(flat[:, 1]) < EGO_BOX[1])
           & (flat[:, 2] > -0.2) & (flat[:, 2] < EGO_BOX[2])
           & np.isfinite(zbuf).reshape(-1))
    ok = valid.reshape(-1) & proj_valid & ~ego
    u = np.round(uv[ok, 0]).astype(int); v = np.round(uv[ok, 1]).astype(int)
    inside = (u >= 0) & (u < SW) & (v >= 0) & (v < SH)
    u, v = u[inside], v[inside]
    d = depth[ok][inside]; c = colors[ok][inside]
    order = np.argsort(-d)
    img = np.zeros((SH, SW, 3), dtype=np.float64)
    filled = np.zeros((SH, SW), dtype=bool)
    img[v[order], u[order]] = c[order]
    filled[v[order], u[order]] = True
    ego_img = ego.reshape(SH, SW)
    img[ego_img] = frame[ego_img].astype(np.float64)
    filled |= ego_img
    return np.clip(np.round(img), 0, 255).astype(np.uint8), filled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--capture-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import warmup_splat_kernel
    from geo_sdxl_combo import make_depth_src
    from geo_depth_boundary import VARIANTS
    from geo_cand_offset_expand import CandHead
    import geo_gaussian_head2 as head2
    from geo_gaussian_ceiling import INDICES, KEYS, KEY_POS
    from geo_ego_separated import ego_pixel_mask, composite_sequence_opaque, \
        composite_ego_opaque, coverage_with_ego
    from geo_flicker import label_frame, ema_sequence
    from geo_night_gap import sequence_metrics
    from geo_splat import edge_f1
    from geo_sidecar_rescue import sidecar_diag
    from geo_video import _load_gt, _load_meta
    from geo_inpaint import fill_holes, fill_telea, hole_stats
    from geo_reproject import fill_holes_nearest
    from geo_slerp import interpolate_pose, pose_rt
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0),
          torch.cuda.mem_get_info(), flush=True)
    ego = ego_pixel_mask()
    spec = VARIANTS["post_snap_far"]
    spec_head = {"flag": "none", "amp": (0.25, 0.25), "reg": (0.03, 0.03)}
    need_capture = not all(os.path.exists(os.path.join(args.out, f"cache_{s}.npz"))
                           for s in ("eval", "train", "val"))
    if need_capture:
        class A:
            da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
            model = "da3"; lora_file = ""
        da3 = make_depth_src("da3", A())
        dino = head2.DinoFeaturizer(os.path.expanduser(
            "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
        assert dino.ok
        dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                               list(range(0, 501, 25)))
        head = CandHead(torch, 32)
        head.net.load_state_dict(torch.load(os.path.expanduser(
            "~/carla-work/depth-boundary-retrain-out/head_post_snap_far.pt"),
            map_location="cuda")); head.net.eval()
        ev = capture(da3, torch, dino, head, [(EVAL_RUN, KEYS)], "eval",
                     args.out, spec, spec_head)
        tr = capture(da3, torch, dino, head, TRAIN_SETS, "train",
                     args.out, spec, spec_head)
        va = capture(da3, torch, dino, head, VAL_SETS, "val",
                     args.out, spec, spec_head)
        del da3, dino, head; torch.cuda.empty_cache()
    else:
        ev, tr, va = [{k: np.load(os.path.join(args.out, f"cache_{s}.npz"))[k]
                       for k in np.load(os.path.join(args.out, f"cache_{s}.npz")).files}
                      for s in ("eval", "train", "val")]
        print("all cache hit", flush=True)
    if args.capture_only:
        print("CAPTURE_DONE", flush=True); return

    # --- 진짜 커버리지 마스크 저장 + 통계 ---
    mask_dir = os.path.join(args.out, "coverage_masks")
    os.makedirs(mask_dir, exist_ok=True)
    alphas = ev["alpha"].astype(np.float32)
    holes = (alphas < 0.5) & ~ego[None]
    for i, idx in enumerate(ev["idx"]):
        Image.fromarray((holes[i] * 255).astype(np.uint8)).save(
            os.path.join(mask_dir, f"hole_key_{int(idx):06d}.png"))
        Image.fromarray((np.clip(alphas[i], 0, 1) * 255).astype(np.uint8)).save(
            os.path.join(mask_dir, f"alpha_key_{int(idx):06d}.png"))
    np.savez_compressed(os.path.join(args.out, "coverage_masks_eval.npz"),
                        hole=holes, alpha=ev["alpha"], idx=ev["idx"],
                        ego=ego)
    bands = {"top_quarter": float(holes[:, :H // 4].mean()),
             "mid_half": float(holes[:, H // 4:3 * H // 4].mean()),
             "bottom_quarter": float(holes[:, 3 * H // 4:].mean()),
             "left_quarter": float(holes[:, :, :W // 4].mean()),
             "right_quarter": float(holes[:, :, 3 * W // 4:].mean()),
             "center_half": float(holes[:, :, W // 4:3 * W // 4].mean())}
    cov_stats = {
        "ego_frac": round(float(ego.mean()), 4),
        "hole_frac_excl_ego": round(float(holes.mean()), 4),
        "coverage_true_mean": round(float((alphas >= 0.5).mean()), 4),
        "alpha_lt_0.3": round(float((alphas < 0.3).mean()), 4),
        "alpha_0.3_0.5": round(float(((alphas >= 0.3) & (alphas < 0.5)).mean()), 4),
        "alpha_0.5_0.8": round(float(((alphas >= 0.5) & (alphas < 0.8)).mean()), 4),
        "alpha_ge_0.8": round(float((alphas >= 0.8).mean()), 4),
        "hole_bands": {k: round(v, 4) for k, v in bands.items()},
        "hole_stats_mid": hole_stats(holes[len(holes) // 2]),
        "train_hole_frac": round(float(((tr["alpha"].astype(np.float32) < 0.5)
                                        & ~ego[None]).mean()), 4),
        "val_hole_frac": round(float(((va["alpha"].astype(np.float32) < 0.5)
                                      & ~ego[None]).mean()), 4),
        "n_train": int(len(tr["raw"])), "n_val": int(len(va["raw"])),
        "n_eval_keys": int(len(ev["raw"]))}
    print("coverage", json.dumps(cov_stats), flush=True)

    # --- 학습 채움 모델 3종 (같은 예산) ---
    nets, train_info = {}, {}
    for mode, seed in [("full", 0), ("full", 1), ("raw", 0)]:
        net, info = train_fill(torch, tr, va, ego, mode, args.steps, seed,
                               args.out)
        nets[f"{mode}{seed}"] = (net, mode); train_info[f"{mode}{seed}"] = info
        torch.cuda.empty_cache()

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    key_gts = [gts[n] for n in KEY_POS]

    # 중간 프레임 워핑 원본/구멍 (키 i -> 표시 i+1)
    warp = {}
    for ki, n in enumerate(KEY_POS[:-1]):
        if n + 1 in KEY_POS:
            continue  # 마지막 표시 프레임은 키프레임 자체
        pose = interpolate_pose(metas[n], metas[n + 2], 0.5, mode="slerp")
        wimg, wfilled = forward_warp_raw(ev["harm"][ki], ev["zbuf"][ki],
                                         metas[n], pose)
        wh = ~wfilled & ~ego
        warp[n + 1] = (wimg, wh, fill_holes(wimg, ~wfilled, "harmonic_fast"))
    warp_hole_frac = float(np.mean([v[1].mean() for v in warp.values()]))
    print("warp hole frac excl ego", round(warp_hole_frac, 4), flush=True)

    # 시간 메모리: 앞뒤 키 워핑 색
    temporal_key = []
    for ki, n in enumerate(KEY_POS):
        acc = np.zeros((H, W, 3), np.float64); cnt = np.zeros((H, W), np.float64)
        for kj in (ki - 1, ki + 1):
            if 0 <= kj < len(KEY_POS):
                wimg, wfilled = forward_warp_raw(
                    ev["harm"][kj], ev["zbuf"][kj], metas[KEY_POS[kj]],
                    pose_rt(metas[n]))
                acc += wimg.astype(np.float64) * wfilled[..., None]
                cnt += wfilled
        temporal_key.append((acc, cnt))
    temp_cover = float(np.mean([float((temporal_key[i][1][holes[i]] > 0).mean())
                                for i in range(len(KEY_POS))]))
    print("temporal covers hole frac", round(temp_cover, 4), flush=True)

    def flatness_mask(img, frac):
        import cv2
        g = img.astype(np.float32).mean(-1)
        mean = cv2.blur(g, (9, 9)); sq = cv2.blur(g * g, (9, 9))
        std = np.sqrt(np.maximum(sq - mean ** 2, 0))
        std[ego] = 1e9
        thr = np.quantile(std[~ego], frac)
        return (std <= thr) & ~ego

    def key_fill(name, ki):
        raw, harm, gt = ev["raw"][ki], ev["harm"][ki], key_gts[ki]
        alpha = alphas[ki]; hole = holes[ki]
        if name == "base_harmonic" or name == "oracle_warp_only":
            return harm
        if name in ("oracle_key", "oracle_all"):
            out = harm.copy(); out[hole] = gt[hole]; return out
        if name == "oracle_alpha08":
            m = (alpha < 0.8) & ~ego; out = harm.copy(); out[m] = gt[m]
            return out
        if name == "telea":
            return fill_telea(raw, hole | ego, 3)
        if name == "nearest":
            return fill_holes_nearest(raw, hole | ego)
        if name in ("temporal", "learned_temporal"):
            acc, cnt = temporal_key[ki]
            out = harm.copy(); sel = hole & (cnt > 0)
            out[sel] = np.clip(acc[sel] / cnt[sel][:, None], 0, 255).astype(np.uint8)
            if name == "temporal":
                return out
            rem = hole & (cnt == 0)
            net, mode = nets["full0"]
            return predict_fill(torch, net, out, raw, rem, alpha, mode)
        if name.startswith("learned"):
            net_key = {"learned": "full0", "learned_seed1": "full1",
                       "learned_rawinput": "raw0"}.get(name, "full0")
            net, mode = nets[net_key]
            if name == "learned_alpha08":
                m = (alpha < 0.8) & ~ego
                return predict_fill(torch, net, harm, raw, m, alpha, mode)
            if name == "learned_dilate3":
                m = dilate(hole, 3) & ~ego
                return predict_fill(torch, net, harm, raw, m, alpha, mode)
            if name == "learned_feather":
                import cv2
                filled = predict_fill(torch, net, harm, raw,
                                      dilate(hole, 3) & ~ego, alpha, mode)
                wgt = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]
                return np.clip(harm * (1 - wgt) + filled * wgt, 0, 255).astype(np.uint8)
            if name == "proxy_flat":
                m = flatness_mask(harm, float(hole.mean()))
                return predict_fill(torch, net, harm, raw, m, alpha, mode)
            if name == "random_mask":
                m = np.roll(hole, (110, 260), axis=(0, 1)) & ~ego
                return predict_fill(torch, net, harm, raw, m, alpha, mode)
            return predict_fill(torch, net, harm, raw, hole, alpha, mode)
        if name in ("proxy_flat", "random_mask"):
            net, mode = nets["full0"]
            m = flatness_mask(harm, float(hole.mean())) if name == "proxy_flat" \
                else np.roll(hole, (110, 260), axis=(0, 1)) & ~ego
            return predict_fill(torch, net, harm, raw, m, alpha, mode)
        raise ValueError(name)

    def warp_fill(name, n):
        wimg, wh, wharm = warp[n]
        gt = gts[n]
        if name in ("oracle_all", "oracle_warp_only", "oracle_alpha08"):
            out = wharm.copy(); out[wh] = gt[wh]; return out
        if name.startswith("learned") or name == "temporal":
            net, mode = nets["full0"]
            if name == "learned_rawinput":
                net, mode = nets["raw0"]
            if name == "learned_seed1":
                net, mode = nets["full1"]
            a_ch = (~wh).astype(np.float32)
            return predict_fill(torch, net, wharm, wimg, wh, a_ch, mode)
        if name == "telea":
            return fill_telea(wimg, wh | ego, 3)
        if name == "nearest":
            return fill_holes_nearest(wimg, wh | ego)
        return wharm  # base/oracle_key/proxy/random: 중간은 현행 harmonic

    arms = ["base_harmonic", "oracle_key", "oracle_warp_only", "oracle_all",
            "oracle_alpha08", "telea", "nearest", "temporal",
            "learned", "learned_seed1", "learned_rawinput",
            "learned_alpha08", "learned_dilate3", "learned_feather",
            "learned_temporal", "proxy_flat", "random_mask"]
    summary = {"coverage_stats": cov_stats, "train_info": train_info,
               "warp_hole_frac_excl_ego": round(warp_hole_frac, 4),
               "temporal_hole_cover_frac": round(temp_cover, 4),
               "refs": {"da3_best": 0.6041, "da3_snap": 0.6061},
               "variants": {}}
    images = {}
    base_cov = [coverage_with_ego(float((alphas[ki] >= 0.5).mean()))
                for ki in range(len(KEY_POS))]
    for name in arms:
        t0 = time.time()
        seq = [None] * len(INDICES); covs = [None] * len(INDICES)
        key_imgs = []
        for ki, n in enumerate(KEY_POS):
            img = key_fill(name, ki); key_imgs.append(img); seq[n] = img
            covs[n] = base_cov[ki]
        for n, (wimg, wh, wharm) in warp.items():
            seq[n] = warp_fill(name, n)
            covs[n] = coverage_with_ego(1.0 - float(wh.mean()))  # ego는 워핑에서 채워짐
        if seq[-1] is None:
            seq[-1] = seq[-2]; covs[-1] = covs[-2]
        fill_ms = (time.time() - t0) * 1000 / len(INDICES)
        imgs = composite_sequence_opaque(ema_sequence(seq, 0.5))
        m = sequence_metrics(imgs, gts, covs, [fill_ms])
        m.pop("rows", None)
        m["edge_f1"] = round(float(np.mean([edge_f1(im, gt)
                                            for im, gt in zip(imgs, gts)])), 4)
        m["edge_f1_key"] = round(float(np.mean(
            [edge_f1(composite_ego_opaque(im), gt)
             for im, gt in zip(key_imgs, key_gts)])), 4)
        m["sidecar"] = sidecar_diag(imgs, gts)
        # 키 구멍/관측 MAE (자차 제외, 평활 전)
        hm, om = [], []
        for ki in range(len(KEY_POS)):
            d = np.abs(key_imgs[ki].astype(np.float32)
                       - key_gts[ki].astype(np.float32)).mean(-1)
            hm.append(float(d[holes[ki]].mean()))
            om.append(float(d[(~holes[ki]) & ~ego].mean()))
        m["key_hole_mae"] = round(float(np.mean(hm)), 2)
        m["key_observed_mae"] = round(float(np.mean(om)), 2)
        m["fill_ms_per_display_frame"] = round(fill_ms, 1)
        summary["variants"][name] = m; images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key", m["edge_f1_key"],
              "hole_mae", m["key_hole_mae"], "fill_ms", round(fill_ms, 1),
              flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    base = summary["variants"]["base_harmonic"]
    for name, m in summary["variants"].items():
        m["delta_ssim_vs_base"] = round(m["ssim_mean"] - base["ssim_mean"], 4)
        m["edge_key_retention_vs_base"] = round(
            m["edge_f1_key"] / base["edge_f1_key"], 4)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    mid = len(INDICES) // 2
    show = ["base_harmonic", "oracle_all", "temporal", "learned",
            "learned_alpha08", "proxy_flat"]
    rows = [label_frame(gts[mid], images[n][mid],
                        f"main F coverage-fill {n} SSIM "
                        f"{summary['variants'][n]['ssim_mean']} edge_key "
                        f"{summary['variants'][n]['edge_f1_key']} holeMAE "
                        f"{summary['variants'][n]['key_hole_mae']}",
                        smoothing="ego_separated") for n in show]
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    # 마스크 시각화: GT | 결과 | 구멍 마스크 | 알파
    ki = len(KEY_POS) // 2
    panels = [key_gts[ki], composite_ego_opaque(key_fill("learned", ki)),
              np.repeat((holes[ki][..., None] * 255).astype(np.uint8), 3, -1),
              np.repeat((np.clip(alphas[ki], 0, 1)[..., None] * 255)
                        .astype(np.uint8), 3, -1)]
    Image.fromarray(np.hstack(panels)).save(
        os.path.join(args.out, "mask_panel.jpg"), quality=88)
    for name in ["base_harmonic", "learned"]:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for i, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main F coverage-fill {name} frame {INDICES[i]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{i:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(args.out, f"gt_vs_{name}.mp4")],
                       check=True, capture_output=True)
    print("DONE", json.dumps({k: v["ssim_mean"] for k, v in
                              summary["variants"].items()}), flush=True)


if __name__ == "__main__":
    main()
