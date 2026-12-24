#!/usr/bin/env python3
"""메인 옆차 번짐 수리 (2026-12-24, Lee '옆차 번짐 수리부터').

F안 결론: 구멍(미관측)은 1.17%뿐, 병목은 관측됐지만 틀린 영역.
여기서는 (1) 오라클 상한으로 '어디를 고치면 게이트(+0.01)를 넘는가'를
먼저 재고, (2) 신뢰도 낮은 픽셀만 골라 다시 그리는 학습 수리를 검증한다.

선택자(selector): 렌더 결과+원본+알파를 보고 픽셀별 오차 크기를 예측하는
오류예측 헤드. 수리: 잔차(residual) UNet. 손실은 L1+윤곽 기울기+SSIM
(구조) 손실로, F안 채움이 L1 평균색으로 뭉개진 실패를 피한다.
확신 영역은 하드 합성으로 픽셀 단위 고정, 자차 분리 유지.
키프레임만 수리, 중간 워핑 프레임은 현행 harmonic (F안: 중간 오라클도 손해).

팔: base / oracle(옆차, 오차상위 5/10/20%, 무작위10, 알파하위10,
평탄10, 깊이불연속10, 예측선택자+GT채움) / learned(전체, 예측10/20,
오라클마스크10, 무작위10, 알파10, 시드1, L1전용) / 고전(언샤프, 양방향).
학습 town15+town12 174장, 검증 33장, 평가 town10_day 50프레임 분리.
캐시는 F안 f-coverage-fill-out 재사용 (스냅 헤드 렌더, 기준 0.6061).
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work"); sys.path.insert(0, ROOT)
_cu = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu):
    os.environ["CUDA_HOME"] = _cu
W, H = 768, 432
EVAL_RUN = "geo-night-ped-data/town10_day"
CACHE_DIR = os.path.join(ROOT, "f-coverage-fill-out")


def load_cache(label):
    z = np.load(os.path.join(CACHE_DIR, f"cache_{label}.npz"))
    return {k: z[k] for k in z.files}


def forward_warp_raw(frame, zbuf, meta_from, pose_to):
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


def topk_mask(score, frac, ego):
    """score 상위 frac (자차 제외) 마스크."""
    s = score.copy().astype(np.float32)
    s[ego] = -1e9
    n = int(frac * (~ego).sum())
    thr = np.partition(s.ravel(), -n)[-n]
    m = (s >= thr) & ~ego
    return m


def sidecar_mask(gt):
    h, w = gt.shape[:2]
    mask = np.zeros((h, w), bool)
    mask[int(h * 0.25):int(h * 0.75), :int(w * 0.32)] = True
    return mask & (gt.mean(-1) < 70)


def make_net(torch, in_ch=7, base=32):
    nn = torch.nn
    def blk(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b),
                             nn.SiLU(), nn.Conv2d(b, b, 3, padding=1),
                             nn.GroupNorm(8, b), nn.SiLU())
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = blk(in_ch, base); self.e2 = blk(base, base * 2)
            self.e3 = blk(base * 2, base * 4); self.e4 = blk(base * 4, base * 8)
            self.pool = nn.MaxPool2d(2)
            self.d3 = blk(base * 8 + base * 4, base * 4)
            self.d2 = blk(base * 4 + base * 2, base * 2)
            self.d1 = blk(base * 2 + base, base)
            self.out = nn.Conv2d(base, 4, 1)  # 잔차 RGB + 오류예측 1
        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
            up = lambda t, s: torch.nn.functional.interpolate(
                t, size=s.shape[-2:], mode="bilinear", align_corners=False)
            d3 = self.d3(torch.cat([up(e4, e3), e3], 1))
            d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
            d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
            o = self.out(d1)
            harm = x[:, :3]
            repaired = torch.clamp(harm + 0.5 * torch.tanh(o[:, :3]), 0, 1)
            return repaired, torch.sigmoid(o[:, 3:4])
    return Net().cuda()


def ssim_loss(torch, pred, target):
    F = torch.nn.functional
    # 11x11 가우시안 창 SSIM (채널 평균)
    coords = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    g = torch.exp(-coords ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
    win = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    mu_x = F.conv2d(pred, win, padding=5, groups=3)
    mu_y = F.conv2d(target, win, padding=5, groups=3)
    sx = F.conv2d(pred * pred, win, padding=5, groups=3) - mu_x ** 2
    sy = F.conv2d(target * target, win, padding=5, groups=3) - mu_y ** 2
    sxy = F.conv2d(pred * target, win, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)
            / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2)))
    return 1 - ssim.mean()


def make_input(harm, raw, alpha):
    x = np.concatenate([harm.astype(np.float32) / 255,
                        raw.astype(np.float32) / 255,
                        alpha.astype(np.float32)[..., None]], -1)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def train_repair(torch, train, val, ego, steps, seed, out, tag, loss_mode):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = make_net(torch)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(train["raw"]); F = torch.nn.functional
    ego_t = torch.tensor(ego[None, None].astype(np.float32), device="cuda")
    losses = []
    for step in range(steps):
        idxs = rng.integers(0, n, 2)
        xs, ys = [], []
        for i in idxs:
            x = make_input(train["harm"][i], train["raw"][i],
                           train["alpha"][i].astype(np.float32))
            y = np.ascontiguousarray(
                (train["gt"][i].astype(np.float32) / 255).transpose(2, 0, 1))
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            xs.append(np.ascontiguousarray(x)); ys.append(np.ascontiguousarray(y))
        x = torch.tensor(np.stack(xs), device="cuda")
        y = torch.tensor(np.stack(ys), device="cuda")
        pred, err_pred = net(x)
        w = 1 - ego_t  # 자차 제외 (좌우반전 시 자차 위치 근사 대칭 가정)
        l1 = ((pred - y).abs() * w).sum() / (w.sum() * 3 * len(idxs))
        gx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs()
        gy = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
        grad = (gx - gy).abs().mean()
        err_true = (x[:, :3] - y).abs().mean(1, keepdim=True)  # 0..1
        err_loss = F.mse_loss(err_pred * w, torch.clamp(err_true * 4, 0, 1) * w)
        if loss_mode == "ssim":
            loss = l1 + 0.5 * grad + 0.5 * ssim_loss(torch, pred, y) \
                + 0.5 * err_loss
        else:  # l1only 대조 (F안 실패 재현 조건)
            loss = l1 + 0.5 * err_loss
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 500 == 0:
            print(f"train {tag} {step+1}/{steps} "
                  f"loss {np.mean(losses[-100:]):.4f}", flush=True)
    net.eval()
    # 검증: 전체 수리 MAE, 오류예측-실제오차 상관/상위10% 포착률
    vh, vr, corrs, caps = [], [], [], []
    with torch.no_grad():
        for i in range(len(val["raw"])):
            rep, errp = predict(torch, net, val["harm"][i], val["raw"][i],
                                val["alpha"][i].astype(np.float32))
            gt = val["gt"][i].astype(np.float32)
            d0 = np.abs(val["harm"][i].astype(np.float32) - gt).mean(-1)
            d1 = np.abs(rep.astype(np.float32) - gt).mean(-1)
            vh.append(float(d0[~ego].mean())); vr.append(float(d1[~ego].mean()))
            m = topk_mask(errp, 0.10, ego)
            caps.append(float(d0[m].sum() / d0[~ego].sum()))
            corrs.append(float(np.corrcoef(errp[~ego], d0[~ego])[0, 1]))
    info = {"tag": tag, "loss_mode": loss_mode, "seed": seed, "steps": steps,
            "loss_first100": round(float(np.mean(losses[:100])), 4),
            "loss_last100": round(float(np.mean(losses[-100:])), 4),
            "val_mae_base": round(float(np.mean(vh)), 2),
            "val_mae_repaired_full": round(float(np.mean(vr)), 2),
            "val_errpred_corr": round(float(np.mean(corrs)), 3),
            "val_top10_error_capture": round(float(np.mean(caps)), 3),
            "params": sum(p.numel() for p in net.parameters())}
    torch.save(net.state_dict(), os.path.join(out, f"repair_{tag}.pt"))
    print("trained", json.dumps(info), flush=True)
    return net, info


def predict(torch, net, harm, raw, alpha):
    x = torch.tensor(make_input(harm, raw, alpha)[None], device="cuda")
    with torch.no_grad():
        rep, errp = net(x)
    return (np.clip(rep[0].cpu().numpy().transpose(1, 2, 0) * 255, 0, 255)
            .astype(np.uint8), errp[0, 0].cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch, cv2
    from geo_gaussian_ceiling import INDICES, KEYS, KEY_POS
    from geo_ego_separated import (ego_pixel_mask, composite_sequence_opaque,
                                   composite_ego_opaque, coverage_with_ego)
    from geo_flicker import label_frame, ema_sequence
    from geo_night_gap import sequence_metrics
    from geo_splat import edge_f1
    from geo_sidecar_rescue import sidecar_diag
    from geo_video import _load_gt, _load_meta
    from geo_inpaint import fill_holes
    from geo_slerp import interpolate_pose
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.mem_get_info(),
          flush=True)
    ego = ego_pixel_mask()
    ev, tr, va = load_cache("eval"), load_cache("train"), load_cache("val")
    print("caches", ev["raw"].shape, tr["raw"].shape, va["raw"].shape,
          flush=True)
    alphas = ev["alpha"].astype(np.float32)
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    key_gts = [gts[n] for n in KEY_POS]

    # 중간 워핑 프레임 (현행 harmonic 고정)
    warp = {}
    for ki, n in enumerate(KEY_POS[:-1]):
        if n + 1 in KEY_POS:
            continue
        pose = interpolate_pose(metas[n], metas[n + 2], 0.5, mode="slerp")
        wimg, wfilled = forward_warp_raw(ev["harm"][ki], ev["zbuf"][ki],
                                         metas[n], pose)
        warp[n + 1] = fill_holes(wimg, ~wfilled, "harmonic_fast")

    # ---- 오차 분포 진단 ----
    diag = {"sidecar_frac": [], "sidecar_mae_share": [],
            "top5_mae_share": [], "top10_mae_share": [],
            "top20_mae_share": [], "left32_mae_share": [],
            "hole_mae_share": [], "alpha_lt08_frac": []}
    for ki in range(len(KEY_POS)):
        d = np.abs(ev["harm"][ki].astype(np.float32)
                   - key_gts[ki].astype(np.float32)).mean(-1)
        tot = d[~ego].sum()
        sm = sidecar_mask(key_gts[ki]) & ~ego
        diag["sidecar_frac"].append(float(sm.mean()))
        diag["sidecar_mae_share"].append(float(d[sm].sum() / tot))
        for frac, k in [(0.05, "top5_mae_share"), (0.10, "top10_mae_share"),
                        (0.20, "top20_mae_share")]:
            diag[k].append(float(d[topk_mask(d, frac, ego)].sum() / tot))
        left = np.zeros_like(ego); left[:, :int(W * 0.32)] = True
        diag["left32_mae_share"].append(float(d[left & ~ego].sum() / tot))
        hole = (alphas[ki] < 0.5) & ~ego
        diag["hole_mae_share"].append(float(d[hole].sum() / tot))
        diag["alpha_lt08_frac"].append(float((alphas[ki] < 0.8).mean()))
    diag = {k: round(float(np.mean(v)), 4) for k, v in diag.items()}
    print("diag", json.dumps(diag), flush=True)

    # ---- 학습 수리 모델 3종 같은 예산 ----
    nets, train_info = {}, {}
    for tag, seed, mode in [("ssim0", 0, "ssim"), ("ssim1", 1, "ssim"),
                            ("l1only0", 0, "l1")]:
        net, info = train_repair(torch, tr, va, ego, args.steps, seed,
                                 args.out, tag, mode)
        nets[tag] = net; train_info[tag] = info
        torch.cuda.empty_cache()

    # 키별 예측 캐시
    preds = {}
    for tag, net in nets.items():
        preds[tag] = [predict(torch, net, ev["harm"][ki], ev["raw"][ki],
                              alphas[ki]) for ki in range(len(KEY_POS))]

    def flat_score(img):
        g = img.astype(np.float32).mean(-1)
        mean = cv2.blur(g, (9, 9)); sq = cv2.blur(g * g, (9, 9))
        return -np.sqrt(np.maximum(sq - mean ** 2, 0))  # 평탄할수록 상위

    def zbuf_disc(ki):
        z = ev["zbuf"][ki].astype(np.float32)
        z = np.where(np.isfinite(z), z, np.nanmax(z[np.isfinite(z)]))
        gx = np.abs(np.gradient(np.log1p(np.maximum(z, 0)), axis=1))
        gy = np.abs(np.gradient(np.log1p(np.maximum(z, 0)), axis=0))
        return gx + gy

    def key_fill(name, ki):
        harm, gt = ev["harm"][ki], key_gts[ki]
        d = np.abs(harm.astype(np.float32) - gt.astype(np.float32)).mean(-1)
        rep0, err0 = preds["ssim0"][ki]
        def comp(fill, mask):
            out = harm.copy(); out[mask] = fill[mask]; return out
        if name == "base":
            return harm
        if name == "oracle_sidecar":
            return comp(gt, sidecar_mask(gt) & ~ego)
        if name.startswith("oracle_err"):
            frac = int(name.replace("oracle_err", "")) / 100
            return comp(gt, topk_mask(d, frac, ego))
        if name == "oracle_random10":
            return comp(gt, np.roll(topk_mask(d, 0.10, ego), (110, 260),
                                    axis=(0, 1)) & ~ego)
        if name == "oracle_alpha10":
            return comp(gt, topk_mask(-alphas[ki], 0.10, ego))
        if name == "oracle_flat10":
            return comp(gt, topk_mask(flat_score(harm), 0.10, ego))
        if name == "oracle_zdisc10":
            return comp(gt, topk_mask(zbuf_disc(ki), 0.10, ego))
        if name == "oracle_predsel10":  # 예측 선택자 + GT 채움 (선택자 상한)
            return comp(gt, topk_mask(err0, 0.10, ego))
        if name == "oracle_predsel20":
            return comp(gt, topk_mask(err0, 0.20, ego))
        if name == "learned_full":
            return comp(rep0, ~ego)
        if name == "learned_pred10":
            return comp(rep0, topk_mask(err0, 0.10, ego))
        if name == "learned_pred20":
            return comp(rep0, topk_mask(err0, 0.20, ego))
        if name == "learned_pred10_feather":
            m = topk_mask(err0, 0.10, ego)
            wgt = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)[..., None]
            wgt[ego] = 0
            return np.clip(harm * (1 - wgt) + rep0 * wgt, 0, 255).astype(np.uint8)
        if name == "learned_oraclemask10":
            return comp(rep0, topk_mask(d, 0.10, ego))
        if name == "learned_random10":
            return comp(rep0, np.roll(topk_mask(err0, 0.10, ego), (110, 260),
                                      axis=(0, 1)) & ~ego)
        if name == "learned_alpha10":
            return comp(rep0, topk_mask(-alphas[ki], 0.10, ego))
        if name == "learned_seed1_pred10":
            rep, err = preds["ssim1"][ki]
            return comp(rep, topk_mask(err, 0.10, ego))
        if name == "learned_l1only_pred10":
            rep, err = preds["l1only0"][ki]
            return comp(rep, topk_mask(err, 0.10, ego))
        if name == "learned_l1only_full":
            return comp(preds["l1only0"][ki][0], ~ego)
        if name in ("unsharp_full", "unsharp_pred10"):
            blur = cv2.GaussianBlur(harm, (0, 0), 2)
            sharp = np.clip(harm.astype(np.float32) * 1.8
                            - blur.astype(np.float32) * 0.8, 0, 255).astype(np.uint8)
            return comp(sharp, ~ego if name == "unsharp_full"
                        else topk_mask(err0, 0.10, ego))
        if name == "bilateral_full":
            bil = cv2.bilateralFilter(harm, 9, 50, 50)
            return comp(bil, ~ego)
        raise ValueError(name)

    arms = ["base", "oracle_sidecar", "oracle_err5", "oracle_err10",
            "oracle_err20", "oracle_random10", "oracle_alpha10",
            "oracle_flat10", "oracle_zdisc10", "oracle_predsel10",
            "oracle_predsel20", "learned_full", "learned_pred10",
            "learned_pred20", "learned_pred10_feather",
            "learned_oraclemask10", "learned_random10", "learned_alpha10",
            "learned_seed1_pred10", "learned_l1only_pred10",
            "learned_l1only_full", "unsharp_full", "unsharp_pred10",
            "bilateral_full"]
    summary = {"diag": diag, "train_info": train_info,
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
        for n, wimg in warp.items():
            seq[n] = wimg
            covs[n] = coverage_with_ego(0.8411)  # 워핑 커버리지 근사(전 팔 공통)
        if seq[-1] is None:
            seq[-1] = seq[-2]; covs[-1] = covs[-2]
        fill_ms = (time.time() - t0) * 1000 / len(INDICES)
        imgs = composite_sequence_opaque(ema_sequence(seq, 0.5))
        m = sequence_metrics(imgs, gts, covs, [fill_ms])
        m.pop("rows", None)
        m["edge_f1_key"] = round(float(np.mean(
            [edge_f1(composite_ego_opaque(im), gt)
             for im, gt in zip(key_imgs, key_gts)])), 4)
        m["sidecar"] = sidecar_diag(imgs, gts)
        hm = []
        for ki in range(len(KEY_POS)):
            d = np.abs(key_imgs[ki].astype(np.float32)
                       - key_gts[ki].astype(np.float32)).mean(-1)
            hm.append(float(d[~ego].mean()))
        m["key_mae_excl_ego"] = round(float(np.mean(hm)), 2)
        m["fill_ms_per_display_frame"] = round(fill_ms, 1)
        summary["variants"][name] = m; images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key", m["edge_f1_key"],
              "key_mae", m["key_mae_excl_ego"],
              "sidecar_mae", m["sidecar"].get("mae"), flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    base = summary["variants"]["base"]
    for name, m in summary["variants"].items():
        m["delta_ssim_vs_base"] = round(m["ssim_mean"] - base["ssim_mean"], 4)
        m["edge_key_retention_vs_base"] = round(
            m["edge_f1_key"] / base["edge_f1_key"], 4)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    mid = len(INDICES) // 2
    show = ["base", "oracle_sidecar", "oracle_err10", "oracle_predsel10",
            "learned_pred10", "learned_full"]
    rows = [label_frame(gts[mid], images[n][mid],
                        f"main sidecar-repair {n} SSIM "
                        f"{summary['variants'][n]['ssim_mean']} edge_key "
                        f"{summary['variants'][n]['edge_f1_key']} sidecarMAE "
                        f"{summary['variants'][n]['sidecar'].get('mae')}",
                        smoothing="ego_separated") for n in show]
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    # 선택자 패널: GT | 기준 | 예측오류 | 상위10% 마스크
    ki = len(KEY_POS) // 2
    rep, err = preds["ssim0"][ki]
    err_img = np.repeat((np.clip(err, 0, 1)[..., None] * 255).astype(np.uint8),
                        3, -1)
    mask_img = np.repeat((topk_mask(err, 0.10, ego)[..., None] * 255)
                         .astype(np.uint8), 3, -1)
    panels = [key_gts[ki], composite_ego_opaque(ev["harm"][ki]),
              err_img, mask_img]
    Image.fromarray(np.hstack(panels)).save(
        os.path.join(args.out, "selector_panel.jpg"), quality=88)
    for name in ["base", "learned_pred10", "learned_full"]:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for i, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main sidecar-repair {name} frame {INDICES[i]}",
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
