#!/usr/bin/env python3
"""옆차 번짐 수리 후속 분리 (2026-12-24).

1차 결과: 예측 선택자+GT 채움 +0.0214(선택자는 쓸 만함), 학습 수리
오라클 마스크 +0.0121(수리 내용도 가능), 그러나 예측 마스크 하드 합성은
-0.0061(이음새), 페더로 -0.0006 회복, 전체 수리 +0.0014이나 옆차 MAE 악화.
후속: (a) 부드러운 게이트(예측오류 비례 블렌드) 추론 스윕,
(b) 합성 후 손실로 학습(배포 형태와 학습 목표 일치),
(c) 오차 가중 손실(나쁜 픽셀에 용량 집중) 재학습. 같은 2500스텝 예산.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work"); sys.path.insert(0, ROOT)
from geo_sidecar_repair import (load_cache, forward_warp_raw, topk_mask,
                                sidecar_mask, make_net, ssim_loss,
                                make_input, predict, EVAL_RUN, W, H)


def train_variant(torch, train, val, ego, steps, seed, out, tag, mode):
    """mode: composite(부드러운 게이트 합성 후 손실) / errweight(오차 가중)."""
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
        w = 1 - ego_t
        err_true = (x[:, :3] - y).abs().mean(1, keepdim=True)
        err_loss = F.mse_loss(err_pred * w, torch.clamp(err_true * 4, 0, 1) * w)
        if mode == "composite":
            gate = torch.clamp(err_pred.detach() * 4, 0, 1) * w
            comp = x[:, :3] * (1 - gate) + pred * gate
            l1 = ((comp - y).abs() * w).sum() / (w.sum() * 3 * len(idxs))
            gx = (comp[:, :, :, 1:] - comp[:, :, :, :-1]).abs()
            gy = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
            loss = l1 + 0.5 * (gx - gy).abs().mean() \
                + 0.5 * ssim_loss(torch, comp, y) + 0.5 * err_loss
        elif mode == "errweight":
            pw = (1 + 8 * err_true.detach()) * w
            l1 = ((pred - y).abs() * pw).sum() / (pw.sum() * 3)
            gx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs()
            gy = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
            loss = l1 + 0.5 * (gx - gy).abs().mean() \
                + 0.5 * ssim_loss(torch, pred, y) + 0.5 * err_loss
        else:
            raise ValueError(mode)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 500 == 0:
            print(f"train {tag} {step+1}/{steps} "
                  f"loss {np.mean(losses[-100:]):.4f}", flush=True)
    net.eval()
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
    info = {"tag": tag, "mode": mode, "seed": seed, "steps": steps,
            "val_mae_base": round(float(np.mean(vh)), 2),
            "val_mae_repaired_full": round(float(np.mean(vr)), 2),
            "val_errpred_corr": round(float(np.mean(corrs)), 3),
            "val_top10_error_capture": round(float(np.mean(caps)), 3)}
    torch.save(net.state_dict(), os.path.join(out, f"repair_{tag}.pt"))
    print("trained", json.dumps(info), flush=True)
    return net, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-out", required=True)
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
    ego = ego_pixel_mask()
    ev, tr, va = load_cache("eval"), load_cache("train"), load_cache("val")
    alphas = ev["alpha"].astype(np.float32)
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    key_gts = [gts[n] for n in KEY_POS]
    warp = {}
    for ki, n in enumerate(KEY_POS[:-1]):
        if n + 1 in KEY_POS:
            continue
        pose = interpolate_pose(metas[n], metas[n + 2], 0.5, mode="slerp")
        wimg, wfilled = forward_warp_raw(ev["harm"][ki], ev["zbuf"][ki],
                                         metas[n], pose)
        warp[n + 1] = fill_holes(wimg, ~wfilled, "harmonic_fast")

    nets, train_info = {}, {}
    base_net = make_net(torch)
    base_net.load_state_dict(torch.load(
        os.path.join(args.base_out, "repair_ssim0.pt"), map_location="cuda"))
    base_net.eval(); nets["ssim0"] = base_net
    for tag, mode in [("composite0", "composite"), ("errweight0", "errweight")]:
        net, info = train_variant(torch, tr, va, ego, args.steps, 0,
                                  args.out, tag, mode)
        nets[tag] = net; train_info[tag] = info
        torch.cuda.empty_cache()
    preds = {tag: [predict(torch, net, ev["harm"][ki], ev["raw"][ki],
                           alphas[ki]) for ki in range(len(KEY_POS))]
             for tag, net in nets.items()}

    # 지역별 진단: 기준 vs 전체 수리 (옆차/왼쪽/나머지 MAE, 밝기 편향)
    region = {}
    for name, get in [("base", lambda ki: ev["harm"][ki]),
                      ("learned_full", lambda ki: preds["ssim0"][ki][0]),
                      ("composite_soft4", None)]:
        rows = {"sidecar": [], "left32": [], "rest": [],
                "sidecar_lum_bias": []}
        for ki in range(len(KEY_POS)):
            if get is not None:
                img = get(ki)
            else:
                rep, err = preds["composite0"][ki]
                wgt = np.clip(err * 4, 0, 1)[..., None]; wgt[ego] = 0
                img = np.clip(ev["harm"][ki] * (1 - wgt) + rep * wgt,
                              0, 255).astype(np.uint8)
            gt = key_gts[ki]
            d = np.abs(img.astype(np.float32) - gt.astype(np.float32)).mean(-1)
            sm = sidecar_mask(gt) & ~ego
            left = np.zeros_like(ego); left[:, :int(W * 0.32)] = True
            left &= ~ego
            rows["sidecar"].append(float(d[sm].mean()))
            rows["left32"].append(float(d[left].mean()))
            rows["rest"].append(float(d[~left & ~ego].mean()))
            rows["sidecar_lum_bias"].append(
                float(img.mean(-1)[sm].mean() - gt.mean(-1)[sm].mean()))
        region[name] = {k: round(float(np.mean(v)), 2)
                        for k, v in rows.items()}
    print("region", json.dumps(region), flush=True)

    def blend(harm, rep, wgt):
        wgt = wgt.copy(); wgt[ego] = 0
        return np.clip(harm * (1 - wgt[..., None]) + rep * wgt[..., None],
                       0, 255).astype(np.uint8)

    def key_fill(name, ki):
        harm, gt = ev["harm"][ki], key_gts[ki]
        rep, err = preds["ssim0"][ki]
        if name == "base":
            return harm
        if name.startswith("soft"):
            k = float(name.replace("soft", ""))
            return blend(harm, rep, np.clip(err * k, 0, 1))
        if name.startswith("sigmoid"):
            thr = float(name.replace("sigmoid", "")) / 100
            return blend(harm, rep, 1 / (1 + np.exp(-(err - thr) / 0.03)))
        if name in ("pred10_feather4", "pred20_feather4", "pred10_dilate_feather"):
            frac = 0.20 if name.startswith("pred20") else 0.10
            m = topk_mask(err, frac, ego)
            if "dilate" in name:
                m = cv2.dilate(m.astype(np.uint8),
                               np.ones((7, 7), np.uint8)) > 0
            wgt = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4)
            return blend(harm, rep, np.clip(wgt * 1.5, 0, 1))
        if name == "full_unsharp":
            blur = cv2.GaussianBlur(rep, (0, 0), 2)
            out = np.clip(rep.astype(np.float32) * 1.5
                          - blur.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
            out[ego] = harm[ego]; return out
        if name == "left32_learned":
            m = np.zeros_like(ego); m[:, :int(W * 0.32)] = True
            wgt = cv2.GaussianBlur((m & ~ego).astype(np.float32), (0, 0), 4)
            return blend(harm, rep, np.clip(wgt * 1.5, 0, 1))
        for tag in ("composite0", "errweight0"):
            if name == f"{tag}_full":
                out = preds[tag][ki][0].copy(); out[ego] = harm[ego]
                return out
            if name == f"{tag}_soft4":
                r2, e2 = preds[tag][ki]
                return blend(harm, r2, np.clip(e2 * 4, 0, 1))
            if name == f"{tag}_pred10_feather":
                r2, e2 = preds[tag][ki]
                m = topk_mask(e2, 0.10, ego)
                wgt = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)
                return blend(harm, r2, np.clip(wgt * 1.5, 0, 1))
        raise ValueError(name)

    arms = ["base", "soft2", "soft4", "soft8", "sigmoid10", "sigmoid20",
            "pred10_feather4", "pred20_feather4", "pred10_dilate_feather",
            "full_unsharp", "left32_learned",
            "composite0_full", "composite0_soft4",
            "composite0_pred10_feather",
            "errweight0_full", "errweight0_soft4",
            "errweight0_pred10_feather"]
    summary = {"train_info": train_info, "region_diag": region,
               "refs": {"base": 0.6061}, "variants": {}}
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
            seq[n] = wimg; covs[n] = coverage_with_ego(0.8411)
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
        m["key_mae_excl_ego"] = round(float(np.mean([
            np.abs(key_imgs[ki].astype(np.float32)
                   - key_gts[ki].astype(np.float32)).mean(-1)[~ego].mean()
            for ki in range(len(KEY_POS))])), 2)
        summary["variants"][name] = m; images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key", m["edge_f1_key"],
              "key_mae", m["key_mae_excl_ego"],
              "sidecar_mae", m["sidecar"].get("mae"), flush=True)
        with open(os.path.join(args.out, "summary_follow.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    base = summary["variants"]["base"]
    for name, m in summary["variants"].items():
        m["delta_ssim_vs_base"] = round(m["ssim_mean"] - base["ssim_mean"], 4)
        m["edge_key_retention_vs_base"] = round(
            m["edge_f1_key"] / base["edge_f1_key"], 4)
    with open(os.path.join(args.out, "summary_follow.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    mid = len(INDICES) // 2
    best = max((n for n in arms if n != "base"),
               key=lambda n: summary["variants"][n]["ssim_mean"])
    show = ["base", "soft4", "composite0_soft4", "errweight0_soft4", best]
    rows = [label_frame(gts[mid], images[n][mid],
                        f"main sidecar-repair follow {n} SSIM "
                        f"{summary['variants'][n]['ssim_mean']} edge_key "
                        f"{summary['variants'][n]['edge_f1_key']} sidecarMAE "
                        f"{summary['variants'][n]['sidecar'].get('mae')}",
                        smoothing="ego_separated") for n in show]
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_follow_frame25.jpg"), quality=88)
    for name in [best]:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for i, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main sidecar-repair follow {name} frame {INDICES[i]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{i:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(args.out, f"gt_vs_{name}.mp4")],
                       check=True, capture_output=True)
    print("DONE best", best, json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)


if __name__ == "__main__":
    main()
