#!/usr/bin/env python3
"""T target-map improvement + camera-semantic rerun (sub1, 2027-01-01).

Queue item after stage d / blocked aligned-3diag collection:
target-map improvement then camera-semantic rerun.

Base: T atlas1536 (+-15m) UNet, base9 + dedicated camera-semantic CNN
encoder (10ch) FiLM into skips/bottleneck, render1920x1080, observed
fixed composite (unet_fixed_rainfb primary), ego separate overlay.
Diagnostic only: CARLA camera semantic GT labels, not real-car input.
Instance/actor-box 3-diagnostic rule: aligned cache blocked (CARLA
driver mismatch on sub1/sub2), so this is a camera-semantic-only
diagnostic rerun, NOT a 3-diagnostic judgement. No partial substitute.

Target-map improvement (loss-side, same median target cache):
- confidence weight from target count cnt_t (low-count cells downweighted)
- dynamic downweight where current vehicle/dynamic semantic > 0.1
- near-centre mild upweight, far mild downweight (radial)
- gradient loss upweighted on roadline semantic + strong target edges
Old-target matched arm uses the previous uniform weighting.
Semantic branch dropout 0.10 for fusion arms. No contrastive loss
(nocontrast baseline separation per Q14 lesson).
Arms (1500 steps, bs4, crop768, seed0, lr2e-4):
  oldtarget_fusion_on, targetmap_fusion_on, targetmap_fusion_off
  (FiLM frozen at zero = layer injection OFF), targetmap_remove,
  targetmap_farshuffle (train-time far scene+spatial shuffle)
Counterfactual eval of targetmap_fusion_on with remove/farshuffle.
Gate: eval15 delta >= +0.01 vs base_atlas1536_rainfb 0.7285,
edge_ret >= 0.80, disp50 no decline. Input-use evidence only if
fusion > remove AND fusion > farshuffle (counterfactual).
"""
import argparse, copy, json, os, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
from PIL import Image
import t_cam_sem_diag as C
import t_stage3_unet as U
import t_stage1 as S
import t_render_res as RR
from t_dedicated_fusion import build_fusion

RES, CROP = C.RES, C.CROP
ARMS = [
    # name, improved_target, mode, layer_on
    ("oldtarget_fusion_on", False, "fusion", True),
    ("targetmap_fusion_on", True, "fusion", True),
    ("targetmap_fusion_off", True, "fusion", False),
    ("targetmap_remove", True, "remove", True),
    ("targetmap_farshuffle", True, "farshuffle", True),
]
_xs = -S.ATLAS_HALF + (np.arange(RES) + 0.5) * (2 * S.ATLAS_HALF / RES)
_X, _Y = np.meshgrid(_xs, _xs)
RADIAL = np.sqrt(_X ** 2 + _Y ** 2).astype(np.float32)


def make_batch(cache, ids, improved, augment=True, rng=None):
    xs, ys, ws, gws = [], [], [], []
    for pid in ids:
        x_u8, x_f16, yt_u8, obs_t, cnt_t, obs_a, rain = cache[pid]
        w = np.zeros((RES, RES), np.float32)
        w[obs_t & ~obs_a] = 1.0
        w[obs_t & obs_a] = 0.15
        w[C.EGO_M & obs_t] = 1.0
        if augment and CROP < RES:
            y0 = np.random.randint(0, RES - CROP + 1)
            x0 = np.random.randint(0, RES - CROP + 1)
            sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        else:
            sl = (slice(None), slice(None))
        x = np.zeros((x_u8[sl].shape[0], x_u8[sl].shape[1], 19), np.float32)
        u8_idx = [0, 1, 2, 3, 5, 6] + list(range(9, 19))
        x[..., u8_idx] = x_u8[sl].astype(np.float32) / 255.0
        x[..., [4, 7, 8]] = x_f16[sl].astype(np.float32)
        yt = yt_u8[sl].astype(np.float32) / 255.0
        w = w[sl].copy()
        cnt = cnt_t[sl].astype(np.float32)
        radial = RADIAL[sl]
        if augment:
            if np.random.rand() < 0.5:
                x, yt, w = x[:, ::-1].copy(), yt[:, ::-1], w[:, ::-1]
                cnt, radial = cnt[:, ::-1], radial[:, ::-1]
                x[..., 8] *= -1
            if np.random.rand() < 0.5:
                x, yt, w = x[::-1].copy(), yt[::-1], w[::-1]
                cnt, radial = cnt[::-1], radial[::-1]
                x[..., 7] *= -1
        gw = np.ones_like(w)
        if improved:
            conf = 0.35 + 0.65 * np.clip(np.log1p(cnt) / np.log1p(24.0), 0, 1)
            dyn = np.maximum(x[..., 16], x[..., 17])
            dyn_f = np.where(dyn > 0.1, 0.15, 1.0).astype(np.float32)
            near_f = (1.25 - 0.5 * np.clip(radial / S.ATLAS_HALF, 0, 1)).astype(np.float32)
            w = w * conf * dyn_f * near_f
            lane = x[..., 10]
            tg = np.zeros_like(w)
            tg[:, 1:] += np.abs(yt[:, 1:] - yt[:, :-1]).mean(-1)
            tg[1:, :] += np.abs(yt[1:, :] - yt[:-1, :]).mean(-1)
            gw = 1.0 + 4.0 * lane + 2.0 * np.clip(tg * 4.0, 0, 1)
        xs.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
        ys.append(np.ascontiguousarray(yt.transpose(2, 0, 1)))
        ws.append(np.ascontiguousarray(w[None]))
        gws.append(np.ascontiguousarray(gw[None].astype(np.float32)))
    import torch
    return (torch.as_tensor(np.stack(xs), device="cuda"),
            torch.as_tensor(np.stack(ys), device="cuda"),
            torch.as_tensor(np.stack(ws), device="cuda"),
            torch.as_tensor(np.stack(gws), device="cuda"))


def loss_fn(model, x, y, w, gw, mode, dropout_p=0.0, rng=None):
    import torch
    xx = x
    if mode == "farshuffle":
        xx = x.clone()
        sem = torch.roll(x[:, 9:19], shifts=1, dims=0)
        sem = torch.roll(sem, shifts=(384, 384), dims=(2, 3))
        xx[:, 9:19] = sem
    elif dropout_p > 0 and rng is not None:
        keep = (rng.random(x.shape[0]) >= dropout_p)
        if not keep.all():
            xx = x.clone()
            xx[torch.as_tensor(~keep, device=x.device), 9:19] = 0
    pred = model(xx).float()
    l1 = ((pred - y).abs() * w).sum() / (w.sum() * 3)
    gx = (pred[..., 1:] - pred[..., :-1] - (y[..., 1:] - y[..., :-1])).abs()
    gy = (pred[..., 1:, :] - pred[..., :-1, :] - (y[..., 1:, :] - y[..., :-1, :])).abs()
    wx = torch.minimum(w[..., 1:], w[..., :-1]) * 0.5 * (gw[..., 1:] + gw[..., :-1])
    wy = torch.minimum(w[..., 1:, :], w[..., :-1, :]) * 0.5 * (gw[..., 1:, :] + gw[..., :-1, :])
    grad = (gx * wx).sum() / (wx.sum() * 3 + 1e-6) + (gy * wy).sum() / (wy.sum() * 3 + 1e-6)
    return l1 + 0.5 * grad, pred


def diagnostics(torch, cache, train_ids):
    """Pre-training token/feature diagnostics for semantic branch."""
    torch.manual_seed(0); np.random.seed(0)
    model = build_fusion(torch, "fusion").cuda()
    ids = train_ids[:8]
    x, y, w, gw = make_batch(cache, ids, True, augment=False)
    # crop centre 768 for diagnostics memory/speed
    s = slice(384, 384 + CROP)
    x, y, w, gw = x[:, :, s, s], y[:, :, s, s], w[:, :, s, s], gw[:, :, s, s]
    with torch.no_grad():
        skips, bot = model.sem(x[:, 9:19])
        sem_s = torch.roll(torch.roll(x[:, 9:19], 1, dims=0), (384, 384), dims=(2, 3))
        skips_s, bot_s = model.sem(sem_s)
        cos = []
        for a, b in zip(skips + [bot], skips_s + [bot_s]):
            af = a.flatten(1).float(); bf = b.flatten(1).float()
            cos.append(round(float(torch.nn.functional.cosine_similarity(af, bf, dim=1).mean()), 5))
        film_rms = []
        for film, f in zip(model.film, skips):
            film_rms.append(round(float(film(f).float().pow(2).mean().sqrt()), 6))
    model.train()
    loss, _ = loss_fn(model, x, y, w, gw, "fusion")
    model.zero_grad(); loss.backward()
    def gnorm(params):
        tot = 0.0
        for p in params:
            if p.grad is not None:
                tot += float(p.grad.float().pow(2).sum())
        return tot ** 0.5
    g_sem = gnorm(model.sem.parameters())
    g_base = gnorm(model.enc.parameters())
    g_film = gnorm(list(model.film.parameters()) + list(model.film_bot.parameters()))
    # 8-scene overfit probe: 24 steps bs2 on same 8 ids (centre crop)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    losses = []
    rng = np.random.default_rng(0)
    for step in range(24):
        idx = rng.integers(0, 8, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = loss_fn(model, x[idx], y[idx], w[idx], gw[idx], "fusion")
        opt.zero_grad(); l.backward(); opt.step()
        losses.append(float(l.detach()))
    diag = {
        "semantic_feature_cosine_correct_vs_farshuffle_per_scale": cos,
        "cosine_max": max(cos),
        "gradient_norm_semantic_encoder": round(g_sem, 6),
        "gradient_norm_base_encoder": round(g_base, 6),
        "gradient_ratio_sem_over_base": round(g_sem / max(g_base, 1e-12), 4),
        "gradient_norm_film": round(g_film, 6),
        "film_output_rms_at_init_per_scale": film_rms,
        "attention_entropy": "N/A - dense FiLM, no attention",
        "overfit_probe_8scene_loss_first": round(losses[0], 5),
        "overfit_probe_8scene_loss_last": round(losses[-1], 5),
        "overfit_probe_decrease_frac": round(1 - losses[-1] / max(losses[0], 1e-12), 4),
        "criteria": "cosine<=0.95, gradient ratio 0.2-5.0, overfit>=30% (diagnostic criteria, not Lee gate)",
    }
    print("DIAGNOSTICS", json.dumps(diag), flush=True)
    del model
    torch.cuda.empty_cache()
    return diag


def train_arm(torch, arm, improved, mode, layer_on, jobs, cache, out, steps=1500):
    ckpt = os.path.join(out, arm + ".pt")
    torch.manual_seed(0); np.random.seed(0)
    train_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs if s == "train"]
    hold_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs if s == "holdout"]
    model = build_fusion(torch, "remove" if mode == "remove" else "fusion").cuda()
    if not layer_on:
        for f in list(model.film) + [model.film_bot]:
            for p in f.parameters():
                p.requires_grad = False
    if os.path.isfile(ckpt):
        d = torch.load(ckpt, map_location="cuda")
        model.load_state_dict(d["model"])
        print(arm, "RESUME from checkpoint, skip training", flush=True)
        return model, d.get("hist", [])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0)

    def holdout():
        model.eval()
        num = den = hnum = snum = rnum = 0.0
        with torch.no_grad():
            for pid in hold_ids:
                x, y, w, gw = make_batch(cache, [pid], improved, augment=False)
                s = slice(384, 384 + CROP)
                x, y, w, gw = x[:, :, s, s], y[:, :, s, s], w[:, :, s, s], gw[:, :, s, s]
                m = (w > 0.5 * w.max()).float() if improved else (w > 0.5).float()
                # unobserved mask: recompute plain weight>0.5 equivalent via obs channels
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x).float()
                    xs = x.clone(); xs[:, 9:19] = torch.roll(x[:, 9:19], (384, 384), dims=(2, 3))
                    pred_s = model(xs).float()
                    xr = x.clone(); xr[:, 9:19] = 0
                    pred_r = model(xr).float()
                num += float(((pred - y).abs() * m).sum())
                snum += float(((pred_s - y).abs() * m).sum())
                rnum += float(((pred_r - y).abs() * m).sum())
                hnum += float(((x[:, :3] - y).abs() * m).sum())
                den += float(m.sum()) * 3
        model.train()
        return {"holdout_l1_unobs": round(num / max(den, 1), 5),
                "harmonic_l1_unobs": round(hnum / max(den, 1), 5),
                "holdout_l1_farshuffle_sem": round(snum / max(den, 1), 5),
                "holdout_l1_remove_sem": round(rnum / max(den, 1), 5),
                "holdout_farshuffle_gap": round((snum - num) / max(den, 1), 5),
                "holdout_remove_gap": round((rnum - num) / max(den, 1), 5)}

    hist = []
    t0 = time.time()
    print(arm, "train", len(train_ids), "hold", len(hold_ids),
          "improved", improved, "mode", mode, "layer_on", layer_on, flush=True)
    for step in range(1, steps + 1):
        ids = [train_ids[i] for i in rng.integers(0, len(train_ids), 4)]
        x, y, w, gw = make_batch(cache, ids, improved, augment=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = loss_fn(model, x, y, w, gw, mode,
                              dropout_p=0.10 if mode == "fusion" else 0.0, rng=rng)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            free, _ = torch.cuda.mem_get_info()
            if free < 6144 * 1024 * 1024:
                raise RuntimeError(f"VRAM guard free {free//2**20}MiB")
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1), **holdout()}
            hist.append(row)
            print(arm, row, flush=True)
            torch.save({"model": model.state_dict(), "arm": arm, "hist": hist}, ckpt)
    return model, hist


def hole_boundary(finals, prep_out):
    out = {}
    for arm, per in finals.items():
        hl = bl = hn = bn = 0.0
        for run, idx in S.DISP:
            pid = f"{run}_frame_{idx:06d}"
            if pid not in per:
                continue
            prep = dict(np.load(os.path.join(prep_out, "eval_prep1920", pid + ".npz")))
            hole = prep["hole"].astype(np.uint8)
            gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H).astype(np.float32)
            im = per[pid].astype(np.float32)
            dil = cv2.dilate(hole, np.ones((15, 15), np.uint8))
            ero = cv2.erode(hole, np.ones((15, 15), np.uint8))
            band = (dil > 0) & (ero == 0)
            hm = hole > 0
            hl += float(np.abs(im[hm] - gt[hm]).mean()) if hm.any() else 0
            hn += 1
            bl += float(np.abs(im[band] - gt[band]).mean()) if band.any() else 0
            bn += 1
        out[arm] = {"disp50_hole_L1_255": round(hl / max(hn, 1), 3),
                    "disp50_boundary_L1_255": round(bl / max(bn, 1), 3)}
    return out


def make_media(finals, prep_out, out):
    arms = ["oldtarget_fusion_on", "targetmap_fusion_on", "targetmap_fusion_off",
            "targetmap_remove", "targetmap_farshuffle"]
    rows = []
    for pid in S.REP:
        run, idx = pid.rsplit("_frame_", 1)
        gt = RR.load_gt_wh(run, int(idx), C.RENDER_W, C.RENDER_H)
        prep = dict(np.load(os.path.join(prep_out, "eval_prep1920", pid + ".npz")))
        base = C.apply_ego1920(prep["base"].copy())
        harm = C.fast_harmonic_res(prep["col_a"], prep["obs_a"])
        base1536 = base if bool(prep["rain"]) else C.apply_ego1920(
            S.apply_atlas(prep["base"], harm, prep["gx"], prep["gy"], prep["gvalid"]))
        items = [(gt, "GT1920up"), (base1536, "base1536")] + \
                [(finals[a][pid], a) for a in arms]
        cells = []
        for im, tag in items:
            im2 = np.asarray(Image.fromarray(im).resize((512, 288), Image.LANCZOS))
            cells.append(S.label(im2, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    contact = os.path.join(out, "contact_targetmap_camsem.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    fdir = os.path.join(out, "frames_gt_vs_targetmap")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H)
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(gt).resize((512, 288))), "GT"),
            S.label(np.asarray(Image.fromarray(finals["targetmap_fusion_on"][pid]).resize((512, 288))),
                    "targetmap_fusion_on")])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(out, "gt_vs_targetmap_fusion_on.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=False, capture_output=True)
    return {"contact": contact, "video": video}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--prep-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    args = ap.parse_args()
    prep_out = os.path.abspath(args.prep_out)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    cfg = {"data": os.path.abspath(args.data), "code": os.path.abspath(args.code),
           "out": prep_out, "median_out": "", "stage2_out": "",
           "ffmpeg": "ffmpeg", "g_img": ""}
    U._init(cfg); C.CFG.update(cfg)
    import torch
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "total", total // 2**20,
          "free_frac", round(free / total, 3), flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule free<30%")
    jobs = U.select_frames()
    cache, used_jobs, skipped = C.load_train_cache(jobs, workers=8)
    print("cache", len(cache), "skipped", skipped, flush=True)
    train_ids = [f"{r}_frame_{i:06d}" for s, r, i in used_jobs if s == "train"]
    diag = diagnostics(torch, cache, train_ids)
    models, results = {}, {}
    for arm, improved, mode, layer_on in ARMS:
        model, hist = train_arm(torch, arm, improved, mode, layer_on,
                                used_jobs, cache, out, steps=args.steps)
        models[arm] = model
        results[arm] = {"steps": args.steps, "improved_target": improved,
                        "mode": mode, "layer_on": layer_on, "hist": hist,
                        "final": hist[-1] if hist else {}}
        print("ARM TRAIN DONE", arm, results[arm]["final"], flush=True)
    del cache
    # counterfactual eval copies of targetmap_fusion_on
    cf_remove = copy.deepcopy(models["targetmap_fusion_on"]); cf_remove.mode = "remove"
    cf_shuffle = copy.deepcopy(models["targetmap_fusion_on"]); cf_shuffle.mode = "shuffle"
    models["targetmap_counter_remove"] = cf_remove
    models["targetmap_counter_farshuffle"] = cf_shuffle
    cfg["data"] = os.path.abspath(args.eval_data)
    U._init(cfg); C.CFG.update(cfg); S._pose_cache.clear()
    rows, agg, finals, media, coverage = C.evaluate_all(models, torch)
    hb = hole_boundary(finals, prep_out)
    media_files = make_media(finals, prep_out, out)
    summary = {
        "experiment": "T target-map improvement + camera-semantic rerun (sub1)",
        "condition": ("atlas1536 +-15m cell1.95cm, render1920x1080, GT1280x720 upscaled, "
                      "base9+dedicated camera-semantic10 FiLM, observed fixed rainfb primary, "
                      "ego separate, diagnostic GT semantic only, instance/actor aligned cache "
                      "blocked so NOT 3-diagnostic judgement, semantic dropout0.10, nocontrast, "
                      "1500 steps bs4 crop768 seed0"),
        "target_map_improvement": ("confidence cnt_t weight, dynamic vehicle/dynamic downweight0.15, "
                                   "near radial weight, roadline+target-edge gradient upweight; "
                                   "oldtarget arm uniform weighting matched"),
        "diagnostics": diag,
        "arms": results, "agg": agg, "media": media,
        "hole_boundary": hb, "media_files": media_files,
        "coverage_sample": coverage[:3],
        "gate": "eval15 base0.7285 +0.01, edge_ret>=0.80, disp50 no decline vs base0.6720",
    }
    path = os.path.join(out, "summary_targetmap_camsem.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for arm in models:
        print(arm, "eval15", agg["eval15"]["arms"][arm + "_unet_fixed_rainfb"],
              "disp50", agg["disp50"]["arms"][arm + "_unet_fixed_rainfb"],
              media[arm], hb.get(arm), flush=True)
    print("DONE", path, media_files, flush=True)


if __name__ == "__main__":
    main()
