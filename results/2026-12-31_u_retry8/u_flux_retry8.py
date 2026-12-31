#!/usr/bin/env python3
"""U retry (Lee 2026-12-31 21:05): injection strength/position redesign,
position-loss strengthening, and 8-frame segment generation.

Tesla segment form tested here: the previous generated segment (8 frames)
is ego-warped frame-by-frame to the corresponding frames of the next
segment, noised (sigma0), and used as the starting state from which the
next 8 frames are generated jointly as one batch.  The same trained
adapter is also evaluated in 1-frame form: previous generated frame
(1 frame) ego-warped + noised -> next 1 frame, sequentially.  This is
the segment8 vs frame1 comparison Lee ordered 2026-12-31 21:06 KST.

Why redesign: previous U parallel/warp arms injected residuals at
8 FLUX sites with learned scale ~0.10-0.18 and hook RMS exploding to
~1-2 at late single blocks; remove/shuffle did not drop (no input-use
evidence) and output collapsed to an average road.  Here adapter output
is RMS-normalized per site to a fixed target (0.05 or 0.15 sweep) and
injection sites are redesigned (early/mid only vs all sites).
Position loss: GT Sobel+Canny token weight 1+18*edge (was 1+2*edge),
x0 loss weight 1.0 (was 0.5), latent spatial-gradient loss x2,
segment temporal-difference loss x1, hard-negative contrast margin
0.05 weight 3 (was 0.02/1), branch dropout 0.25 (was 0.15).
Previous generated screen is NOT sent to the adapter as a branch input
beyond the temporal branch latent; the segment start state goes to the
generator latent directly.  Adapter carries fisheye RGB/depth/diag
condition features.

Generation/supervision 512x288 (existing U cache), render 768x432
upscale+ego composite.  Not native 1920; scores are continuity
diagnostics against old U/F2, gate labelled accordingly.
Input-use evidence only if fusion > remove AND fusion > shuffle.
"""
import argparse, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u_flux_schnell as U
import u_flux_parallel as P
import u_flux_warp as W

OUT = os.path.join(U.ROOT, "out_retry8")
BRANCHES = P.BRANCHES
ALL_SITES = [f"d{i}" for i in U.DOUBLE_SITES] + \
            [f"s{i}" for i in U.SINGLE_SITES]
EARLYMID_SITES = ["d0", "d6", "d12", "s0", "s12"]
ARMS = {
    "seg8_earlymid_rms005": {"sites": EARLYMID_SITES, "rms": 0.05},
    "seg8_all_rms005": {"sites": ALL_SITES, "rms": 0.05},
    "seg8_earlymid_rms015": {"sites": EARLYMID_SITES, "rms": 0.15},
}
SEG = 8
SIGMA0 = 0.5


def wrap_feats(adapter, batch, cfg, drop=None):
    feats = adapter(batch, branch_drop=drop)
    out = {}
    for s in cfg["sites"]:
        f = feats[s]
        denom = f.float().pow(2).mean(dim=(1, 2), keepdim=True) \
            .sqrt().clamp_min(1e-6)
        out[s] = (f.float() * (cfg["rms"] / denom)).to(f.dtype)
    return out


def position_weights(gt_u8_batch):
    """GT Sobel+Canny position weight per token, 1+18*edge (B,576)."""
    ws = []
    for img in np.asarray(gt_u8_batch):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        canny = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
        canny = cv2.dilate(canny, np.ones((3, 3), np.uint8))
        edge = np.clip(mag / (np.percentile(mag, 95) + 1e-6), 0, 1)
        edge = np.maximum(edge, canny)
        small = cv2.resize(edge, (U.TOK_W, U.TOK_H),
                           interpolation=cv2.INTER_AREA)
        small = small / (np.percentile(small, 95) + 1e-6)
        ws.append((1.0 + 18.0 * np.clip(small, 0, 1)).reshape(-1))
    return np.stack(ws).astype(np.float32)


def segment_windows(meta, train_idx):
    by_run = {}
    for i in train_idx:
        run = meta["train_pids"][i].rsplit("_frame_", 1)[0]
        by_run.setdefault(run, []).append(i)
    segs = []
    for run, idxs in by_run.items():
        for s in range(0, len(idxs) - SEG + 1, 2):
            segs.append(idxs[s:s + SEG])
    return segs


def train_arm(torch, pipe, arm, cfg, steps, lr=2e-4, seed=0):
    data = W.load_warp_cache()
    meta = data["meta"]
    pids = meta["train_pids"]
    train_idx = [i for i, p in enumerate(pids)
                 if p.rsplit("_frame_", 1)[0] not in U.HOLDOUT_RUNS]
    segs = segment_windows(meta, train_idx)
    seg_w = np.array([np.mean([meta["weights"][i] for i in s])
                      for s in segs], np.float64)
    seg_w /= seg_w.sum()
    print(arm, "segments", len(segs), "train frames", len(train_idx),
          "sites", cfg["sites"], "rms", cfg["rms"], flush=True)
    gt_lat = U.encode_gt_latents(torch, pipe, data["gt_train"])
    prev_lat_all = U.encode_gt_latents(torch, pipe,
                                       data["prevgt_train"])
    emb, pooled = U.prompt_embeds(torch, pipe)
    sigmas, _ts = U.sigmas_for(torch, pipe, 4)
    adapter = P.build_parallel(torch, "fusion")
    pipe.transformer.enable_gradient_checkpointing()
    npar = sum(p.numel() for p in adapter.parameters())
    print(arm, "adapter params", npar, flush=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    inj = U.Injector(pipe.transformer)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hist, t0 = [], time.time()
    os.makedirs(OUT, exist_ok=True)
    for step in range(1, steps + 1):
        idx = segs[int(rng.choice(len(segs), p=seg_w))]
        prev_clean = prev_lat_all[idx].cuda().float()
        prev = prev_clean + 0.15 * torch.randn_like(prev_clean)
        keep = 0.0 if rng.random() < 0.2 else 1.0
        prev = prev * keep
        batch = P.make_batch(torch, data, "train", idx, prev_lat=prev)
        batch["prev_valid"] = torch.full((SEG,), keep, device="cuda")
        neg = P.shuffle_batch(batch, BRANCHES)
        if step % 3 == 0:
            neg = dict(batch)
            cond = batch["cond"].clone()
            cond[:, 3:45] = torch.roll(cond[:, 3:45],
                                       shifts=(96, 96), dims=(2, 3))
            neg["cond"] = cond
            neg["prev_lat"] = torch.roll(batch["prev_lat"], 1, 0)
        drop = {name: torch.as_tensor(rng.random(SEG) < 0.25,
                                      device="cuda")
                for name in BRANCHES}
        all_drop = drop[BRANCHES[0]].clone()
        for name in BRANCHES[1:]:
            all_drop &= drop[name]
        drop["rgb"] = drop["rgb"] & ~all_drop
        x0 = gt_lat[idx].cuda().float()
        noise = torch.randn_like(x0)
        sigma = float(rng.choice(sigmas)) if rng.random() < 0.8 \
            else float(rng.uniform(0.25, 1.0))
        segment_mode = rng.random() < 0.5
        if segment_mode:
            sigma = max(sigma, 0.3)
            xt = (1 - sigma) * prev_clean + sigma * noise
            target_v = (xt - x0) / sigma
        else:
            xt = (1 - sigma) * x0 + sigma * noise
            target_v = noise - x0
        ew = torch.as_tensor(position_weights(data["gt_train"][idx]),
                             device="cuda")
        xt2 = torch.cat([xt, xt], 0)
        feats_c = wrap_feats(adapter, batch, cfg, drop=drop)
        feats_n = wrap_feats(adapter, neg, cfg)
        feats = {s: torch.cat([feats_c[s], feats_n[s]], 0)
                 for s in feats_c}
        inj.feats = feats
        pred = U.transformer_fwd(
            torch, pipe, xt2.to(torch.bfloat16), sigma,
            emb.repeat(2 * SEG, 1, 1),
            pooled.repeat(2 * SEG, 1), 2 * SEG).float()
        inj.feats = None
        per = ((pred - target_v.repeat(2, 1, 1)) ** 2).mean(-1)
        per = (per * ew.repeat(2, 1)).sum(1) / ew.sum(1).repeat(2)
        loss_c, loss_n = per[:SEG], per[SEG:]
        x0_hat = xt - sigma * pred[:SEG]
        loss_x0 = ((x0_hat - x0).abs().mean(-1) * ew).sum(1) / ew.sum(1)
        h = x0_hat.reshape(SEG, U.TOK_H, U.TOK_W, -1)
        g = x0.reshape(SEG, U.TOK_H, U.TOK_W, -1)
        loss_grad = (h[:, :, 1:] - h[:, :, :-1]
                     - (g[:, :, 1:] - g[:, :, :-1])).abs().mean() \
            + (h[:, 1:] - h[:, :-1]
               - (g[:, 1:] - g[:, :-1])).abs().mean()
        loss_temp = ((x0_hat[1:] - x0_hat[:-1])
                     - (x0[1:] - x0[:-1])).abs().mean()
        loss_contrast = torch.relu(0.05 - (loss_n - loss_c)).mean()
        loss = loss_c.mean() + 1.0 * loss_x0.mean() \
            + 2.0 * loss_grad + 1.0 * loss_temp \
            + 3.0 * loss_contrast
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0 or step == steps:
            free, _tot = U.vram_guard(torch)
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "loss_c": round(float(loss_c.mean().detach()), 5),
                   "loss_neg": round(float(loss_n.mean().detach()), 5),
                   "gap": round(float((loss_n - loss_c).mean()
                                      .detach()), 5),
                   "contrast": round(float(loss_contrast.detach()), 5),
                   "loss_x0": round(float(loss_x0.mean().detach()), 5),
                   "loss_grad": round(float(loss_grad.detach()), 5),
                   "loss_temp": round(float(loss_temp.detach()), 5),
                   "sigma": round(sigma, 3),
                   "segment_mode": bool(segment_mode),
                   "grad_norm": round(float(gn), 3),
                   "hook_rms": {k: round(v, 4)
                                for k, v in inj.rms.items()},
                   "free_mib": int(free),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print(arm, row, flush=True)
            torch.save({"adapter": adapter.state_dict(), "arm": arm,
                        "cfg": cfg, "steps": step, "hist": hist},
                       os.path.join(OUT, f"{arm}_ckpt.pt"))
    inj.close()
    torch.save({"adapter": adapter.state_dict(), "arm": arm, "cfg": cfg,
                "steps": steps, "hist": hist},
               os.path.join(OUT, f"{arm}.pt"))
    return adapter, {"steps": steps, "segment_frames": SEG,
                     "frames_seen": steps * SEG, "lr": lr,
                     "params": npar, "hist": hist,
                     "train_sec": round(time.time() - t0, 1),
                     "sites": cfg["sites"], "rms_target": cfg["rms"],
                     "position_weight": "1+18*Sobel/Canny edge",
                     "contrast_margin": 0.05, "contrast_weight": 3.0,
                     "branch_dropout": 0.25}


def denoise(torch, pipe, adapter, cfg, data, idxs, starts=None,
            sigma0=SIGMA0, zero_branches=(), shuffle_branches=(),
            layerwise_latest=False):
    """Generate len(idxs) frames as one batch. starts: (B,576,64)
    previous-segment/frame latents noised at sigma0, or None."""
    from geo_ego_separated import composite_ego_opaque
    emb, pooled = U.prompt_embeds(torch, pipe)
    b = len(idxs)
    batch = P.make_batch(torch, data, "eval", idxs, prev_lat=starts)
    batch["prev_valid"] = torch.ones(b, device="cuda") \
        if starts is not None else torch.zeros(b, device="cuda")
    if shuffle_branches:
        n_all = len(data["cond_eval"])
        other = P.make_batch(torch, data, "eval",
                             [(i + 25) % n_all for i in idxs],
                             prev_lat=starts)
        cond = batch["cond"].clone()
        if "geom" in shuffle_branches:
            cond[:, 3:9] = other["cond"][:, 3:9]
        if "diag" in shuffle_branches:
            cond[:, 9:45] = other["cond"][:, 9:45]
        batch["cond"] = cond
        if "rgb" in shuffle_branches:
            batch["fish"] = other["fish"]
            batch["dino"] = other["dino"]
        if "temporal" in shuffle_branches:
            oi = [(i + 25) % n_all for i in idxs]
            batch["prev_lat"] = U.encode_gt_latents(
                torch, pipe, data["prevgt_eval"][oi]).cuda().float()
            batch["prev_valid"] = torch.ones(b, device="cuda")
    if zero_branches:
        batch = P.zero_batch(batch, list(zero_branches))
    noises = []
    for i in idxs:
        g = torch.Generator("cuda").manual_seed(1000 + i)
        noises.append(torch.randn(1, U.TOK_H * U.TOK_W, 64,
                                  device="cuda", generator=g))
    noise = torch.cat(noises, 0)
    if starts is not None and sigma0 < 1.0:
        x = (1 - sigma0) * starts.float() + sigma0 * noise
        sigmas = [sigma0, sigma0 * 0.75, sigma0 * 0.5, sigma0 * 0.25]
    else:
        x = noise
        sigmas, _ = U.sigmas_for(torch, pipe, 4)
    inj = U.Injector(pipe.transformer) if adapter is not None else None
    with torch.no_grad():
        feats = wrap_feats(adapter, batch, cfg) \
            if adapter is not None else None
        for k, sigma in enumerate(sigmas):
            sn = sigmas[k + 1] if k + 1 < len(sigmas) else 0.0
            if layerwise_latest and adapter is not None and k > 0:
                # Latest-feature reinjection: recompute adapter
                # features at each denoising step with the current
                # latent estimate as the temporal-branch input, so
                # deeper/later layers see fresher features than the
                # ones computed before generation started.
                batch2 = dict(batch)
                batch2["prev_lat"] = x.detach().float()
                batch2["prev_valid"] = torch.ones(b, device="cuda")
                if zero_branches:
                    batch2 = P.zero_batch(batch2, list(zero_branches))
                feats = wrap_feats(adapter, batch2, cfg)
            if inj is not None:
                inj.feats = feats
            v = U.transformer_fwd(torch, pipe, x.to(torch.bfloat16),
                                  sigma, emb.repeat(b, 1, 1),
                                  pooled.repeat(b, 1), b).float()
            if inj is not None:
                inj.feats = None
            x = x + (sn - sigma) * v
    if inj is not None:
        inj.close()
    raw = U.decode_packed(torch, pipe, x)
    disp = []
    for im in raw:
        up = np.asarray(Image.fromarray(im).resize((768, 432),
                                                   Image.LANCZOS))
        disp.append(composite_ego_opaque(up))
    U.vram_guard(torch)
    return disp, raw


def poses_of(data, idxs):
    meta = data["meta"]
    out = []
    for idx in idxs:
        run, fidx = meta["eval_pids"][idx].rsplit("_frame_", 1)
        out.append(W.gt_pose(U.EVAL_DATA, run, int(fidx)))
    return out


def gen_segment8(torch, pipe, adapter, cfg, data, idxs, focal,
                 sigma0=SIGMA0, warp=True, zero_branches=(),
                 shuffle_branches=(), layerwise_latest=False):
    """Previous segment (8 generated frames) ego-warped to the
    corresponding next-segment frames, noised, next 8 generated
    jointly as one batch."""
    imgs, prev_raw, prev_poses = [], None, None
    for s in range(0, len(idxs), SEG):
        block = idxs[s:s + SEG]
        poses = poses_of(data, block)
        starts = None
        if prev_raw is not None:
            src = []
            for j in range(len(block)):
                pj = min(j, len(prev_raw) - 1)
                src.append(W.warp_image(prev_raw[pj], prev_poses[pj],
                                        poses[j], focal)
                           if warp else prev_raw[pj])
            starts = U.encode_gt_latents(
                torch, pipe, np.stack(src).astype(np.uint8)) \
                .cuda().float()
        disp, raw = denoise(torch, pipe, adapter, cfg, data, block,
                            starts=starts, sigma0=sigma0,
                            zero_branches=zero_branches,
                            shuffle_branches=shuffle_branches,
                            layerwise_latest=layerwise_latest)
        imgs.extend(disp)
        prev_raw, prev_poses = raw, poses
    return imgs


def gen_frame1(torch, pipe, adapter, cfg, data, idxs, focal,
               sigma0=SIGMA0, warp=True):
    """1-frame generation, 1 previous generated frame input,
    sequential. Same adapter/conditions as segment8."""
    imgs, prev_raw, prev_pose = [], None, None
    for idx in idxs:
        pose = poses_of(data, [idx])[0]
        starts = None
        if prev_raw is not None:
            src = W.warp_image(prev_raw, prev_pose, pose, focal) \
                if warp else prev_raw
            starts = U.encode_gt_latents(
                torch, pipe, src[None].astype(np.uint8)).cuda().float()
        disp, raw = denoise(torch, pipe, adapter, cfg, data, [idx],
                            starts=starts, sigma0=sigma0)
        imgs.extend(disp)
        prev_raw, prev_pose = raw[0], pose
    return imgs


def eval_arm(torch, pipe, arm, cfg, adapter, data, focal):
    eval_idx, disp_idx = list(range(15)), list(range(15, 65))
    eval_gts = [np.asarray(data["gt_eval"][i]) for i in eval_idx]
    disp_gts = [np.asarray(data["gt_eval"][i]) for i in disp_idx]
    res = {"sites": cfg["sites"], "rms_target": cfg["rms"],
           "sigma0": SIGMA0}
    t0 = time.time()
    ev = []
    for s in range(0, 15, 5):
        d, _r = denoise(torch, pipe, adapter, cfg, data,
                        eval_idx[s:s + 5])
        ev.extend(d)
    ea, _ = U.summarize(ev, eval_gts)
    res["eval15"] = ea
    print("EVAL", arm, "eval15", ea, flush=True)
    seg = gen_segment8(torch, pipe, adapter, cfg, data, disp_idx, focal)
    da, _ = U.summarize(seg, disp_gts)
    res["disp50_segment8"] = da
    res["disp50_segment8_bg_motion"] = U.bg_motion(seg, disp_gts)
    print("EVAL", arm, "disp50_segment8", da,
          res["disp50_segment8_bg_motion"], flush=True)
    fr1 = gen_frame1(torch, pipe, adapter, cfg, data, disp_idx, focal)
    fa, _ = U.summarize(fr1, disp_gts)
    res["disp50_frame1"] = fa
    res["disp50_frame1_bg_motion"] = U.bg_motion(fr1, disp_gts)
    print("EVAL", arm, "disp50_frame1", fa,
          res["disp50_frame1_bg_motion"], flush=True)
    res["segment8_minus_frame1_ssim"] = round(
        da["ssim"] - fa["ssim"], 4)
    lay = gen_segment8(torch, pipe, adapter, cfg, data, disp_idx,
                       focal, layerwise_latest=True)
    la, _ = U.summarize(lay, disp_gts)
    res["disp50_segment8_layerwise_latest"] = la
    res["disp50_segment8_layerwise_latest_bg_motion"] = \
        U.bg_motion(lay, disp_gts)
    res["layerwise_minus_segment8_ssim"] = round(
        la["ssim"] - da["ssim"], 4)
    res["layerwise_minus_frame1_ssim"] = round(
        la["ssim"] - fa["ssim"], 4)
    print("EVAL", arm, "disp50_segment8_layerwise_latest", la,
          res["disp50_segment8_layerwise_latest_bg_motion"],
          flush=True)
    for name, kw in (("remove_all", {"zero_branches": BRANCHES}),
                     ("shuffle_all", {"shuffle_branches": BRANCHES}),
                     ("nowarp_segment8", {"warp": False})):
        imgs = gen_segment8(torch, pipe, adapter, cfg, data, disp_idx,
                            focal, **kw)
        a, _ = U.summarize(imgs, disp_gts)
        res[f"disp50_{name}"] = a
        print("CONTROL", arm, name, a["ssim"], flush=True)
    for s0 in (0.3, 0.7):
        imgs = gen_segment8(torch, pipe, adapter, cfg, data, disp_idx,
                            focal, sigma0=s0)
        a, _ = U.summarize(imgs, disp_gts)
        res[f"disp50_segment8_sigma{int(s0 * 10):02d}"] = a
        print("CONTROL", arm, f"segment8_sigma{s0}", a["ssim"],
              flush=True)
    U.OUT = OUT
    contact, video, sha = U.media(f"{arm}_segment8", ev, eval_gts,
                                  seg, disp_gts)
    res.update({"contact_segment8": contact, "video_segment8": video,
                "sha256_segment8": sha})
    contact, video, sha = U.media(f"{arm}_frame1", ev, eval_gts,
                                  fr1, disp_gts)
    res.update({"contact_frame1": contact, "video_frame1": video,
                "sha256_frame1": sha})
    contact, video, sha = U.media(f"{arm}_layerwise", ev, eval_gts,
                                  lay, disp_gts)
    res.update({"contact_layerwise": contact,
                "video_layerwise": video,
                "sha256_layerwise": sha})
    res["eval_sec"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    focal = W.prep_warp()
    import torch
    free, total = U.vram_guard(torch)
    print(f"VRAM free {free}MiB / {total}MiB ({100*free/total:.0f}%)",
          flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule: free <30%")
    os.makedirs(OUT, exist_ok=True)
    summary_path = os.path.join(OUT, "summary_retry8.json")
    summary = json.load(open(summary_path)) \
        if os.path.isfile(summary_path) else {"arms": {}}
    summary.update({
        "definition": "U retry REASON (Lee 2026-12-31 21:07): previous "
                      "U results were far too bad (eval15 0.375-0.379, "
                      "no input-use evidence), so this re-experiment "
                      "reinforces U first; the 3-way comparison "
                      "(segment8 / frame1 / segment8+layerwise-latest) "
                      "is secondary evidence, not the purpose. "
                      "Reinforcement: injection RMS-normalized scale "
                      "sweep + "
                      "early/mid vs all sites, position loss "
                      "1+18*edge + gradient/temporal loss, "
                      "8-frame segment generation (previous segment "
                      "8 frames ego-warped+noised -> next 8 jointly) "
                      "vs 1-frame generation (previous 1 frame) "
                      "same adapter, sub1, Lee 2026-12-31 21:05/21:06",
        "tesla_segment_note": "Tesla generates 8 frames at once from "
                              "the noised previous segment; it does "
                              "not reinsert all 8 one by one. "
                              "segment8 here follows that form; "
                              "frame1 is the 1-in/1-out comparison.",
        "generation_supervision": "512x288 cache, render 768x432 "
                                  "upscale; not native 1920, "
                                  "continuity diagnostic",
        "gate": {"f2_eval15": 0.6230, "f2_disp50": 0.5883,
                 "delta_ssim": 0.01, "edge_retention": 0.80},
        "input_use_criterion": "fusion > remove AND fusion > shuffle",
        "previous_u": {"parallel_fusion_eval15": 0.3750,
                       "parallel_fusion_disp50": 0.3115,
                       "warp_eval15": 0.3785, "warp_disp50": 0.4225}})

    def save():
        json.dump(summary, open(summary_path, "w"),
                  ensure_ascii=False, indent=1)
    save()
    pipe = U.load_pipe(torch)
    print("pipe loaded", flush=True)
    data = W.load_warp_cache()
    for arm in args.arms.split(","):
        cfg = ARMS[arm]
        final = os.path.join(OUT, f"{arm}.pt")
        if os.path.isfile(final) and args.steps >= 1500:
            adapter = P.build_parallel(torch, "fusion")
            ck = torch.load(final, map_location="cuda")
            adapter.load_state_dict(ck["adapter"]); adapter.eval()
            print(arm, "loaded existing final, skip train", flush=True)
        else:
            adapter, info = train_arm(torch, pipe, arm, cfg, args.steps)
            summary["arms"].setdefault(arm, {})["train"] = info
            save()
        if not args.skip_eval:
            adapter.eval()
            res = eval_arm(torch, pipe, arm, cfg, adapter, data, focal)
            summary["arms"].setdefault(arm, {}).update(res)
            save()
            print("ARM_DONE", arm, res["eval15"]["ssim"],
                  res["disp50_segment8"]["ssim"],
                  res["disp50_frame1"]["ssim"],
                  res["disp50_segment8_layerwise_latest"]["ssim"],
                  flush=True)
        del adapter
        torch.cuda.empty_cache()
    print("DONE u-retry8", flush=True)


if __name__ == "__main__":
    main()
