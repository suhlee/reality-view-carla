#!/usr/bin/env python3
"""T reinforcement (sub1): semantic_completed + uncertainty, non-zero FiLM,
hole/boundary separated loss, ON/OFF, remove/far-shuffle controls.

Diagnostic semantic only. Instance/actor-box aligned cache is absent, so the
3-diagnostic arm is BLOCKED and no partial 3-diagnostic judgement is made.
Observed atlas fixed in primary composite, ego separate, render1920.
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
import t_targetmap_camsem as TM

RES, CROP = C.RES, C.CROP
# name, variant(original/completed/completed_unc), mode, layer_on
ARMS = [
    ("sem_original_on", "original", "fusion", True),
    ("sem_completed_on", "completed", "fusion", True),
    ("sem_completed_unc_on", "completed_unc", "fusion", True),
    ("sem_completed_unc_off", "completed_unc", "fusion", False),
    ("sem_completed_unc_remove", "completed_unc", "remove", True),
    ("sem_completed_unc_farshuffle", "completed_unc", "farshuffle", True),
]
FILM_STD = 0.05


def complete_semantic(torch, sem):
    """Propagate observed semantic fractions into holes (diagnostic input only).

    sem: (B,10,H,W), channels 0..8 fractions, 9 observed mask.
    Returns completed (B,10,H,W) and uncertainty (B,1,H,W).
    Low-res masked diffusion anchored at observed cells; observed kept exact.
    """
    F = torch.nn.functional
    frac, obs = sem[:, :9], sem[:, 9:10].clamp(0, 1)
    h, w = sem.shape[-2:]
    small = 384
    fs = F.interpolate(frac * obs, (small, small), mode="area")
    os_ = F.interpolate(obs, (small, small), mode="area")
    anchor = (os_ > 0.05).float()
    cur = fs / os_.clamp_min(1e-6)
    cur = cur * anchor
    # global mean fallback for regions with no anchor nearby
    gmean = (frac * obs).sum((2, 3), keepdim=True) / obs.sum((2, 3), keepdim=True).clamp_min(1.0)
    cur = cur + gmean * (1 - anchor)
    for _ in range(60):
        blur = F.avg_pool2d(F.pad(cur, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        cur = anchor * (fs / os_.clamp_min(1e-6)) + (1 - anchor) * blur
    comp = F.interpolate(cur, (h, w), mode="bilinear", align_corners=False)
    comp = obs * frac + (1 - obs) * comp
    comp = comp / comp.sum(1, keepdim=True).clamp_min(1e-6)
    # uncertainty: distance proxy from blurred observed mask + entropy
    blur_obs = F.avg_pool2d(F.pad(obs, (16, 16, 16, 16), mode="replicate"), 33, stride=1)
    ent = -(comp.clamp_min(1e-6).log() * comp).sum(1, keepdim=True) / np.log(9.0)
    unc = (0.7 * (1 - blur_obs.clamp(0, 1)) + 0.3 * ent) * (1 - obs)
    return torch.cat([comp, obs], 1), unc.clamp(0, 1)


def build_model(torch, variant="completed_unc", mode="fusion", layer_on=True,
                film_std=FILM_STD, base=32):
    nn = torch.nn
    sem_ch = 11 if variant == "completed_unc" else 10

    class Block(nn.Module):
        def __init__(self, c0, c1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(c0, c1, 3, padding=1), nn.GroupNorm(8, c1), nn.SiLU(),
                nn.Conv2d(c1, c1, 3, padding=1), nn.GroupNorm(8, c1), nn.SiLU())
        def forward(self, x):
            return self.net(x)

    class SemEnc(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.blocks = nn.ModuleList(); c = sem_ch
            for co in ch:
                self.blocks.append(Block(c, co)); c = co
            self.pool = nn.MaxPool2d(2)
            self.bot = Block(ch[-1], ch[-1] * 2)
        def forward(self, x):
            skips = []; h = x
            for blk in self.blocks:
                h = blk(h); skips.append(h); h = self.pool(h)
            return skips, self.bot(h)

    class TReinforceUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variant, self.mode, self.layer_on = variant, mode, layer_on
            ch = [base, base * 2, base * 4, base * 8]; self.ch = ch
            self.enc = nn.ModuleList(); c = 9
            for co in ch:
                self.enc.append(Block(c, co)); c = co
            self.pool = nn.MaxPool2d(2); self.bot = Block(ch[-1], ch[-1] * 2)
            self.sem = SemEnc(ch)
            self.film = nn.ModuleList([nn.Conv2d(co, co * 2, 1) for co in ch])
            self.film_bot = nn.Conv2d(ch[-1] * 2, ch[-1] * 4, 1)
            for f in list(self.film) + [self.film_bot]:
                nn.init.normal_(f.weight, std=film_std)  # non-zero FiLM
                nn.init.zeros_(f.bias)
            self.up = nn.ModuleList(); self.dec = nn.ModuleList(); c = ch[-1] * 2
            for co in reversed(ch):
                self.up.append(nn.ConvTranspose2d(c, co, 2, stride=2))
                self.dec.append(Block(co * 2, co)); c = co
            self.head = nn.Conv2d(ch[0], 3, 1)

        def sem_input(self, x):
            sem = x[:, 9:19]
            if self.mode == "remove":
                sem = torch.zeros_like(sem)
            elif self.mode in ("farshuffle", "shuffle"):
                if sem.shape[0] > 1:
                    sem = torch.roll(sem, 1, dims=0)
                sem = torch.roll(sem, shifts=(384, 384), dims=(2, 3))
            if self.variant == "original":
                return sem
            comp, unc = complete_semantic(torch, sem.float())
            if self.variant == "completed":
                return comp.to(x.dtype)
            return torch.cat([comp, unc], 1).to(x.dtype)

        def forward(self, x):
            base_x = x[:, :9]
            sem_skips, sem_bot = self.sem(self.sem_input(x))
            skips = []; h = base_x
            for blk, film, sem_f in zip(self.enc, self.film, sem_skips):
                h = blk(h)
                if self.layer_on:
                    scale, shift = film(sem_f).chunk(2, 1)
                    h = h * (1 + scale) + shift
                skips.append(h); h = self.pool(h)
            h = self.bot(h)
            if self.layer_on:
                scale, shift = self.film_bot(sem_bot).chunk(2, 1)
                h = h * (1 + scale) + shift
            for up, dec, sk in zip(self.up, self.dec, reversed(skips)):
                h = dec(torch.cat([up(h), sk], 1))
            return x[:, :3] + self.head(h)

    return TReinforceUNet()


def hole_boundary_masks(torch, x, w):
    obs = x[:, 3:4]  # atlas observed mask in base9
    hole = (1 - obs) * (w > 0).float()
    dil = torch.nn.functional.max_pool2d(obs, 15, stride=1, padding=7)
    ero = -torch.nn.functional.max_pool2d(-obs, 15, stride=1, padding=7)
    band = ((dil > 0) & (ero == 0)).float() * (w > 0).float()
    return hole, band


def loss_fn(model, x, y, w, gw, dropout_p=0.0, rng=None):
    import torch
    xx = x
    if dropout_p > 0 and rng is not None:
        keep = (rng.random(x.shape[0]) >= dropout_p)
        if not keep.all():
            xx = x.clone()
            xx[torch.as_tensor(~keep, device=x.device), 9:19] = 0
    pred = model(xx).float()
    hole, band = hole_boundary_masks(torch, x, w)
    # hole/boundary separated emphasis; observed keeps target-map weight
    w2 = w * (1.0 + 1.0 * hole + 1.0 * band)
    err = (pred - y).abs()
    l1 = (err * w2).sum() / (w2.sum() * 3)
    gx = (pred[..., 1:] - pred[..., :-1] - (y[..., 1:] - y[..., :-1])).abs()
    gy = (pred[..., 1:, :] - pred[..., :-1, :] - (y[..., 1:, :] - y[..., :-1, :])).abs()
    wx = torch.minimum(w2[..., 1:], w2[..., :-1]) * 0.5 * (gw[..., 1:] + gw[..., :-1])
    wy = torch.minimum(w2[..., 1:, :], w2[..., :-1, :]) * 0.5 * (gw[..., 1:, :] + gw[..., :-1, :])
    grad = (gx * wx).sum() / (wx.sum() * 3 + 1e-6) + (gy * wy).sum() / (wy.sum() * 3 + 1e-6)
    def masked(m):
        return float((err.detach() * m).sum() / (m.sum() * 3 + 1e-6))
    comps = {"l1_hole": round(masked(hole), 5),
             "l1_boundary": round(masked(band), 5),
             "l1_weighted": round(float(l1.detach()), 5),
             "grad": round(float(grad.detach()), 5)}
    return l1 + 0.5 * grad, pred, comps


def diagnostics(torch, cache, train_ids):
    torch.manual_seed(0); np.random.seed(0)
    ids = train_ids[:8]
    x, y, w, gw = TM.make_batch(cache, ids, True, augment=False)
    s = slice(384, 384 + CROP)
    x, y, w, gw = x[:, :, s, s], y[:, :, s, s], w[:, :, s, s], gw[:, :, s, s]
    out = {"film_std_sweep": {}, "criteria":
           "cosine<=0.95 target, 0.99+ no main train; gradient ratio 0.2-5.0; overfit>=30%"}
    for std in (0.0, 0.005, 0.01, 0.02, 0.05):
        torch.manual_seed(0)
        model = build_model(torch, "completed_unc", "fusion", True, film_std=std).cuda()
        with torch.no_grad():
            sem_in = model.sem_input(x)
            skips, bot = model.sem(sem_in)
            xs = x.clone(); xs[:, 9:19] = torch.roll(
                torch.roll(x[:, 9:19], 1, dims=0), (384, 384), dims=(2, 3))
            skips_s, bot_s = model.sem(model.sem_input(xs))
            cos = [round(float(torch.nn.functional.cosine_similarity(
                a.flatten(1).float(), b.flatten(1).float(), dim=1).mean()), 5)
                for a, b in zip(skips + [bot], skips_s + [bot_s])]
            film_rms = [round(float(f(f_).float().pow(2).mean().sqrt()), 6)
                        for f, f_ in zip(model.film, skips)]
        model.train()
        loss, _, _ = loss_fn(model, x, y, w, gw)
        model.zero_grad(); loss.backward()
        def gnorm(params):
            return sum(float(p.grad.float().pow(2).sum())
                       for p in params if p.grad is not None) ** 0.5
        g_sem, g_base = gnorm(model.sem.parameters()), gnorm(model.enc.parameters())
        g_film = gnorm(list(model.film.parameters()) + list(model.film_bot.parameters()))
        out["film_std_sweep"][str(std)] = {
            "cosine_per_scale": cos, "cosine_max": max(cos),
            "gradient_semantic": round(g_sem, 6), "gradient_base": round(g_base, 6),
            "gradient_ratio_sem_over_base": round(g_sem / max(g_base, 1e-12), 4),
            "gradient_film": round(g_film, 6), "film_rms": film_rms}
        del model; torch.cuda.empty_cache()
    # overfit probe at chosen std
    torch.manual_seed(0)
    model = build_model(torch, "completed_unc", "fusion", True).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0); losses = []
    for _ in range(24):
        idx = rng.integers(0, 8, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _, _ = loss_fn(model, x[idx], y[idx], w[idx], gw[idx])
        opt.zero_grad(); l.backward(); opt.step()
        losses.append(float(l.detach()))
    out["chosen_film_std"] = FILM_STD
    out["attention_entropy"] = "N/A - dense FiLM, no attention"
    out["overfit_probe_8scene"] = {
        "loss_first": round(losses[0], 5), "loss_last": round(losses[-1], 5),
        "decrease_frac": round(1 - losses[-1] / max(losses[0], 1e-12), 4)}
    print("DIAGNOSTICS", json.dumps(out), flush=True)
    del model; torch.cuda.empty_cache()
    return out


def train_arm(torch, arm, variant, mode, layer_on, jobs, cache, out, steps=1500):
    ckpt = os.path.join(out, arm + ".pt")
    torch.manual_seed(0); np.random.seed(0)
    train_ids = [f"{r}_frame_{i:06d}" for s_, r, i in jobs if s_ == "train"]
    hold_ids = [f"{r}_frame_{i:06d}" for s_, r, i in jobs if s_ == "holdout"]
    model = build_model(torch, variant, mode, layer_on).cuda()
    if os.path.isfile(ckpt):
        d = torch.load(ckpt, map_location="cuda")
        model.load_state_dict(d["model"])
        print(arm, "RESUME checkpoint skip training", flush=True)
        return model, d.get("hist", [])

    def holdout():
        model.eval(); num = den = hnum = snum = rnum = 0.0
        with torch.no_grad():
            for pid in hold_ids:
                x, y, w, gw = TM.make_batch(cache, [pid], True, augment=False)
                s = slice(384, 384 + CROP)
                x, y, w = x[:, :, s, s], y[:, :, s, s], w[:, :, s, s]
                m = (w > 0.5 * w.max()).float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x).float()
                    old = model.mode; model.mode = "farshuffle"
                    pred_s = model(x).float(); model.mode = "remove"
                    pred_r = model(x).float(); model.mode = old
                num += float(((pred - y).abs() * m).sum())
                snum += float(((pred_s - y).abs() * m).sum())
                rnum += float(((pred_r - y).abs() * m).sum())
                hnum += float(((x[:, :3] - y).abs() * m).sum())
                den += float(m.sum()) * 3
        model.train()
        return {"holdout_l1_unobs": round(num / max(den, 1), 5),
                "harmonic_l1_unobs": round(hnum / max(den, 1), 5),
                "holdout_l1_farshuffle": round(snum / max(den, 1), 5),
                "holdout_l1_remove": round(rnum / max(den, 1), 5),
                "holdout_farshuffle_gap": round((snum - num) / max(den, 1), 5),
                "holdout_remove_gap": round((rnum - num) / max(den, 1), 5)}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0); hist = []; t0 = time.time()
    print(arm, "train", len(train_ids), "hold", len(hold_ids), variant, mode,
          "layer_on", layer_on, flush=True)
    for step in range(1, steps + 1):
        ids = [train_ids[i] for i in rng.integers(0, len(train_ids), 4)]
        x, y, w, gw = TM.make_batch(cache, ids, True, augment=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, comps = loss_fn(model, x, y, w, gw,
                                     dropout_p=0.10 if mode == "fusion" else 0.0,
                                     rng=rng)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            free, _ = torch.cuda.mem_get_info()
            if free < 6144 * 1024 * 1024:
                raise RuntimeError(f"VRAM guard free {free//2**20}MiB")
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1), **comps, **holdout()}
            hist.append(row); print(arm, row, flush=True)
            torch.save({"model": model.state_dict(), "arm": arm, "hist": hist}, ckpt)
    return model, hist


def make_media(finals, prep_out, out):
    arms = [a for a, *_ in ARMS]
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
        cells = [S.label(np.asarray(Image.fromarray(im).resize((512, 288), Image.LANCZOS)),
                         f"{pid} {tag}") for im, tag in items]
        rows.append(np.hstack(cells))
    contact = os.path.join(out, "contact_t_reinforce.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    fdir = os.path.join(out, "frames_gt_vs_t_reinforce")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H)
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(gt).resize((512, 288))), "GT"),
            S.label(np.asarray(Image.fromarray(
                finals["sem_completed_unc_on"][pid]).resize((512, 288))),
                "sem_completed_unc_on")])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(out, "gt_vs_t_reinforce.mp4")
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
    prep_out, out = os.path.abspath(args.prep_out), os.path.abspath(args.out)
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
    cache, used_jobs, skipped = C.load_train_cache(jobs, workers=2)
    print("cache", len(cache), "skipped", skipped, flush=True)
    train_ids = [f"{r}_frame_{i:06d}" for s_, r, i in used_jobs if s_ == "train"]
    diag = diagnostics(torch, cache, train_ids)
    models, results = {}, {}
    for arm, variant, mode, layer_on in ARMS:
        model, hist = train_arm(torch, arm, variant, mode, layer_on,
                                used_jobs, cache, out, steps=args.steps)
        models[arm] = model
        results[arm] = {"steps": args.steps, "variant": variant, "mode": mode,
                        "layer_on": layer_on, "hist": hist,
                        "final": hist[-1] if hist else {}}
        print("ARM TRAIN DONE", arm, results[arm]["final"], flush=True)
    del cache
    cf_r = copy.deepcopy(models["sem_completed_unc_on"]); cf_r.mode = "remove"
    cf_s = copy.deepcopy(models["sem_completed_unc_on"]); cf_s.mode = "farshuffle"
    models["sem_completed_unc_counter_remove"] = cf_r
    models["sem_completed_unc_counter_farshuffle"] = cf_s
    cfg["data"] = os.path.abspath(args.eval_data)
    U._init(cfg); C.CFG.update(cfg); S._pose_cache.clear()
    rows, agg, finals, media, coverage = C.evaluate_all(models, torch)
    hb = TM.hole_boundary(finals, prep_out)
    media_files = make_media(finals, prep_out, out)
    summary = {
        "experiment": "T reinforcement semantic_completed+uncertainty (sub1)",
        "condition": ("atlas1536 +-15m cell1.95cm render1920x1080 GT1280x720 upscaled; "
                      "observed fixed rainfb primary, ego separate; semantic_completed "
                      "propagated from observed diagnostic semantic only + uncertainty; "
                      "FiLM non-zero init std0.02 with scale sweep diagnostics; "
                      "hole/boundary separated loss emphasis and metrics; layer ON/OFF; "
                      "remove/far-shuffle train arms + counterfactual eval; dropout0.10; "
                      "nocontrast; 1500 steps bs4 crop768 seed0"),
        "diagnostic_3": ("BLOCKED: instance/actor-box aligned cache absent "
                         "(READY_3DIAG_ALIGNED missing); semantic-only diagnostic, "
                         "NOT a 3-diagnostic judgement, no partial substitute"),
        "diagnostics": diag, "arms": results, "agg": agg, "media": media,
        "hole_boundary": hb, "media_files": media_files,
        "coverage_sample": coverage[:3],
        "gate": "eval15 base0.7285 +0.01=0.7385, edge_ret>=0.80, disp50 no decline vs 0.6720",
        "evidence_rule": "fusion>remove AND fusion>farshuffle only",
    }
    path = os.path.join(out, "summary_t_reinforce.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for arm in models:
        print(arm, "eval15", agg["eval15"]["arms"][arm + "_unet_fixed_rainfb"],
              "disp50", agg["disp50"]["arms"][arm + "_unet_fixed_rainfb"],
              media[arm], hb.get(arm), flush=True)
    print("DONE", path, media_files, flush=True)


if __name__ == "__main__":
    main()
