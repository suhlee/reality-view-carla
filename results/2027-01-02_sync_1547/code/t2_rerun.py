#!/usr/bin/env python3
"""T2 RERUN (sub1, Lee 2027-01-02 10:24 queue head after AF): hole
quality + dense residual strengthening. Original T2 best 0.7220,
gate 0.7385 missed, hole quality below harmonic. Rerun changes:
mainline arms sem-free (clean controls), semantic_completed+
uncertainty t2r_semdiag_on DIAGNOSTIC ONLY, instance/actor BLOCKED
(READY_3DIAG_ALIGNED absent, no partial judgement); geo dense
residual 3x3 + learnable gate, injection RMS cap sweep 0.5/1.0/1.5
recorded per layer (F2 2.22 lesson); hole/boundary loss 4/2;
cosine-attention temp0.03 (entropy lesson); adapter-output cosine
re-measured, cosine>=0.99 main-train forbidden; raw-gen L1 separate;
2000 steps (vs 1500) ckpt/holdout every 500; crop1024 main vs 768.
Gate rep15 0.7385, edge>=0.80, disp50>=0.6720, hole L1/gap primary,
evidence only fusion>remove AND fusion>farshuffle.
--- original T2 docstring follows ---
T2 (sub1): observed/unobserved separation, hole+boundary generation only.

Queue: atlas range -> T reinforce -> T2 -> AF. Conditions applied:
- Observed atlas fixed copy in composite (unet_fixed_rainfb primary), ego
  separate overlay, render1920. Generation target is hole+boundary only:
  hole harmonic interpolation REMOVED from input (hole RGB zeroed, no
  harmonic residual base) and loss weight is hole/boundary only.
  Judgement: hole L1 + remove/far-shuffle gap first, whole SSIM gate second.
- geometry branch: atlas-aligned dense residual (obs/cnt/rain/ego/xy +
  observed RGB), xy embedding + LayerNorm + token centering at bottleneck
  (content tokens only, LN->centering->xy), far-scene InfoNCE 0.5 only,
  no geometry aux reconstruction.
- raw local/register branch: observed-RGB local encoder + 8 register tokens
  cross-attending bottleneck. NOTE label: raw fisheye DINO features are not
  in the atlas cache, so this is atlas-aligned observed-RGB local/register,
  NOT fisheye DINOv2. Recorded as limitation, not hidden.
- pose/time global token: ego-mask centroid, rain, frame-index sin/cos
  proxy (true ego yaw/time not in cache; labelled proxy).
- semantic_completed+uncertainty FiLM dedicated branch: ON from the
  second arm onward (Lee 2027-01-02 05:03 KST); first arm t2_main_on
  no-sem baseline finished unchanged, checkpoint reused on restart.
- diagnostic 3 (semantic/instance/actor box): BLOCKED, READY_3DIAG_ALIGNED
  absent; no partial judgement. Mainline arms exclude diagnostic inputs.
- layer injection ON/OFF, remove/far-shuffle train arms + counterfactual,
  branch dropout 0.10, crop1024 (20m span on atlas1536 +-15m) main axis vs
  crop768 (15m) axis arm, far-distance hole L1 by radial bins.
- summary JSON written BEFORE media; media failure non-fatal; ffmpeg
  absolute venv path (PATH failure lesson from T reinforce).
Gate: rep15 0.7285+0.01=0.7385, edge>=0.80, disp50 no decline vs 0.6720.
Evidence only if fusion>remove AND fusion>farshuffle.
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
import t_reinforce as TR

RES = C.RES
FFMPEG = os.path.expanduser("~/carla-work/venv-sub/bin/ffmpeg")
# name, mode, layer_on, use_sem_diag, crop, inj_cap (RMS sweep)
# mainline sem-free; semdiag diagnostic-only arm
ARMS = [
    ("t2r_main_on", "fusion", True, False, 1024, 1.0),
    ("t2r_main_off", "fusion", False, False, 1024, 1.0),
    ("t2r_main_remove", "remove", True, False, 1024, 1.0),
    ("t2r_main_farshuffle", "farshuffle", True, False, 1024, 1.0),
    ("t2r_semdiag_on", "fusion", True, True, 1024, 1.0),
    ("t2r_crop768_on", "fusion", True, False, 768, 1.0),
    ("t2r_injcap05_on", "fusion", True, False, 1024, 0.5),
    ("t2r_injcap15_on", "fusion", True, False, 1024, 1.5),
]


def make_batch_crop(cache, ids, crop, augment=True):
    """TM.make_batch with configurable crop (768 default there)."""
    xs, ys, ws, gws = [], [], [], []
    for pid in ids:
        x_u8, x_f16, yt_u8, obs_t, cnt_t, obs_a, rain = cache[pid]
        w = np.zeros((RES, RES), np.float32)
        w[obs_t & ~obs_a] = 1.0
        w[obs_t & obs_a] = 0.15
        w[C.EGO_M & obs_t] = 1.0
        if augment and crop < RES:
            y0 = np.random.randint(0, RES - crop + 1)
            x0 = np.random.randint(0, RES - crop + 1)
            sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        elif crop < RES:
            c = (RES - crop) // 2
            sl = (slice(c, c + crop), slice(c, c + crop))
        else:
            sl = (slice(None), slice(None))
        x = np.zeros((x_u8[sl].shape[0], x_u8[sl].shape[1], 19), np.float32)
        u8_idx = [0, 1, 2, 3, 5, 6] + list(range(9, 19))
        x[..., u8_idx] = x_u8[sl].astype(np.float32) / 255.0
        x[..., [4, 7, 8]] = x_f16[sl].astype(np.float32)
        yt = yt_u8[sl].astype(np.float32) / 255.0
        w = w[sl].copy()
        cnt = cnt_t[sl].astype(np.float32)
        radial = TM.RADIAL[sl]
        if augment:
            if np.random.rand() < 0.5:
                x, yt, w = x[:, ::-1].copy(), yt[:, ::-1], w[:, ::-1]
                cnt, radial = cnt[:, ::-1], radial[:, ::-1]
                x[..., 8] *= -1
            if np.random.rand() < 0.5:
                x, yt, w = x[::-1].copy(), yt[::-1], w[::-1]
                cnt, radial = cnt[::-1], radial[::-1]
                x[..., 7] *= -1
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


def build_model(torch, mode="fusion", layer_on=True, use_sem=False, base=32,
                inj_cap=1.0):
    nn = torch.nn
    F = torch.nn.functional

    class Block(nn.Module):
        def __init__(self, c0, c1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(c0, c1, 3, padding=1), nn.GroupNorm(8, c1), nn.SiLU(),
                nn.Conv2d(c1, c1, 3, padding=1), nn.GroupNorm(8, c1), nn.SiLU())
        def forward(self, x):
            return self.net(x)

    class Enc(nn.Module):
        def __init__(self, cin, ch):
            super().__init__()
            self.blocks = nn.ModuleList(); c = cin
            for co in ch:
                self.blocks.append(Block(c, co)); c = co
            self.pool = nn.MaxPool2d(2)
            self.bot = Block(ch[-1], ch[-1] * 2)
        def forward(self, x):
            skips = []; h = x
            for blk in self.blocks:
                h = blk(h); skips.append(h); h = self.pool(h)
            return skips, self.bot(h)

    class T2UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode, self.layer_on, self.use_sem = mode, layer_on, use_sem
            self.inj_cap = inj_cap
            ch = [base, base * 2, base * 4, base * 8]; self.ch = ch
            # main trunk: observed RGB (hole zeroed) + obs mask
            self.enc = nn.ModuleList(); c = 4
            for co in ch:
                self.enc.append(Block(c, co)); c = co
            self.pool = nn.MaxPool2d(2); self.bot = Block(ch[-1], ch[-1] * 2)
            # geometry dense residual branch (9ch base geometry+obsRGB)
            self.geo = Enc(9, ch)
            self.geo_res = nn.ModuleList(
                [nn.Conv2d(co, co, 3, padding=1) for co in ch])  # dense 3x3
            self.geo_res_bot = nn.Conv2d(ch[-1] * 2, ch[-1] * 2, 3, padding=1)
            self.geo_gate = nn.Parameter(torch.ones(len(ch)))
            self.geo_gate_bot = nn.Parameter(torch.ones(1))
            # raw local branch (observed RGB+obs) + register tokens
            self.raw = Enc(4, ch)
            self.raw_res = nn.ModuleList([nn.Conv2d(co, co, 1) for co in ch])
            self.register = nn.Parameter(torch.randn(8, ch[-1] * 2) * 0.02)
            self.reg_q = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.reg_k = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.reg_v = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.reg_out = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.bot_ln = nn.LayerNorm(ch[-1] * 2)
            # pose/time global token (proxy features -> FiLM at bottleneck)
            self.pose_mlp = nn.Sequential(nn.Linear(6, 64), nn.SiLU(),
                                          nn.Linear(64, ch[-1] * 4))
            # semantic diagnostic FiLM branch
            self.sem = Enc(11, ch)
            self.film = nn.ModuleList([nn.Conv2d(co, co * 2, 1) for co in ch])
            self.film_bot = nn.Conv2d(ch[-1] * 2, ch[-1] * 4, 1)
            for m in list(self.geo_res) + [self.geo_res_bot] + list(self.raw_res):
                nn.init.normal_(m.weight, std=0.05); nn.init.zeros_(m.bias)
            for f in list(self.film) + [self.film_bot]:
                nn.init.normal_(f.weight, std=0.05); nn.init.zeros_(f.bias)
            nn.init.normal_(self.pose_mlp[-1].weight, std=0.05)
            nn.init.zeros_(self.pose_mlp[-1].bias)
            self.up = nn.ModuleList(); self.dec = nn.ModuleList(); c = ch[-1] * 2
            for co in reversed(ch):
                self.up.append(nn.ConvTranspose2d(c, co, 2, stride=2))
                self.dec.append(Block(co * 2, co)); c = co
            self.head = nn.Conv2d(ch[0], 3, 1)
            self.last_entropy = None
            self.last_geo_tokens = None
            self.last_inj_rms = []
            self.last_gen = None

        def branch_inputs(self, x):
            obs = x[:, 3:4]
            obs_rgb = x[:, :3] * obs  # hole harmonic removed: hole RGB = 0
            geo_in = torch.cat([obs_rgb, x[:, 3:9]], 1)
            raw_in = torch.cat([obs_rgb, obs], 1)
            if self.mode == "remove":
                geo_in = torch.zeros_like(geo_in)
                raw_in = torch.zeros_like(raw_in)
            elif self.mode in ("farshuffle", "shuffle"):
                sh = (384, 384)
                geo_in = torch.roll(torch.roll(geo_in, 1, 0), sh, (2, 3))
                raw_in = torch.roll(torch.roll(raw_in, 1, 0), sh, (2, 3))
            return obs, obs_rgb, geo_in, raw_in

        def pose_feats(self, x):
            ego = x[:, 6:7]
            h, w = ego.shape[-2:]
            ys = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1)
            xs = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w)
            den = ego.sum((2, 3)).clamp_min(1.0)
            cy = (ego * ys).sum((2, 3)) / den
            cx = (ego * xs).sum((2, 3)) / den
            rain = x[:, 5:6].mean((2, 3))
            obs_frac = x[:, 3:4].mean((2, 3))
            # time proxy: constant phase per sample index is unavailable in
            # eval; use obs_frac/rain as scene phase proxy, labelled.
            feats = torch.cat([cx, cy, rain, obs_frac,
                               torch.sin(6.2831 * obs_frac),
                               torch.cos(6.2831 * obs_frac)], 1)
            if self.mode == "remove":
                feats = torch.zeros_like(feats)
            elif self.mode in ("farshuffle", "shuffle"):
                feats = torch.roll(feats, 1, 0)
            return feats.float()

        def forward(self, x):
            obs, obs_rgb, geo_in, raw_in = self.branch_inputs(x)
            geo_skips, geo_bot = self.geo(geo_in)
            raw_skips, _ = self.raw(raw_in)
            if self.use_sem:
                sem = x[:, 9:19]
                if self.mode == "remove":
                    sem = torch.zeros_like(sem)
                elif self.mode in ("farshuffle", "shuffle"):
                    sem = torch.roll(torch.roll(sem, 1, 0), (384, 384), (2, 3))
                comp, unc = TR.complete_semantic(torch, sem.float())
                sem_skips, sem_bot = self.sem(torch.cat([comp, unc], 1).to(x.dtype))
            self.last_inj_rms = []
            trunk = torch.cat([obs_rgb, obs], 1)
            skips = []; h = trunk
            for i, blk in enumerate(self.enc):
                h = blk(h)
                if self.layer_on:
                    geo_inj = self.geo_gate[i] * self.geo_res[i](geo_skips[i])
                    inj = geo_inj + self.raw_res[i](raw_skips[i])
                    hid_rms = h.float().pow(2).mean().sqrt().clamp_min(1e-6)
                    ratio = float((inj.float().pow(2).mean().sqrt()
                                   / hid_rms).detach())
                    geo_ratio = float((geo_inj.float().pow(2).mean().sqrt()
                                       / hid_rms).detach())
                    if ratio > self.inj_cap:  # cap over-injection (F2 2.22)
                        inj = inj * (self.inj_cap / ratio)
                    self.last_inj_rms.append(
                        {"layer": i, "pre_ratio": round(ratio, 4),
                         "geo_ratio": round(geo_ratio, 4),
                         "geo_gate": round(float(self.geo_gate[i].detach()), 4),
                         "post_ratio": round(min(ratio, self.inj_cap), 4),
                         "cap": self.inj_cap})
                    h = h + inj
                    if self.use_sem:
                        scale, shift = self.film[i](sem_skips[i]).chunk(2, 1)
                        h = h * (1 + scale) + shift
                skips.append(h); h = self.pool(h)
            h = self.bot(h)
            if self.layer_on:
                injb = self.geo_gate_bot[0] * self.geo_res_bot(geo_bot)
                rb = float((injb.float().pow(2).mean().sqrt() /
                            h.float().pow(2).mean().sqrt().clamp_min(1e-6)).detach())
                if rb > self.inj_cap:
                    injb = injb * (self.inj_cap / rb)
                self.last_inj_rms.append(
                    {"layer": "bot", "pre_ratio": round(rb, 4),
                     "geo_ratio": round(rb, 4),
                     "geo_gate": round(float(self.geo_gate_bot[0].detach()), 4),
                     "post_ratio": round(min(rb, self.inj_cap), 4),
                     "cap": self.inj_cap})
                h = h + injb
                # register cross-attention on bottleneck tokens
                B, Cc, Hh, Ww = h.shape
                tok = h.flatten(2).transpose(1, 2).float()
                tok = self.bot_ln(tok)
                tok = tok - tok.mean(1, keepdim=True)  # centering, content only
                yy, xx = torch.meshgrid(
                    torch.linspace(-1, 1, Hh, device=x.device),
                    torch.linspace(-1, 1, Ww, device=x.device), indexing="ij")
                xy = torch.stack([xx, yy], -1).reshape(1, -1, 2)
                tok_in = tok.clone()
                tok_in[..., :2] = tok_in[..., :2] + xy.to(tok.dtype)
                self.last_geo_tokens = tok
                reg = self.register[None].expand(B, -1, -1).float()
                q = self.reg_q(reg); k = self.reg_k(tok_in); v = self.reg_v(tok_in)
                # cosine attention temp 0.03: sharpen vs T2 entropy 1.0
                qn = torch.nn.functional.normalize(q.float(), dim=-1)
                kn = torch.nn.functional.normalize(k.float(), dim=-1)
                scores = (qn @ kn.transpose(1, 2)) / 0.03
                attn_w = torch.softmax(scores, dim=-1)
                attn_out = self.reg_out(attn_w @ v)
                ent = -(attn_w.clamp_min(1e-9).log() * attn_w).sum(-1).mean()
                self.last_entropy = float(ent.detach()) / float(np.log(tok.shape[1]))
                h = h + attn_out.mean(1).view(B, Cc, 1, 1).to(h.dtype)
                scale, shift = self.pose_mlp(self.pose_feats(x)).chunk(2, 1)
                h = h * (1 + scale.view(B, Cc, 1, 1).to(h.dtype)) \
                    + shift.view(B, Cc, 1, 1).to(h.dtype)
                if self.use_sem:
                    scale, shift = self.film_bot(sem_bot).chunk(2, 1)
                    h = h * (1 + scale) + shift
            for up, dec, sk in zip(self.up, self.dec, reversed(skips)):
                h = dec(torch.cat([up(h), sk], 1))
            gen = torch.sigmoid(self.head(h))
            self.last_gen = gen
            # observed fixed copy, generation only in hole (boundary via composite)
            return obs * x[:, :3] + (1 - obs) * gen

    return T2UNet()


def hole_boundary_masks(torch, x, w):
    obs = x[:, 3:4]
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
            xx[torch.as_tensor(~keep, device=x.device), 3:19] = 0
    pred = model(xx).float()
    hole, band = hole_boundary_masks(torch, x, w)
    # hole+boundary only; observed weight ~0 (fixed copy, no shortcut credit)
    w2 = w * (4.0 * hole + 2.0 * band) + 1e-4 * w  # rerun hole priority
    err = (pred - y).abs()
    l1 = (err * w2).sum() / (w2.sum() * 3 + 1e-6)
    gx = (pred[..., 1:] - pred[..., :-1] - (y[..., 1:] - y[..., :-1])).abs()
    gy = (pred[..., 1:, :] - pred[..., :-1, :] - (y[..., 1:, :] - y[..., :-1, :])).abs()
    wx = torch.minimum(w2[..., 1:], w2[..., :-1]) * 0.5 * (gw[..., 1:] + gw[..., :-1])
    wy = torch.minimum(w2[..., 1:, :], w2[..., :-1, :]) * 0.5 * (gw[..., 1:, :] + gw[..., :-1, :])
    grad = (gx * wx).sum() / (wx.sum() * 3 + 1e-6) + (gy * wy).sum() / (wy.sum() * 3 + 1e-6)
    # far-scene InfoNCE 0.5 on geometry bottleneck tokens only
    nce = torch.zeros((), device=x.device)
    tok = getattr(model, "last_geo_tokens", None)
    if tok is not None and tok.shape[0] > 1 and model.mode == "fusion" and model.layer_on:
        z = torch.nn.functional.normalize(tok.mean(1), dim=1)
        logits = z @ z.T / 0.1
        labels = torch.arange(z.shape[0], device=x.device)
        nce = torch.nn.functional.cross_entropy(logits, labels)
    def masked(m):
        return float((err.detach() * m).sum() / (m.sum() * 3 + 1e-6))
    comps = {"l1_hole": round(masked(hole), 5),
             "l1_boundary": round(masked(band), 5),
             "l1_weighted": round(float(l1.detach()), 5),
             "grad": round(float(grad.detach()), 5),
             "infonce": round(float(nce.detach()), 5),
             "attn_entropy_norm": round(model.last_entropy, 4)
             if model.last_entropy is not None else None,
             "inj_rms_ratios": getattr(model, "last_inj_rms", [])}
    return l1 + 0.5 * grad + 0.5 * nce, pred, comps


def diagnostics(torch, cache, train_ids):
    torch.manual_seed(0); np.random.seed(0)
    ids = train_ids[:8]
    x, y, w, gw = make_batch_crop(cache, ids, 1024, augment=False)
    out = {"criteria": "cosine<=0.95 target, 0.99+ no main train; gradient "
           "ratio 0.2-5.0; entropy<=0.95; overfit>=30%; far gap>=0.005"}
    torch.manual_seed(0)
    model = build_model(torch, "fusion", True, False).cuda()
    with torch.no_grad():
        _, _, geo_in, raw_in = model.branch_inputs(x)
        xs = x.clone()
        xs[:, 3:19] = torch.roll(torch.roll(x[:, 3:19], 1, 0), (384, 384), (2, 3))
        _, _, geo_s, raw_s = model.branch_inputs(xs)
        def cos_enc(enc, a, b):
            sa, ba = enc(a); sb, bb = enc(b)
            return [round(float(torch.nn.functional.cosine_similarity(
                p.flatten(1).float(), q.flatten(1).float(), dim=1).mean()), 5)
                for p, q in zip(sa + [ba], sb + [bb])]
        out["geometry_cosine_per_scale"] = cos_enc(model.geo, geo_in, geo_s)
        out["raw_cosine_per_scale"] = cos_enc(model.raw, raw_in, raw_s)
        out["cosine_max"] = max(out["geometry_cosine_per_scale"] +
                                out["raw_cosine_per_scale"])
    model.train()
    loss, _, comps = loss_fn(model, x, y, w, gw)
    model.zero_grad(); loss.backward()
    def gnorm(params):
        return sum(float(p.grad.float().pow(2).sum())
                   for p in params if p.grad is not None) ** 0.5
    g_geo, g_raw = gnorm(model.geo.parameters()), gnorm(model.raw.parameters())
    g_trunk = gnorm(model.enc.parameters())
    out["gradient_geometry"] = round(g_geo, 6)
    out["gradient_raw"] = round(g_raw, 6)
    out["gradient_trunk"] = round(g_trunk, 6)
    out["gradient_ratio_geo_over_trunk"] = round(g_geo / max(g_trunk, 1e-12), 4)
    out["gradient_ratio_raw_over_trunk"] = round(g_raw / max(g_trunk, 1e-12), 4)
    out["attention_entropy_norm"] = comps["attn_entropy_norm"]
    out["inj_rms_ratios_diag"] = getattr(model, "last_inj_rms", [])
    with torch.no_grad():
        tok_a = model.last_geo_tokens
        old_m = model.mode; model.mode = "farshuffle"
        _ = model(x); tok_b = model.last_geo_tokens; model.mode = old_m
        if tok_a is not None and tok_b is not None:
            out["adapter_output_cosine_correct_vs_farshuffle"] = round(float(
                torch.nn.functional.cosine_similarity(
                    tok_a.flatten(1).float(), tok_b.flatten(1).float(),
                    dim=1).mean()), 5)
    # far-shuffle gap + overfit probe
    model.eval()
    with torch.no_grad():
        p = model(x).float()
        old = model.mode; model.mode = "farshuffle"
        ps = model(x).float(); model.mode = "remove"
        pr = model(x).float(); model.mode = old
        hole, band = hole_boundary_masks(torch, x, w)
        m = hole + band
        def ml1(a):
            return float(((a - y).abs() * m).sum() / (m.sum() * 3 + 1e-6))
        out["diag_hole_boundary_l1"] = round(ml1(p), 5)
        out["diag_farshuffle_gap"] = round(ml1(ps) - ml1(p), 5)
        out["diag_remove_gap"] = round(ml1(pr) - ml1(p), 5)
    del model; torch.cuda.empty_cache()
    torch.manual_seed(0)
    model = build_model(torch, "fusion", True, False).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0); losses = []
    for _ in range(24):
        idx = rng.integers(0, 8, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _, _ = loss_fn(model, x[idx], y[idx], w[idx], gw[idx])
        opt.zero_grad(); l.backward(); opt.step()
        losses.append(float(l.detach()))
    out["overfit_probe_8scene"] = {
        "loss_first": round(losses[0], 5), "loss_last": round(losses[-1], 5),
        "decrease_frac": round(1 - losses[-1] / max(losses[0], 1e-12), 4)}
    out["gates"] = {
        "cosine_le_0.95": bool(out["cosine_max"] <= 0.95),
        "cosine_lt_0.99_main_train_allowed": bool(out["cosine_max"] < 0.99),
        "gradient_geo_0.2_5": bool(0.2 <= out["gradient_ratio_geo_over_trunk"] <= 5.0),
        "gradient_raw_0.2_5": bool(0.2 <= out["gradient_ratio_raw_over_trunk"] <= 5.0),
        "entropy_le_0.95": bool((out["attention_entropy_norm"] or 9) <= 0.95),
        "overfit_ge_30pct": bool(out["overfit_probe_8scene"]["decrease_frac"] >= 0.30),
        "far_gap_ge_0.005": bool(out["diag_farshuffle_gap"] >= 0.005),
        "centering_order": "LayerNorm->centering->xy, content tokens only",
        "geometry_film_init": "non-zero std0.05 (zero-init forbidden)",
        "inj_sweep": "cap0.5/1.0(main)/1.5 arms, RMS ratio per layer"}
    print("DIAGNOSTICS", json.dumps(out), flush=True)
    del model; torch.cuda.empty_cache()
    return out


def train_arm(torch, arm, mode, layer_on, use_sem, crop, jobs, cache, out,
              steps=2000, inj_cap=1.0):
    ckpt = os.path.join(out, arm + ".pt")
    torch.manual_seed(0); np.random.seed(0)
    train_ids = [f"{r}_frame_{i:06d}" for s_, r, i in jobs if s_ == "train"]
    hold_ids = [f"{r}_frame_{i:06d}" for s_, r, i in jobs if s_ == "holdout"]
    model = build_model(torch, mode, layer_on, use_sem, inj_cap=inj_cap).cuda()
    if os.path.isfile(ckpt):
        d = torch.load(ckpt, map_location="cuda")
        if d.get("hist") and d["hist"][-1].get("step", 0) >= steps:
            model.load_state_dict(d["model"])
            print(arm, "RESUME checkpoint skip training", flush=True)
            return model, d.get("hist", [])

    def holdout():
        model.eval(); num = den = snum = rnum = rgnum = 0.0
        far = {}
        with torch.no_grad():
            for pid in hold_ids:
                x, y, w, gw = make_batch_crop(cache, [pid], 1024, augment=False)
                hole, band = hole_boundary_masks(torch, x, w)
                m = (hole + band).clamp(max=1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x).float()
                    raw_gen = (model.last_gen.float()
                               if model.last_gen is not None else pred)
                    old = model.mode; model.mode = "farshuffle"
                    pred_s = model(x).float(); model.mode = "remove"
                    pred_r = model(x).float(); model.mode = old
                rgnum += float(((raw_gen - y).abs() * m).sum())
                num += float(((pred - y).abs() * m).sum())
                snum += float(((pred_s - y).abs() * m).sum())
                rnum += float(((pred_r - y).abs() * m).sum())
                den += float(m.sum()) * 3
                # far-distance hole L1 by radial bin (atlas metres, approx
                # crop1024 centre crop of atlas1536: cell 1.953cm)
                hh, ww = hole.shape[-2:]
                yy, xx = np.mgrid[0:hh, 0:ww]
                rad = np.sqrt((xx - ww / 2) ** 2 + (yy - hh / 2) ** 2) * 0.01953
                err = (pred - y).abs().mean(1)[0].cpu().numpy()
                hm = hole[0, 0].cpu().numpy() > 0
                for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 99)):
                    sel = hm & (rad >= lo) & (rad < hi)
                    if sel.any():
                        a, b = far.get(f"{lo}-{hi}m", (0.0, 0))
                        far[f"{lo}-{hi}m"] = (a + float(err[sel].sum()),
                                              b + int(sel.sum()))
        model.train()
        return {"holdout_hole_boundary_l1": round(num / max(den, 1), 5),
                "holdout_farshuffle_gap": round((snum - num) / max(den, 1), 5),
                "holdout_remove_gap": round((rnum - num) / max(den, 1), 5),
                "holdout_raw_gen_hole_boundary_l1": round(rgnum / max(den, 1), 5),
                "far_hole_l1_by_radius": {k: round(a / max(b, 1), 5)
                                          for k, (a, b) in sorted(far.items())}}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0); hist = []; t0 = time.time()
    print(arm, "train", len(train_ids), "hold", len(hold_ids), mode,
          "layer_on", layer_on, "sem_diag", use_sem, "crop", crop,
          "inj_cap", inj_cap, flush=True)
    for step in range(1, steps + 1):
        ids = [train_ids[i] for i in rng.integers(0, len(train_ids), 4)]
        x, y, w, gw = make_batch_crop(cache, ids, crop, augment=True)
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
        items = [(gt, "GT1920up")] + [(finals[a][pid], a) for a in arms]
        cells = [S.label(np.asarray(Image.fromarray(im).resize((512, 288), Image.LANCZOS)),
                         f"{pid} {tag}") for im, tag in items]
        rows.append(np.hstack(cells))
    contact = os.path.join(out, "contact_t2r.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    fdir = os.path.join(out, "frames_gt_vs_t2r")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H)
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(gt).resize((512, 288))), "GT"),
            S.label(np.asarray(Image.fromarray(
                finals["t2r_main_on"][pid]).resize((512, 288))), "t2r_main_on")])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(out, "gt_vs_t2r.mp4")
    r = subprocess.run([FFMPEG, "-y", "-framerate", "10", "-i",
                        os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", video],
                       check=False, capture_output=True, text=True)
    return {"contact": contact, "video": video,
            "ffmpeg_rc": r.returncode, "ffmpeg_err_tail": r.stderr[-500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--prep-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    prep_out, out = os.path.abspath(args.prep_out), os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    cfg = {"data": os.path.abspath(args.data), "code": os.path.abspath(args.code),
           "out": prep_out, "median_out": "", "stage2_out": "",
           "ffmpeg": FFMPEG, "g_img": ""}
    U._init(cfg); C.CFG.update(cfg)
    import torch
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "total", total // 2**20,
          "free_frac", round(free / total, 3), flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule free<30%")
    jobs = U.select_frames()
    cache, used_jobs, skipped = C.load_train_cache(jobs, workers=2)
    print("cache", len(cache), "skipped", len(skipped), flush=True)
    train_ids = [f"{r}_frame_{i:06d}" for s_, r, i in used_jobs if s_ == "train"]
    diag = diagnostics(torch, cache, train_ids)
    if diag["cosine_max"] >= 0.99:
        raise RuntimeError("LESSON GATE: cosine>=0.99 main train forbidden")
    models, results = {}, {}
    for arm, mode, layer_on, use_sem, crop, inj_cap in ARMS:
        model, hist = train_arm(torch, arm, mode, layer_on, use_sem, crop,
                                used_jobs, cache, out, steps=args.steps,
                                inj_cap=inj_cap)
        models[arm] = model
        results[arm] = {"steps": args.steps, "mode": mode,
                        "layer_on": layer_on, "sem_diag": use_sem,
                        "crop": crop, "inj_cap": inj_cap, "hist": hist,
                        "final": hist[-1] if hist else {}}
        print("ARM TRAIN DONE", arm, results[arm]["final"], flush=True)
    del cache
    cf_r = copy.deepcopy(models["t2r_main_on"]); cf_r.mode = "remove"
    cf_s = copy.deepcopy(models["t2r_main_on"]); cf_s.mode = "farshuffle"
    models["t2r_counter_remove"] = cf_r
    models["t2r_counter_farshuffle"] = cf_s
    cfg["data"] = os.path.abspath(args.eval_data)
    U._init(cfg); C.CFG.update(cfg); S._pose_cache.clear()
    rows, agg, finals, media, coverage = C.evaluate_all(models, torch)
    hb = TM.hole_boundary(finals, prep_out)
    summary = {
        "experiment": "T2 RERUN hole quality + dense residual (sub1)",
        "condition": ("atlas1536 +-15m cell1.95cm render1920x1080; observed "
                      "fixed rainfb, ego separate; hole harmonic REMOVED "
                      "(hole RGB zero, hole+boundary loss only); geometry "
                      "dense residual + raw local/register (atlas observed "
                      "RGB, not fisheye DINO - cache limitation) + pose/time "
                      "proxy global token; mainline sem-free, "
                      "semantic_completed+uncertainty t2r_semdiag_on "
                      "DIAGNOSTIC ONLY; geo dense 3x3+gate, inj RMS cap "
                      "sweep 0.5/1.0/1.5; hole/boundary loss 4/2; cosine "
                      "attn temp0.03; layer ON/OFF; remove/far-shuffle "
                      "+ counterfactual; crop1024 main vs crop768 axis; "
                      "2000 steps bs4 seed0 ckpt500"),
        "diagnostic_3": ("BLOCKED: READY_3DIAG_ALIGNED absent; semantic-only "
                         "diagnostic arm, NOT 3-diagnostic judgement"),
        "diagnostics": diag, "arms": results, "agg": agg, "media": media,
        "hole_boundary": hb, "coverage_sample": coverage[:3],
        "gate": "eval15 base0.7285 +0.01=0.7385, edge_ret>=0.80, disp50>=0.6720; hole L1/gap primary",
        "evidence_rule": "fusion>remove AND fusion>farshuffle only",
    }
    path = os.path.join(out, "summary_t2r.json")
    with open(path, "w") as f:  # summary BEFORE media (T reinforce lesson)
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for arm in models:
        print(arm, "eval15", agg["eval15"]["arms"][arm + "_unet_fixed_rainfb"],
              "disp50", agg["disp50"]["arms"][arm + "_unet_fixed_rainfb"],
              media[arm], hb.get(arm), flush=True)
    try:
        mf = make_media(finals, prep_out, out)
        print("MEDIA", mf, flush=True)
    except Exception as e:
        print("MEDIA_FAILED_NONFATAL", repr(e), flush=True)
    print("DONE", path, flush=True)


if __name__ == "__main__":
    main()
