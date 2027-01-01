#!/usr/bin/env python3
"""W probe (sub1, Lee 2027-01-01 08:02 KST).

W = UVE-style visual-feature generation. This probe applies the
2027-01-01 geometry-diagnostic passing combination exactly:
geometry input includes base RGB (cond channels 0:9) + xy embedding +
LayerNorm + token centering + far-scene InfoNCE weight 0.5 only.
No geometry auxiliary reconstruction loss.
Adapter branches are raw + geometry only:
  raw      original fisheye RGB DINOv2 tokens + fisheye RGB CNN
  geometry base RGB + observed/count/rain/ego/x/y geometry channels
Diagnostic semantic/map/instance/box and temporal adapter branches are
removed. Previous generated segment8 is ego-warped, noise-mixed, and
used only as generator start/hint, never through the adapter.
Adapter delivery: patch xy, nominal camera yaw sin/cos + camera index,
time position, modality embeddings; branch dropout 0.25; far-shuffle
(different run) hard-negative contrast; injection capped/recorded as
hidden-relative RMS ratio (exact 0.05); pre-training diagnostics
(correct vs far-shuffle cosine, branch gradient, attention entropy,
8-scene overfit probe).
Cache limits labelled: cond is atlas-derived 384x384 base channels, not
output-aligned depth-projection latent and not native 1920; exact
camera ray/pose are not in this cache, so nominal yaw/camera-index is
a placeholder, not exact ray/pose. Generation/supervision 512x288,
render/eval 768x432 upscale. FLUX.1 schnell 4-step generator (official
MeanFlow weights unverified on sub1; few-step distilled generator).
Gate: eval15 >= F2 0.6230+0.01, edge retention >=80%, disp50 no
decline vs F2 0.5883; input-use evidence only if fusion > remove AND
fusion > far-shuffle for all/raw/geometry separately.
VRAM: start only if free >=30%; free<6GiB guard stops only our work.
"""
import argparse, copy, json, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u_flux_schnell as U
import u_flux_parallel as P
import u_flux_warp as W

OUT = os.path.join(U.ROOT, "out_w_probe")
BRANCHES = ["raw", "geometry"]
SITES = ["d0", "d6", "d12", "s0", "s12"]  # early/mid repeated injection
SEG = 8
SIGMA0 = 0.5
DIM = 256
ARM = "w_probe_seg8_earlymid_ratio005"


def xy_grid(h, w):
    ys = np.linspace(-1, 1, h, dtype=np.float32)
    xs = np.linspace(-1, 1, w, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([xx, yy], -1).reshape(-1, 2)


def build_w(torch):
    nn = torch.nn
    F = nn.functional

    class CNN(nn.Module):
        def __init__(self, cin, widths, strides):
            super().__init__()
            layers, c = [], cin
            for wd, s in zip(widths, strides):
                layers += [nn.Conv2d(c, wd, 3, stride=s, padding=1),
                           nn.GroupNorm(8, wd), nn.SiLU()]
                c = wd
            self.net = nn.Sequential(*layers)
            self.out = c

        def forward(self, x):
            return self.net(x)

    class WAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.dino_proj = nn.Linear(384, DIM)
            self.fish_cnn = CNN(3, [24, 48, 72], [2, 2, 2])
            self.fish_proj = nn.Linear(72, DIM)
            self.cam_emb = nn.Parameter(torch.randn(4, DIM) * 0.02)
            # nominal yaw front/rear/left/right, sin/cos (placeholder:
            # exact camera ray/pose not in cache)
            yaw = np.array([0.0, math.pi, -math.pi / 2, math.pi / 2],
                           np.float32)
            self.register_buffer("cam_yaw_sincos", torch.as_tensor(
                np.stack([np.sin(yaw), np.cos(yaw)], -1)))
            self.yaw_mlp = nn.Sequential(nn.Linear(2, DIM), nn.SiLU(),
                                         nn.Linear(DIM, DIM))
            # geometry: base RGB included, cond 0:9
            self.geom_cnn = CNN(9, [32, 64, 96], [4, 2, 2])
            self.geom_proj = nn.Linear(96, DIM)
            self.geom_norm = nn.LayerNorm(DIM)
            self.geom_global = nn.Sequential(nn.Linear(96, DIM),
                                             nn.SiLU(),
                                             nn.Linear(DIM, DIM))
            self.xy_mlp = nn.Sequential(nn.Linear(2, DIM), nn.SiLU(),
                                        nn.Linear(DIM, DIM))
            self.time_mlp = nn.Sequential(nn.Linear(1, DIM), nn.SiLU(),
                                          nn.Linear(DIM, DIM))
            self.modality = nn.Parameter(torch.randn(2, DIM) * 0.02)
            self.register_buffer("xy_cam",
                                 torch.as_tensor(xy_grid(9, 12)))
            self.register_buffer("xy_geom",
                                 torch.as_tensor(xy_grid(24, 24)))
            self.register_buffer("xy_q",
                                 torch.as_tensor(xy_grid(18, 32)))
            self.query = nn.Parameter(
                torch.randn(1, U.TOK_H * U.TOK_W, DIM) * 0.02)
            self.cross = nn.ModuleList([
                nn.MultiheadAttention(DIM, 4, batch_first=True)
                for _ in range(2)])
            self.cross_norm = nn.ModuleList(
                [nn.LayerNorm(DIM) for _ in range(2)])
            self.ffn = nn.ModuleList([
                nn.Sequential(nn.Linear(DIM, DIM * 2), nn.SiLU(),
                              nn.Linear(DIM * 2, DIM))
                for _ in range(2)])
            self.ffn_norm = nn.ModuleList(
                [nn.LayerNorm(DIM) for _ in range(2)])
            self.proj = nn.ModuleDict(
                {s: nn.Linear(DIM, 3072) for s in SITES})
            for p in self.proj.values():
                nn.init.normal_(p.weight, std=0.01)
                nn.init.zeros_(p.bias)
            self.sites = SITES
            self.last_entropy = None

        def _time_emb(self, batch, b):
            t = batch.get("time_pos")
            if t is None:
                t = torch.zeros(b, device="cuda")
            return self.time_mlp(t.float().reshape(b, 1))[:, None]

        def raw_tokens(self, batch):
            b = batch["cond"].shape[0]
            d = batch["dino"].float().reshape(b * 4, 18, 24, 384)
            d = d.permute(0, 3, 1, 2)
            d = F.adaptive_avg_pool2d(d, (9, 12)).permute(0, 2, 3, 1)
            dtok = self.dino_proj(d.reshape(b, 4, 108, 384))
            f = batch["fish"].float() / 255.0
            f = f.reshape(b * 4, 144, 256, 3).permute(0, 3, 1, 2)
            ff = F.adaptive_avg_pool2d(self.fish_cnn(f), (9, 12))
            ff = ff.permute(0, 2, 3, 1).reshape(b, 4, 108, 72)
            ftok = self.fish_proj(ff)
            tok = dtok + ftok
            tok = tok + self.xy_mlp(self.xy_cam)[None, None]
            tok = tok + self.cam_emb[None, :, None]
            tok = tok + self.yaw_mlp(self.cam_yaw_sincos)[None, :, None]
            tok = tok.reshape(b, 4 * 108, DIM)
            tok = tok + self.modality[0] + self._time_emb(batch, b)
            return tok

        def geom_feat(self, cond):
            return self.geom_cnn(cond[:, 0:9])  # B,96,24,24 base RGB incl.

        def geom_tokens(self, batch):
            b = batch["cond"].shape[0]
            feat = self.geom_feat(batch["cond"])
            tok = self.geom_proj(feat.flatten(2).transpose(1, 2))
            tok = self.geom_norm(tok)              # LayerNorm
            tok = tok - tok.mean(dim=1, keepdim=True)  # centering
            tok = tok + self.xy_mlp(self.xy_geom)[None]  # xy embedding
            tok = tok + self.modality[1] + self._time_emb(batch, b)
            return tok

        def geometry_global(self, cond):
            feat = self.geom_feat(cond)
            return F.normalize(
                self.geom_global(feat.mean(dim=(2, 3))), dim=-1)

        def branch_tokens(self, batch):
            return {"raw": self.raw_tokens(batch),
                    "geometry": self.geom_tokens(batch)}

        def fused_tokens(self, batch, branch_drop=None, override=None):
            toks = self.branch_tokens(batch)
            if override:
                toks = dict(toks)
                toks.update(override)
            b = batch["cond"].shape[0]
            keys, masks = [], []
            for name in BRANCHES:
                t = toks[name]
                keys.append(t)
                if branch_drop is not None and name in branch_drop:
                    m = branch_drop[name].reshape(b, 1).expand(
                        b, t.shape[1])
                else:
                    m = torch.zeros(b, t.shape[1], dtype=torch.bool,
                                    device=t.device)
                masks.append(m)
            kv = torch.cat(keys, 1)
            mask = torch.cat(masks, 1)
            q = self.query.expand(b, -1, -1) + \
                self.xy_mlp(self.xy_q)[None]
            for li, (cross, cn, ffn, fn) in enumerate(zip(
                    self.cross, self.cross_norm, self.ffn,
                    self.ffn_norm)):
                attn, w = cross(cn(q), kv, kv, key_padding_mask=mask,
                                need_weights=(li == 0),
                                average_attn_weights=True)
                if li == 0 and w is not None:
                    with torch.no_grad():
                        ent = -(w.clamp_min(1e-9).log() * w).sum(-1)
                        self.last_entropy = float(ent.mean())
                q = q + attn
                q = q + ffn(fn(q))
            return q

        def forward(self, batch, branch_drop=None):
            tok = self.fused_tokens(batch, branch_drop=branch_drop)
            return {s: 0.1 * self.proj[s](tok) for s in self.sites}

    return WAdapter().cuda()


class CapInjector:
    """Inject adapter feats capped at 0.15 x hidden RMS; record ratio."""

    def __init__(self, transformer, cap=0.05):
        self.feats = None
        self.cap = cap
        self.ratio = {}
        self.rms = {}
        self.handles = []
        for i in U.DOUBLE_SITES:
            if f"d{i}" in SITES:
                self.handles.append(
                    transformer.transformer_blocks[i]
                    .register_forward_hook(self._make(f"d{i}", True)))
        for i in U.SINGLE_SITES:
            if f"s{i}" in SITES:
                self.handles.append(
                    transformer.single_transformer_blocks[i]
                    .register_forward_hook(self._make(f"s{i}", False)))

    def _scaled(self, name, feat, hid):
        import torch
        with torch.no_grad():
            fr = float(feat.float().pow(2).mean().sqrt().clamp_min(1e-6))
            hr = float(hid.float().pow(2).mean().sqrt().clamp_min(1e-6))
            scale = self.cap * hr / fr  # exact ratio, float constant
            self.rms[name] = fr * scale
            self.ratio[name] = self.rms[name] / hr
        return feat * scale

    def _make(self, name, double):
        def hook(module, inputs, output):
            if not self.feats or name not in self.feats:
                return output
            feat = self.feats[name]
            if double:
                enc, hid = output[0], output[1]
                return (enc, hid + self._scaled(name, feat, hid)
                        .to(hid.dtype)) + tuple(output[2:])
            if isinstance(output, tuple) and len(output) >= 2:
                enc, hid = output[0], output[1]
                return (enc, hid + self._scaled(name, feat, hid)
                        .to(hid.dtype)) + tuple(output[2:])
            hid = output[0] if isinstance(output, tuple) else output
            n = feat.shape[1]
            img = hid[:, -n:] + self._scaled(
                name, feat, hid[:, -n:]).to(hid.dtype)
            import torch as _t
            hid2 = _t.cat([hid[:, :-n], img], 1)
            return (hid2,) + tuple(output[1:]) \
                if isinstance(output, tuple) else hid2
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def position_weights(gt_u8_batch):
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
    return segs, by_run


def make_batch(torch, data, split, idxs):
    batch = P.make_batch(torch, data, split, idxs, prev_lat=None)
    batch["time_pos"] = torch.arange(len(idxs), device="cuda",
                                     dtype=torch.float32) / max(SEG - 1, 1)
    return batch


def diagnostics(torch, pipe, adapter, data, meta, train_idx, by_run,
                gt_lat, emb, pooled, sigmas):
    """Pre-training diagnostics on the actual W adapter."""
    F = torch.nn.functional
    rng = np.random.default_rng(7)
    runs = sorted(by_run)
    idx8 = [by_run[r][len(by_run[r]) // 2] for r in runs[::max(1, len(runs) // 8)][:8]]
    far8 = []
    for i in idx8:
        r = meta["train_pids"][i].rsplit("_frame_", 1)[0]
        others = [x for x in runs if x != r]
        far8.append(by_run[others[int(rng.integers(len(others)))]][0])
    adapter.eval()
    with torch.no_grad():
        b = make_batch(torch, data, "train", idx8)
        bh = make_batch(torch, data, "train", far8)
        t, th = adapter.branch_tokens(b), adapter.branch_tokens(bh)
        cos = {}
        for name in BRANCHES:
            cos[name] = round(float(F.cosine_similarity(
                t[name].flatten(1), th[name].flatten(1), dim=1).mean()), 5)
        a = torch.cat([t["raw"], t["geometry"]], 1).flatten(1)
        ah = torch.cat([th["raw"], th["geometry"]], 1).flatten(1)
        cos["all"] = round(float(F.cosine_similarity(a, ah, dim=1).mean()), 5)
        fa = adapter.fused_tokens(b)
        fh = adapter.fused_tokens(bh)
        cos["adapter_out"] = round(float(F.cosine_similarity(
            fa.flatten(1), fh.flatten(1), dim=1).mean()), 5)
        entropy = adapter.last_entropy
        entropy_norm = entropy / math.log(432 + 576) if entropy else None
    # branch gradient from main generator loss, one segment batch
    adapter.train()
    idx = idx8
    batch = make_batch(torch, data, "train", idx)
    x0 = gt_lat[idx].cuda().float()
    noise = torch.randn_like(x0)
    sigma = float(sigmas[1])
    xt = (1 - sigma) * x0 + sigma * noise
    target_v = noise - x0
    ew = torch.as_tensor(position_weights(data["gt_train"][idx]),
                         device="cuda")
    inj = CapInjector(pipe.transformer)
    inj.feats = adapter(batch)
    pred = U.transformer_fwd(torch, pipe, xt.to(torch.bfloat16), sigma,
                             emb.repeat(SEG, 1, 1),
                             pooled.repeat(SEG, 1), SEG).float()
    inj.feats = None
    per = ((pred - target_v) ** 2).mean(-1)
    loss_main = ((per * ew).sum(1) / ew.sum(1)).mean()
    for p in adapter.parameters():
        p.grad = None
    loss_main.backward()

    def gnorm(mods):
        s = 0.0
        for m in mods:
            for p in m.parameters():
                if p.grad is not None:
                    s += float(p.grad.float().pow(2).sum())
        return math.sqrt(s)
    raw_g = gnorm([adapter.dino_proj, adapter.fish_cnn,
                   adapter.fish_proj])
    geom_g = gnorm([adapter.geom_cnn, adapter.geom_proj,
                    adapter.geom_norm])
    inj_ratio = dict(inj.ratio)
    inj.close()
    for p in adapter.parameters():
        p.grad = None
    # 8-scene overfit probe on a copy + surrogate decoder
    probe = copy.deepcopy(adapter)
    probe.train()
    dec = torch.nn.Sequential(
        torch.nn.Conv2d(DIM, 64, 3, padding=1), torch.nn.SiLU(),
        torch.nn.Upsample(scale_factor=2, mode="bilinear",
                          align_corners=False),
        torch.nn.Conv2d(64, 32, 3, padding=1), torch.nn.SiLU(),
        torch.nn.Upsample(scale_factor=2, mode="bilinear",
                          align_corners=False),
        torch.nn.Conv2d(32, 16, 3, padding=1), torch.nn.SiLU(),
        torch.nn.Upsample(scale_factor=2, mode="bilinear",
                          align_corners=False),
        torch.nn.Conv2d(16, 3, 3, padding=1)).cuda()
    y = torch.as_tensor(np.ascontiguousarray(
        np.asarray(data["gt_train"][idx8])), device="cuda").float()
    y = (y / 127.5 - 1.0).permute(0, 3, 1, 2)
    y = F.interpolate(y, size=(144, 256), mode="area")

    def probe_loss(override=None):
        tok = probe.fused_tokens(b, override=override)
        img = dec(tok.transpose(1, 2).reshape(-1, DIM, 18, 32))
        return (img - y).abs().mean()
    with torch.no_grad():
        l0 = float(probe_loss())
    opt = torch.optim.AdamW(list(probe.parameters()) +
                            list(dec.parameters()), lr=8e-4,
                            weight_decay=0.0)
    for _ in range(150):
        opt.zero_grad()
        loss = probe_loss() + 0.5 * _infonce(torch, probe, b["cond"])
        loss.backward()
        opt.step()
    with torch.no_grad():
        l1 = float(probe_loss())
        th2 = probe.branch_tokens(bh)
        l_sh = float(probe_loss(override={"geometry": th2["geometry"]}))
        t2 = probe.branch_tokens(b)
        l_rm = float(probe_loss(override={
            "geometry": torch.zeros_like(t2["geometry"])}))
    del probe, dec, opt
    torch.cuda.empty_cache()
    adapter.train()
    return {"cosine_correct_vs_far": cos,
            "attention_entropy": round(entropy, 4) if entropy else None,
            "attention_entropy_norm": round(entropy_norm, 4)
            if entropy_norm else None,
            "branch_gradient_main_loss": {
                "raw": round(raw_g, 5), "geometry": round(geom_g, 5),
                "geometry_over_raw": round(geom_g / (raw_g + 1e-9), 4)},
            "injection_hidden_rms_ratio": {k: round(v, 5)
                                           for k, v in inj_ratio.items()},
            "overfit8_150": {"loss0": round(l0, 5),
                             "loss150": round(l1, 5),
                             "drop_frac": round((l0 - l1) / max(l0, 1e-9), 4),
                             "geometry_shuffle_gap": round(l_sh - l1, 5),
                             "geometry_remove_gap": round(l_rm - l1, 5)},
            "idx8": idx8, "far8": far8}


def _infonce(torch, adapter, cond):
    emb = adapter.geometry_global(cond)
    logits = emb @ emb.T / 0.1
    labels = torch.arange(emb.shape[0], device=emb.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def train_arm(torch, pipe, steps, lr=2e-4, seed=0):
    data = W.load_warp_cache()
    meta = data["meta"]
    pids = meta["train_pids"]
    train_idx = [i for i, p in enumerate(pids)
                 if p.rsplit("_frame_", 1)[0] not in U.HOLDOUT_RUNS]
    segs, by_run = segment_windows(meta, train_idx)
    seg_run = [meta["train_pids"][s[0]].rsplit("_frame_", 1)[0]
               for s in segs]
    seg_w = np.array([np.mean([meta["weights"][i] for i in s])
                      for s in segs], np.float64)
    seg_w /= seg_w.sum()
    print(ARM, "segments", len(segs), "train frames", len(train_idx),
          "sites", SITES, "branches", BRANCHES, flush=True)
    gt_lat = U.encode_gt_latents(torch, pipe, data["gt_train"])
    prev_lat_all = U.encode_gt_latents(torch, pipe,
                                       data["prevgt_train"])
    emb, pooled = U.prompt_embeds(torch, pipe)
    sigmas, _ts = U.sigmas_for(torch, pipe, 4)
    adapter = build_w(torch)
    diag = diagnostics(torch, pipe, adapter, data, meta, train_idx,
                       by_run, gt_lat, emb, pooled, sigmas)
    print("DIAGNOSTICS", json.dumps(diag), flush=True)
    pipe.transformer.enable_gradient_checkpointing()
    npar = sum(p.numel() for p in adapter.parameters())
    print(ARM, "adapter params", npar, flush=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    inj = CapInjector(pipe.transformer)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hist, t0 = [], time.time()
    os.makedirs(OUT, exist_ok=True)
    runs = sorted(by_run)
    for step in range(1, steps + 1):
        si = int(rng.choice(len(segs), p=seg_w))
        idx = segs[si]
        # far-shuffle negative: segment from a different run
        far_segs = [j for j, r in enumerate(seg_run) if r != seg_run[si]]
        far_idx = segs[far_segs[int(rng.integers(len(far_segs)))]]
        prev_clean = prev_lat_all[idx].cuda().float()
        keep = 0.0 if rng.random() < 0.2 else 1.0
        batch = make_batch(torch, data, "train", idx)
        neg = make_batch(torch, data, "train", far_idx)
        drop = {name: torch.as_tensor(rng.random(SEG) < 0.25,
                                      device="cuda")
                for name in BRANCHES}
        both = drop["raw"] & drop["geometry"]
        drop["raw"] = drop["raw"] & ~both
        x0 = gt_lat[idx].cuda().float()
        noise = torch.randn_like(x0)
        sigma = float(rng.choice(sigmas)) if rng.random() < 0.8 \
            else float(rng.uniform(0.25, 1.0))
        segment_mode = rng.random() < 0.5
        if segment_mode and keep > 0:
            sigma = max(sigma, 0.3)
            xt = (1 - sigma) * prev_clean + sigma * noise
            target_v = (xt - x0) / sigma
        else:
            xt = (1 - sigma) * x0 + sigma * noise
            target_v = noise - x0
        ew = torch.as_tensor(position_weights(data["gt_train"][idx]),
                             device="cuda")
        xt2 = torch.cat([xt, xt], 0)
        feats_c = adapter(batch, branch_drop=drop)
        feats_n = adapter(neg)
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
        # far-scene InfoNCE 0.5 only; no aux reconstruction loss.
        # Diverse-run geometry batch so negatives are far scenes.
        div_runs = rng.choice(runs, size=8, replace=False)
        div_idx = [by_run[r][int(rng.integers(len(by_run[r])))]
                   for r in div_runs]
        div_cond = U.cond_tensor(torch, data["cond_train"][div_idx])
        loss_infonce = _infonce(torch, adapter, div_cond)
        loss = loss_c.mean() + 1.0 * loss_x0.mean() \
            + 2.0 * loss_grad + 1.0 * loss_temp \
            + 3.0 * loss_contrast + 0.5 * loss_infonce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0 or step == steps:
            free, _tot = U.vram_guard(torch)
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "loss_c": round(float(loss_c.mean().detach()), 5),
                   "loss_neg_far": round(float(loss_n.mean().detach()), 5),
                   "gap": round(float((loss_n - loss_c).mean()
                                      .detach()), 5),
                   "contrast": round(float(loss_contrast.detach()), 5),
                   "infonce": round(float(loss_infonce.detach()), 5),
                   "loss_x0": round(float(loss_x0.mean().detach()), 5),
                   "sigma": round(sigma, 3),
                   "segment_mode": bool(segment_mode and keep > 0),
                   "grad_norm": round(float(gn), 3),
                   "inject_ratio": {k: round(v, 4)
                                    for k, v in inj.ratio.items()},
                   "entropy": adapter.last_entropy,
                   "free_mib": int(free),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print(ARM, row, flush=True)
            torch.save({"adapter": adapter.state_dict(), "arm": ARM,
                        "steps": step, "hist": hist,
                        "diagnostics": diag},
                       os.path.join(OUT, f"{ARM}_ckpt.pt"))
    inj.close()
    torch.save({"adapter": adapter.state_dict(), "arm": ARM,
                "steps": steps, "hist": hist, "diagnostics": diag},
               os.path.join(OUT, f"{ARM}.pt"))
    info = {"steps": steps, "segment_frames": SEG,
            "frames_seen": steps * SEG, "lr": lr, "params": npar,
            "hist": hist, "diagnostics": diag,
            "train_sec": round(time.time() - t0, 1),
            "sites": SITES, "injection_hidden_rms_ratio_target": 0.05,
            "position_weight": "1+18*Sobel/Canny edge",
            "contrast_margin": 0.05, "contrast_weight": 3.0,
            "infonce_weight": 0.5, "aux_reconstruction_weight": 0.0,
            "branch_dropout": 0.25, "branches": BRANCHES}
    return adapter, info, data


def denoise(torch, pipe, adapter, data, idxs, starts=None,
            sigma0=SIGMA0, drop_branches=(), shuffle_branches=()):
    from geo_ego_separated import composite_ego_opaque
    emb, pooled = U.prompt_embeds(torch, pipe)
    b = len(idxs)
    batch = make_batch(torch, data, "eval", idxs)
    if shuffle_branches:
        n_all = len(data["cond_eval"])
        other = make_batch(torch, data, "eval",
                           [(i + 15) % n_all for i in idxs])
        if "geometry" in shuffle_branches:
            cond = batch["cond"].clone()
            cond[:, 0:9] = other["cond"][:, 0:9]
            batch["cond"] = cond
        if "raw" in shuffle_branches:
            batch["fish"] = other["fish"]
            batch["dino"] = other["dino"]
    drop = None
    if drop_branches:
        drop = {name: torch.ones(b, dtype=torch.bool, device="cuda")
                for name in drop_branches}
    noises = []
    for i in idxs:
        gen = torch.Generator("cuda").manual_seed(1000 + i)
        noises.append(torch.randn(1, U.TOK_H * U.TOK_W, 64,
                                  device="cuda", generator=gen))
    noise = torch.cat(noises, 0)
    if starts is not None and sigma0 < 1.0:
        x = (1 - sigma0) * starts.float() + sigma0 * noise
        sigmas = [sigma0, sigma0 * 0.75, sigma0 * 0.5, sigma0 * 0.25]
    else:
        x = noise
        sigmas, _ = U.sigmas_for(torch, pipe, 4)
    inj = CapInjector(pipe.transformer)
    with torch.no_grad():
        feats = adapter(batch, branch_drop=drop)
        for k, sigma in enumerate(sigmas):
            sn = sigmas[k + 1] if k + 1 < len(sigmas) else 0.0
            inj.feats = feats
            v = U.transformer_fwd(torch, pipe, x.to(torch.bfloat16),
                                  sigma, emb.repeat(b, 1, 1),
                                  pooled.repeat(b, 1), b).float()
            inj.feats = None
            x = x + (sn - sigma) * v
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


def gen_segment8(torch, pipe, adapter, data, idxs, focal,
                 sigma0=SIGMA0, warp=True, prev=True, **kw):
    imgs, prev_raw, prev_poses = [], None, None
    for s in range(0, len(idxs), SEG):
        block = idxs[s:s + SEG]
        poses = poses_of(data, block)
        starts = None
        if prev and prev_raw is not None:
            src = []
            for j in range(len(block)):
                pj = min(j, len(prev_raw) - 1)
                src.append(W.warp_image(prev_raw[pj], prev_poses[pj],
                                        poses[j], focal)
                           if warp else prev_raw[pj])
            starts = U.encode_gt_latents(
                torch, pipe, np.stack(src).astype(np.uint8)) \
                .cuda().float()
        disp, raw = denoise(torch, pipe, adapter, data, block,
                            starts=starts, sigma0=sigma0, **kw)
        imgs.extend(disp)
        prev_raw, prev_poses = raw, poses
    return imgs


def gen_frame1(torch, pipe, adapter, data, idxs, focal):
    imgs, prev_raw, prev_pose = [], None, None
    for idx in idxs:
        pose = poses_of(data, [idx])[0]
        starts = None
        if prev_raw is not None:
            src = W.warp_image(prev_raw, prev_pose, pose, focal)
            starts = U.encode_gt_latents(
                torch, pipe, src[None].astype(np.uint8)).cuda().float()
        disp, raw = denoise(torch, pipe, adapter, data, [idx],
                            starts=starts)
        imgs.extend(disp)
        prev_raw, prev_pose = raw[0], pose
    return imgs


def eval_arm(torch, pipe, adapter, data, focal):
    eval_idx, disp_idx = list(range(15)), list(range(15, 65))
    eval_gts = [np.asarray(data["gt_eval"][i]) for i in eval_idx]
    disp_gts = [np.asarray(data["gt_eval"][i]) for i in disp_idx]
    res = {"sites": SITES, "sigma0": SIGMA0}
    t0 = time.time()
    ev = []
    for s in range(0, 15, 5):
        d, _r = denoise(torch, pipe, adapter, data, eval_idx[s:s + 5])
        ev.extend(d)
    ea, _ = U.summarize(ev, eval_gts)
    res["eval15"] = ea
    print("EVAL", ARM, "eval15", ea, flush=True)
    seg = gen_segment8(torch, pipe, adapter, data, disp_idx, focal)
    da, _ = U.summarize(seg, disp_gts)
    res["disp50_segment8"] = da
    res["disp50_segment8_bg_motion"] = U.bg_motion(seg, disp_gts)
    print("EVAL", ARM, "disp50_segment8", da,
          res["disp50_segment8_bg_motion"], flush=True)
    fr1 = gen_frame1(torch, pipe, adapter, data, disp_idx, focal)
    fa, _ = U.summarize(fr1, disp_gts)
    res["disp50_frame1"] = fa
    res["disp50_frame1_bg_motion"] = U.bg_motion(fr1, disp_gts)
    print("EVAL", ARM, "disp50_frame1", fa,
          res["disp50_frame1_bg_motion"], flush=True)
    controls = (
        ("raw_only", {"drop_branches": ("geometry",)}),
        ("geometry_only", {"drop_branches": ("raw",)}),
        ("remove_raw", {"drop_branches": ("raw",)}),
        ("remove_geometry", {"drop_branches": ("geometry",)}),
        ("remove_all", {"drop_branches": tuple(BRANCHES)}),
        ("shuffle_raw", {"shuffle_branches": ("raw",)}),
        ("shuffle_geometry", {"shuffle_branches": ("geometry",)}),
        ("shuffle_all", {"shuffle_branches": tuple(BRANCHES)}),
        ("prev_remove", {"prev": False}),
        ("nowarp_segment8", {"warp": False}),
    )
    # raw_only == remove_geometry and geometry_only == remove_raw by
    # construction; keep both labels for the queue comparison table.
    for name, kw in controls:
        imgs = gen_segment8(torch, pipe, adapter, data, disp_idx,
                            focal, **kw)
        a, _ = U.summarize(imgs, disp_gts)
        res[f"disp50_{name}"] = a
        print("CONTROL", ARM, name, a["ssim"], flush=True)
    U.OUT = OUT
    contact, video, sha = U.media(f"{ARM}_segment8", ev, eval_gts,
                                  seg, disp_gts)
    res.update({"contact_segment8": contact, "video_segment8": video,
                "sha256_segment8": sha})
    contact, video, sha = U.media(f"{ARM}_frame1", ev, eval_gts,
                                  fr1, disp_gts)
    res.update({"contact_frame1": contact, "video_frame1": video,
                "sha256_frame1": sha})
    res["eval_sec"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    import torch
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free {free // 2**20}MiB / {total // 2**20}MiB "
          f"({100 * free / total:.1f}%)", flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule: free <30%; not starting")
    focal = W.prep_warp()
    os.makedirs(OUT, exist_ok=True)
    summary_path = os.path.join(OUT, "summary_w_probe.json")
    summary = {"definition": "W probe UVE-style visual-feature "
                             "generation, geometry diagnostic passing "
                             "combination (base RGB+xy+LayerNorm+"
                             "centering+far-scene InfoNCE 0.5 only, "
                             "no aux), raw+geometry only, adapter "
                             "delivery principles, sub1, Lee "
                             "2027-01-01 08:02 KST",
               "cache_limits": "cond atlas-derived 384 base channels, "
                               "not output-aligned depth projection, "
                               "not native 1920; exact camera ray/pose "
                               "not in cache (nominal yaw placeholder); "
                               "generation/supervision 512x288, "
                               "render/eval 768x432 upscale",
               "gate": {"f2_eval15": 0.6230, "f2_disp50": 0.5883,
                        "delta_ssim": 0.01, "edge_retention": 0.80},
               "input_use_criterion": "fusion > remove AND fusion > "
                                      "far-shuffle, all/raw/geometry",
               "vram_free_start_mib": int(free // 2**20),
               "vram_total_mib": int(total // 2**20),
               "arms": {}}

    def save():
        json.dump(summary, open(summary_path, "w"),
                  ensure_ascii=False, indent=1)
    save()
    pipe = U.load_pipe(torch)
    print("pipe loaded", flush=True)
    adapter, info, data = train_arm(torch, pipe, args.steps)
    summary["arms"][ARM] = {"train": info}
    save()
    if not args.skip_eval:
        adapter.eval()
        res = eval_arm(torch, pipe, adapter, data, focal)
        summary["arms"][ARM].update(res)
        save()
        print("ARM_DONE", ARM, res["eval15"]["ssim"],
              res["disp50_segment8"]["ssim"],
              res["disp50_frame1"]["ssim"], flush=True)
    print("DONE w-probe", flush=True)


if __name__ == "__main__":
    main()
