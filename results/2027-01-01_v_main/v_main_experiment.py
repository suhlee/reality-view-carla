#!/usr/bin/env python3
"""V main experiment on sub2 (Lee instruction 2027-01-01 00:56 KST).

V = Open Reality View structure reference (official code/models coming soon,
structure imitation only): parallel encoders + Spatial Adapter -> shared
scene representation -> MeanFlow-objective generation head + true 4DGS head
(gsplat) + planner head. No previous generated frame (that is V2).

Adapter delivery principles (Lee 2026-12-31 21:57) and raw+geometry two
branches only (Lee 2026-12-31 22:27) applied:
- branches: raw (fisheye RGB DINOv2 tokens + RGB CNN) and geometry
  (fisheye depth CNN + output-screen-aligned geometry projection RGB
  latent + observed/hole/lod/dist masks). Temporal/diagnostic branches
  removed.
- every token carries patch xy, camera ray (fisheye 190deg approx),
  camera position rotated into ego frame, camera yaw as sin/cos,
  time embedding, modality embedding.
- geometry condition is output-screen aligned (no atlas top-down
  transform left to cross-attention).
- branch dropout 0.25, far-shuffle hard-negative contrastive
  (other scene >60 frames away, margin 0.05 weight 3).
- injection delta RMS ratio to hidden RMS logged per site; delta capped
  at 0.15 of hidden RMS.
- pre-training diagnostics: correct vs far-shuffle adapter-output
  cosine, branch gradient norms, attention entropy, 8-scene overfit
  probe.
Input-use evidence only if fusion > remove AND fusion > shuffle
(raw/geometry/all). Supervision/render 768x432 cache continuity
(not native 1920; labelled). MeanFlow: average-velocity identity loss
via JVP; no official conditional weights (measured limitation, as V2).
VRAM 30% start rule, free<6GiB guard waits only our work, other users
untouched.
"""
import argparse, importlib.util, json, math, os, sys, time
import numpy as np
import cv2

BASE = "/mnt/hdd/suhlee/v-orv-probe-20261231"
OUT = os.path.join(BASE, "v_main")
os.makedirs(os.path.join(OUT, "media"), exist_ok=True)
spec = importlib.util.spec_from_file_location(
    "probe3", os.path.join(BASE, "v_orv_probe3_parallel.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def ego_yaws(pids):
    out = []
    for pid in pids:
        run, idx = P.parse_pid(pid)
        p = os.path.join(P.DATA, run, f"frame_{idx:06d}", "meta.json")
        if os.path.exists(p):
            with open(p) as f:
                out.append(json.load(f)["ego_rotation"]["yaw"])
        else:
            out.append(0.0)
    return out


def final_comp(mm, i, resid):
    base = np.asarray(mm["base"][i])
    hole = np.asarray(mm["hole"][i])
    r768 = cv2.resize(np.moveaxis(resid, 0, -1), (768, 432),
                      interpolation=cv2.INTER_LINEAR)
    raw = np.clip(base.astype(np.float32) + r768 * 127.5, 0, 255)
    mask = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(dm / 48.0, 0, 1) * 0.30  # feather48_a30 (probe3/V2 main)
    return np.clip(np.round(base.astype(np.float32)
                            + alpha[..., None] * (raw - base.astype(np.float32))),
                   0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--arms", default="earlymid,all")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--init", default=os.path.join(BASE, "probe3_parallel", "parallel.pt"))
    args = ap.parse_args()
    free, total = P.wait_vram_start(max_wait=3600)
    print(f"V MAIN start VRAM free={free}/{total} frac={free/total:.3f}", flush=True)
    cache_pids = {f[:-4] for f in os.listdir(P.CACHE) if f.endswith(".npz")}
    train_pids = sorted(p for p in cache_pids if p.startswith("o2best_"))
    eval_pids = [f"{r}_frame_{i:06d}" for r, i in P.EVAL15]
    disp_pids = [f"{r}_frame_{i:06d}" for r, i in P.DISP]
    pids = train_pids + eval_pids + disp_pids
    n_train, n_eval = len(train_pids), len(eval_pids)
    train_idx = list(range(n_train))
    eval_idx = list(range(n_train, n_train + n_eval))
    disp_idx = list(range(n_train + n_eval, len(pids)))
    print("train/eval15/disp", n_train, n_eval, len(disp_idx), flush=True)
    mm, _ = P.build_cache(pids, cache_pids, workers=8)
    import torch
    nn, F = torch.nn, torch.nn.functional
    print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)
    dino_tok, _ = P.dino_tokens(torch, mm, len(pids))
    yaws = ego_yaws(pids)
    runs = [P.parse_pid(p)[0] for p in pids]
    hole_ratio = np.asarray(mm["meta_num"][:, 2], np.float64)
    # far-shuffle hard negative: same run >60 frames away, similar hole ratio
    hard_idx = {}
    for i in train_idx:
        cands = [j for j in train_idx if runs[j] == runs[i]
                 and abs(int(mm["meta_num"][j][3]) - int(mm["meta_num"][i][3])) > 60]
        hard_idx[i] = min(cands, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))

    def make_bt(idxs, flips, src_idxs=None):
        bt = P.batch_tensors(torch, mm, dino_tok, idxs, flips, src_idxs=src_idxs)
        srcs = [int(src_idxs[j]) if src_idxs is not None else int(i)
                for j, i in enumerate(idxs)]
        # output-aligned geometry projection RGB (base render, 384x216)
        base_small = []
        for j, s in enumerate(srcs):
            b = cv2.resize(np.asarray(mm["base"][s]), (P.W, P.H),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
            b = b / 127.5 - 1.0
            if flips[j]:
                b = b[:, ::-1]
            base_small.append(np.ascontiguousarray(np.moveaxis(b, -1, 0)))
        bt["base_small"] = torch.as_tensor(np.stack(base_small), device="cuda")
        # camera pose: rotate world offset into ego frame, yaw sin/cos
        cp = bt["cam_pose"].float().clone()  # dx/5 dy/5 dz/2 yaw_d/180 pitch/45
        for j, s in enumerate(srcs):
            yaw = math.radians(yaws[s] if not flips[j] else -yaws[s])
            c, sn = math.cos(yaw), math.sin(yaw)
            dxw, dyw = cp[j, :, 0] * 5.0, cp[j, :, 1] * 5.0
            cp[j, :, 0] = (c * dxw + sn * dyw) / 5.0
            cp[j, :, 1] = (-sn * dxw + c * dyw) / 5.0
        yaw_d = cp[:, :, 3] * math.pi
        bt["cam_pose6"] = torch.cat(
            [cp[:, :, :3], torch.sin(yaw_d)[..., None],
             torch.cos(yaw_d)[..., None], cp[:, :, 4:5]], dim=-1)
        bt["yaw_d_rad"] = yaw_d
        return bt

    class VMain(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.branches = ["rgb", "depth_geom"]  # raw, geometry
            base.branches = self.branches
            # pose MLP with sin/cos yaw (6 inputs)
            base.cam_pose_mlp = nn.Sequential(
                nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, 128)).cuda()
            # camera-ray embedding MLP
            base.ray_mlp = nn.Sequential(
                nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128)).cuda()
            # geometry CNN widened: weak5 + base RGB3 (output-aligned)
            old = base.geom_cnn[0]
            new = nn.Conv2d(8, old.out_channels, 3, stride=2, padding=1).cuda()
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :5].copy_(old.weight)
                new.bias.copy_(old.bias)
            base.geom_cnn[0] = new
            self.u_head = nn.Conv2d(24, 3, 1).cuda()
            nn.init.zeros_(self.u_head.weight); nn.init.zeros_(self.u_head.bias)
            self.gs_head = nn.Conv2d(24, 16, 1).cuda()
            nn.init.zeros_(self.gs_head.weight); nn.init.zeros_(self.gs_head.bias)
            self.gs_gate = nn.Parameter(torch.tensor(0.3))
            gx = torch.linspace(18.0, -12.0, 36)
            gy = torch.linspace(15.0, -15.0, 64)
            yy, xx = torch.meshgrid(gx, gy, indexing="ij")
            self.register_buffer("gs_xy", torch.stack([xx, yy], -1).reshape(-1, 2))
            pitch = math.radians(25.0)
            fwd = torch.tensor([math.cos(pitch), 0.0, -math.sin(pitch)])
            right = torch.tensor([0.0, -1.0, 0.0])
            down = torch.cross(fwd, right)
            R = torch.stack([right, down, fwd])
            cam_pos = torch.tensor([-8.0, 0.0, 5.0])
            view = torch.eye(4); view[:3, :3] = R; view[:3, 3] = -R @ cam_pos
            self.register_buffer("viewmat", view)
            self.register_buffer("K", torch.tensor(
                [[115.0, 0, 96.0], [0, 115.0, 54.0], [0, 0, 1.0]]))
            self.inject_sites = ("e2", "e3", "e4", "d3", "d2")
            self.rms_ratio = 0.15
            self.rms_log = {}

        def cam_tokens(self, feat, bt, modality_idx):
            # feat B,4,128,POOL_H,POOL_W; tokens + xy + ray + pose + time + modality
            m = self.base
            b = feat.shape[0]
            t = feat.permute(0, 1, 3, 4, 2).reshape(b, 4, P.TOK_CAM, 128)
            pose = m.cam_pose_mlp(bt["cam_pose6"].float())[:, :, None, :]
            xy = m.xy_mlp(m.xy_cam)[None, None]
            # fisheye ray: azimuth = cam yaw + x*95deg, elevation = pitch - y*53deg
            xyv = m.xy_cam  # TOK,2 in [-1,1]
            az = bt["yaw_d_rad"].float()[:, :, None] + xyv[None, None, :, 0] * math.radians(95.0)
            pitch = bt["cam_pose6"][:, :, 5].float() * math.radians(45.0)
            el = pitch[:, :, None] - xyv[None, None, :, 1] * math.radians(53.0)
            ray = torch.stack([torch.cos(el) * torch.cos(az),
                               torch.cos(el) * torch.sin(az),
                               torch.sin(el)], dim=-1)  # B,4,TOK,3
            t = t + pose + xy + m.ray_mlp(ray) + m.modality[modality_idx] + m.time_embed
            return t.reshape(b, 4 * P.TOK_CAM, 128)

        def branch_tokens(self, bt):
            m = self.base
            b = bt["dino"].shape[0]
            out = {}
            dino = m.dino_norm(m.dino_proj(bt["dino"].float()))
            dino = dino.permute(0, 1, 4, 2, 3).reshape(b * 4, 128, P.POOL_H, P.POOL_W)
            dino = (dino + m.dino_cnn(dino)).reshape(b, 4, 128, P.POOL_H, P.POOL_W)
            rgb = (bt["rgb"].float() / 127.5 - 1.0).reshape(b * 4, 3, 144, 256)
            rgb_f = F.adaptive_avg_pool2d(m.rgb_proj(m.rgb_cnn(rgb)), (P.POOL_H, P.POOL_W))
            rgb_f = rgb_f.reshape(b, 4, 128, P.POOL_H, P.POOL_W)
            out["rgb"] = self.cam_tokens(dino + rgb_f, bt, 0)
            dep = bt["depth"].float().reshape(b * 4, 1, 144, 256)
            dep_f = F.adaptive_avg_pool2d(m.depth_proj(m.depth_cnn(dep)), (P.POOL_H, P.POOL_W))
            dep_f = dep_f.reshape(b, 4, 128, P.POOL_H, P.POOL_W)
            geom_in = torch.cat([bt["weak"].float(), bt["base_small"].float()], dim=1)
            geom_f = m.geom_proj(m.geom_cnn(geom_in))
            gf = F.adaptive_avg_pool2d(geom_f, (12, 24))
            map_tok = gf.flatten(2).transpose(1, 2) + m.xy_mlp(m.xy_map)[None] \
                + m.modality[1] + m.time_embed
            out["depth_geom"] = torch.cat([self.cam_tokens(dep_f, bt, 1), map_tok], dim=1)
            return out

        def tokens_with_controls(self, bt, drop=None, override=None):
            toks = self.branch_tokens(bt)
            parts = []
            for bi, name in enumerate(self.branches):
                t = toks[name]
                if override is not None and name in override:
                    t = override[name]
                if drop is not None and name in drop:
                    null = self.base.null_tok[bi].expand_as(t)
                    dm = drop[name].float().view(-1, 1, 1)
                    t = t * (1 - dm) + null * dm
                parts.append(t)
            return torch.cat(parts, dim=1)

        def apply_inject(self, module, x, tokens, site):
            if site not in self.inject_sites:
                return x
            y = module(x, tokens)
            delta = (y - x).float()
            d_rms = delta.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
            x_rms = x.float().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
            ratio = (d_rms / (x_rms + 1e-6)).mean()
            self.rms_log[site] = float(ratio.detach())
            scale = (self.rms_ratio * x_rms / (d_rms + 1e-6)).clamp(max=4.0)
            return x + (delta * scale).to(x.dtype)

        def trunk(self, bt, tokens, z, r, t):
            m = self.base
            b = bt["weak"].shape[0]
            prev0 = torch.zeros(b, 3, P.H, P.W, device="cuda")
            valid = torch.ones(b, 1, P.H, P.W, device="cuda")
            rmap = r.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            tmap = t.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            stem = torch.cat([m.coord.expand(b, -1, -1, -1), bt["mask"].float(),
                              bt["hole_small"].float(), prev0, valid, z.float(),
                              rmap, tmap], dim=1)
            e1 = m.e1(stem)
            e2 = self.apply_inject(m.inject2, m.e2(m.pool(e1)), tokens, "e2")
            e3 = self.apply_inject(m.inject3, m.e3(m.pool(e2)), tokens, "e3")
            e4 = self.apply_inject(m.inject4, m.e4(m.pool(e3)), tokens, "e4")
            d3 = self.apply_inject(m.injectd3, m.d3(torch.cat([m.up3(e4), e3], 1)), tokens, "d3")
            d2 = self.apply_inject(m.injectd2, m.d2(torch.cat([m.up2(d3), e2], 1)), tokens, "d2")
            d1 = m.d1(torch.cat([m.up1(d2), e1], 1))
            return d1, e4

        def u_only(self, bt, tokens, z, r, t):
            d1, _ = self.trunk(bt, tokens, z, r, t)
            return self.u_head(d1)

        def render_4dgs(self, d1):
            from gsplat import rasterization
            b = d1.shape[0]
            with torch.autocast("cuda", enabled=False):
                feat = F.adaptive_avg_pool2d(d1.float(), (36, 64))
                g = self.gs_head(feat.float())
            g = g.float().permute(0, 2, 3, 1).reshape(b, -1, 16)
            dz = torch.tanh(g[..., 0]) * 2.0
            scales = torch.exp(g[..., 1:4].clamp(-3, 0.4)) * 0.35
            quats = F.normalize(g[..., 4:8] + torch.tensor([1.0, 0, 0, 0], device=g.device), dim=-1)
            opacity = torch.sigmoid(g[..., 8] - 1.0)
            colors = torch.tanh(g[..., 9:12])
            vel = torch.tanh(g[..., 12:14]) * 3.0
            t_mu = torch.tanh(g[..., 14]) * 0.5
            t_sig = F.softplus(g[..., 15]) + 0.05
            temporal = torch.exp(-0.5 * (t_mu / t_sig) ** 2)
            xy = self.gs_xy[None].expand(b, -1, -1) + vel * (-t_mu)[..., None]
            means = torch.cat([xy, dz[..., None]], dim=-1)
            renders, alphas = [], []
            for i in range(b):
                r_, a_, _ = rasterization(
                    means=means[i], quats=quats[i], scales=scales[i],
                    opacities=opacity[i] * temporal[i], colors=colors[i],
                    viewmats=self.viewmat[None], Ks=self.K[None],
                    width=P.W // 2, height=P.H // 2,
                    backgrounds=torch.zeros(3, device=g.device))
                renders.append(r_[0]); alphas.append(a_[0])
            render = torch.stack(renders).permute(0, 3, 1, 2)
            render = F.interpolate(render, size=(P.H, P.W), mode="bilinear", align_corners=False)
            return render, torch.stack(alphas)

        def forward(self, bt, tokens, z, r, t, use_4dgs=True):
            d1, e4 = self.trunk(bt, tokens, z, r, t)
            u = self.u_head(d1)
            y_hat = z.float() - t.float().view(-1, 1, 1, 1) * u.float()
            gs_render, _ = (self.render_4dgs(d1) if use_4dgs
                            else (torch.zeros_like(y_hat), None))
            gate = torch.sigmoid(self.gs_gate)
            residual = (1 - gate) * y_hat + gate * gs_render if use_4dgs else y_hat
            planner = self.base.planner(e4.mean(dim=(2, 3)))
            return {"u": u, "y_hat": y_hat, "residual": residual,
                    "gs_render": gs_render, "planner": planner}

    def make_model():
        torch.manual_seed(0)
        bm = P.build_model(torch, False)
        old = bm.e1[0]
        new = nn.Conv2d(13, old.out_channels, 3, padding=1).cuda()
        with torch.no_grad():
            new.weight.zero_(); new.bias.copy_(old.bias)
        bm.e1[0] = new
        model = VMain(bm).cuda()
        if os.path.exists(args.init):
            ck = torch.load(args.init, map_location="cuda", weights_only=False)
            state = ck["state"]; own = model.state_dict(); loaded = 0
            with torch.no_grad():
                for k, v in state.items():
                    kk = k if k.startswith("base.") else "base." + k
                    if kk in own and own[kk].shape == v.shape:
                        own[kk].copy_(v); loaded += 1
                w_old = state.get("e1.0.weight", state.get("base.e1.0.weight"))
                if w_old is not None and w_old.shape[1] == 4:
                    model.base.e1[0].weight[:, :4].copy_(w_old); loaded += 1
                gh = state.get("gen_head.weight", state.get("base.gen_head.weight"))
                if gh is not None:
                    model.u_head.weight.copy_(gh)
                    model.u_head.bias.copy_(state.get("gen_head.bias", state.get("base.gen_head.bias")))
                    loaded += 1
            print(f"init from {args.init}: {loaded} tensors", flush=True)
        return model

    def pos_weight(y):
        g = y.mean(dim=1, keepdim=True)
        gx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1))
        edge = (gx.abs() + gy.abs()).clamp(0, 1)
        return 1.0 + 18.0 * edge[:, 0]

    probs = np.asarray(mm["meta_num"][train_idx, 1], np.float64)
    probs = probs / probs.sum()

    def diagnostics(model):
        """Pre-training diagnostics (adapter delivery principles)."""
        model.eval()
        idx = np.array(train_idx[:8])
        flips = np.zeros(8, bool)
        bt = make_bt(idx, flips)
        bt_h = make_bt(idx, flips, src_idxs=[hard_idx[int(i)] for i in idx])
        with torch.no_grad():
            toks = model.branch_tokens(bt)
            toks_h = model.branch_tokens(bt_h)
            cos = {}
            for name in model.branches:
                a = toks[name].float().flatten(1)
                b_ = toks_h[name].float().flatten(1)
                cos[name] = round(float(F.cosine_similarity(a, b_, dim=1).mean()), 5)
            all_a = torch.cat([toks[n] for n in model.branches], 1).float().flatten(1)
            all_b = torch.cat([toks_h[n] for n in model.branches], 1).float().flatten(1)
            cos["all"] = round(float(F.cosine_similarity(all_a, all_b, dim=1).mean()), 5)
            # attention entropy at inject3
            m = model.base
            tokens = model.tokens_with_controls(bt)
            bsz = 8
            stem = torch.cat([m.coord.expand(bsz, -1, -1, -1), bt["mask"].float(),
                              bt["hole_small"].float(),
                              torch.zeros(bsz, 3, P.H, P.W, device="cuda"),
                              torch.ones(bsz, 1, P.H, P.W, device="cuda"),
                              torch.zeros(bsz, 3, P.H, P.W, device="cuda"),
                              torch.zeros(bsz, 1, P.H, P.W, device="cuda"),
                              torch.full((bsz, 1, P.H, P.W), 0.3, device="cuda")], dim=1)
            e1 = m.e1(stem)
            e2 = model.apply_inject(m.inject2, m.e2(m.pool(e1)), tokens, "e2")
            x3 = m.e3(m.pool(e2))
            inj = m.inject3
            q = inj.q(inj.norm(x3)).flatten(2).transpose(1, 2)
            k, _v = inj.kv(tokens).chunk(2, dim=-1)
            hd = q.shape[-1] // inj.heads
            q = q.reshape(bsz, -1, inj.heads, hd).transpose(1, 2)
            k = k.reshape(bsz, tokens.shape[1], inj.heads, hd).transpose(1, 2)
            att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd), dim=-1)
            entropy = float((-(att.clamp_min(1e-9).log() * att).sum(-1)).mean())
            max_ent = math.log(tokens.shape[1])
        # branch gradient norms: one backward
        model.train()
        for p in model.parameters():
            p.grad = None
        tokens = model.tokens_with_controls(bt)
        alpha = torch.full((8,), 0.3, device="cuda")
        eps = torch.randn(8, 3, P.H, P.W, device="cuda") * 0.5
        z = alpha.view(-1, 1, 1, 1) * eps
        out = model(bt, tokens, z, torch.zeros_like(alpha), alpha, use_4dgs=False)
        loss = (out["residual"] - bt["y"].float()).abs().mean()
        loss.backward()
        def gnorm(mods):
            s = 0.0
            for mod in mods:
                for p in mod.parameters():
                    if p.grad is not None:
                        s += float(p.grad.float().pow(2).sum())
            return round(math.sqrt(s), 5)
        grads = {"raw": gnorm([model.base.dino_proj, model.base.rgb_cnn]),
                 "geometry": gnorm([model.base.depth_cnn, model.base.geom_cnn]),
                 "inject": gnorm([model.base.inject2, model.base.inject3,
                                  model.base.inject4, model.base.injectd3,
                                  model.base.injectd2])}
        for p in model.parameters():
            p.grad = None
        # 8-scene overfit probe on a copy
        probe = make_model()
        probe.inject_sites = model.inject_sites
        opt = torch.optim.AdamW(probe.parameters(), lr=5e-4)
        y = bt["y"].float()
        def probe_loss():
            tk = probe.tokens_with_controls(bt)
            o = probe(bt, tk, z, torch.zeros_like(alpha), alpha, use_4dgs=False)
            return (o["residual"] - y).abs().mean()
        with torch.no_grad():
            l0 = float(probe_loss())
        for _ in range(150):
            opt.zero_grad()
            l = probe_loss()
            l.backward()
            opt.step()
        with torch.no_grad():
            l1 = float(probe_loss())
            tk_h = probe.tokens_with_controls(
                bt, override={n: probe.branch_tokens(bt_h)[n] for n in probe.branches})
            o_h = probe(bt, tk_h, z, torch.zeros_like(alpha), alpha, use_4dgs=False)
            l_sh = float((o_h["residual"] - y).abs().mean())
        del probe, opt
        torch.cuda.empty_cache()
        diag = {"correct_vs_far_shuffle_cosine": cos,
                "branch_grad_norm": grads,
                "attention_entropy_inject3": round(entropy, 4),
                "attention_entropy_max": round(max_ent, 4),
                "overfit8": {"loss0": round(l0, 5), "loss150": round(l1, 5),
                             "far_shuffle_loss": round(l_sh, 5),
                             "gap": round(l_sh - l1, 5)},
                "inject_rms_ratio_pre_cap": {k: round(v, 5) for k, v in model.rms_log.items()}}
        print("DIAGNOSTICS", json.dumps(diag), flush=True)
        model.train()
        return diag

    ARMS = {"earlymid": ("e2", "e3", "e4"),
            "all": ("e2", "e3", "e4", "d3", "d2")}
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary = {"experiment": "V main: ORV structure, raw+geometry two branches, adapter delivery principles, MeanFlow objective + 4DGS + planner, no prev frame",
               "conditions": {"server": "sub2", "vram_free_start_mib": free,
                              "vram_total_mib": total, "steps_per_arm": args.steps,
                              "batch": 8, "train_frames": n_train, "init": args.init,
                              "branches": "raw(rgb DINO+CNN) + geometry(depth CNN + output-aligned base RGB latent + mask/hole/lod/dist); temporal/diag removed",
                              "token_position": "patch xy + camera ray + ego-frame cam pos + yaw sin/cos + time + modality",
                              "composite": "feather48_a30", "rms_ratio_cap": 0.15,
                              "position_loss": "1+18*edge", "branch_dropout": 0.25,
                              "contrastive": "far-shuffle all-branch hard-negative margin0.05 weight3",
                              "supervision_render": "768x432 cache continuity, not native 1920",
                              "meanflow": "average-velocity identity JVP, no official conditional weights",
                              "gate": "eval15 SSIM >= input+0.01, edge retention >=80%, disp50 no decline; fusion>remove and >shuffle"},
               "arms": {}}
    sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from geo_depth_o_boundary_color import apply_ego
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    for arm_name in arm_names:
        print(f"=== ARM {arm_name} sites={ARMS[arm_name]} ===", flush=True)
        model = make_model()
        model.inject_sites = ARMS[arm_name]
        print(arm_name, "params", sum(p.numel() for p in model.parameters()),
              "branches", model.branches, flush=True)
        diag = diagnostics(model)
        summary["arms"][arm_name] = {"diagnostics": diag}
        if args.diag_only:
            continue
        rng_sample = np.random.default_rng(0); rng_aug = np.random.default_rng(100)
        schedule = []
        for _ in range(args.steps):
            idx = rng_sample.choice(train_idx, size=8, replace=False, p=probs)
            flip = bool(rng_aug.random() < 0.5)
            flips = np.full(8, flip)
            drops = rng_aug.random((2, 8)) < 0.25
            alpha = float(rng_aug.uniform(0.1, 0.6))
            schedule.append((idx, flips, drops, alpha))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
        hist, t0 = [], time.time()
        for step in range(1, args.steps + 1):
            if step % 10 == 1:
                P.guard()
            idx, flips, drops, alpha_v = schedule[step - 1]
            opt.zero_grad()
            bt = make_bt(idx, flips)
            drop = {name: torch.as_tensor(drops[bi], device="cuda")
                    for bi, name in enumerate(model.branches)}
            alpha = torch.full((8,), alpha_v, device="cuda")
            eps = torch.randn(8, 3, P.H, P.W, device="cuda") * 0.5
            av = alpha.view(-1, 1, 1, 1)
            z = av * eps  # no prev frame: noise start scaled by alpha
            y = bt["y"].float(); v = eps - y
            r = torch.where(torch.rand_like(alpha) < 0.7, torch.zeros_like(alpha),
                            torch.rand_like(alpha) * alpha)
            tokens = model.tokens_with_controls(bt, drop=drop)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt, tokens, z, r, alpha)
            def f_u(z_, r_, t_):
                return model.u_only(bt, tokens, z_, r_, t_)
            with torch.no_grad():
                _, dudt = torch.func.jvp(f_u, (z, r, alpha),
                                         (v, torch.zeros_like(r), torch.ones_like(alpha)))
                u_tgt = v - (alpha - r).view(-1, 1, 1, 1) * dudt.float()
            wgt = bt["w"].float() * pos_weight(y)
            mf = (wgt * (out["u"].float() - u_tgt).pow(2).mean(1)).mean()
            aux = (wgt * (out["residual"] - y).abs().mean(1)).mean()
            gs_loss = (wgt * (out["gs_render"] - y).abs().mean(1)).mean()
            plan = (((out["planner"] - bt["plan"]) ** 2).mean(1) * bt["plan_valid"]).mean()
            loss = mf + 3.0 * aux + 0.3 * gs_loss + 0.1 * plan
            bt_h = make_bt(idx, flips, src_idxs=[hard_idx[int(i)] for i in idx])
            toks_h = model.branch_tokens(bt_h)
            tokens_sh = model.tokens_with_controls(
                bt, override={n: toks_h[n] for n in model.branches})
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_sh = model(bt, tokens_sh, z, torch.zeros_like(alpha), alpha)
            l1 = (wgt * (out["residual"] - y).abs().mean(1)).mean()
            l1_sh = (wgt * (out_sh["residual"] - y).abs().mean(1)).mean()
            gap = l1_sh - l1
            contrast = torch.relu(0.05 - gap) * 3.0
            loss = loss + contrast
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if step % 100 == 0 or step == args.steps:
                row = {"step": step, "loss": round(float(loss.detach()), 5),
                       "mf": round(float(mf.detach()), 5),
                       "aux": round(float(aux.detach()), 5),
                       "gs": round(float(gs_loss.detach()), 5),
                       "contrast": round(float(contrast.detach()), 5),
                       "gap": round(float(gap.detach()), 5),
                       "rms_ratio": {k: round(v, 4) for k, v in model.rms_log.items()},
                       "sec": round(time.time() - t0, 1),
                       "vram_free": P.vram_free_mib()[0]}
                hist.append(row); print(arm_name, row, flush=True)
            del bt, bt_h, out, out_sh, loss, tokens
        train_sec = time.time() - t0
        torch.save({"state": model.state_dict(), "hist": hist, "arm": arm_name},
                   os.path.join(OUT, f"{arm_name}.pt"))
        print(f"{arm_name} train done {train_sec:.1f}s", flush=True)
        if args.skip_eval:
            summary["arms"][arm_name].update({"hist": hist, "train_sec": round(train_sec, 1)})
            continue
        model.eval()

        def predict_set(idxs, alpha=0.3, use_4dgs=True, drop_branches=(),
                        shuffle_branches=()):
            preds = {}
            hard = {i: min((j for j in idxs if j != i),
                           key=lambda j: abs(hole_ratio[j] - hole_ratio[i])) for i in idxs}
            with torch.no_grad():
                for s in range(0, len(idxs), 2):
                    batch = idxs[s:s + 2]
                    flips = np.zeros(len(batch), bool)
                    bt = make_bt(batch, flips)
                    override = None
                    if shuffle_branches:
                        bt_h = make_bt(batch, flips, src_idxs=[hard[int(i)] for i in batch])
                        toks_h = model.branch_tokens(bt_h)
                        override = {n: toks_h[n] for n in shuffle_branches}
                    drop = None
                    if drop_branches:
                        drop = {n: torch.ones(len(batch), dtype=torch.bool, device="cuda")
                                for n in drop_branches}
                    tokens = model.tokens_with_controls(bt, drop=drop, override=override)
                    torch.manual_seed(1234 + int(batch[0]))
                    eps = torch.randn(len(batch), 3, P.H, P.W, device="cuda") * 0.5
                    a = torch.full((len(batch),), alpha, device="cuda")
                    z = a.view(-1, 1, 1, 1) * eps
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(bt, tokens, z, torch.zeros_like(a), a,
                                    use_4dgs=use_4dgs)
                    resid = out["residual"].float().cpu().numpy()
                    for i, r_ in zip(batch, resid):
                        preds[int(i)] = final_comp(mm, int(i), r_)
            return preds

        controls = [("normal", {}), ("no_4dgs", {"use_4dgs": False}),
                    ("alpha01", {"alpha": 0.1}), ("alpha05", {"alpha": 0.5}),
                    ("all_remove", {"drop_branches": model.branches}),
                    ("all_shuffle", {"shuffle_branches": model.branches})]
        for branch in model.branches:
            controls.append((f"remove_{branch}", {"drop_branches": [branch]}))
            controls.append((f"shuffle_{branch}", {"shuffle_branches": [branch]}))
        arm_summary = {"diagnostics": diag, "hist": hist,
                       "train_sec": round(train_sec, 1), "sets": {}}
        final_imgs = {}
        for set_name, idxs in (("eval15", eval_idx), ("disp50", disp_idx)):
            arm_summary["sets"][set_name] = {}; final_imgs[set_name] = {}
            inp = {i: np.asarray(mm["base"][i]).copy() for i in idxs}
            for cname, kw in [("input", None)] + controls:
                preds = inp if kw is None else predict_set(idxs, **kw)
                rows, imgs = [], {}
                for i in idxs:
                    final = apply_ego(preds[i]); imgs[i] = final
                    rows.append(P.metrics(final, np.asarray(mm["gt"][i]),
                                          np.asarray(mm["hole"][i])))
                agg = P.aggregate(rows)
                if set_name == "disp50":
                    gt_motion = np.mean([np.abs(np.asarray(mm["gt"][idxs[k+1]]).astype(float) - np.asarray(mm["gt"][idxs[k]]).astype(float)).mean() for k in range(len(idxs)-1)])
                    motion = np.mean([np.abs(imgs[idxs[k+1]].astype(float) - imgs[idxs[k]].astype(float)).mean() for k in range(len(idxs)-1)])
                    agg["background_motion_ratio"] = round(float(motion / gt_motion), 4)
                arm_summary["sets"][set_name][cname] = agg
                final_imgs[set_name][cname] = imgs
                print(arm_name, set_name, cname, agg, flush=True)
        summary["arms"][arm_name] = arm_summary
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        rows_img = []
        for i in eval_idx[::3][:6]:
            cells = [P.label(cv2.resize(np.asarray(mm["gt"][i]), (256, 144)), f"GT {pids[i]}"),
                     P.label(cv2.resize(final_imgs["eval15"]["input"][i], (256, 144)), "input"),
                     P.label(cv2.resize(final_imgs["eval15"]["normal"][i], (256, 144)), arm_name),
                     P.label(cv2.resize(final_imgs["eval15"]["all_remove"][i], (256, 144)), "all_remove"),
                     P.label(cv2.resize(final_imgs["eval15"]["all_shuffle"][i], (256, 144)), "all_shuffle")]
            rows_img.append(np.concatenate(cells, axis=1))
        contact = np.concatenate(rows_img, axis=0)
        cv2.imwrite(os.path.join(OUT, "media", f"contact_{arm_name}.jpg"),
                    cv2.cvtColor(contact, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        frames_dir = os.path.join(OUT, "media", f"frames_{arm_name}")
        os.makedirs(frames_dir, exist_ok=True)
        for k, i in enumerate(disp_idx):
            gt = cv2.resize(np.asarray(mm["gt"][i]), (512, 288))
            res = cv2.resize(final_imgs["disp50"]["normal"][i], (512, 288))
            frame = np.concatenate([P.label(gt, "GT"), P.label(res, arm_name)], axis=1)
            cv2.imwrite(os.path.join(frames_dir, f"{k:03d}.png"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        os.path.join(OUT, "media", f"gt_vs_{arm_name}.mp4")],
                       check=True, capture_output=True)
        print(f"ARM DONE {arm_name}", flush=True)
        del model
        torch.cuda.empty_cache()
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({a: summary["arms"][a].get("sets", {}) for a in summary["arms"]}, indent=2), flush=True)
    print("V MAIN DONE", flush=True)


if __name__ == "__main__":
    main()
