#!/usr/bin/env python3
"""V2 main experiment on sub2 (Lee instruction 2026-12-31 19:35 KST).

V parallel encoders + Spatial Adapter, with the four items missed in probe:
1. ego-motion warp of the previous generated frame (affine, from meta ego pose)
2. true MeanFlow objective: average-velocity u(z,r,t,cond) trained with the
   MeanFlow identity u = v - (t-r) du/dt, dudt via torch.func.jvp (no_grad).
   No official conditional MeanFlow weights exist locally / official model is
   ImageNet class-conditional JAX with no surround-condition slot, so the
   objective is trained from the V2 probe checkpoint (measured limitation).
3. true 4DGS head: per-cell Gaussians (xyz, scale, quat, opacity, color,
   velocity, time centre/width) rendered with gsplat rasterization to the
   GT viewpoint (rear 8m, above 5m, pitch -25deg from meta), fused with the
   MeanFlow one-step prediction.
4. input-use evidence: prev remove/shuffle (shuffle fixed to other-scene prev
   in eval too), branch all/individual remove/shuffle, no-warp and no-4DGS
   ablations. Evidence only if fusion > remove AND fusion > shuffle.

Previous frame start point (Tesla-style): z_a = (1-a)*warp(prev) + a*eps,
one-step prediction y_hat = z_a - a*u(z_a, 0, a, cond).
Supervision/render 768x432 cache continuity (not native 1920).
VRAM 30% start rule, free<6GiB guard, other users untouched.
"""
import argparse, importlib.util, json, math, os, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw

BASE = "/mnt/hdd/suhlee/v-orv-probe-20261231"
OUT = os.path.join(BASE, "v2_main")
os.makedirs(os.path.join(OUT, "media"), exist_ok=True)
spec = importlib.util.spec_from_file_location(
    "probe3", os.path.join(BASE, "v_orv_probe3_parallel.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def prev_map(pids):
    parsed = [P.parse_pid(p) for p in pids]
    out = []
    for i, (run, fr) in enumerate(parsed):
        cands = [j for j, (r, f) in enumerate(parsed)
                 if r == run and f < fr]
        out.append(max(cands, key=lambda j: parsed[j][1]) if cands else -1)
    return out


def ego_poses(pids):
    poses = []
    for pid in pids:
        run, idx = P.parse_pid(pid)
        p = os.path.join(P.DATA, run, f"frame_{idx:06d}", "meta.json")
        if os.path.exists(p):
            with open(p) as f:
                m = json.load(f)
            loc, rot = m["ego_location"], m["ego_rotation"]
            poses.append((loc["x"], loc["y"], rot["yaw"]))
        else:
            poses.append((0.0, 0.0, 0.0))
    return poses


def rel_motion(poses, i, j):
    """Motion of ego from frame j (prev) to i (curr), in curr ego frame.
    Returns dx forward m, dy right m, dyaw deg."""
    if j < 0:
        return 0.0, 0.0, 0.0
    x0, y0, yaw0 = poses[j]
    x1, y1, yaw1 = poses[i]
    yaw = math.radians(yaw1)
    c, s = math.cos(yaw), math.sin(yaw)
    dxw, dyw = x1 - x0, y1 - y0
    dx = c * dxw + s * dyw
    dy = -s * dxw + c * dyw
    dyaw = (yaw1 - yaw0 + 180.0) % 360.0 - 180.0
    return float(dx), float(dy), float(dyaw)


def warp_prev(torch, prev, motions, flips):
    """Affine ego-motion warp of prev residual (B,3,H,W) -> curr view.
    Content expands by 1+dx/10 about ego centre (0.5W, 0.62H), shifts
    -dy*23px laterally and rotates by -dyaw. Returns warped, valid mask."""
    F = torch.nn.functional
    b, _, h, w = prev.shape
    cx, cy = 0.5 * w, 0.62 * h
    thetas = []
    for k in range(b):
        dx, dy, dyaw = motions[k]
        if flips[k]:
            dy, dyaw = -dy, -dyaw
        scale = 1.0 + float(np.clip(dx, -3, 3)) / 10.0
        tx = -float(np.clip(dy, -2, 2)) * 23.0
        ang = -math.radians(float(np.clip(dyaw, -15, 15)))
        ca, sa = math.cos(ang), math.sin(ang)
        # content transform: p_out = R*scale*(p_in-c)+c+t
        # grid_sample needs inverse: p_in = R^T*(p_out-c-t)/scale + c
        a00, a01 = ca / scale, sa / scale
        a10, a11 = -sa / scale, ca / scale
        # normalised coords: x_n = 2x/(w-1)-1
        sx, sy = 2.0 / (w - 1), 2.0 / (h - 1)
        # p_in_px = A (p_out_px - c - t) + c ; convert to normalised affine
        # x_in_n = a00*(x_out_n/sx +1 ... ) -- do it with matrices in px then map
        A = np.array([[a00, a01], [a10, a11]], np.float64)
        cvec = np.array([cx, cy])
        tvec = np.array([tx, 0.0])
        bvec = cvec - A @ (cvec + tvec)
        # px -> norm: p_n = S p_px - 1, S=diag(sx,sy); p_px=(p_n+1)/S
        S = np.diag([sx, sy])
        Sinv = np.diag([1.0 / sx, 1.0 / sy])
        An = S @ A @ Sinv
        bn = S @ (A @ Sinv @ np.ones(2) + bvec) - np.ones(2)
        theta = np.concatenate([An, bn[:, None]], axis=1)
        thetas.append(theta)
    theta = torch.as_tensor(np.stack(thetas), dtype=torch.float32,
                            device=prev.device)
    grid = F.affine_grid(theta, size=prev.shape, align_corners=True)
    warped = F.grid_sample(prev.float(), grid, mode="bilinear",
                           padding_mode="zeros", align_corners=True)
    ones = torch.ones((b, 1, h, w), device=prev.device)
    valid = F.grid_sample(ones, grid, mode="bilinear",
                          padding_mode="zeros", align_corners=True)
    return warped, valid


def final_comp(mm, i, resid):
    base = np.asarray(mm["base"][i])
    hole = np.asarray(mm["hole"][i])
    r768 = cv2.resize(np.moveaxis(resid, 0, -1), (768, 432),
                      interpolation=cv2.INTER_LINEAR)
    raw = np.clip(base.astype(np.float32) + r768 * 127.5, 0, 255)
    mask = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(dm / 48.0, 0, 1) * 0.30
    return np.clip(np.round(base.astype(np.float32)
                            + alpha[..., None] * (raw - base.astype(np.float32))),
                   0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--init", default=os.path.join(BASE, "v2_prev_frame", "v2.pt"))
    args = ap.parse_args()
    free, total = P.wait_vram_start(max_wait=3600)
    print(f"V2 MAIN start VRAM free={free}/{total} frac={free/total:.3f}",
          flush=True)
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
    print("torch", torch.__version__, torch.cuda.get_device_name(0),
          flush=True)
    dino_tok, _ = P.dino_tokens(torch, mm, len(pids))
    prev_idx = prev_map(pids)
    poses = ego_poses(pids)
    motions = [rel_motion(poses, i, prev_idx[i]) for i in range(len(pids))]
    print("prev available train/eval/disp",
          sum(prev_idx[i] >= 0 for i in train_idx),
          sum(prev_idx[i] >= 0 for i in eval_idx),
          sum(prev_idx[i] >= 0 for i in disp_idx),
          "motion sample", motions[train_idx[10]], flush=True)
    runs = [P.parse_pid(p)[0] for p in pids]
    hole_ratio = np.asarray(mm["meta_num"][:, 2], np.float64)
    hard_idx = {}
    for i in train_idx:
        cands = [j for j in train_idx if runs[j] == runs[i]
                 and abs(int(mm["meta_num"][j][3])
                         - int(mm["meta_num"][i][3])) > 60]
        hard_idx[i] = min(cands, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))
    # hard-negative prev source for every index (eval/disp: other scene)
    hard_prev_src = {}
    for i in range(len(pids)):
        pool = train_idx if i in hard_idx else [j for j in range(len(pids))
                                                if j != i and prev_idx[j] >= 0]
        if i in hard_idx:
            hard_prev_src[i] = hard_idx[i]
        else:
            hard_prev_src[i] = min(
                pool, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))

    resid_path = os.path.join(BASE, "v2_prev_frame", "probe3_resid.npy")
    probe3_resid = np.load(resid_path, mmap_mode="r")
    print("probe3 resid reuse", probe3_resid.shape, flush=True)

    def prev_raw_np(idxs, flips, mode="normal"):
        rows = []
        for j, i in enumerate(idxs):
            if mode == "remove":
                r = np.zeros((3, P.H, P.W), np.float32)
            else:
                src = hard_prev_src[int(i)] if mode == "shuffle" else int(i)
                pi = prev_idx[src]
                r = (np.asarray(probe3_resid[pi], np.float32)
                     if pi >= 0 else np.zeros((3, P.H, P.W), np.float32))
            if flips[j]:
                r = r[:, :, ::-1]
            rows.append(np.ascontiguousarray(r))
        return torch.as_tensor(np.stack(rows), device="cuda")

    # ---- model: ParallelV trunk + MeanFlow u head + 4DGS head ----
    torch.manual_seed(0)
    base_model = P.build_model(torch, False)
    nn, F = torch.nn, torch.nn.functional
    old_conv = base_model.e1[0]
    # stem: coord2 mask hole prev3 valid1 z3 r1 t1 = 13
    new_conv = nn.Conv2d(13, old_conv.out_channels, 3, padding=1).cuda()
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.bias.copy_(old_conv.bias)
    base_model.e1[0] = new_conv

    class V2Main(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.branches = base.branches
            self.u_head = nn.Conv2d(24, 3, 1).cuda()
            nn.init.zeros_(self.u_head.weight)
            nn.init.zeros_(self.u_head.bias)
            # 4DGS head on pooled d1 (54x96 grid): dz,scale3,quat4,opacity,
            # color3,vel2,t_mu,t_sigma = 16
            self.gs_head = nn.Conv2d(24, 16, 1).cuda()
            nn.init.zeros_(self.gs_head.weight)
            nn.init.zeros_(self.gs_head.bias)
            self.gs_gate = nn.Parameter(torch.tensor(0.3))
            gx = torch.linspace(18.0, -12.0, 36)   # forward m, far at top
            gy = torch.linspace(15.0, -15.0, 64)   # left m (right-handed)
            yy, xx = torch.meshgrid(gx, gy, indexing="ij")
            self.register_buffer("gs_xy", torch.stack([xx, yy], -1)
                                 .reshape(-1, 2))  # (x_fwd, y_left)
            # GT camera: rear 8m above 5m pitch -25deg, fx=fy=230 @384x216
            pitch = math.radians(25.0)
            fwd = torch.tensor([math.cos(pitch), 0.0, -math.sin(pitch)])
            right = torch.tensor([0.0, -1.0, 0.0])
            down = torch.cross(fwd, right)
            R = torch.stack([right, down, fwd])  # world->cam rotation rows
            cam_pos = torch.tensor([-8.0, 0.0, 5.0])
            view = torch.eye(4)
            view[:3, :3] = R
            view[:3, 3] = -R @ cam_pos
            self.register_buffer("viewmat", view)
            K = torch.tensor([[115.0, 0, 96.0], [0, 115.0, 54.0],
                              [0, 0, 1.0]])
            self.register_buffer("K", K)

        def branch_tokens(self, bt):
            return self.base.branch_tokens(bt)

        def tokens_with_controls(self, bt, drop=None, override=None):
            toks = self.base.branch_tokens(bt)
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

        def trunk(self, bt, tokens, z, r, t, prev_w, valid):
            m = self.base
            b = bt["weak"].shape[0]
            rmap = r.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            tmap = t.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            stem = torch.cat([m.coord.expand(b, -1, -1, -1),
                              bt["mask"].float(), bt["hole_small"].float(),
                              prev_w.float(), valid.float(), z.float(),
                              rmap, tmap], dim=1)
            e1 = m.e1(stem)
            e2 = m.inject2(m.e2(m.pool(e1)), tokens)
            e3 = m.inject3(m.e3(m.pool(e2)), tokens)
            e4 = m.inject4(m.e4(m.pool(e3)), tokens)
            d3 = m.injectd3(m.d3(torch.cat([m.up3(e4), e3], 1)), tokens)
            d2 = m.injectd2(m.d2(torch.cat([m.up2(d3), e2], 1)), tokens)
            d1 = m.d1(torch.cat([m.up1(d2), e1], 1))
            return d1, e4

        def u_only(self, bt, tokens, prev_w, valid, z, r, t):
            d1, _ = self.trunk(bt, tokens, z, r, t, prev_w, valid)
            return self.u_head(d1)

        def render_4dgs(self, d1):
            import torch
            from gsplat import rasterization
            b = d1.shape[0]
            with torch.autocast("cuda", enabled=False):
                feat = F.adaptive_avg_pool2d(d1.float(), (36, 64))
                g = self.gs_head(feat.float())  # B,16,54,96
            g = g.float()
            g = g.permute(0, 2, 3, 1).reshape(b, -1, 16)
            dz = torch.tanh(g[..., 0]) * 2.0
            scales = torch.exp(g[..., 1:4].clamp(-3, 0.4)) * 0.35
            quats = F.normalize(g[..., 4:8] + torch.tensor(
                [1.0, 0, 0, 0], device=g.device), dim=-1)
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
                renders.append(r_[0])
                alphas.append(a_[0])
            render = torch.stack(renders).permute(0, 3, 1, 2)
            render = F.interpolate(render, size=(P.H, P.W),
                                   mode="bilinear", align_corners=False)
            return render, torch.stack(alphas)

        def forward(self, bt, tokens, prev_w, valid, z, r, t,
                    use_4dgs=True):
            d1, e4 = self.trunk(bt, tokens, z, r, t, prev_w, valid)
            u = self.u_head(d1)
            y_hat = z.float() - t.float().view(-1, 1, 1, 1) * u.float()
            gs_render, gs_alpha = (self.render_4dgs(d1) if use_4dgs
                                   else (torch.zeros_like(y_hat), None))
            gate = torch.sigmoid(self.gs_gate)
            residual = (1 - gate) * y_hat + gate * gs_render \
                if use_4dgs else y_hat
            planner = self.base.planner(e4.mean(dim=(2, 3)))
            return {"u": u, "y_hat": y_hat, "residual": residual,
                    "gs_render": gs_render, "planner": planner}

    model = V2Main(base_model).cuda()
    # init from V2 probe checkpoint (base.* keys)
    if os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cuda", weights_only=False)
        state = ck["state"]
        own = model.state_dict()
        loaded = 0
        with torch.no_grad():
            for k, v in state.items():
                if k.startswith("base."):
                    nk = k
                    if nk in own and own[nk].shape == v.shape:
                        own[nk].copy_(v)
                        loaded += 1
            # e1 stem: v2 channels coord2 mask hole prev3 -> ours 0..6
            w_old = state.get("base.e1.0.weight")
            if w_old is not None and w_old.shape[1] == 7:
                model.base.e1[0].weight[:, :7].copy_(w_old)
                loaded += 1
            gh = state.get("base.gen_head.weight")
            if gh is not None:
                model.u_head.weight.copy_(gh)
                model.u_head.bias.copy_(state["base.gen_head.bias"])
                loaded += 1
        print(f"init from {args.init}: {loaded} tensors", flush=True)
    print("v2main params", sum(p.numel() for p in model.parameters()),
          "branches", model.branches, flush=True)

    rng_sample = np.random.default_rng(0)
    rng_aug = np.random.default_rng(100)
    probs = np.asarray(mm["meta_num"][train_idx, 1], np.float64)
    probs = probs / probs.sum()
    schedule = []
    for _ in range(args.steps):
        pos = rng_sample.choice(n_train, size=8, p=probs)
        idx = np.array([train_idx[p] for p in pos])
        flips = rng_aug.random(8) < 0.5
        drops = rng_aug.random((4, 8)) < 0.15
        alphas = rng_aug.uniform(0.1, 0.6, size=8)
        prev_drop = rng_aug.random(8) < 0.10
        schedule.append((idx, flips, drops, alphas, prev_drop))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    hist, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        if step % 10 == 1:
            P.guard()
        idx, flips, drops, alphas, prev_drop = schedule[step - 1]
        opt.zero_grad()
        agg = {"loss": 0.0, "mf": 0.0, "aux": 0.0, "gs": 0.0,
               "contrast": 0.0, "gap": 0.0, "planner": 0.0}
        for a, b in ((0, 8),):
            bt = P.batch_tensors(torch, mm, dino_tok, idx[a:b], flips[a:b])
            drop = {name: torch.as_tensor(drops[bi][a:b], device="cuda")
                    for bi, name in enumerate(model.branches)}
            prev_raw = prev_raw_np(idx[a:b], flips[a:b], "normal")
            prev_raw = prev_raw * torch.as_tensor(
                (~prev_drop[a:b]).astype(np.float32),
                device="cuda").view(-1, 1, 1, 1)
            mot = [motions[int(i)] for i in idx[a:b]]
            prev_w, valid = warp_prev(torch, prev_raw, mot, flips[a:b])
            alpha = torch.as_tensor(alphas[a:b].astype(np.float32),
                                    device="cuda")
            eps = torch.randn_like(prev_w) * 0.5
            z = (1 - alpha.view(-1, 1, 1, 1)) * prev_w \
                + alpha.view(-1, 1, 1, 1) * eps
            y = bt["y"].float()
            v = eps - y
            r = torch.where(torch.rand_like(alpha) < 0.7,
                            torch.zeros_like(alpha),
                            torch.rand_like(alpha) * alpha)
            tokens = model.tokens_with_controls(bt, drop=drop)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt, tokens, prev_w, valid, z, r, alpha)
            # MeanFlow identity target via JVP (no_grad dudt)
            def f_u(z_, r_, t_):
                return model.u_only(bt, tokens, prev_w, valid, z_, r_, t_)
            with torch.no_grad():
                _, dudt = torch.func.jvp(
                    f_u, (z, r, alpha),
                    (v, torch.zeros_like(r), torch.ones_like(alpha)))
                u_tgt = v - (alpha - r).view(-1, 1, 1, 1) * dudt.float()
            wgt = bt["w"].float()
            mf = (wgt * (out["u"].float() - u_tgt).pow(2).mean(1)).mean()
            aux = (wgt * (out["residual"] - y).abs().mean(1)).mean()
            gs_loss = (wgt * (out["gs_render"] - y).abs().mean(1)).mean()
            plan = (((out["planner"] - bt["plan"]) ** 2).mean(1)
                    * bt["plan_valid"]).mean()
            loss = mf + 2.0 * aux + 0.3 * gs_loss + 0.1 * plan
            # hard-negative prev shuffle contrast (every step, sub-batch)
            prev_sh_raw = prev_raw_np(idx[a:b], flips[a:b], "shuffle")
            prev_sh, valid_sh = warp_prev(torch, prev_sh_raw, mot,
                                          flips[a:b])
            z_sh = (1 - alpha.view(-1, 1, 1, 1)) * prev_sh \
                + alpha.view(-1, 1, 1, 1) * eps
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_sh = model(bt, tokens, prev_sh, valid_sh, z_sh,
                               torch.zeros_like(alpha), alpha)
            l1 = (wgt * (out["residual"] - y).abs().mean(1)).mean()
            l1_sh = (wgt * (out_sh["residual"] - y).abs().mean(1)).mean()
            gap = l1_sh - l1
            contrast = torch.relu(0.02 - gap) * 2.0
            loss = loss + contrast
            loss.backward()
            for k, val in (("loss", loss), ("mf", mf), ("aux", aux),
                           ("gs", gs_loss), ("contrast", contrast),
                           ("gap", gap), ("planner", plan)):
                agg[k] += float(val.detach())
            del bt, out, out_sh, loss, tokens
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            row = {"step": step,
                   **{k: round(vv, 5) for k, vv in agg.items()},
                   "sec": round(time.time() - t0, 1),
                   "vram_free": P.vram_free_mib()[0]}
            hist.append(row)
            print("v2main", row, flush=True)
        if step % 1000 == 0:
            torch.save({"state": model.state_dict(), "hist": hist,
                        "step": step},
                       os.path.join(OUT, f"v2main_step{step}.pt"))
    train_sec = time.time() - t0
    torch.save({"state": model.state_dict(), "hist": hist},
               os.path.join(OUT, "v2main.pt"))
    print(f"train done {train_sec:.1f}s", flush=True)
    if args.skip_eval:
        print("V2 MAIN SMOKE DONE", flush=True)
        return
    model.eval()

    def predict_set(idxs, prev_mode="normal", alpha=0.3, warp=True,
                    use_4dgs=True, drop_branches=(), shuffle_branches=(),
                    sequential=False):
        preds, prev_seq = {}, None
        hard = {i: min((j for j in idxs if j != i),
                       key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))
                for i in idxs}
        with torch.no_grad():
            for s in range(0, len(idxs), 1 if sequential else 2):
                batch = idxs[s:s + (1 if sequential else 2)]
                flips = np.zeros(len(batch), bool)
                bt = P.batch_tensors(torch, mm, dino_tok, batch, flips)
                if sequential and prev_mode == "normal" and prev_seq is not None:
                    prev_raw = prev_seq
                elif prev_mode == "remove":
                    prev_raw = torch.zeros((len(batch), 3, P.H, P.W),
                                           device="cuda")
                else:
                    prev_raw = prev_raw_np(batch, flips, prev_mode)
                mot = [motions[int(i)] for i in batch]
                if warp:
                    prev_w, valid = warp_prev(torch, prev_raw, mot, flips)
                else:
                    prev_w = prev_raw.float()
                    valid = torch.ones((len(batch), 1, P.H, P.W),
                                       device="cuda")
                override = None
                if shuffle_branches:
                    bt_h = P.batch_tensors(
                        torch, mm, dino_tok, batch, flips,
                        src_idxs=[hard[int(i)] for i in batch])
                    toks_h = model.branch_tokens(bt_h)
                    override = {n: toks_h[n] for n in shuffle_branches}
                drop = None
                if drop_branches:
                    drop = {n: torch.ones(len(batch), dtype=torch.bool,
                                          device="cuda")
                            for n in drop_branches}
                tokens = model.tokens_with_controls(bt, drop=drop,
                                                    override=override)
                torch.manual_seed(1234 + int(batch[0]))
                eps = torch.randn_like(prev_w) * 0.5
                a = torch.full((len(batch),), alpha, device="cuda")
                z = (1 - a.view(-1, 1, 1, 1)) * prev_w \
                    + a.view(-1, 1, 1, 1) * eps
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(bt, tokens, prev_w, valid, z,
                                torch.zeros_like(a), a, use_4dgs=use_4dgs)
                resid = out["residual"].float().cpu().numpy()
                for i, r_ in zip(batch, resid):
                    preds[int(i)] = final_comp(mm, int(i), r_)
                if sequential:
                    prev_seq = out["residual"].float().detach()
        return preds

    sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from geo_depth_o_boundary_color import apply_ego
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    arms_def = [
        ("input", None),
        ("v2main", {}),
        ("v2main_remove_prev", {"prev_mode": "remove"}),
        ("v2main_shuffle_prev", {"prev_mode": "shuffle"}),
        ("v2main_no_warp", {"warp": False}),
        ("v2main_no_4dgs", {"use_4dgs": False}),
        ("v2main_alpha01", {"alpha": 0.1}),
        ("v2main_alpha05", {"alpha": 0.5}),
        ("v2main_all_remove", {"drop_branches": model.branches}),
        ("v2main_all_shuffle", {"shuffle_branches": model.branches}),
    ]
    for branch in model.branches:
        arms_def.append((f"v2main_remove_{branch}",
                         {"drop_branches": [branch]}))
        arms_def.append((f"v2main_shuffle_{branch}",
                         {"shuffle_branches": [branch]}))
    pred_sets, summary = {}, {
        "experiment": "V2 main: ego-motion warp + MeanFlow objective + "
                      "gsplat 4DGS head + input-use controls",
        "conditions": {
            "server": "sub2", "vram_free_start_mib": free,
            "vram_total_mib": total, "steps": args.steps, "batch": 8,
            "train_frames": n_train, "init": args.init,
            "meanflow": "average-velocity identity loss, JVP dudt no_grad, "
                        "r=0 70% / r~U(0,t) 30%, t=alpha~U(0.1,0.6), "
                        "eps std 0.5; no official conditional weights "
                        "(local search none, official ImageNet JAX no "
                        "surround condition slot) - objective trained here",
            "warp": "affine ego-motion from meta poses, scale 1+dx/10, "
                    "lateral -dy*23px, rotation -dyaw, centre (0.5W,0.62H)",
            "gs4d": "gsplat rasterization, 36x64 BEV grid x[-12,18] "
                    "y_left[-15,15], vel/time-centre/width, GT cam rear8 "
                    "above5 pitch-25 fx115@192x108 upsampled, gate sigmoid(gs_gate)",
            "prev_train": "frozen probe3 residual prev frame, warped",
            "prev_disp50": "sequential own previous residual, warped",
            "branch_dropout": 0.15, "prev_dropout": 0.10,
            "contrastive": "prev shuffle hard-negative margin0.02 weight2",
            "supervision_render": "768x432 cache continuity",
            "composite": "feather48_a30 + Model3 ego",
            "train_sec": round(train_sec, 1)},
        "hist": hist, "arms": {}}
    final_imgs = {}
    for set_name, idxs, seq in (("eval15", eval_idx, False),
                                ("disp50", disp_idx, True)):
        pred_sets[set_name] = {}
        for arm, kw in arms_def:
            if kw is None:
                pred_sets[set_name][arm] = {
                    i: np.asarray(mm["base"][i]).copy() for i in idxs}
            else:
                pred_sets[set_name][arm] = predict_set(
                    idxs, sequential=seq, **kw)
        summary["arms"][set_name] = {}
        final_imgs[set_name] = {}
        for arm, preds in pred_sets[set_name].items():
            rows, imgs = [], {}
            for i in idxs:
                gt = np.asarray(mm["gt"][i])
                hole = np.asarray(mm["hole"][i])
                final = apply_ego(preds[i])
                imgs[i] = final
                rows.append(P.metrics(final, gt, hole))
            agg = P.aggregate(rows)
            if set_name == "disp50":
                gt_motion = np.mean([
                    np.abs(np.asarray(mm["gt"][idxs[k + 1]]).astype(float)
                           - np.asarray(mm["gt"][idxs[k]]).astype(float)).mean()
                    for k in range(len(idxs) - 1)])
                motion = np.mean([
                    np.abs(imgs[idxs[k + 1]].astype(float)
                           - imgs[idxs[k]].astype(float)).mean()
                    for k in range(len(idxs) - 1)])
                agg["background_motion_ratio"] = round(
                    float(motion / gt_motion), 4)
            summary["arms"][set_name][arm] = agg
            final_imgs[set_name][arm] = imgs
            print(set_name, arm, agg, flush=True)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    arms_show = ["input", "v2main", "v2main_remove_prev",
                 "v2main_shuffle_prev", "v2main_no_warp", "v2main_no_4dgs"]
    rows_img = []
    for i in eval_idx[::3][:6]:
        gt = np.asarray(mm["gt"][i])
        cells = [P.label(cv2.resize(gt, (256, 144)), f"GT {pids[i]}")]
        for arm in arms_show:
            cells.append(P.label(
                cv2.resize(final_imgs["eval15"][arm][i], (256, 144)), arm))
        rows_img.append(np.concatenate(cells, axis=1))
    contact = np.concatenate(rows_img, axis=0)
    cv2.imwrite(os.path.join(OUT, "media", "contact_v2main.jpg"),
                cv2.cvtColor(contact, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    for arm in ("v2main", "v2main_remove_prev"):
        frames_dir = os.path.join(OUT, "media", f"frames_{arm}")
        os.makedirs(frames_dir, exist_ok=True)
        for k, i in enumerate(disp_idx):
            gt = cv2.resize(np.asarray(mm["gt"][i]), (512, 288))
            res = cv2.resize(final_imgs["disp50"][arm][i], (512, 288))
            frame = np.concatenate([P.label(gt, "GT"),
                                    P.label(res, arm)], axis=1)
            cv2.imwrite(os.path.join(frames_dir, f"{k:03d}.png"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        import subprocess
        subprocess.run([
            "ffmpeg", "-y", "-framerate", "10", "-i",
            os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            os.path.join(OUT, "media", f"gt_vs_{arm}.mp4")],
            check=True, capture_output=True)
    print(json.dumps(summary["arms"], indent=2), flush=True)
    print("V2 MAIN DONE", flush=True)


if __name__ == "__main__":
    main()
