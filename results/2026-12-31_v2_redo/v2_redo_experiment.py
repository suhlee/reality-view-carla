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
OUT = os.path.join(BASE, "v2_redo")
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
    alpha = np.clip(dm / 24.0, 0, 1) * 0.65  # geometry dependence reduced: feather24_a65 (was feather48_a30)
    return np.clip(np.round(base.astype(np.float32)
                            + alpha[..., None] * (raw - base.astype(np.float32))),
                   0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--arms", default="seg8_earlymid,seg8_all,seg8_all_latest")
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

    def prev_seg_np(idxs, flips, mode="normal"):
        """Previous 8-frame segment residuals: source entry is idx-8 in the
        same run (Tesla-style previous segment), warped to each target."""
        rows, srcs = [], []
        for j, i in enumerate(idxs):
            i = int(i)
            if mode == "remove":
                src = -1
                r = np.zeros((3, P.H, P.W), np.float32)
            else:
                base_src = hard_prev_src[i] if mode == "shuffle" else i
                src = base_src - 8
                if src < 0 or runs[src] != runs[base_src]:
                    src = prev_idx[base_src]
                r = (np.asarray(probe3_resid[src], np.float32)
                     if src >= 0 else np.zeros((3, P.H, P.W), np.float32))
            srcs.append(src)
            if flips[j]:
                r = r[:, :, ::-1]
            rows.append(np.ascontiguousarray(r))
        return torch.as_tensor(np.stack(rows), device="cuda"), srcs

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

        inject_sites = ("e2", "e3", "e4", "d3", "d2")
        rms_ratio = 0.15
        latest_on = False

        def apply_inject(self, module, x, tokens, site):
            if site not in self.inject_sites:
                return x
            y = module(x, tokens)
            delta = (y - x).float()
            d_rms = delta.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
            x_rms = x.float().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
            scale = (self.rms_ratio * x_rms / (d_rms + 1e-6)).clamp(max=4.0)
            return x + (delta * scale).to(x.dtype)

        def trunk(self, bt, tokens, z, r, t, prev_w, valid,
                  latest_tokens=None):
            m = self.base
            b = bt["weak"].shape[0]
            rmap = r.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            tmap = t.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            stem = torch.cat([m.coord.expand(b, -1, -1, -1),
                              bt["mask"].float(), bt["hole_small"].float(),
                              prev_w.float(), valid.float(), z.float(),
                              rmap, tmap], dim=1)
            e1 = m.e1(stem)
            e2 = self.apply_inject(m.inject2, m.e2(m.pool(e1)), tokens, "e2")
            e3 = self.apply_inject(m.inject3, m.e3(m.pool(e2)), tokens, "e3")
            e4 = self.apply_inject(m.inject4, m.e4(m.pool(e3)), tokens, "e4")
            late = latest_tokens if (self.latest_on and latest_tokens is not None) else tokens
            d3 = self.apply_inject(m.injectd3, m.d3(torch.cat([m.up3(e4), e3], 1)), late, "d3")
            d2 = self.apply_inject(m.injectd2, m.d2(torch.cat([m.up2(d3), e2], 1)), late, "d2")
            d1 = m.d1(torch.cat([m.up1(d2), e1], 1))
            return d1, e4

        def u_only(self, bt, tokens, prev_w, valid, z, r, t,
                   latest_tokens=None):
            d1, _ = self.trunk(bt, tokens, z, r, t, prev_w, valid,
                               latest_tokens)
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
                    use_4dgs=True, latest_tokens=None):
            d1, e4 = self.trunk(bt, tokens, z, r, t, prev_w, valid,
                                latest_tokens)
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

    def make_model():
        torch.manual_seed(0)
        bm = P.build_model(torch, False)
        old = bm.e1[0]
        new = nn.Conv2d(13, old.out_channels, 3, padding=1).cuda()
        with torch.no_grad():
            new.weight.zero_(); new.bias.copy_(old.bias)
        bm.e1[0] = new
        model = V2Main(bm).cuda()
        if os.path.exists(args.init):
            ck = torch.load(args.init, map_location="cuda", weights_only=False)
            state = ck["state"]; own = model.state_dict(); loaded = 0
            with torch.no_grad():
                for k, v in state.items():
                    if k.startswith("base.") and k in own and own[k].shape == v.shape:
                        own[k].copy_(v); loaded += 1
                w_old = state.get("base.e1.0.weight")
                if w_old is not None and w_old.shape[1] == 7:
                    model.base.e1[0].weight[:, :7].copy_(w_old); loaded += 1
                gh = state.get("base.gen_head.weight")
                if gh is not None:
                    model.u_head.weight.copy_(gh)
                    model.u_head.bias.copy_(state["base.gen_head.bias"]); loaded += 1
            print(f"init from {args.init}: {loaded} tensors", flush=True)
        return model

    ARMS = {
        "seg8_earlymid": {"sites": ("e2", "e3", "e4"), "latest": False},
        "seg8_all": {"sites": ("e2", "e3", "e4", "d3", "d2"), "latest": False},
        "seg8_all_latest": {"sites": ("e2", "e3", "e4", "d3", "d2"), "latest": True},
    }
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    # valid segment starts: 8 consecutive train entries, prev segment idx-8 same run
    valid_starts = []
    for st in train_idx:
        idxs = list(range(st, st + 8))
        if idxs[-1] >= n_train: continue
        if len({runs[i] for i in idxs}) != 1: continue
        if st - 8 < 0 or runs[st - 8] != runs[st]: continue
        valid_starts.append(st)
    print("valid segment starts", len(valid_starts), flush=True)
    probs_all = np.asarray(mm["meta_num"][train_idx, 1], np.float64)
    start_probs = np.array([probs_all[st] for st in valid_starts], np.float64)
    start_probs = start_probs / start_probs.sum()

    def pos_weight(y):
        g = y.mean(dim=1, keepdim=True)
        gx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1))
        edge = (gx.abs() + gy.abs()).clamp(0, 1)
        return 1.0 + 18.0 * edge[:, 0]

    def latest_idxs(idxs):
        out = []
        for i in idxs:
            j = int(i) + 1
            out.append(j if j < len(pids) and runs[j] == runs[int(i)] else int(i))
        return out

    summary = {"experiment": "V2 redo reinforced: seg8 previous segment + latest-layer injection + geometry-dependence reduction + RMS-limited adapter injection + position loss",
               "conditions": {"server": "sub2", "vram_free_start_mib": free, "vram_total_mib": total,
                              "steps_per_arm": args.steps, "segment": 8, "train_frames": n_train,
                              "init": args.init, "composite": "feather24_a65 (was feather48_a30; geometry dependence reduced)",
                              "rms_ratio": 0.15, "position_loss": "1+18*edge(Sobel of GT residual)",
                              "branch_dropout": 0.25, "prev_dropout": 0.10,
                              "contrastive": "alternate prev-shuffle / branch-all-shuffle hard-negative margin0.05 weight3",
                              "latest": "decoder d3/d2 receive next-entry branch tokens (features arriving during generation); early e2/e3/e4 current",
                              "prev_segment": "source idx-8 same run, ego-motion warp to target, noise alpha U(0.1,0.6) shared per segment",
                              "supervision_render": "768x432 cache continuity, not native 1920",
                              "meanflow": "average-velocity identity loss JVP, no official conditional weights (as V2 main)"},
               "arms": {}}
    sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from geo_depth_o_boundary_color import apply_ego
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    for arm_name in arm_names:
        cfg = ARMS[arm_name]
        print(f"=== ARM {arm_name} {cfg} ===", flush=True)
        model = make_model()
        model.inject_sites = cfg["sites"]; model.rms_ratio = 0.15
        model.latest_on = cfg["latest"]
        print(arm_name, "params", sum(p.numel() for p in model.parameters()),
              "branches", model.branches, flush=True)
        rng_sample = np.random.default_rng(0); rng_aug = np.random.default_rng(100)
        schedule = []
        for _ in range(args.steps):
            st = valid_starts[rng_sample.choice(len(valid_starts), p=start_probs)]
            idx = np.array(list(range(st, st + 8)))
            flip = bool(rng_aug.random() < 0.5)
            flips = np.full(8, flip)
            drops = rng_aug.random((4, 8)) < 0.25
            alpha = float(rng_aug.uniform(0.1, 0.6))
            prev_drop = bool(rng_aug.random() < 0.10)
            schedule.append((idx, flips, drops, alpha, prev_drop))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
        hist, t0 = [], time.time()
        for step in range(1, args.steps + 1):
            if step % 10 == 1: P.guard()
            idx, flips, drops, alpha_v, prev_drop = schedule[step - 1]
            opt.zero_grad()
            bt = P.batch_tensors(torch, mm, dino_tok, idx, flips)
            drop = {name: torch.as_tensor(drops[bi], device="cuda")
                    for bi, name in enumerate(model.branches)}
            prev_raw, srcs = prev_seg_np(idx, flips, "normal")
            if prev_drop: prev_raw = torch.zeros_like(prev_raw)
            mot = [rel_motion(poses, int(i), srcs[k]) for k, i in enumerate(idx)]
            prev_w, valid = warp_prev(torch, prev_raw, mot, flips)
            alpha = torch.full((8,), alpha_v, device="cuda")
            eps = torch.randn_like(prev_w) * 0.5
            av = alpha.view(-1, 1, 1, 1)
            z = (1 - av) * prev_w + av * eps
            y = bt["y"].float(); v = eps - y
            r = torch.where(torch.rand_like(alpha) < 0.7, torch.zeros_like(alpha),
                            torch.rand_like(alpha) * alpha)
            tokens = model.tokens_with_controls(bt, drop=drop)
            latest_tokens = None
            if cfg["latest"]:
                bt_l = P.batch_tensors(torch, mm, dino_tok, latest_idxs(idx), flips)
                latest_tokens = model.tokens_with_controls(bt_l, drop=drop)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt, tokens, prev_w, valid, z, r, alpha,
                            latest_tokens=latest_tokens)
            def f_u(z_, r_, t_):
                return model.u_only(bt, tokens, prev_w, valid, z_, r_, t_, latest_tokens)
            with torch.no_grad():
                _, dudt = torch.func.jvp(f_u, (z, r, alpha),
                                         (v, torch.zeros_like(r), torch.ones_like(alpha)))
                u_tgt = v - (alpha - r).view(-1, 1, 1, 1) * dudt.float()
            wgt = bt["w"].float() * pos_weight(y)
            mf = (wgt * (out["u"].float() - u_tgt).pow(2).mean(1)).mean()
            aux = (wgt * (out["residual"] - y).abs().mean(1)).mean()
            gs_loss = (wgt * (out["gs_render"] - y).abs().mean(1)).mean()
            plan = (((out["planner"] - bt["plan"]) ** 2).mean(1) * bt["plan_valid"]).mean()
            # temporal segment consistency: adjacent residual diff vs GT diff
            temp = ((out["residual"][1:] - out["residual"][:-1]) - (y[1:] - y[:-1])).abs().mean()
            loss = mf + 3.0 * aux + 0.3 * gs_loss + 0.1 * plan + 1.0 * temp
            # hard-negative contrast: alternate prev shuffle / branch shuffle
            if step % 2 == 0:
                prev_sh_raw, srcs_sh = prev_seg_np(idx, flips, "shuffle")
                mot_sh = [rel_motion(poses, int(i), srcs_sh[k]) for k, i in enumerate(idx)]
                prev_sh, valid_sh = warp_prev(torch, prev_sh_raw, mot_sh, flips)
                z_sh = (1 - av) * prev_sh + av * eps
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_sh = model(bt, tokens, prev_sh, valid_sh, z_sh,
                                   torch.zeros_like(alpha), alpha,
                                   latest_tokens=latest_tokens)
            else:
                bt_h = P.batch_tensors(torch, mm, dino_tok, idx, flips,
                                       src_idxs=[hard_prev_src[int(i)] for i in idx])
                toks_h = model.branch_tokens(bt_h)
                tokens_sh = model.tokens_with_controls(bt, override={n: toks_h[n] for n in model.branches})
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_sh = model(bt, tokens_sh, prev_w, valid, z,
                                   torch.zeros_like(alpha), alpha,
                                   latest_tokens=latest_tokens)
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
                       "mf": round(float(mf.detach()), 5), "aux": round(float(aux.detach()), 5),
                       "gs": round(float(gs_loss.detach()), 5), "temp": round(float(temp.detach()), 5),
                       "contrast": round(float(contrast.detach()), 5), "gap": round(float(gap.detach()), 5),
                       "sec": round(time.time() - t0, 1), "vram_free": P.vram_free_mib()[0]}
                hist.append(row); print(arm_name, row, flush=True)
            del bt, out, out_sh, loss, tokens
        train_sec = time.time() - t0
        torch.save({"state": model.state_dict(), "hist": hist, "arm": arm_name, "cfg": str(cfg)},
                   os.path.join(OUT, f"{arm_name}.pt"))
        print(f"{arm_name} train done {train_sec:.1f}s", flush=True)
        if args.skip_eval:
            summary["arms"][arm_name] = {"hist": hist, "train_sec": round(train_sec, 1)}
            continue
        model.eval()

        def predict_set(idxs, prev_mode="normal", alpha=0.3, warp=True,
                        use_4dgs=True, drop_branches=(), shuffle_branches=(),
                        sequential=False, latest_override=None):
            preds, prev_chunk = {}, None
            hard = {i: min((j for j in idxs if j != i),
                           key=lambda j: abs(hole_ratio[j] - hole_ratio[i])) for i in idxs}
            old_latest = model.latest_on
            if latest_override is not None: model.latest_on = latest_override
            chunk = 8 if sequential else 2
            with torch.no_grad():
                for s in range(0, len(idxs), chunk):
                    batch = idxs[s:s + chunk]
                    flips = np.zeros(len(batch), bool)
                    bt = P.batch_tensors(torch, mm, dino_tok, batch, flips)
                    if prev_mode == "remove":
                        prev_raw = torch.zeros((len(batch), 3, P.H, P.W), device="cuda")
                        srcs = [-1] * len(batch)
                    elif sequential and prev_mode == "normal" and prev_chunk is not None:
                        # previous generated segment (own output), pad last if short chunk
                        prev_raw = prev_chunk[:len(batch)]
                        srcs = [int(batch[k]) - 8 for k in range(len(batch))]
                    else:
                        prev_raw, srcs = prev_seg_np(batch, flips, prev_mode)
                    mot = [rel_motion(poses, int(i), srcs[k]) for k, i in enumerate(batch)]
                    if warp:
                        prev_w, valid = warp_prev(torch, prev_raw, mot, flips)
                    else:
                        prev_w = prev_raw.float()
                        valid = torch.ones((len(batch), 1, P.H, P.W), device="cuda")
                    override = None
                    if shuffle_branches:
                        bt_h = P.batch_tensors(torch, mm, dino_tok, batch, flips,
                                               src_idxs=[hard[int(i)] for i in batch])
                        toks_h = model.branch_tokens(bt_h)
                        override = {n: toks_h[n] for n in shuffle_branches}
                    drop = None
                    if drop_branches:
                        drop = {n: torch.ones(len(batch), dtype=torch.bool, device="cuda")
                                for n in drop_branches}
                    tokens = model.tokens_with_controls(bt, drop=drop, override=override)
                    latest_tokens = None
                    if model.latest_on:
                        bt_l = P.batch_tensors(torch, mm, dino_tok, latest_idxs(batch), flips)
                        latest_tokens = model.tokens_with_controls(bt_l, drop=drop)
                    torch.manual_seed(1234 + int(batch[0]))
                    eps = torch.randn_like(prev_w) * 0.5
                    a = torch.full((len(batch),), alpha, device="cuda")
                    z = (1 - a.view(-1, 1, 1, 1)) * prev_w + a.view(-1, 1, 1, 1) * eps
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(bt, tokens, prev_w, valid, z, torch.zeros_like(a), a,
                                    use_4dgs=use_4dgs, latest_tokens=latest_tokens)
                    resid = out["residual"].float().cpu().numpy()
                    for i, r_ in zip(batch, resid):
                        preds[int(i)] = final_comp(mm, int(i), r_)
                    if sequential:
                        prev_chunk = out["residual"].float().detach()
            model.latest_on = old_latest
            return preds

        controls = [("normal", {}), ("remove_prev", {"prev_mode": "remove"}),
                    ("shuffle_prev", {"prev_mode": "shuffle"}),
                    ("no_warp", {"warp": False}), ("no_4dgs", {"use_4dgs": False}),
                    ("latest_off", {"latest_override": False}),
                    ("latest_on", {"latest_override": True}),
                    ("all_remove", {"drop_branches": model.branches}),
                    ("all_shuffle", {"shuffle_branches": model.branches})]
        for branch in model.branches:
            controls.append((f"remove_{branch}", {"drop_branches": [branch]}))
            controls.append((f"shuffle_{branch}", {"shuffle_branches": [branch]}))
        arm_summary = {"cfg": str(cfg), "hist": hist, "train_sec": round(train_sec, 1), "sets": {}}
        final_imgs = {}
        for set_name, idxs, seq in (("eval15", eval_idx, False), ("disp50", disp_idx, True)):
            arm_summary["sets"][set_name] = {}; final_imgs[set_name] = {}
            # input baseline
            inp = {i: np.asarray(mm["base"][i]).copy() for i in idxs}
            for cname, kw in [("input", None)] + controls:
                preds = inp if kw is None else predict_set(idxs, sequential=seq, **kw)
                rows, imgs = [], {}
                for i in idxs:
                    final = apply_ego(preds[i]); imgs[i] = final
                    rows.append(P.metrics(final, np.asarray(mm["gt"][i]), np.asarray(mm["hole"][i])))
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
        # media: contact + GT|normal video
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
    print("V2 REDO DONE", flush=True)


if __name__ == "__main__":
    main()
