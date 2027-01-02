#!/usr/bin/env python3
"""V2 raw+geometry re-experiment on sub2 (queue front, 2027-01-01).

V2 structure: parallel encoders + Spatial Adapter -> shared scene ->
MeanFlow-objective (average-velocity identity, reduced; NO official
MeanFlow weights, do not claim them) generation head + true 4DGS
(gsplat only, INRIA banned) + Planner. Previous generated segment
(frame1 / seg8 / seg8+latest arms) ego-motion warped + noise mixed
ONLY as generator start/hint (stem z/prev channels), never through
the adapter; no temporal/diagnostic adapter branch.
Adapter branches: raw (fisheye RGB DINOv2+CNN) + geometry
(output-aligned depth-projection base RGB latent + observed/hole/
lod/dist masks) + pose separate branch (ego/camera pose yaw sin/cos,
global tokens). Adapter delivery: patch xy / camera ray / camera
pos+pose / yaw sin-cos / time / modality per token, geometry output
aligned, branch dropout 0.25, far-shuffle (>60 frames, no adjacent
shuffle), injection RMS ratio to hidden logged per site + 0.15 cap,
pre-training diagnostics (correct vs far-shuffle cosine, branch
gradient, attention entropy, 8-scene overfit probe).
Geometry diagnostic passing combo only: base RGB included + xy
embedding + LayerNorm + token centering + far-scene InfoNCE 0.5;
no geometry aux reconstruction loss.
Composite feather48_a30: observed region fixed, generation only
fills hole/boundary band (residual composite scope recorded).
Ego Model3 composited separately via apply_ego at eval.
Controls: prev remove/far-shuffle/nowarp, raw/geometry/pose/all
remove+far-shuffle, latest layer injection ON and OFF, no-4DGS.
Input-use evidence only if fusion > remove AND > far-shuffle.
Gate: eval15 SSIM >= 0.6902 (V/V2 best 0.6802 + 0.01; input 0.6788
+0.01=0.6888 also recorded), edge retention >=80%, disp50 no
decline, hole/boundary metrics, photo/video. Supervision/render
768x432 cache continuity (NOT native 1920, labelled).
VRAM measured via torch (NVML mismatch), 30% start rule,
free<6GiB guard waits only our work, other users untouched.
"""
import argparse, importlib.util, json, math, os, sys, time
import numpy as np
import cv2

BASE = "/mnt/hdd/suhlee/v-orv-probe-20261231"
OUT = os.path.expanduser("~/suhlee/v34-dense-20270102/out")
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
    has_prev = (prev.abs().flatten(1).amax(1) > 0).float().view(b, 1, 1, 1)
    return warped, valid * has_prev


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


def final_comp(mm, i, resid, alpha_max=0.30, raw_only=False):
    base = np.asarray(mm["base"][i])
    hole = np.asarray(mm["hole"][i])
    r768 = cv2.resize(np.moveaxis(resid, 0, -1), (768, 432),
                      interpolation=cv2.INTER_LINEAR)
    raw = np.clip(base.astype(np.float32) + r768 * 127.5, 0, 255)
    if raw_only:
        return np.clip(np.round(raw),0,255).astype(np.uint8)
    mask = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    alpha = mask.astype(np.float32)  # V3 hard hole+boundary, NO feather/harmonic, observed fixed
    return np.clip(np.round(base.astype(np.float32)
                            + alpha[..., None] * (raw - base.astype(np.float32))),
                   0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--arms", default="v3dense_cap015_on,v4dense_cap015_on,v3dense_cap005_on,v4dense_cap005_on,v3dense_cap030_on,v4dense_cap030_on,v3dense_cap015_off,v4dense_cap015_off")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--init", default=os.path.join(BASE, "probe3_parallel", "parallel.pt"))
    args = ap.parse_args()
    import torch as _t
    def _torch_vram():
        f, t = _t.cuda.mem_get_info()
        return f // 1048576, t // 1048576
    P.vram_free_mib = _torch_vram  # NVML mismatch: torch measurement
    free, total = P.wait_vram_start(max_wait=3600)
    print(f"V2 RAW+GEOMETRY start VRAM free={free}/{total} frac={free/total:.3f}", flush=True)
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
    prev_idx = prev_map(pids)
    poses = ego_poses(pids)
    print("prev available train/eval/disp",
          sum(prev_idx[i] >= 0 for i in train_idx),
          sum(prev_idx[i] >= 0 for i in eval_idx),
          sum(prev_idx[i] >= 0 for i in disp_idx), flush=True)
    hard_prev_src = {}
    for i in range(len(pids)):
        if i in train_idx:
            hard_prev_src[i] = None  # filled below from hard_idx
        else:
            pool = [j for j in range(len(pids)) if j != i and prev_idx[j] >= 0]
            hard_prev_src[i] = min(pool, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))
    probe3_resid = np.load(os.path.join(BASE, "v2_prev_frame", "probe3_resid.npy"), mmap_mode="r")
    SELF_PREV = {}  # Self-Forcing: own generated rollout residuals by frame idx
    print("probe3 resid reuse (prev generated distribution proxy)", probe3_resid.shape, flush=True)
    # far-shuffle hard negative: same run >60 frames away, similar hole ratio
    hard_idx = {}
    for i in train_idx:
        cands = [j for j in train_idx if runs[j] == runs[i]
                 and abs(int(mm["meta_num"][j][3]) - int(mm["meta_num"][i][3])) > 60]
        hard_idx[i] = min(cands, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))
        hard_prev_src[i] = hard_idx[i]

    def prev_raw_np(idxs, flips, mode="normal"):
        rows, srcs = [], []
        for j, i in enumerate(idxs):
            if mode == "remove":
                src = -1; r = np.zeros((3, P.H, P.W), np.float32)
            else:
                base_src = hard_prev_src[int(i)] if mode == "shuffle" else int(i)
                src = prev_idx[base_src]
                r = (np.asarray(probe3_resid[src], np.float32)
                     if src >= 0 else np.zeros((3, P.H, P.W), np.float32))
            srcs.append(src)
            if flips[j]:
                r = r[:, :, ::-1]
            rows.append(np.ascontiguousarray(r))
        return torch.as_tensor(np.stack(rows), device="cuda"), srcs

    def prev_seg_np(idxs, flips, mode="normal"):
        rows, srcs = [], []
        for j, i in enumerate(idxs):
            i = int(i)
            if mode == "remove":
                src = -1; r = np.zeros((3, P.H, P.W), np.float32)
            else:
                base_src = hard_prev_src[i] if mode == "shuffle" else i
                src = base_src - 8
                if src < 0 or runs[src] != runs[base_src]:
                    src = prev_idx[base_src]
                if src in SELF_PREV:
                    r = np.asarray(SELF_PREV[src], np.float32)
                else:
                    r = (np.asarray(probe3_resid[src], np.float32)
                         if src >= 0 else np.zeros((3, P.H, P.W), np.float32))
            srcs.append(src)
            if flips[j]:
                r = r[:, :, ::-1]
            rows.append(np.ascontiguousarray(r))
        return torch.as_tensor(np.stack(rows), device="cuda"), srcs

    def prev_for(cfg_prev, idxs, flips, mode="normal"):
        if cfg_prev == "none":  # V4: no previous screen at all
            return torch.zeros((len(idxs), 3, P.H, P.W), device="cuda"), [-1] * len(idxs)
        return prev_raw_np(idxs, flips, mode) if cfg_prev == "frame1" else prev_seg_np(idxs, flips, mode)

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
        bt["ego_yaw"] = torch.as_tensor(
            [math.radians(yaws[s] if not flips[j] else -yaws[s])
             for j, s in enumerate(srcs)], device="cuda")
        return bt

    class VMain(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.branches = ["rgb", "depth_geom", "pose", "semantic_diag"]  # raw,geometry,pose,semantic DIAGNOSTIC ONLY
            base.branches = self.branches
            # expand modality/null to 3 branches (pose separate branch)
            with torch.no_grad():
                mod = nn.Parameter(torch.zeros(4, 1, 128).cuda())
                mod.data[:2] = base.modality.data[:2]
                nn.init.normal_(mod.data[2:], std=0.02)
                base.modality = mod
                nul = nn.Parameter(torch.zeros(4, 1, 128).cuda())
                nul.data[:2] = base.null_tok.data[:2]
                nn.init.normal_(nul.data[2:], std=0.02)
                base.null_tok = nul
            # geometry diagnostic combo: LayerNorm + centering + xy
            base.geom_norm = nn.LayerNorm(128).cuda()
            base.geom_global = nn.Linear(128, 128).cuda()
            base.pose_mlp = nn.Sequential(
                nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 128)).cuda()
            xy_geom_all = torch.cat(
                [base.xy_cam.repeat(4, 1), base.xy_map], dim=0)
            base.register_buffer("xy_geom_all", xy_geom_all.cuda())
            self.latest_on = False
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
                nn.init.normal_(new.weight[:, 5:], std=0.05)  # base RGB not zero-init (V lesson)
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
            self.cov_log = {}
            # ---- V3/V4 dense residual re-experiment (2027-01-02) ----
            # raw/geometry/semantic-diag branch tokens -> learned spatial
            # resampler (output-grid xy queries, 27x48 = e4 grid) -> dense
            # map; pose -> global FiLM map broadcast. Separate FiLM head
            # per branch per site (e2/e3/e4/d3/d2), bias-free so remove=0.
            # Injection RMS normalised to exactly dense_cap x hidden RMS
            # per branch per site (forced channel, cap sweep axis).
            # Pos-mean centering (O2 lesson) calibrated in diagnostics.
            self.dense_cap = 0.15
            self.current_dense = None
            self.dense_rms_log = {}
            self.dense_query = nn.ParameterDict()
            self.dense_q = nn.ModuleDict(); self.dense_k = nn.ModuleDict()
            self.dense_v = nn.ModuleDict(); self.dense_out = nn.ModuleDict()
            self.dense_norm = nn.ModuleDict(); self.dense_norm2 = nn.ModuleDict()
            for _br in ("rgb", "depth_geom", "semantic_diag"):
                self.dense_query[_br] = nn.Parameter(torch.randn(27 * 48, 128).cuda() * 0.02)
                self.dense_q[_br] = nn.Linear(128, 128).cuda()
                self.dense_k[_br] = nn.Linear(128, 128).cuda()
                self.dense_v[_br] = nn.Linear(128, 128).cuda()
                self.dense_out[_br] = nn.Linear(128, 128).cuda()
                self.dense_norm[_br] = nn.LayerNorm(128).cuda()
                self.dense_norm2[_br] = nn.LayerNorm(128).cuda()
                self.register_buffer(f"dense_pos_mean_{_br}", torch.zeros(27 * 48, 128).cuda())
                self.register_buffer(f"dense_pos_ready_{_br}", torch.zeros(1).cuda())
            self.pose_dense_mlp = nn.Sequential(
                nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128)).cuda()
            _xy = []
            for _yy in range(27):
                for _xx in range(48):
                    _xy.append([_xx / 47 * 2 - 1, _yy / 26 * 2 - 1])
            self.register_buffer("xy_dense", torch.tensor(_xy, dtype=torch.float32).cuda())
            self.dense_film = nn.ModuleDict()
            for _br in self.branches:
                for _site, _ch in (("e2", 48), ("e3", 96), ("e4", 192), ("d3", 96), ("d2", 48)):
                    _conv = nn.Conv2d(128, _ch, 1, bias=False).cuda()
                    nn.init.normal_(_conv.weight, std=0.02)
                    self.dense_film[f"{_br}_{_site}"] = _conv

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
            geom_in = torch.cat([bt["weak"].float(), bt["base_small"].float()*2.0], dim=1)
            geom_f = m.geom_proj(m.geom_cnn(geom_in))
            gf = F.adaptive_avg_pool2d(geom_f, (12, 24))
            map_tok = gf.flatten(2).transpose(1, 2)  # content only
            dep_tok = dep_f.permute(0,1,3,4,2).reshape(b, 4*P.TOK_CAM, 128)  # content only
            geom_tok = torch.cat([dep_tok, map_tok], dim=1)
            # diagnostic combo order: content LayerNorm -> centering -> xy (0.1 scaled embeddings)
            geom_tok = m.geom_norm(geom_tok)
            geom_tok = geom_tok - geom_tok.mean(dim=1, keepdim=True)
            geom_tok = geom_tok + 0.05*(m.xy_mlp(m.xy_geom_all)[None] + m.modality[1] + m.time_embed)
            out["depth_geom"] = geom_tok
            # pose branch: per-camera pose tokens + ego global token
            cam_tok = m.cam_pose_mlp(bt["cam_pose6"].float())
            cam_tok = cam_tok + m.modality[2] + m.time_embed
            ego_in = torch.cat([
                torch.sin(bt["ego_yaw"].float())[:, None],
                torch.cos(bt["ego_yaw"].float())[:, None],
                bt["cam_pose6"].float().mean(dim=1)], dim=-1)  # B,8
            ego_tok = m.pose_mlp(ego_in)[:, None] + m.modality[2] + m.time_embed
            out["pose"] = torch.cat([cam_tok, ego_tok], dim=1)  # B,5,128
            sem = m.sem_embed(bt["sem"].long().clamp(0, 31))
            sem = sem.permute(0, 1, 4, 2, 3).reshape(b * 4, 64, 72, 128)
            sem_f = m.sem_proj(m.sem_cnn(sem))
            sem_f = F.adaptive_avg_pool2d(sem_f, (P.POOL_H, P.POOL_W))
            sem_f = sem_f.reshape(b, 4, 128, P.POOL_H, P.POOL_W)
            out["semantic_diag"] = self.cam_tokens(sem_f, bt, 3)
            return out

        def geometry_global(self, bt):
            m = self.base
            geom_in = torch.cat([bt["weak"].float(), bt["base_small"].float()*2.0], dim=1)
            feat = m.geom_proj(m.geom_cnn(geom_in))
            return F.normalize(m.geom_global(feat.mean(dim=(2, 3))), dim=-1)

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

        def dense_maps(self, bt, drop=None, bt_far=None, shuffle=()):
            toks = self.branch_tokens(bt)
            if shuffle and bt_far is not None:
                toks_h = self.branch_tokens(bt_far)
                for _br in shuffle:
                    toks[_br] = toks_h[_br]
            out = {}
            for br in ("rgb", "depth_geom", "semantic_diag"):
                q = self.dense_query[br] + self.base.xy_mlp(self.xy_dense)
                att = F.scaled_dot_product_attention(
                    self.dense_q[br](q)[None].expand(toks[br].shape[0], -1, -1),
                    self.dense_k[br](toks[br].float()),
                    self.dense_v[br](toks[br].float()),
                    scale=4.0 / math.sqrt(128))
                dense = self.dense_norm[br](self.dense_out[br](att) + 0.1 * q[None])
                if float(getattr(self, f"dense_pos_ready_{br}")) > 0.5:
                    dense = self.dense_norm2[br](
                        dense - getattr(self, f"dense_pos_mean_{br}")[None])
                out[br] = dense
            pose_tok = toks["pose"].float().mean(dim=1)
            out["pose"] = self.pose_dense_mlp(pose_tok)[:, None].expand(-1, 27 * 48, -1)
            if drop:
                for br, dm in drop.items():
                    if br in out:
                        out[br] = out[br] * (1.0 - dm.float().view(-1, 1, 1))
            return out

        def apply_dense(self, x, site):
            if self.current_dense is None:
                return x
            total = None
            x_rms = x.float().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
            for br in self.branches:
                d = self.current_dense[br].float().permute(0, 2, 1).reshape(-1, 128, 27, 48)
                if d.shape[2:] != x.shape[2:]:
                    d = F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False)
                delta = self.dense_film[f"{br}_{site}"](d)
                d_rms = (delta.pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12).sqrt()
                # scale must be a no-grad constant: dropped branch delta=0
                # gives sqrt-gradient NaN otherwise (step25 NaN, O2 lesson)
                scale = (self.dense_cap * x_rms / (d_rms + 1e-6)).clamp(0.01, 20.0).detach()
                delta = delta * scale
                ratio = float((delta.pow(2).mean(dim=(1, 2, 3)).sqrt()
                               / (x_rms.flatten() + 1e-6)).mean().detach())
                self.dense_rms_log[f"{br}_{site}"] = round(ratio, 4)
                total = delta if total is None else total + delta
            return x + total.to(x.dtype)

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

        def trunk(self, bt, tokens, z, r, t, prev_w=None, valid=None,
                  latest_tokens=None):
            m = self.base
            b = bt["weak"].shape[0]
            if prev_w is None:
                prev_w = torch.zeros(b, 3, P.H, P.W, device="cuda")
            if valid is None:
                valid = torch.ones(b, 1, P.H, P.W, device="cuda")
            rmap = r.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            tmap = t.float().view(b, 1, 1, 1).expand(b, 1, P.H, P.W)
            # prev hint enters generator stem only, never the adapter
            stem = torch.cat([m.coord.expand(b, -1, -1, -1), bt["mask"].float(),
                              bt["hole_small"].float(), prev_w.float(), valid.float(), z.float(),
                              rmap, tmap], dim=1)
            e1 = m.e1(stem)
            e2 = self.apply_dense(self.apply_inject(m.inject2, m.e2(m.pool(e1)), tokens, "e2"), "e2")
            e3 = self.apply_dense(self.apply_inject(m.inject3, m.e3(m.pool(e2)), tokens, "e3"), "e3")
            e4 = self.apply_dense(self.apply_inject(m.inject4, m.e4(m.pool(e3)), tokens, "e4"), "e4")
            late = latest_tokens if (self.latest_on and latest_tokens is not None) else tokens
            d3 = self.apply_dense(self.apply_inject(m.injectd3, m.d3(torch.cat([m.up3(e4), e3], 1)), late, "d3"), "d3")
            d2 = self.apply_dense(self.apply_inject(m.injectd2, m.d2(torch.cat([m.up2(d3), e2], 1)), late, "d2"), "d2")
            d1 = m.d1(torch.cat([m.up1(d2), e1], 1))
            return d1, e4

        def u_only(self, bt, tokens, z, r, t, prev_w=None, valid=None,
                   latest_tokens=None):
            d1, _ = self.trunk(bt, tokens, z, r, t, prev_w, valid, latest_tokens)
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
            cov = torch.stack(alphas).float()
            if cov.dim() == 4:
                cov = cov.permute(0, 3, 1, 2)[:, :1]
            elif cov.dim() == 3:
                cov = cov[:, None]
            cov = F.interpolate(cov, size=(P.H, P.W), mode="bilinear", align_corners=False).clamp(0, 1)
            return render, cov

        def forward(self, bt, tokens, z, r, t, use_4dgs=True, prev_w=None,
                    valid=None, latest_tokens=None):
            d1, e4 = self.trunk(bt, tokens, z, r, t, prev_w, valid, latest_tokens)
            u = self.u_head(d1)
            y_hat = z.float() - t.float().view(-1, 1, 1, 1) * u.float()
            gs_render, cov = (self.render_4dgs(d1) if use_4dgs
                            else (torch.zeros_like(y_hat), torch.zeros_like(y_hat[:, :1])))
            gate = torch.sigmoid(self.gs_gate)
            residual = (1 - gate * cov) * y_hat + gate * cov * gs_render if use_4dgs else y_hat
            self.cov_log = {"cov_mean": round(float(cov.detach().mean()), 4), "cov_hole": round(float((cov.detach() * bt["hole_small"].float()).sum() / bt["hole_small"].float().sum().clamp(min=1)), 4)}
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
        # V lesson: learned geometry encoder collapse -> reinit depth/geometry encoders
        torch.manual_seed(1)
        for mod in [model.base.depth_cnn, model.base.depth_proj, model.base.geom_cnn, model.base.geom_proj]:
            for layer in mod.modules():
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
        print("geometry/depth encoders reinitialized (V lesson)", flush=True)
        return model

    def pos_weight(y):
        g = y.mean(dim=1, keepdim=True)
        gx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1))
        edge = (gx.abs() + gy.abs()).clamp(0, 1)
        return 1.0 + 18.0 * edge[:, 0]

    probs = np.asarray(mm["meta_num"][train_idx, 1], np.float64)
    probs = probs / probs.sum()

    def diagnostics(model, cfg):
        """Pre-training diagnostics (adapter delivery principles)."""
        model.eval()
        idx = np.array(train_idx[:8])
        flips = np.zeros(8, bool)
        bt = make_bt(idx, flips)
        bt_h = make_bt(idx, flips, src_idxs=[hard_idx[int(i)] for i in idx])
        _pr, _srcs = prev_for(cfg["prev"], idx, flips, "normal")
        _mot = [rel_motion(poses, int(i), _srcs[k]) for k, i in enumerate(idx)]
        prev_w, valid = warp_prev(torch, _pr, _mot, flips)
        # dense pos-mean centering calibration from 64 train scenes (O2 lesson)
        with torch.no_grad():
            _acc = {br: [] for br in ("rgb", "depth_geom", "semantic_diag")}
            for _s0 in range(0, 64, 8):
                _btc = make_bt(np.array(train_idx[_s0:_s0 + 8]), np.zeros(8, bool))
                _dm = model.dense_maps(_btc)
                for _br in _acc:
                    _acc[_br].append(_dm[_br].float().mean(dim=0))
            for _br in _acc:
                getattr(model, f"dense_pos_mean_{_br}").copy_(
                    torch.stack(_acc[_br]).mean(dim=0))
                getattr(model, f"dense_pos_ready_{_br}").fill_(1.0)
            _d0 = model.dense_maps(bt); _d1 = model.dense_maps(bt_h)
            dense_cos = {br: round(float(F.cosine_similarity(
                _d0[br].float(), _d1[br].float(), dim=-1).mean()), 5)
                for br in model.branches}
            _ad0 = model.tokens_with_controls(bt).float()
            _ad1 = model.tokens_with_controls(bt_h).float()
            adapter_cos = round(float(F.cosine_similarity(_ad0, _ad1, dim=-1).mean()), 5)
            print("DENSE_COSINE", dense_cos, "adapter_output_cosine", adapter_cos,
                  "dense_cap", model.dense_cap, flush=True)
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
                              prev_w.float(), valid.float(),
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
        model.current_dense = model.dense_maps(bt)
        alpha = torch.full((8,), 0.3, device="cuda")
        eps = torch.randn(8, 3, P.H, P.W, device="cuda") * 0.5
        z = (1 - alpha.view(-1, 1, 1, 1)) * prev_w + alpha.view(-1, 1, 1, 1) * eps
        out = model(bt, tokens, z, torch.zeros_like(alpha), alpha, use_4dgs=False,
                    prev_w=prev_w, valid=valid)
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
                 "pose": gnorm([model.base.pose_mlp, model.base.cam_pose_mlp]),
                 "inject": gnorm([model.base.inject2, model.base.inject3,
                                  model.base.inject4, model.base.injectd3,
                                  model.base.injectd2])}
        for p in model.parameters():
            p.grad = None
        # 8-scene overfit probe on a copy
        probe = make_model()
        probe.inject_sites = model.inject_sites; probe.dense_cap = model.dense_cap
        opt = torch.optim.AdamW(probe.parameters(), lr=5e-4)
        y = bt["y"].float()
        def probe_loss():
            tk = probe.tokens_with_controls(bt)
            probe.current_dense = probe.dense_maps(bt)
            o = probe(bt, tk, z, torch.zeros_like(alpha), alpha, use_4dgs=False,
                      prev_w=prev_w, valid=valid)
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
            probe.current_dense = probe.dense_maps(bt, bt_far=bt_h, shuffle=probe.branches)
            o_h = probe(bt, tk_h, z, torch.zeros_like(alpha), alpha, use_4dgs=False,
                        prev_w=prev_w, valid=valid)
            l_sh = float((o_h["residual"] - y).abs().mean())
        del probe, opt
        torch.cuda.empty_cache()
        diag = {"dense_cosine_correct_vs_far": dense_cos,
                "adapter_output_cosine": adapter_cos,
                "dense_gate": {
                    "cosine_le_0.95": {br: bool(dense_cos[br] <= 0.95) for br in dense_cos},
                    "cosine_ge_0.99_ban": {br: bool(dense_cos[br] >= 0.99)
                                           for br in ("rgb", "depth_geom", "semantic_diag")},
                    "pose_excluded": "pose rig near-constant across scenes, cosine~1 by construction, excluded from >=0.99 abort"},
                "correct_vs_far_shuffle_cosine": cos,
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

    ARMS = {}
    for _ver, _prev, _latest in (("v3", "seg8", True), ("v4", "none", False)):
        for _cap_name, _cap in (("cap005", 0.05), ("cap015", 0.15), ("cap030", 0.30)):
            ARMS[f"{_ver}dense_{_cap_name}_on"] = {
                "sites": ("e2", "e3", "e4", "d3", "d2"), "latest": _latest,
                "prev": _prev, "dense_cap": _cap, "layer": "on"}
        ARMS[f"{_ver}dense_cap015_off"] = {
            "sites": (), "latest": _latest, "prev": _prev,
            "dense_cap": 0.15, "layer": "off_dense_only"}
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

    summary = {"experiment": "V3 unobserved-separation reduced probe 500steps/arm 768x432cache NOT native1920 gate0.6902 holeL1/gap primary (base V2): own rollout prev retrain, sigma sweep 0.1/0.3/0.5, latest re-inject, flow/temporal loss, pose perturb control, raw-generated eval + feather alpha axis, geometry reinit+content centering;  adapter delivery principles, prev frame1 vs seg8 vs seg8+latest, MeanFlow-objective reduced + 4DGS(gsplat) + planner",
               "conditions": {"server": "sub2 <hostname-sub2> suhlee", "vram_free_start_mib": free, "vram_total_mib": total,
                              "vram_measure": "torch.cuda.mem_get_info (NVML mismatch)",
                              "steps_per_arm": args.steps, "batch": 8, "train_frames": n_train,
                              "init": args.init,
                              "branches": "raw(rgb DINOv2+CNN) + geometry(depth CNN + output-aligned base RGB latent + mask/hole/lod/dist, LayerNorm+centering+xy) + pose(ego/cam yaw sin/cos global tokens); semantic diagnostic-only, instance/actor-box BLOCKED",
                              "geometry_combo": "base RGB + xy + LayerNorm + token centering + far-scene InfoNCE 0.5 only; no geometry aux loss",
                              "token_position": "patch xy + camera ray + ego-frame cam pos + yaw sin/cos + time + modality",
                              "prev": "previous generated (probe3_resid proxy distribution) ego-motion warp + noise alpha U(0.1,0.6) generator start/hint only, never adapter; frame1=prev frame, seg8=idx-8 segment source, seg8_latest=+decoder latest tokens",
                              "composite": "V3 hard mask hole+boundary dilate9 observed fixed NO feather/harmonic; ego Model3 apply_ego separate",
                              "rms_ratio_cap": 0.15, "position_loss": "1+18*edge hole x(1+9*hole)",
                              "branch_dropout": 0.25, "prev_dropout": 0.10,
                              "contrastive": "alternate prev far-shuffle / branch-all far-shuffle margin0.05 weight3; far = >60 frames same run (train) / other scene (eval), no adjacent shuffle",
                              "supervision_render": "768x432 cache continuity, NOT native 1920",
                              "meanflow": "average-velocity identity JVP reduced objective, NO official MeanFlow weights",
                              "gate": "eval15 SSIM >=0.6902 (V/V2 best 0.6802+0.01; input 0.6788+0.01=0.6888 recorded), edge retention >=80%, disp50 no decline, hole/boundary metrics; fusion>remove and >far-shuffle only"},
               "dense_design": "V3(prev seg8+latest)/V4(no prev) dense residual re-experiment 2027-01-02: raw/geometry/semantic-diagnostic branch tokens -> learned spatial resampler to output-aligned 27x48 grid (xy queries, attn scale x4) -> pos-mean centred dense map; pose global FiLM broadcast; separate bias-free FiLM head per branch at e2/e3/e4/d3/d2, injection RMS normalised to exactly cap x hidden RMS per branch/site, cap sweep 0.05/0.15/0.30 layer ON (cross-attn+dense) + cap0.15 layer OFF (dense only, no cross-attn); dense_off/dense_only eval controls; branch remove=dense zero, far-shuffle=dense from far scene; token+dense+adapter-output cosine gate le0.95 / ge0.99 abort (pose excluded rig-constant); observed fixed hole+boundary dilate9 hard mask, NO feather/harmonic, ego separate, hole loss x9, gate 0.6902 edge>=80% disp50 no decline, hole L1/gap primary, semantic diagnostic only instance/actor-box BLOCKED, 768x432 cache NOT native1920, output home NVMe HDD queue-append only",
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
        model.dense_cap = cfg["dense_cap"]
        model.latest_on = cfg["latest"]
        print(arm_name, "params", sum(p.numel() for p in model.parameters()),
              "branches", model.branches, flush=True)
        diag = diagnostics(model, cfg)
        summary["arms"][arm_name] = {"diagnostics": diag, "cfg": str(cfg)}
        _bad = [br for br, v in diag["dense_gate"]["cosine_ge_0.99_ban"].items() if v]
        if _bad:
            print("DIAGNOSTIC_GATE_ABORT dense cosine>=0.99", _bad, arm_name, flush=True)
            with open(os.path.join(OUT, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            continue
        if args.diag_only:
            continue
        rng_sample = np.random.default_rng(0); rng_aug = np.random.default_rng(100)
        schedule = []
        for _ in range(args.steps):
            if cfg["prev"] == "frame1":
                idx = rng_sample.choice(train_idx, size=8, replace=False)
            else:
                st = valid_starts[rng_sample.choice(len(valid_starts), p=start_probs)]
                idx = np.array(list(range(st, st + 8)))
            flip = bool(rng_aug.random() < 0.5)
            flips = np.full(8, flip)
            drops = rng_aug.random((4, 8)) < 0.25
            alpha = [0.1, 0.3, 0.5][len(schedule) % 3]  # prev noise sigma sweep
            prev_drop = bool(rng_aug.random() < 0.10)
            schedule.append((idx, flips, drops, alpha, prev_drop))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
        hist, t0 = [], time.time()
        for step in range(1, args.steps + 1):
            if step == args.steps // 2 + 1 and not SELF_PREV and cfg["prev"] != "none":
                # Self-Forcing: generate own rollout prev for train frames, use thereafter
                model.eval(); gen = {}
                with torch.no_grad():
                    for s0 in range(0, len(train_idx), 8):
                        batch = np.array(train_idx[s0:s0+8]); fl = np.zeros(len(batch), bool)
                        bt_g = make_bt(batch, fl)
                        pr_g, src_g = prev_for(cfg["prev"], batch, fl, "normal")
                        mot_g = [rel_motion(poses, int(i), src_g[k]) for k, i in enumerate(batch)]
                        pw_g, val_g = warp_prev(torch, pr_g, mot_g, fl)
                        tok_g = model.tokens_with_controls(bt_g)
                        model.current_dense = model.dense_maps(bt_g)
                        lat_g = model.tokens_with_controls(make_bt(latest_idxs(batch), fl)) if cfg["latest"] else None
                        a_g = torch.full((len(batch),), 0.3, device="cuda")
                        eps_g = torch.randn_like(pw_g) * 0.5
                        z_g = 0.7 * pw_g + 0.3 * eps_g
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out_g = model(bt_g, tok_g, z_g, torch.zeros_like(a_g), a_g, prev_w=pw_g, valid=val_g, latest_tokens=lat_g)
                        for i_, r_ in zip(batch, out_g["residual"].float().cpu().numpy()):
                            gen[int(i_)] = r_
                SELF_PREV.update(gen); model.train()
                print(arm_name, "SELF_FORCING rollout prev generated", len(gen), flush=True)
            if step % 10 == 1: P.guard()
            idx, flips, drops, alpha_v, prev_drop = schedule[step - 1]
            opt.zero_grad()
            bt = make_bt(idx, flips)
            drop = {name: torch.as_tensor(drops[bi], device="cuda")
                    for bi, name in enumerate(model.branches)}
            prev_raw, srcs = prev_for(cfg["prev"], idx, flips, "normal")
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
            model.current_dense = model.dense_maps(bt, drop=drop)
            latest_tokens = None
            if cfg["latest"]:
                bt_l = make_bt(latest_idxs(idx), flips)
                latest_tokens = model.tokens_with_controls(bt_l, drop=drop)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt, tokens, z, r, alpha, prev_w=prev_w, valid=valid,
                            latest_tokens=latest_tokens)
            def f_u(z_, r_, t_):
                return model.u_only(bt, tokens, z_, r_, t_, prev_w=prev_w, valid=valid, latest_tokens=latest_tokens)
            with torch.no_grad():
                _, dudt = torch.func.jvp(f_u, (z, r, alpha),
                                         (v, torch.zeros_like(r), torch.ones_like(alpha)))
                u_tgt = v - (alpha - r).view(-1, 1, 1, 1) * dudt.float()
            wgt = bt["w"].float() * pos_weight(y) * (1.0 + 9.0 * bt["hole_small"].float()[:, 0])
            mf = (wgt * (out["u"].float() - u_tgt).pow(2).mean(1)).mean()
            aux = (wgt * (out["residual"] - y).abs().mean(1)).mean()
            gs_loss = (wgt * (out["gs_render"] - y).abs().mean(1)).mean()
            plan = (((out["planner"] - bt["plan"]) ** 2).mean(1) * bt["plan_valid"]).mean()
            # temporal segment consistency: adjacent residual diff vs GT diff
            temp = ((out["residual"][1:] - out["residual"][:-1]) - (y[1:] - y[:-1])).abs().mean()
            loss = mf + 3.0 * aux + 0.3 * gs_loss + 0.1 * plan + 1.0 * temp
            # hard-negative contrast: alternate prev shuffle / branch shuffle
            if step % 2 == 0 and cfg["prev"] != "none":
                prev_sh_raw, srcs_sh = prev_for(cfg["prev"], idx, flips, "shuffle")
                mot_sh = [rel_motion(poses, int(i), srcs_sh[k]) for k, i in enumerate(idx)]
                prev_sh, valid_sh = warp_prev(torch, prev_sh_raw, mot_sh, flips)
                z_sh = (1 - av) * prev_sh + av * eps
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_sh = model(bt, tokens, z_sh, torch.zeros_like(alpha), alpha,
                                   prev_w=prev_sh, valid=valid_sh,
                                   latest_tokens=latest_tokens)
            else:
                bt_h = make_bt(idx, flips, src_idxs=[hard_prev_src[int(i)] for i in idx])
                toks_h = model.branch_tokens(bt_h)
                tokens_sh = model.tokens_with_controls(bt, override={n: toks_h[n] for n in model.branches})
                model.current_dense = model.dense_maps(bt, bt_far=bt_h, shuffle=model.branches)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_sh = model(bt, tokens_sh, z, torch.zeros_like(alpha), alpha,
                                   prev_w=prev_w, valid=valid,
                                   latest_tokens=latest_tokens)
            l1 = (wgt * (out["residual"] - y).abs().mean(1)).mean()
            l1_sh = (wgt * (out_sh["residual"] - y).abs().mean(1)).mean()
            gap = l1_sh - l1
            contrast = torch.relu(0.05 - gap) * 3.0
            div_idx = rng_aug.choice(train_idx, size=8, replace=False)
            bt_div = make_bt(div_idx, np.zeros(8, bool))
            bt_div_f = make_bt(div_idx, np.ones(8, bool))
            emb_g = model.geometry_global(bt_div)
            emb_gf = model.geometry_global(bt_div_f)
            infonce = F.cross_entropy(emb_g @ emb_gf.T / 0.1,
                                      torch.arange(8, device="cuda"))
            loss = loss + contrast + 0.5 * infonce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if step % 25 == 0 or step == 1 or step == args.steps:
                row = {"step": step, "loss": round(float(loss.detach()), 5),
                       "mf": round(float(mf.detach()), 5), "aux": round(float(aux.detach()), 5),
                       "gs": round(float(gs_loss.detach()), 5), "temp": round(float(temp.detach()), 5),
                       "contrast": round(float(contrast.detach()), 5), "gap": round(float(gap.detach()), 5),
                       "infonce": round(float(infonce.detach()), 5),
                       "rms_ratio": {k: round(v, 4) for k, v in model.rms_log.items()},
                       "dense_cap": model.dense_cap, "dense_rms_ratio": dict(model.dense_rms_log),
                       "cov4dgs": model.cov_log,
                       "sec": round(time.time() - t0, 1), "vram_free": P.vram_free_mib()[0]}
                hist.append(row); print(arm_name, row, flush=True)
            del bt, out, out_sh, loss, tokens
        train_sec = time.time() - t0
        torch.save({"state": model.state_dict(), "hist": hist, "arm": arm_name, "cfg": str(cfg)},
                   os.path.join(OUT, f"{arm_name}.pt"))
        print(f"{arm_name} train done {train_sec:.1f}s", flush=True)
        if args.skip_eval:
            summary["arms"][arm_name] = {"diagnostics": diag, "hist": hist, "train_sec": round(train_sec, 1)}
            continue
        model.eval()

        def predict_set(idxs, prev_mode="normal", alpha=0.3, warp=True,
                        use_4dgs=True, drop_branches=(), shuffle_branches=(),
                        sequential=False, latest_override=None, comp_alpha=0.30,
                        raw_only=False, pose_perturb_deg=0.0,
                        dense_mode="on", sites_override=None):
            preds, prev_chunk = {}, None
            hard = {i: min((j for j in idxs if j != i),
                           key=lambda j: abs(hole_ratio[j] - hole_ratio[i])) for i in idxs}
            old_latest = model.latest_on
            if latest_override is not None: model.latest_on = latest_override
            old_sites = model.inject_sites
            if sites_override is not None: model.inject_sites = sites_override
            chunk = (1 if cfg["prev"] == "frame1" else 8) if sequential else 2
            with torch.no_grad():
                for s in range(0, len(idxs), chunk):
                    batch = idxs[s:s + chunk]
                    flips = np.zeros(len(batch), bool)
                    bt = make_bt(batch, flips)
                    if pose_perturb_deg:
                        th = math.radians(pose_perturb_deg)
                        sy, cy = bt["cam_pose6"][:, :, 3].clone(), bt["cam_pose6"][:, :, 4].clone()
                        bt["cam_pose6"][:, :, 3] = sy * math.cos(th) + cy * math.sin(th)
                        bt["cam_pose6"][:, :, 4] = cy * math.cos(th) - sy * math.sin(th)
                        bt["ego_yaw"] = bt["ego_yaw"] + th
                    if prev_mode == "remove":
                        prev_raw = torch.zeros((len(batch), 3, P.H, P.W), device="cuda")
                        srcs = [-1] * len(batch)
                    elif sequential and prev_mode == "normal" and prev_chunk is not None and cfg["prev"] != "none":
                        # own previous generated output (seg8 chunk / frame1 last)
                        if cfg["prev"] == "frame1":
                            prev_raw = prev_chunk[-1:].expand(len(batch), -1, -1, -1).contiguous()
                            srcs = [int(batch[k]) - 1 for k in range(len(batch))]
                        else:
                            prev_raw = prev_chunk[:len(batch)]
                            srcs = [int(batch[k]) - 8 for k in range(len(batch))]
                    else:
                        prev_raw, srcs = prev_for(cfg["prev"], batch, flips, prev_mode)
                    mot = [rel_motion(poses, int(i), srcs[k]) for k, i in enumerate(batch)]
                    if warp:
                        prev_w, valid = warp_prev(torch, prev_raw, mot, flips)
                    else:
                        prev_w = prev_raw.float()
                        valid = torch.ones((len(batch), 1, P.H, P.W), device="cuda")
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
                    if dense_mode == "off":
                        model.current_dense = None
                    else:
                        _bt_far = make_bt(batch, flips, src_idxs=[hard[int(i)] for i in batch]) if shuffle_branches else None
                        model.current_dense = model.dense_maps(
                            bt, drop=drop, bt_far=_bt_far, shuffle=shuffle_branches)
                    latest_tokens = None
                    if model.latest_on:
                        bt_l = make_bt(latest_idxs(batch), flips)
                        latest_tokens = model.tokens_with_controls(bt_l, drop=drop)
                    torch.manual_seed(1234 + int(batch[0]))
                    eps = torch.randn_like(prev_w) * 0.5
                    a = torch.full((len(batch),), alpha, device="cuda")
                    z = (1 - a.view(-1, 1, 1, 1)) * prev_w + a.view(-1, 1, 1, 1) * eps
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(bt, tokens, z, torch.zeros_like(a), a,
                                    use_4dgs=use_4dgs, prev_w=prev_w, valid=valid,
                                    latest_tokens=latest_tokens)
                    resid = out["residual"].float().cpu().numpy()
                    for i, r_ in zip(batch, resid):
                        preds[int(i)] = final_comp(mm, int(i), r_, alpha_max=comp_alpha, raw_only=raw_only)
                    if sequential:
                        prev_chunk = out["residual"].float().detach()
            model.latest_on = old_latest
            model.inject_sites = old_sites
            model.current_dense = None
            return preds

        controls = [("normal", {}), ("remove_prev", {"prev_mode": "remove"}),
                    ("shuffle_prev", {"prev_mode": "shuffle"}),
                    ("no_warp", {"warp": False}), ("no_4dgs", {"use_4dgs": False}),
                    ("latest_off", {"latest_override": False}),
                    ("latest_on", {"latest_override": True}),
                    ("all_remove", {"drop_branches": model.branches}),
                    ("all_shuffle", {"shuffle_branches": model.branches}),
                    ("raw_generated", {"raw_only": True}),
                    ("pose_perturb10", {"pose_perturb_deg": 10.0}),
                    ("sigma01", {"alpha": 0.1}), ("sigma05", {"alpha": 0.5}),
                    ("dense_off", {"dense_mode": "off"}),
                    ("dense_only", {"sites_override": ()})]
        for branch in model.branches:
            controls.append((f"remove_{branch}", {"drop_branches": [branch]}))
            controls.append((f"shuffle_{branch}", {"shuffle_branches": [branch]}))
        arm_summary = {"cfg": str(cfg), "diagnostics": diag, "hist": hist, "train_sec": round(train_sec, 1), "sets": {}}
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
                    row = P.metrics(final, np.asarray(mm["gt"][i]), np.asarray(mm["hole"][i]))
                    hole_i = np.asarray(mm["hole"][i])
                    band = (cv2.dilate(hole_i.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~hole_i
                    if hole_i.any():
                        row["hole_mae"] = float(np.abs(final[hole_i].astype(np.float64) - np.asarray(mm["gt"][i])[hole_i].astype(np.float64)).mean())
                    if band.any():
                        row["boundary_mae"] = float(np.abs(final[band].astype(np.float64) - np.asarray(mm["gt"][i])[band].astype(np.float64)).mean())
                    rows.append(row)
                agg = P.aggregate(rows)
                if set_name == "disp50":
                    gt_motion = np.mean([np.abs(np.asarray(mm["gt"][idxs[k+1]]).astype(float) - np.asarray(mm["gt"][idxs[k]]).astype(float)).mean() for k in range(len(idxs)-1)])
                    motion = np.mean([np.abs(imgs[idxs[k+1]].astype(float) - imgs[idxs[k]].astype(float)).mean() for k in range(len(idxs)-1)])
                    agg["background_motion_ratio"] = round(float(motion / gt_motion), 4)
                if set_name == "disp50" and cname == "normal":
                    ss = [r.get("ssim", r.get("ssim_gt", 0)) for r in rows]
                    agg["frame_ssim_first8"] = round(float(np.mean(ss[:8])), 4)
                    agg["frame_ssim_last8"] = round(float(np.mean(ss[-8:])), 4)
                    agg["frame_index_drop"] = round(float(np.mean(ss[:8]) - np.mean(ss[-8:])), 4)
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
    print("V34 DENSE DONE", flush=True)


if __name__ == "__main__":
    main()
