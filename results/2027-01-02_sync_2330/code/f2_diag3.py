#!/usr/bin/env python3
"""F2 + diagnostic-3 (sub1, Lee queue 2027-01-02 16:47/16:51, spatial-channel
principle 20:14, real-vehicle-assumption arms 20:36/20:37).

F2 mainline: previous-screen ego-motion warp hint + noise mix into the
generator trunk start/hint ONLY (never through an adapter/branch encoder)
+ depth-geometry spatial-channel injection (injection RMS/hidden RMS cap
0.25 fixed axis, no cap sweep). Observed atlas fixed copy, hole+boundary
only generation, ego separate overlay at render, harmonic/feather removed
(hole RGB zeroed in trunk/branches; harmonic input channel is masked by
obs before any use).

Prev hint label: previous frame (past_indices step) observed atlas built
from fisheye RGB+depth points, ego-motion warped into current atlas frame
via relative pose (ground_points rel), noise-mixed (train alpha=0.25,
eval alpha=0). This approximates prev-generated-screen feedback with prev
observed atlas; no sequential generation in training. Recorded limitation.

Diagnostic-3 real-vehicle-ASSUMPTION arm (assumption label kept; not
mainline adoption evidence unless promoted under the assumption):
- semantic: semantic_completed + uncertainty (t_reinforce.complete_semantic)
  dedicated encoder, spatial dense residual + FiLM per layer.
- instance: instance ID map projected to atlas768 via per-camera depth
  points (same geometry as t_cam_sem_diag.frame_votes): channels
  [mask, dynamic_frac, id_hash_sin, id_hash_cos, boundary_density, mean_z].
  ID encoded as hash sin/cos of CARLA instance colour (G,B), not a learned
  embedding. Dedicated encoder, spatial injection.
- actor box: rotated-rect footprint rasterized on atlas768 from meta
  actor_boxes (ego-frame centre offset dx/dy, log extents, yaw sin/cos,
  speed, occupancy). Dedicated encoder, spatial injection.
No channel concat of diagnostic inputs, no global-token-only path.
Each diagnostic input: remove / far-shuffle / perturbation counterfactual
evaluation + all-3 remove/far-shuffle. Geometry remove/far-shuffle train
arms + counterfactual. Prev remove/far-shuffle counterfactual.
Evidence only if fusion > remove AND fusion > far-shuffle.

Alignment: sub1 caches only (semantic_data + instance_box_data), aligned
subset only. Excluded runs (more_town12_clear_s10, row30_town12_cloudy,
town12_clear, town12_cloudy) dropped from training for ALL arms (same
frame set ON/OFF/main/diag). Per-frame ego distance sem-vs-inst <=0.05m
and actor_boxes present re-verified; failing eval frames get instance/box
zeroed and are flagged (rep15 contains town12_clear/cloudy, so diag arms
report rep13_aligned as primary, rep15 secondary labelled).
No sub2 cache mixing. Semantic-only substitution forbidden: diag arm
always carries all three inputs.

Resolution labels: supervision atlas1536 (+-15m, cell 1.95cm), render
1920x1080, generation crop1024 atlas (20m span), semantic source
960x540/camera -> atlas1536 channels, instance/box/prev spatial maps
atlas768 (cell 3.9cm, upsampled to crop; instance source 960x540/camera,
depth 960x540/camera). NOT native-1920 generation; reason: atlas
infrastructure + step budget, recorded here and in summary.
Gate: rep15 0.6330 (F2), edge_ret>=0.80, disp50 no decline (reported vs
main arm), hole L1/gap primary, hole/boundary separate.
Pre-train diagnostics: branch cosine<=0.95 target, >=0.99 main train
FORBIDDEN (abort), LN->centering->xy content tokens only, gradient ratio
0.2-5.0, entropy<=0.95, 8-scene overfit>=30%, far gap>=0.005,
injection RMS/hidden RMS per layer per branch. Failures recorded.
Layer injection ON = every encoder layer + bottleneck; OFF = single
stem-scale (layer0) injection only, same branches/params (labelled).
Arms: 6 train arms x 1500 steps bs4 crop1024 seed0 ckpt500.
"""
import argparse, copy, json, math, os, subprocess, sys, time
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
ROOT = "/mnt/data/suhlee/t-3d-space-20261230"
SEM_ROOT = os.path.join(ROOT, "out_cam_sem_diag/semantic_data")
INST_ROOT = os.path.join(ROOT, "out_instance_box_diag/instance_box_data")
EXCLUDE_RUNS = {"more_town12_clear_s10", "row30_town12_cloudy",
                "town12_clear", "town12_cloudy"}
INJ_CAP = 0.25
# name, use_diag, layer_on, geo_ctrl
ARMS = [
    ("f2_main_on", False, True, "correct"),
    ("f2_main_off", False, False, "correct"),
    ("f2_diag3_on", True, True, "correct"),
    ("f2_diag3_off", True, False, "correct"),
    ("f2_geo_remove_on", False, True, "remove"),
    ("f2_geo_farshuffle_on", False, True, "farshuffle"),
]
EXTRA_CH = 18  # prev4 + inst6 + box8, stored uint8 at atlas768


# ---------------- extra maps (prev / instance / actor box) ----------------
def _extra_init(cfg):
    U._init(cfg)
    C.CFG.update(cfg)


def _instance_map(run, idx, res=768):
    """Project instance ID map to atlas via depth points (frame_votes geom)."""
    cell = 2 * S.ATLAS_HALF / res
    acc = np.zeros((res * res, 6), np.float64)  # cnt,dyn,sin,cos,bnd,zsum
    for cam in S.CAMERAS:
        fd = os.path.join(INST_ROOT, run, f"frame_{idx:06d}")
        depth = C.decode_depth_fast(np.asarray(Image.open(
            os.path.join(fd, f"{cam}_depth.png")).convert("RGB")))
        im = np.asarray(Image.open(os.path.join(fd, f"{cam}_instance.png")))
        if depth.shape != (C.SEM_H, C.SEM_W):
            depth = depth[::2, ::2]
        if im.shape[:2] != (C.SEM_H, C.SEM_W):
            im = im[::2, ::2]
        tag = im[..., 0].astype(int)
        g = im[..., 1].astype(np.float32)
        b = im[..., 2].astype(np.float32)
        code = g * 256.0 + b
        bnd = np.zeros(code.shape, np.float32)
        bnd[:, :-1] += (code[:, :-1] != code[:, 1:])
        bnd[:-1, :] += (code[:-1, :] != code[1:, :])
        dirs, theta, wbase = C.cam_geom(cam)
        pts = np.array(S.RIG[cam]["pos"], np.float32)[None, None, :] \
            + dirs * depth[..., None]
        valid = (np.isfinite(depth) & (depth > 0.5) & (depth < 40.0)
                 & (theta <= math.radians(95.0))
                 & (pts[..., 2] >= -0.6) & (pts[..., 2] <= 12.0))
        valid &= ~((np.abs(pts[..., 0]) < S.EGO_HALF[0] + 0.1)
                   & (np.abs(pts[..., 1]) < S.EGO_HALF[1] + 0.1)
                   & (pts[..., 2] < S.EGO_HALF[2]))
        p = pts[valid]
        dyn = np.isin(tag[valid], [12, 13, 14, 15, 16, 17, 18, 19, 21])
        ang = 2 * math.pi * (g[valid] / 255.0) + (b[valid] / 255.0)
        w = wbase[valid] / (1.0 + 0.15 * depth[valid])
        ix = np.floor((p[:, 0] + S.ATLAS_HALF) / cell).astype(int)
        iy = np.floor((p[:, 1] + S.ATLAS_HALF) / cell).astype(int)
        m = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        flat = iy[m] * res + ix[m]
        vals = [np.ones_like(w[m]), dyn[m].astype(np.float32),
                np.sin(ang[m]), np.cos(ang[m]), bnd[valid][m],
                np.clip(p[m, 2], 0, 5) / 5.0]
        for k, v in enumerate(vals):
            acc[:, k] += np.bincount(flat, weights=(w[m] * v).astype(np.float64),
                                     minlength=res * res)
    cnt = acc[:, 0]
    out = np.zeros((res, res, 6), np.float32)
    nz = cnt > 0
    out[..., 0] = nz.reshape(res, res)
    for k in range(1, 6):
        ch = np.zeros(res * res, np.float32)
        ch[nz] = (acc[nz, k] / cnt[nz]).astype(np.float32)
        out[..., k] = ch.reshape(res, res)
    out[..., 4] = np.clip(out[..., 4] * 4.0, 0, 1)  # boundary density scale
    return out


def _box_map(run, idx, res=768):
    meta = C.load_meta(INST_ROOT, run, idx)
    R, t = C.pose_of(meta)
    ego_yaw = math.radians(meta["ego_rotation"]["yaw"])
    cell = 2 * S.ATLAS_HALF / res
    xs = -S.ATLAS_HALF + (np.arange(res) + 0.5) * cell
    Xg, Yg = np.meshgrid(xs, xs)
    out = np.zeros((res, res, 8), np.float32)
    boxes = [b for b in (meta.get("actor_boxes") or []) if not b.get("is_ego")]
    items = []
    for b in boxes:
        loc = b["transform"]["location"]
        p = R.T @ (np.array([loc["x"], loc["y"], loc["z"]], float) - t)
        if abs(p[0]) > 17 or abs(p[1]) > 17:
            continue
        items.append((float(np.hypot(p[0], p[1])), b, p))
    for dist, b, p in sorted(items, key=lambda z: -z[0]):  # near overwrites
        ext = b["bounding_box"]["extent"]
        ex, ey = float(ext["x"]), float(ext["y"])
        yaw = math.radians(b["transform"]["rotation"]["yaw"]) - ego_yaw
        d = np.array([math.cos(yaw), math.sin(yaw)])
        n = np.array([-math.sin(yaw), math.cos(yaw)])
        corners = []
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            q = p[:2] + sx * ex * d + sy * ey * n
            corners.append([(q[0] + S.ATLAS_HALF) / cell,
                            (q[1] + S.ATLAS_HALF) / cell])
        mask = np.zeros((res, res), np.uint8)
        cv2.fillPoly(mask, [np.array(corners, np.int32)], 1)
        m = mask > 0
        if not m.any():
            continue
        vel = b.get("velocity") or {}
        speed = math.sqrt(sum(float(vel.get(k, 0)) ** 2 for k in "xy"))
        out[m, 0] = 1.0
        out[m, 1] = np.clip((p[0] - Xg[m]) / 15.0, -1, 1)
        out[m, 2] = np.clip((p[1] - Yg[m]) / 15.0, -1, 1)
        out[m, 3] = np.clip(math.log1p(ex) / 2.0, 0, 1)
        out[m, 4] = np.clip(math.log1p(ey) / 2.0, 0, 1)
        out[m, 5] = math.sin(yaw)
        out[m, 6] = math.cos(yaw)
        out[m, 7] = np.clip(speed / 15.0, 0, 1)
    return out, len(boxes)


def _prev_map(run, idx, res=768):
    past = S.past_indices(run, idx, 1)
    if not past:
        return np.zeros((res, res, 4), np.float32), None
    pi = past[0]
    R_cur, t_cur = S.pose(run, idx)
    R_p, t_p = S.pose(run, pi)
    rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
    pts = S.ground_points(run, pi, rel=rel, stride=2)
    col, obs, _, _ = S.build_atlas([pts], res)
    out = np.zeros((res, res, 4), np.float32)
    out[..., :3] = np.clip(col, 0, 255) / 255.0
    out[..., 3] = obs.astype(np.float32)
    return out, pi


def _align_check(run, idx):
    try:
        a = C.load_meta(SEM_ROOT, run, idx)
        b = C.load_meta(INST_ROOT, run, idx)
    except Exception:
        return None, 0
    d = math.dist([a["ego_location"][k] for k in "xyz"],
                  [b["ego_location"][k] for k in "xyz"])
    return d, len(b.get("actor_boxes") or [])


def _extra_one(job):
    run, idx, out_dir = job
    pid = f"{run}_frame_{idx:06d}"
    path = os.path.join(out_dir, pid + ".npz")
    if os.path.isfile(path):
        d = np.load(path)
        return pid, float(d["align_dist"]), int(d["boxes_n"]), True
    dist, boxes_n = _align_check(run, idx)
    prev, _ = _prev_map(run, idx)
    inst = _instance_map(run, idx)
    box, _ = _box_map(run, idx)
    valid = (dist is not None and dist <= 0.05 and boxes_n > 0
             and run not in EXCLUDE_RUNS)
    if not valid:  # diagnostic instance/box zeroed, flagged; never substituted
        inst[:] = 0
        box[:] = 0
    extra = np.zeros((768, 768, EXTRA_CH), np.float32)
    extra[..., 0:4] = prev
    extra[..., 4:10] = inst
    extra[..., 10:18] = box
    # quantize: signed channels (inst hash 6,7 ; box dx,dy,sin,cos 11,12,15,16)
    q = extra.copy()
    for c in (6, 7, 11, 12, 15, 16):
        q[..., c] = (np.clip(extra[..., c], -1, 1) + 1) / 2
    u8 = np.rint(np.clip(q, 0, 1) * 255).astype(np.uint8)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(path, extra=u8,
                        align_dist=np.float32(dist if dist is not None else -1),
                        boxes_n=np.int32(boxes_n), diag_valid=np.bool_(valid))
    return pid, (dist if dist is not None else -1), boxes_n, valid


def build_extra_maps(pids, cfg, out_dir, workers=4):
    jobs = []
    for pid in pids:
        run, idx = pid.rsplit("_frame_", 1)
        jobs.append((run, int(idx), out_dir))
    import multiprocessing as mp
    info = {}
    with mp.Pool(workers, initializer=_extra_init, initargs=(cfg,)) as pool:
        for n, (pid, dist, boxes_n, valid) in enumerate(
                pool.imap_unordered(_extra_one, jobs)):
            info[pid] = {"align_dist_m": round(float(dist), 4),
                         "boxes_n": int(boxes_n), "diag_valid": bool(valid)}
            if (n + 1) % 50 == 0:
                print("extra_maps", n + 1, "/", len(jobs), flush=True)
    return info


_EXTRA_CACHE = {}


def load_extra(out_dir, pid):
    key = (out_dir, pid)
    if key not in _EXTRA_CACHE:
        d = np.load(os.path.join(out_dir, pid + ".npz"))
        _EXTRA_CACHE[key] = (d["extra"], bool(d["diag_valid"]))
    return _EXTRA_CACHE[key]


# ---------------- batch ----------------
def make_batch(cache, extra_dir, ids, crop, augment=True):
    xs, ys, ws, gws = [], [], [], []
    for pid in ids:
        x_u8, x_f16, yt_u8, obs_t, cnt_t, obs_a, rain = cache[pid]
        extra_u8, _ = load_extra(extra_dir, pid)
        w = np.zeros((RES, RES), np.float32)
        w[obs_t & ~obs_a] = 1.0
        w[obs_t & obs_a] = 0.15
        w[C.EGO_M & obs_t] = 1.0
        if augment and crop < RES:
            y0 = np.random.randint(0, RES - crop + 1)
            x0 = np.random.randint(0, RES - crop + 1)
        elif crop < RES:
            y0 = x0 = (RES - crop) // 2
        else:
            y0 = x0 = 0
        sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        x = np.zeros((crop, crop, 19 + EXTRA_CH), np.float32)
        u8_idx = [0, 1, 2, 3, 5, 6] + list(range(9, 19))
        x[..., u8_idx] = x_u8[sl].astype(np.float32) / 255.0
        x[..., [4, 7, 8]] = x_f16[sl].astype(np.float32)
        # extra atlas768 -> crop region, upsample
        ey0, ex0, ec = y0 // 2, x0 // 2, crop // 2
        ecrop = extra_u8[ey0:ey0 + ec, ex0:ex0 + ec].astype(np.float32) / 255.0
        if ec != crop:  # exact 2x nearest (cv2 channel limit avoided)
            ecrop = ecrop.repeat(2, 0).repeat(2, 1)[:crop, :crop]
        for c in (6, 7, 11, 12, 15, 16):  # dequantize signed
            ecrop[..., c] = ecrop[..., c] * 2 - 1
        x[..., 19:] = ecrop
        yt = yt_u8[sl].astype(np.float32) / 255.0
        w = w[sl].copy()
        cnt = cnt_t[sl].astype(np.float32)
        radial = TM.RADIAL[sl]
        if augment:
            if np.random.rand() < 0.5:  # flip forward (cols=x)
                x, yt, w = x[:, ::-1].copy(), yt[:, ::-1], w[:, ::-1]
                cnt, radial = cnt[:, ::-1], radial[:, ::-1]
                x[..., 7] *= -1
                x[..., 19 + 11] *= -1  # box dx
            if np.random.rand() < 0.5:  # flip lateral (rows=y)
                x, yt, w = x[::-1].copy(), yt[::-1], w[::-1]
                cnt, radial = cnt[::-1], radial[::-1]
                x[..., 8] *= -1
                x[..., 19 + 12] *= -1  # box dy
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


# ---------------- model ----------------
def build_model(torch, use_diag=True, layer_on=True, base=32):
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
            self.blocks = nn.ModuleList()
            c = cin
            for co in ch:
                self.blocks.append(Block(c, co))
                c = co
            self.pool = nn.MaxPool2d(2)
            self.bot = Block(ch[-1], ch[-1] * 2)

        def forward(self, x):
            skips = []
            h = x
            for blk in self.blocks:
                h = blk(h)
                skips.append(h)
                h = self.pool(h)
            return skips, self.bot(h)

    class F2UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_diag, self.layer_on = use_diag, layer_on
            self.inj_cap = INJ_CAP
            self.ctrl = {k: "correct" for k in
                         ("geo", "raw", "prev", "sem", "inst", "box")}
            self.branch_dropout = 0.10
            ch = [base, base * 2, base * 4, base * 8]
            chd = [base // 2, base, base * 2, base * 4]
            self.ch, self.chd = ch, chd
            # trunk: obs_rgb3 + obs1 + prev_hint3 + prev_obs1 (generator start)
            self.enc = nn.ModuleList()
            c = 8
            for co in ch:
                self.enc.append(Block(c, co))
                c = co
            self.pool = nn.MaxPool2d(2)
            self.bot = Block(ch[-1], ch[-1] * 2)
            self.geo = Enc(9, ch)
            self.geo_res = nn.ModuleList(
                [nn.Conv2d(co, co, 3, padding=1) for co in ch])
            self.geo_res_bot = nn.Conv2d(ch[-1] * 2, ch[-1] * 2, 3, padding=1)
            self.geo_gate = nn.Parameter(torch.ones(len(ch)))
            self.geo_gate_bot = nn.Parameter(torch.ones(1))
            self.raw = Enc(4, ch)
            self.raw_res = nn.ModuleList([nn.Conv2d(co, co, 1) for co in ch])
            self.register = nn.Parameter(torch.randn(8, ch[-1] * 2) * 0.02)
            self.reg_q = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.reg_k = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.reg_v = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.reg_out = nn.Linear(ch[-1] * 2, ch[-1] * 2)
            self.bot_ln = nn.LayerNorm(ch[-1] * 2)
            self.pose_mlp = nn.Sequential(nn.Linear(6, 64), nn.SiLU(),
                                          nn.Linear(64, ch[-1] * 4))
            # diagnostic-3 dedicated encoders (spatial residual + FiLM)
            self.sem = Enc(11, chd)
            self.inst = Enc(6, chd)
            self.box = Enc(8, chd)
            self.diag_res = nn.ModuleDict()
            self.diag_film = nn.ModuleDict()
            for name in ("sem", "inst", "box"):
                self.diag_res[name] = nn.ModuleList(
                    [nn.Conv2d(chd[i], ch[i], 3, padding=1) for i in range(4)])
                self.diag_film[name] = nn.ModuleList(
                    [nn.Conv2d(chd[i], ch[i] * 2, 1) for i in range(4)])
                self.diag_res[name + "_bot"] = nn.Conv2d(
                    chd[-1] * 2, ch[-1] * 2, 3, padding=1)
                self.diag_film[name + "_bot"] = nn.Conv2d(
                    chd[-1] * 2, ch[-1] * 4, 1)
            for m in list(self.geo_res) + [self.geo_res_bot] + list(self.raw_res):
                nn.init.normal_(m.weight, std=0.05)
                nn.init.zeros_(m.bias)
            for mod in (self.diag_res, self.diag_film):
                for m in mod.values():
                    layers = m if isinstance(m, nn.ModuleList) else [m]
                    for f in layers:
                        nn.init.normal_(f.weight, std=0.05)
                        nn.init.zeros_(f.bias)
            nn.init.normal_(self.pose_mlp[-1].weight, std=0.05)
            nn.init.zeros_(self.pose_mlp[-1].bias)
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            c = ch[-1] * 2
            for co in reversed(ch):
                self.up.append(nn.ConvTranspose2d(c, co, 2, stride=2))
                self.dec.append(Block(co * 2, co))
                c = co
            self.head = nn.Conv2d(ch[0], 3, 1)
            self.last_entropy = None
            self.last_geo_tokens = None
            self.last_inj_rms = []
            self.last_gen = None

        def _apply_ctrl(self, t, branch):
            mode = self.ctrl.get(branch, "correct")
            if mode == "correct":
                return t
            if mode == "remove":
                return torch.zeros_like(t)
            h, w = t.shape[-2:]
            if mode == "farshuffle":
                return torch.roll(torch.roll(t, 1, 0), (h // 4, w // 4), (2, 3))
            if mode == "perturb":
                if branch == "sem":
                    out = t.clone()
                    out[:, :9] = torch.roll(t[:, :9], 1, 1)  # class permute
                    return out
                if branch == "inst":
                    out = torch.roll(t, (64, 64), (2, 3)).clone()
                    out[:, 2:4] = -out[:, 2:4]  # id hash sign flip
                    return out
                if branch == "box":
                    return torch.roll(t, (128, -96), (2, 3))  # ~2.5m shift
                return torch.roll(t, (64, -64), (2, 3))
            return t

        def _drop(self, t):
            if self.training and self.branch_dropout > 0:
                keep = (torch.rand(t.shape[0], 1, 1, 1, device=t.device)
                        >= self.branch_dropout).to(t.dtype)
                return t * keep
            return t

        def branch_tensors(self, x):
            obs = x[:, 3:4]
            obs_rgb = x[:, :3] * obs  # hole harmonic removed
            geo_in = self._drop(self._apply_ctrl(
                torch.cat([obs_rgb, x[:, 3:9]], 1), "geo"))
            raw_in = self._drop(self._apply_ctrl(
                torch.cat([obs_rgb, obs], 1), "raw"))
            prev = self._drop(self._apply_ctrl(x[:, 19:23], "prev"))
            sem = self._apply_ctrl(x[:, 9:19], "sem")
            inst = self._drop(self._apply_ctrl(x[:, 23:29], "inst"))
            box = self._drop(self._apply_ctrl(x[:, 29:37], "box"))
            return obs, obs_rgb, geo_in, raw_in, prev, sem, inst, box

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
            return torch.cat([cx, cy, rain, obs_frac,
                              torch.sin(6.2831 * obs_frac),
                              torch.cos(6.2831 * obs_frac)], 1).float()

        def _cap(self, inj, h, cap):
            ratio = float((inj.float().pow(2).mean().sqrt()
                           / h.float().pow(2).mean().sqrt().clamp_min(1e-6)
                           ).detach())
            if ratio > cap:
                inj = inj * (cap / ratio)
            return inj, ratio

        def forward(self, x):
            obs, obs_rgb, geo_in, raw_in, prev, sem, inst, box = \
                self.branch_tensors(x)
            geo_skips, geo_bot = self.geo(geo_in)
            raw_skips, _ = self.raw(raw_in)
            diag = {}
            if self.use_diag:
                comp, unc = TR.complete_semantic(torch, sem.float())
                sem_in = self._drop(torch.cat([comp, unc], 1).to(x.dtype))
                diag["sem"] = self.sem(sem_in)
                diag["inst"] = self.inst(inst)
                diag["box"] = self.box(box)
            # prev hint: generator start only, noise-mixed in training,
            # hole-only (observed fixed copy cannot be overwritten)
            hint = prev[:, :3] * prev[:, 3:4] * (1 - obs)
            if self.training:
                hint = 0.75 * hint + 0.25 * torch.rand_like(hint) * (1 - obs)
            trunk = torch.cat([obs_rgb, obs, hint, prev[:, 3:4] * (1 - obs)], 1)
            self.last_inj_rms = []
            skips = []
            h = trunk
            for i, blk in enumerate(self.enc):
                h = blk(h)
                if self.layer_on or i == 0:  # OFF = stem-scale only
                    ratios = {}
                    geo_inj, r = self._cap(
                        self.geo_gate[i] * self.geo_res[i](geo_skips[i]),
                        h, self.inj_cap)
                    ratios["geo"] = round(r, 4)
                    inj = geo_inj
                    raw_inj, r = self._cap(self.raw_res[i](raw_skips[i]),
                                           h, self.inj_cap)
                    ratios["raw"] = round(r, 4)
                    inj = inj + raw_inj
                    films = []
                    for name, (dskips, _) in diag.items():
                        d_inj, r = self._cap(
                            self.diag_res[name][i](dskips[i]), h, self.inj_cap)
                        ratios[name] = round(r, 4)
                        inj = inj + d_inj
                        films.append(self.diag_film[name][i](dskips[i]))
                    total_r = float((inj.float().pow(2).mean().sqrt()
                                     / h.float().pow(2).mean().sqrt()
                                     .clamp_min(1e-6)).detach())
                    ratios["total_pre"] = round(total_r, 4)
                    ratios["cap_per_branch"] = self.inj_cap
                    self.last_inj_rms.append({"layer": i, **ratios})
                    h = h + inj
                    for film in films:
                        scale, shift = film.chunk(2, 1)
                        h = h * (1 + 0.1 * torch.tanh(scale)) + 0.1 * shift
                skips.append(h)
                h = self.pool(h)
            h = self.bot(h)
            if self.layer_on:
                injb, rb = self._cap(self.geo_gate_bot[0]
                                     * self.geo_res_bot(geo_bot), h,
                                     self.inj_cap)
                ratios = {"layer": "bot", "geo": round(rb, 4)}
                inj = injb
                films = []
                for name, (_, dbot) in diag.items():
                    d_inj, r = self._cap(self.diag_res[name + "_bot"](dbot),
                                         h, self.inj_cap)
                    ratios[name] = round(r, 4)
                    inj = inj + d_inj
                    films.append(self.diag_film[name + "_bot"](dbot))
                self.last_inj_rms.append(ratios)
                h = h + inj
                for film in films:
                    scale, shift = film.chunk(2, 1)
                    h = h * (1 + 0.1 * torch.tanh(scale)) + 0.1 * shift
                B, Cc, Hh, Ww = h.shape
                tok = h.flatten(2).transpose(1, 2).float()
                tok = self.bot_ln(tok)
                tok = tok - tok.mean(1, keepdim=True)
                yy, xx = torch.meshgrid(
                    torch.linspace(-1, 1, Hh, device=x.device),
                    torch.linspace(-1, 1, Ww, device=x.device), indexing="ij")
                xy = torch.stack([xx, yy], -1).reshape(1, -1, 2)
                tok_in = tok.clone()
                tok_in[..., :2] = tok_in[..., :2] + xy.to(tok.dtype)
                self.last_geo_tokens = tok
                reg = self.register[None].expand(B, -1, -1).float()
                q = self.reg_q(reg)
                k = self.reg_k(tok_in)
                v = self.reg_v(tok_in)
                qn = F.normalize(q.float(), dim=-1)
                kn = F.normalize(k.float(), dim=-1)
                scores = (qn @ kn.transpose(1, 2)) / 0.03
                attn_w = torch.softmax(scores, dim=-1)
                attn_out = self.reg_out(attn_w @ v)
                ent = -(attn_w.clamp_min(1e-9).log() * attn_w).sum(-1).mean()
                self.last_entropy = float(ent.detach()) / float(np.log(tok.shape[1]))
                h = h + attn_out.mean(1).view(B, Cc, 1, 1).to(h.dtype)
                scale, shift = self.pose_mlp(self.pose_feats(x)).chunk(2, 1)
                h = h * (1 + scale.view(B, Cc, 1, 1).to(h.dtype)) \
                    + shift.view(B, Cc, 1, 1).to(h.dtype)
            for up, dec, sk in zip(self.up, self.dec, reversed(skips)):
                h = dec(torch.cat([up(h), sk], 1))
            gen = torch.sigmoid(self.head(h))
            self.last_gen = gen
            return obs * x[:, :3] + (1 - obs) * gen

    return F2UNet()


def hole_boundary_masks(torch, x, w):
    obs = x[:, 3:4]
    hole = (1 - obs) * (w > 0).float()
    dil = torch.nn.functional.max_pool2d(obs, 15, stride=1, padding=7)
    ero = -torch.nn.functional.max_pool2d(-obs, 15, stride=1, padding=7)
    band = ((dil > 0) & (ero == 0)).float() * (w > 0).float()
    return hole, band


def loss_fn(model, x, y, w, gw):
    import torch
    pred = model(x).float()
    hole, band = hole_boundary_masks(torch, x, w)
    w2 = w * (4.0 * hole + 2.0 * band) + 1e-4 * w
    err = (pred - y).abs()
    l1 = (err * w2).sum() / (w2.sum() * 3 + 1e-6)
    gx = (pred[..., 1:] - pred[..., :-1] - (y[..., 1:] - y[..., :-1])).abs()
    gy = (pred[..., 1:, :] - pred[..., :-1, :] - (y[..., 1:, :] - y[..., :-1, :])).abs()
    wx = torch.minimum(w2[..., 1:], w2[..., :-1]) * 0.5 * (gw[..., 1:] + gw[..., :-1])
    wy = torch.minimum(w2[..., 1:, :], w2[..., :-1, :]) * 0.5 * (gw[..., 1:, :] + gw[..., :-1, :])
    grad = (gx * wx).sum() / (wx.sum() * 3 + 1e-6) \
        + (gy * wy).sum() / (wy.sum() * 3 + 1e-6)
    nce = torch.zeros((), device=x.device)
    tok = getattr(model, "last_geo_tokens", None)
    if tok is not None and tok.shape[0] > 1 and model.layer_on \
            and model.ctrl.get("geo") == "correct":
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


# ---------------- diagnostics ----------------
def diagnostics(torch, cache, extra_dir, train_ids):
    torch.manual_seed(0)
    np.random.seed(0)
    ids = train_ids[:8]
    x, y, w, gw = make_batch(cache, extra_dir, ids, 1024, augment=False)
    out = {"criteria": "cosine<=0.95 target, 0.99+ no main train; gradient "
           "ratio 0.2-5.0; entropy<=0.95; overfit>=30%; far gap>=0.005",
           "model": "f2_diag3_on (all branches incl diagnostic-3)",
           "overfit_pool": "8 scenes, gradient/far bs4 (memory), overfit bs2"}
    torch.manual_seed(0)
    model = build_model(torch, True, True).cuda()
    model.eval()
    with torch.no_grad():
        obs, obs_rgb, geo_in, raw_in, prev, sem, inst, box = \
            model.branch_tensors(x)
        comp, unc = TR.complete_semantic(torch, sem.float())
        sem_in = torch.cat([comp, unc], 1)
        branches = {"geometry": (model.geo, geo_in), "raw": (model.raw, raw_in),
                    "semantic": (model.sem, sem_in),
                    "instance": (model.inst, inst), "actor_box": (model.box, box)}

        def far(t):
            return torch.roll(torch.roll(t, 1, 0), (256, 256), (2, 3))

        def cos_enc(enc, a):
            sa, ba = enc(a)
            sb, bb = enc(far(a))
            return [round(float(torch.nn.functional.cosine_similarity(
                p.flatten(1).float(), q.flatten(1).float(), dim=1).mean()), 5)
                for p, q in zip(sa + [ba], sb + [bb])]
        for name, (enc, t) in branches.items():
            out[name + "_cosine_per_scale"] = cos_enc(enc, t)
        out["prev_input_cosine"] = round(float(
            torch.nn.functional.cosine_similarity(
                prev.flatten(1).float(), far(prev).flatten(1).float(),
                dim=1).mean()), 5)
        out["cosine_max"] = max(
            [max(v) for k, v in out.items() if k.endswith("_per_scale")]
            + [out["prev_input_cosine"]])
    model.train()
    model.branch_dropout = 0.0
    # bs4 for gradient/far (bs8 fp32 with 6 encoders OOMs; cosine bs8 no_grad)
    x8, y8, w8, gw8 = x, y, w, gw
    x, y, w, gw = x[:4], y[:4], w[:4], gw[:4]
    loss, _, comps = loss_fn(model, x, y, w, gw)
    model.zero_grad()
    loss.backward()

    def gnorm(params):
        return sum(float(p.grad.float().pow(2).sum())
                   for p in params if p.grad is not None) ** 0.5
    g_trunk = gnorm(model.enc.parameters())
    out["gradient_trunk"] = round(g_trunk, 6)
    for name, enc in (("geometry", model.geo), ("raw", model.raw),
                      ("semantic", model.sem), ("instance", model.inst),
                      ("actor_box", model.box)):
        g = gnorm(enc.parameters())
        out["gradient_" + name] = round(g, 6)
        out["gradient_ratio_" + name + "_over_trunk"] = round(
            g / max(g_trunk, 1e-12), 4)
    out["attention_entropy_norm"] = comps["attn_entropy_norm"]
    out["inj_rms_ratios_diag"] = getattr(model, "last_inj_rms", [])
    model.eval()
    with torch.no_grad():
        p = model(x).float()
        tok_a = model.last_geo_tokens
        saved = dict(model.ctrl)
        for k in ("geo", "sem", "inst", "box"):
            model.ctrl[k] = "farshuffle"
        ps = model(x).float()
        tok_b = model.last_geo_tokens
        for k in ("geo", "sem", "inst", "box"):
            model.ctrl[k] = "remove"
        pr = model(x).float()
        model.ctrl = saved
        if tok_a is not None and tok_b is not None:
            out["adapter_output_cosine_correct_vs_farshuffle"] = round(float(
                torch.nn.functional.cosine_similarity(
                    tok_a.flatten(1).float(), tok_b.flatten(1).float(),
                    dim=1).mean()), 5)
        hole, band = hole_boundary_masks(torch, x, w)
        m = hole + band

        def ml1(a):
            return float(((a - y).abs() * m).sum() / (m.sum() * 3 + 1e-6))
        out["diag_hole_boundary_l1"] = round(ml1(p), 5)
        out["diag_farshuffle_gap"] = round(ml1(ps) - ml1(p), 5)
        out["diag_remove_gap"] = round(ml1(pr) - ml1(p), 5)
    del model
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    model = build_model(torch, True, True).cuda()
    model.branch_dropout = 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(24):
        idx = rng.integers(0, 8, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _, _ = loss_fn(model, x8[idx], y8[idx], w8[idx], gw8[idx])
        opt.zero_grad()
        l.backward()
        opt.step()
        losses.append(float(l.detach()))
    out["overfit_probe_8scene"] = {
        "loss_first": round(losses[0], 5), "loss_last": round(losses[-1], 5),
        "decrease_frac": round(1 - losses[-1] / max(losses[0], 1e-12), 4)}
    grad_keys = [k for k in out if k.startswith("gradient_ratio_")]
    out["gates"] = {
        "cosine_le_0.95": bool(out["cosine_max"] <= 0.95),
        "cosine_lt_0.99_main_train_allowed": bool(out["cosine_max"] < 0.99),
        "gradient_ratios_0.2_5": {k: bool(0.2 <= out[k] <= 5.0)
                                   for k in grad_keys},
        "entropy_le_0.95": bool((out["attention_entropy_norm"] or 9) <= 0.95),
        "overfit_ge_30pct": bool(
            out["overfit_probe_8scene"]["decrease_frac"] >= 0.30),
        "far_gap_ge_0.005": bool(out["diag_farshuffle_gap"] >= 0.005),
        "centering_order": "LayerNorm->centering->xy, content tokens only",
        "init": "non-zero std0.05 (zero-init forbidden)",
        "inj_cap_per_branch": INJ_CAP}
    print("DIAGNOSTICS", json.dumps(out), flush=True)
    del model
    torch.cuda.empty_cache()
    return out


# ---------------- training ----------------
def train_arm(torch, arm, use_diag, layer_on, geo_ctrl, jobs, cache,
              extra_dir, out, steps=1500):
    ckpt = os.path.join(out, arm + ".pt")
    torch.manual_seed(0)
    np.random.seed(0)
    train_ids = [f"{r}_frame_{i:06d}" for s_, r, i in jobs if s_ == "train"]
    hold_ids = [f"{r}_frame_{i:06d}" for s_, r, i in jobs if s_ == "holdout"]
    model = build_model(torch, use_diag, layer_on).cuda()
    model.ctrl["geo"] = geo_ctrl
    if geo_ctrl != "correct":
        model.branch_dropout = 0.0
    if os.path.isfile(ckpt):
        d = torch.load(ckpt, map_location="cuda")
        if d.get("hist") and d["hist"][-1].get("step", 0) >= steps:
            model.load_state_dict(d["model"])
            print(arm, "RESUME checkpoint skip training", flush=True)
            return model, d.get("hist", [])

    def holdout():
        model.eval()
        sums = {"correct": 0.0, "geo_far": 0.0, "diag_far": 0.0,
                "prev_far": 0.0, "raw_gen": 0.0}
        den = 0.0
        far_bins = {}
        saved = dict(model.ctrl)
        with torch.no_grad():
            for pid in hold_ids:
                x, y, w, gw = make_batch(cache, extra_dir, [pid], 1024,
                                         augment=False)
                hole, band = hole_boundary_masks(torch, x, w)
                m = (hole + band).clamp(max=1)
                preds = {}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model.ctrl = dict(saved)
                    preds["correct"] = model(x).float()
                    sums["raw_gen"] += float(
                        ((model.last_gen.float() - y).abs() * m).sum())
                    for tag, keys in (("geo_far", ["geo"]),
                                      ("diag_far", ["sem", "inst", "box"]),
                                      ("prev_far", ["prev"])):
                        model.ctrl = dict(saved)
                        for k in keys:
                            model.ctrl[k] = "farshuffle"
                        preds[tag] = model(x).float()
                    model.ctrl = dict(saved)
                for tag, pr in preds.items():
                    sums[tag] += float(((pr - y).abs() * m).sum())
                den += float(m.sum()) * 3
                hh, ww = hole.shape[-2:]
                yy, xx = np.mgrid[0:hh, 0:ww]
                rad = np.sqrt((xx - ww / 2) ** 2 + (yy - hh / 2) ** 2) * 0.01953
                err = (preds["correct"] - y).abs().mean(1)[0].cpu().numpy()
                hm = hole[0, 0].cpu().numpy() > 0
                for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 99)):
                    sel = hm & (rad >= lo) & (rad < hi)
                    if sel.any():
                        a, b = far_bins.get(f"{lo}-{hi}m", (0.0, 0))
                        far_bins[f"{lo}-{hi}m"] = (a + float(err[sel].sum()),
                                                   b + int(sel.sum()))
        model.train()
        base = sums["correct"] / max(den, 1)
        return {"holdout_hole_boundary_l1": round(base, 5),
                "holdout_geo_farshuffle_gap": round(
                    sums["geo_far"] / max(den, 1) - base, 5),
                "holdout_diag3_farshuffle_gap": round(
                    sums["diag_far"] / max(den, 1) - base, 5) if use_diag else None,
                "holdout_prev_farshuffle_gap": round(
                    sums["prev_far"] / max(den, 1) - base, 5),
                "holdout_raw_gen_hole_boundary_l1": round(
                    sums["raw_gen"] / max(den, 1), 5),
                "far_hole_l1_by_radius": {k: round(a / max(b, 1), 5)
                                          for k, (a, b) in sorted(far_bins.items())}}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0)
    hist = []
    t0 = time.time()
    print(arm, "train", len(train_ids), "hold", len(hold_ids),
          "use_diag", use_diag, "layer_on", layer_on, "geo_ctrl", geo_ctrl,
          "steps", steps, flush=True)
    for step in range(1, steps + 1):
        ids = [train_ids[i] for i in rng.integers(0, len(train_ids), 4)]
        x, y, w, gw = make_batch(cache, extra_dir, ids, 1024, augment=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, comps = loss_fn(model, x, y, w, gw)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step in (1, 10, 100) or step % 500 == 0 or step == steps:
            free, _ = torch.cuda.mem_get_info()
            print(arm, "step", step, "loss", round(float(loss.detach()), 5),
                  "l1_hole", comps["l1_hole"], "vram_free_mib", free // 2**20,
                  "sec", round(time.time() - t0, 1), flush=True)
            if free < 6144 * 1024 * 1024:
                raise RuntimeError(f"VRAM guard free {free//2**20}MiB")
        if step % 500 == 0 or step == steps:
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1), **comps, **holdout()}
            hist.append(row)
            print(arm, row, flush=True)
            torch.save({"model": model.state_dict(), "arm": arm, "hist": hist},
                       ckpt)
    return model, hist


# ---------------- evaluation (own, extended channels) ----------------
def predict_extended(model, torch, prep, chans, extra_u8):
    x9, harm = C.make_input_res(prep["col_a"], prep["obs_a"], prep["cnt_a"],
                                bool(prep["rain"]))
    x = np.concatenate([x9, chans], -1)
    extra = (extra_u8.astype(np.float32) / 255.0).repeat(2, 0).repeat(2, 1)
    for c in (6, 7, 11, 12, 15, 16):
        extra[..., c] = extra[..., c] * 2 - 1
    x = np.concatenate([x, extra], -1)
    with torch.no_grad():
        xt = torch.as_tensor(x.transpose(2, 0, 1)[None], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xt).float()
        pred = pred[0].cpu().numpy().transpose(1, 2, 0)
    return np.clip(pred * 255.0, 0, 255), harm


def evaluate_all_f2(models, torch, prep_out, extra_dir, extra_info):
    rows = []
    finals = {arm: {} for arm in models}
    infer = {arm: [] for arm in models}
    for run, idx in S.EVAL15 + S.DISP:
        pid = f"{run}_frame_{idx:06d}"
        prep = dict(np.load(os.path.join(prep_out, "eval_prep1920",
                                         pid + ".npz")))
        chans = C.load_chan(prep_out, pid)
        extra_u8, diag_valid = load_extra(extra_dir, pid)
        gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H)
        arms = {}
        base_final = C.apply_ego1920(prep["base"].copy())
        arms["base_harmonic"] = C.metrics_both(base_final, gt, prep["hole"])
        harm = C.fast_harmonic_res(prep["col_a"], prep["obs_a"])
        if bool(prep["rain"]):
            atlas_base = base_final
        else:
            atlas_base = C.apply_ego1920(S.apply_atlas(
                prep["base"], harm, prep["gx"], prep["gy"], prep["gvalid"]))
        arms["base_atlas1536_rainfb"] = C.metrics_both(
            atlas_base, gt, prep["hole"])
        for arm, model in models.items():
            model.eval()
            t0 = time.perf_counter()
            pred, harm2 = predict_extended(model, torch, prep, chans, extra_u8)
            infer[arm].append(time.perf_counter() - t0)
            for variant, atlas in C.composite_res(prep, pred, harm2).items():
                img = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                    prep["gy"], prep["gvalid"])
                final = C.apply_ego1920(img)
                arms[f"{arm}_{variant}"] = C.metrics_both(
                    final, gt, prep["hole"])
                if variant == "unet_fixed":
                    fb = base_final if bool(prep["rain"]) else final
                    arms[f"{arm}_unet_fixed_rainfb"] = C.metrics_both(
                        fb, gt, prep["hole"])
                    if pid in S.REP or run == "town10_disp":
                        finals[arm][pid] = fb
        rows.append({"id": pid, "run": run, "index": idx,
                     "rain": bool(prep["rain"]), "diag_valid": diag_valid,
                     "arms": arms})
        print("eval", pid, "diag_valid", diag_valid,
              {a: arms[a + "_unet_fixed_rainfb"]["ssim_gt"]
               for a in list(models)[:6]}, flush=True)
    agg = C.aggregate_res(rows)
    # rep13 aligned subset (exclude town12_clear/cloudy misaligned runs)
    sub = [r for r in rows if (r["run"], r["index"]) in set(S.EVAL15)
           and r["run"] not in EXCLUDE_RUNS]
    rep13 = {}
    for a in sub[0]["arms"]:
        rep13[a] = {
            "ssim_gt": round(float(np.mean(
                [r["arms"][a]["ssim_gt"] for r in sub])), 4),
            "edge_f1_gt": round(float(np.mean(
                [r["arms"][a]["edge_f1_gt"] for r in sub])), 4)}
    agg["rep13_aligned"] = {"n": len(sub), "arms": rep13}
    media = {arm: {"infer_sec": round(float(np.mean(v)), 4)}
             for arm, v in infer.items()}
    return rows, agg, finals, media


def make_media(finals, prep_out, out):
    rows = []
    for pid in S.REP:
        run, idx = pid.rsplit("_frame_", 1)
        gt = RR.load_gt_wh(run, int(idx), C.RENDER_W, C.RENDER_H)
        items = [(gt, "GT1920up"),
                 (finals["f2_main_on"][pid], "f2_main_on"),
                 (finals["f2_diag3_on"][pid], "f2_diag3_on_assumption")]
        cells = [S.label(np.asarray(Image.fromarray(im).resize(
            (512, 288), Image.LANCZOS)), f"{pid} {tag}")
            for im, tag in items]
        rows.append(np.hstack(cells))
    contact = os.path.join(out, "contact_f2_diag3.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    fdir = os.path.join(out, "frames_gt_vs_f2diag3")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H)
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(gt).resize((512, 288))), "GT"),
            S.label(np.asarray(Image.fromarray(
                finals["f2_diag3_on"][pid]).resize((512, 288))),
                "f2_diag3_on")])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(out, "gt_vs_f2diag3.mp4")
    r = subprocess.run([FFMPEG, "-y", "-framerate", "10", "-i",
                        os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", video],
                       check=False, capture_output=True, text=True)
    return {"contact": contact, "video": video, "ffmpeg_rc": r.returncode,
            "ffmpeg_err_tail": r.stderr[-500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--prep-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    prep_out, out = os.path.abspath(args.prep_out), os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    extra_dir = os.path.join(out, "extra_maps")
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": prep_out, "median_out": "", "stage2_out": "",
           "ffmpeg": FFMPEG, "g_img": ""}
    U._init(cfg)
    C.CFG.update(cfg)
    import torch
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "total", total // 2**20,
          "free_frac", round(free / total, 3), flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule free<30%")
    jobs_all = U.select_frames()
    jobs = [j for j in jobs_all if j[1] not in EXCLUDE_RUNS]
    dropped = [j for j in jobs_all if j[1] in EXCLUDE_RUNS]
    print("jobs", len(jobs), "dropped_excluded_run_frames", len(dropped),
          dropped, flush=True)
    if args.smoke:
        jobs = jobs[:12]
    cache, used_jobs, skipped = C.load_train_cache(jobs, workers=2)
    print("cache", len(cache), "skipped", len(skipped), flush=True)
    train_pids = [f"{r}_frame_{i:06d}" for s_, r, i in used_jobs]
    eval_pids = [f"{r}_frame_{i:06d}" for r, i in S.EVAL15 + S.DISP]
    extra_info = build_extra_maps(
        train_pids if args.smoke else train_pids + eval_pids, cfg, extra_dir)
    n_valid = sum(v["diag_valid"] for v in extra_info.values())
    print("extra_maps", len(extra_info), "diag_valid", n_valid, flush=True)
    with open(os.path.join(out, "extra_maps_info.json"), "w") as f:
        json.dump(extra_info, f, ensure_ascii=False, indent=1)
    train_ids = [f"{r}_frame_{i:06d}" for s_, r, i in used_jobs
                 if s_ == "train"]
    diag = diagnostics(torch, cache, extra_dir, train_ids)
    if diag["cosine_max"] >= 0.99:
        raise RuntimeError("LESSON GATE: cosine>=0.99 main train forbidden")
    if args.smoke:
        model, hist = train_arm(torch, "f2_diag3_on", True, True, "correct",
                                used_jobs, cache, extra_dir, out, steps=3)
        print("SMOKE_OK hist", hist, flush=True)
        return
    models, results = {}, {}
    for arm, use_diag, layer_on, geo_ctrl in ARMS:
        model, hist = train_arm(torch, arm, use_diag, layer_on, geo_ctrl,
                                used_jobs, cache, extra_dir, out,
                                steps=args.steps)
        models[arm] = model
        results[arm] = {"steps": args.steps, "use_diag3_assumption": use_diag,
                        "layer_on": layer_on, "geo_ctrl": geo_ctrl,
                        "hist": hist, "final": hist[-1] if hist else {}}
        print("ARM TRAIN DONE", arm, results[arm]["final"], flush=True)
    del cache
    # counterfactuals from diag3_on + main prev
    cf_specs = []
    for branch in ("sem", "inst", "box"):
        for mode in ("remove", "farshuffle", "perturb"):
            cf_specs.append((f"cf_diag3_{branch}_{mode}", "f2_diag3_on",
                             {branch: mode}))
    cf_specs += [
        ("cf_diag3_all_remove", "f2_diag3_on",
         {"sem": "remove", "inst": "remove", "box": "remove"}),
        ("cf_diag3_all_farshuffle", "f2_diag3_on",
         {"sem": "farshuffle", "inst": "farshuffle", "box": "farshuffle"}),
        ("cf_diag3_geo_remove", "f2_diag3_on", {"geo": "remove"}),
        ("cf_diag3_geo_farshuffle", "f2_diag3_on", {"geo": "farshuffle"}),
        ("cf_diag3_prev_remove", "f2_diag3_on", {"prev": "remove"}),
        ("cf_diag3_prev_farshuffle", "f2_diag3_on", {"prev": "farshuffle"}),
        ("cf_main_prev_remove", "f2_main_on", {"prev": "remove"}),
        ("cf_main_prev_farshuffle", "f2_main_on", {"prev": "farshuffle"}),
    ]
    for name, src, ctrl in cf_specs:
        m = copy.deepcopy(models[src])
        m.ctrl.update(ctrl)
        m.branch_dropout = 0.0
        models[name] = m
    cfg["data"] = os.path.abspath(args.eval_data)
    U._init(cfg)
    C.CFG.update(cfg)
    S._pose_cache.clear()
    rows, agg, finals, media = evaluate_all_f2(models, torch, prep_out,
                                               extra_dir, extra_info)
    hb = TM.hole_boundary(finals, prep_out)

    def rep13(arm):
        return agg["rep13_aligned"]["arms"][arm + "_unet_fixed_rainfb"]["ssim_gt"]

    def rep15(arm):
        return agg["eval15"]["arms"][arm + "_unet_fixed_rainfb"]["ssim_gt"]

    def disp50(arm):
        return agg["disp50"]["arms"][arm + "_unet_fixed_rainfb"]["ssim_gt"]
    evidence = {}
    for branch in ("sem", "inst", "box"):
        evidence[branch] = {
            "fusion_rep13": rep13("f2_diag3_on"),
            "remove_rep13": rep13(f"cf_diag3_{branch}_remove"),
            "farshuffle_rep13": rep13(f"cf_diag3_{branch}_farshuffle"),
            "perturb_rep13": rep13(f"cf_diag3_{branch}_perturb"),
            "evidence": bool(rep13("f2_diag3_on")
                             > rep13(f"cf_diag3_{branch}_remove")
                             and rep13("f2_diag3_on")
                             > rep13(f"cf_diag3_{branch}_farshuffle"))}
    evidence["diag3_all"] = {
        "fusion_rep13": rep13("f2_diag3_on"),
        "remove_rep13": rep13("cf_diag3_all_remove"),
        "farshuffle_rep13": rep13("cf_diag3_all_farshuffle"),
        "evidence": bool(rep13("f2_diag3_on") > rep13("cf_diag3_all_remove")
                         and rep13("f2_diag3_on")
                         > rep13("cf_diag3_all_farshuffle"))}
    evidence["geometry_main_train_arms"] = {
        "fusion_rep15": rep15("f2_main_on"),
        "remove_train_rep15": rep15("f2_geo_remove_on"),
        "farshuffle_train_rep15": rep15("f2_geo_farshuffle_on"),
        "evidence": bool(rep15("f2_main_on") > rep15("f2_geo_remove_on")
                         and rep15("f2_main_on")
                         > rep15("f2_geo_farshuffle_on"))}
    summary = {
        "experiment": "F2 + diagnostic-3 real-vehicle-assumption (sub1)",
        "assumption_label": ("diagnostic-3 (semantic/instance/actor box) "
                             "assumed obtainable in real vehicle (Lee "
                             "2027-01-02 20:36); assumption-based result, "
                             "mainline judged on f2_main arms separately"),
        "condition": ("atlas1536 +-15m render1920x1080; observed fixed "
                      "rainfb, ego separate; hole harmonic/feather REMOVED; "
                      "prev observed-atlas ego-warp hint + noise mix into "
                      "generator trunk start only (not adapter, not prev "
                      "generated screen - labelled limitation); geometry "
                      "spatial-channel injection cap0.25/branch; diag3 "
                      "dedicated spatial encoders (sem completed+unc, "
                      "instance atlas768 projection hash/boundary, actor "
                      "box atlas768 footprint raster); layer ON=all layers"
                      "+bot, OFF=stem-scale only; branch dropout0.10; "
                      "1500 steps bs4 crop1024 seed0 ckpt500; no flip-TTA"),
        "resolution_labels": ("supervision atlas1536, render1920x1080, "
                              "generation crop1024 atlas (not native1920), "
                              "semantic 960x540/cam->atlas1536, instance/"
                              "box/prev atlas768 upsampled, depth 960x540/cam"),
        "alignment": {"excluded_runs": sorted(EXCLUDE_RUNS),
                      "dropped_train_frames": len(dropped),
                      "extra_maps": len(extra_info),
                      "diag_valid_frames": n_valid,
                      "note": "sub1 caches only, no sub2 mixing; rep13_aligned "
                              "primary for diag arms"},
        "diagnostics": diag, "arms": results, "agg": agg, "media": media,
        "hole_boundary": hb, "evidence": evidence,
        "gate": {"rep15_gate": 0.6330,
                 "f2_main_on_rep15": rep15("f2_main_on"),
                 "f2_main_off_rep15": rep15("f2_main_off"),
                 "f2_diag3_on_rep13_aligned": rep13("f2_diag3_on"),
                 "f2_diag3_off_rep13_aligned": rep13("f2_diag3_off"),
                 "f2_main_on_disp50": disp50("f2_main_on"),
                 "f2_diag3_on_disp50": disp50("f2_diag3_on"),
                 "edge_ret_main_on": agg["eval15"]["arms"]
                 ["f2_main_on_unet_fixed_rainfb"]["edge_ret"],
                 "edge_ret_diag3_on": agg["eval15"]["arms"]
                 ["f2_diag3_on_unet_fixed_rainfb"]["edge_ret"]},
        "evidence_rule": "fusion>remove AND fusion>farshuffle only",
    }
    path = os.path.join(out, "summary_f2_diag3.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for arm in models:
        print(arm, "rep15", rep15(arm), "rep13", rep13(arm),
              "disp50", disp50(arm), hb.get(arm), flush=True)
    print("EVIDENCE", json.dumps(evidence), flush=True)
    try:
        mf = make_media(finals, prep_out, out)
        print("MEDIA", mf, flush=True)
    except Exception as e:
        print("MEDIA_FAILED_NONFATAL", repr(e), flush=True)
    print("DONE", path, flush=True)


if __name__ == "__main__":
    main()
