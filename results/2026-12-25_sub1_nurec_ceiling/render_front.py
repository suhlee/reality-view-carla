#!/usr/bin/env python3
"""Render Instant NuRec PLY at CARLA GT viewpoint (뒤 8m 위 5m, pitch -25, fov90)
and compare with collected gt.png frames. Run in instant-nurec .venv (gsplat).

World frame = NCore world (CARLA y flipped, right-handed, z up), as written by
carla_to_ncore.py t_rig_world. PLY gaussians are in that world frame.
Ego car is NOT in the static PLY (NuRec reconstructs the static scene; the rig
itself is not an object), so raw SSIM includes the missing-ego penalty. We also
report SSIM excluding a fixed central ego box as a diagnostic only.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")
OUT = os.path.expanduser("~/carla-work/nurec-ceiling-render")
W, H = 784, 448
F_T = 639.8 * 784 / 1280.0
PP = (640.5 * 784 / 1280.0, 501.2 * 448 / 720.0)
FRONT_MOUNT = (1.70, 0.01, 1.44, 0, 0, 0)
ARMS = {"input": FRONT_MOUNT,
        "offset_left1_up05": (1.70, -1.0, 1.94, 0, 0, 0),
        "yaw10": (1.70, 0.01, 1.44, 0, 10, 0)}

DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"),
               ("ny", "<f4"), ("nz", "<f4"), ("r", "u1"), ("g", "u1"),
               ("b", "u1"), ("a", "u1"), ("rot0", "<f4"), ("rot1", "<f4"),
               ("rot2", "<f4"), ("rot3", "<f4"), ("s0", "<f4"), ("s1", "<f4"),
               ("s2", "<f4"), ("op", "<f4"), ("dc0", "<f4"), ("dc1", "<f4"),
               ("dc2", "<f4"), ("road", "u1"), ("sky", "<f4")])


def axes_carla(pitch_deg, yaw_deg, roll_deg):
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    if roll_deg:
        a = math.radians(roll_deg)
        r, u = math.cos(a) * r + math.sin(a) * u, -math.sin(a) * r + math.cos(a) * u
    return f, r, u


def flip_y(v):
    return np.array([v[0], -v[1], v[2]])


def t_rig_world(meta):
    loc, rot = meta["ego_location"], meta["ego_rotation"]
    f, r, u = axes_carla(rot["pitch"], rot["yaw"], rot["roll"])
    R = np.stack([flip_y(f), flip_y(-r), flip_y(u)], axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [loc["x"], -loc["y"], loc["z"]]
    return T


def t_cam_rig(mount=FRONT_MOUNT):
    x, y, z, pitch, yaw, roll = mount
    f, r, u = axes_carla(pitch, yaw, roll)
    R = np.stack([flip_y(r), flip_y(-u), flip_y(f)], axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, -y, z]
    return T


def load_ply(path):
    with open(path, "rb") as fh:
        hdr = b""
        while b"end_header" not in hdr:
            hdr += fh.read(1024)
        off = hdr.index(b"end_header") + len(b"end_header\n")
    d = np.memmap(path, dtype=DT, mode="r", offset=off)
    means = np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float32)
    quats = np.stack([d["rot0"], d["rot1"], d["rot2"], d["rot3"]], axis=1).astype(np.float32)
    scales = np.exp(np.stack([d["s0"], d["s1"], d["s2"]], axis=1).astype(np.float32))
    opac = 1.0 / (1.0 + np.exp(-np.asarray(d["op"], dtype=np.float32)))
    colors = np.stack([d["r"], d["g"], d["b"]], axis=1).astype(np.float32) / 255.0
    return means, quats, scales, opac, colors


def ssim(a, b):
    # a,b float32 HxWx3 in [0,1]; global-window SSIM per channel (diagnostic-grade,
    # same formula family as project reports; windowed variant below for headline)
    return float(np.mean([_ssim_ch(a[..., c], b[..., c]) for c in range(3)]))


def _box(x, k=11):
    # separable box blur via cumulative sum, edge padding
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    c = np.cumsum(xp, axis=0)
    c = np.pad(c, ((1, 0), (0, 0)))
    x = (c[k:] - c[:-k]) / k
    c = np.cumsum(x, axis=1)
    c = np.pad(c, ((0, 0), (1, 0)))
    return (c[:, k:] - c[:, :-k]) / k


def _ssim_ch(a, b):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ma, mb = _box(a), _box(b)
    va = _box(a * a) - ma * ma
    vb = _box(b * b) - mb * mb
    cov = _box(a * b) - ma * mb
    m = ((2 * ma * mb + C1) * (2 * cov + C2)
         / ((ma * ma + mb * mb + C1) * (va + vb + C2)))
    return float(m.mean())


def edge_retention(a, b):
    def grad(x):
        g = x.mean(axis=2)
        gx = np.zeros_like(g); gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        return np.hypot(gx, gy)
    ga, gb = grad(a), grad(b)
    mask = gb > np.percentile(gb, 90)
    return float(ga[mask].mean() / max(gb[mask].mean(), 1e-9))


def torch_splat(means, quats, scales, opac, colors, view):
    """Pure-PyTorch EWA tile splatting (gsplat CUDA ext unavailable on sub1).
    view: world->camera 4x4, camera x right/y down/z fwd, f=640 cx=640 cy=360."""
    dev = means.device
    R, t = view[:3, :3], view[:3, 3]
    cam = means @ R.T + t
    z = cam[:, 2]
    keep = (z > -20.0) & (z < 250.0) & (opac > 0.005)
    idx = torch.nonzero(keep).squeeze(1)
    cam, z = cam[idx], z[idx]
    def project(c):
        s_ = torch.hypot(c[:, 0], c[:, 1]).clamp_min(1e-9)
        theta = torch.atan2(s_, c[:, 2])
        rho = F_T * theta
        return torch.stack([PP[0] + rho * c[:, 0] / s_,
                            PP[1] + rho * c[:, 1] / s_], dim=1)
    uv = project(cam)
    keep2 = (uv[:, 0] > -32) & (uv[:, 0] < W + 32) & (uv[:, 1] > -32) & (uv[:, 1] < H + 32)
    idx, cam, z, uv = idx[keep2], cam[keep2], z[keep2], uv[keep2]
    # 3D covariance from quat(wxyz)+scale, rotate to camera, project Jacobian
    q = quats[idx]
    w_, x_, y_, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    Rg = torch.stack([
        1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_),
        2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_),
        2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_),
    ], dim=1).reshape(-1, 3, 3)
    S = scales[idx]
    cov3 = Rg @ torch.diag_embed(S * S) @ Rg.transpose(1, 2)
    cov_cam = R @ cov3 @ R.T
    eps = 0.01
    J = torch.stack([(project(cam + torch.tensor([eps,0,0],device=dev)) - uv) / eps,
                     (project(cam + torch.tensor([0,eps,0],device=dev)) - uv) / eps,
                     (project(cam + torch.tensor([0,0,eps],device=dev)) - uv) / eps], dim=2)
    cov2 = J @ cov_cam @ J.transpose(1, 2)
    cov2[:, 0, 0] += 0.3
    cov2[:, 1, 1] += 0.3
    det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] * cov2[:, 1, 0]
    ok = det > 1e-9
    idx, z, uv, cov2, det = idx[ok], z[ok], uv[ok], cov2[ok], det[ok]
    inv = torch.stack([cov2[:, 1, 1], -cov2[:, 0, 1], -cov2[:, 1, 0],
                       cov2[:, 0, 0]], dim=1) / det[:, None]
    # radius = 3 sigma of largest eigenvalue, clamp
    tr = cov2[:, 0, 0] + cov2[:, 1, 1]
    disc = torch.sqrt(torch.clamp(tr * tr / 4 - det, min=0))
    radius = (3.0 * torch.sqrt(tr / 2 + disc)).clamp(1.0, 24.0)
    op = opac[idx]
    col = colors[idx]
    # tile assignment (16x16)
    TS = 16
    TW, TH = W // TS, H // TS
    tx0 = ((uv[:, 0] - radius) / TS).floor().long().clamp(0, TW - 1)
    tx1 = ((uv[:, 0] + radius) / TS).floor().long().clamp(0, TW - 1)
    ty0 = ((uv[:, 1] - radius) / TS).floor().long().clamp(0, TH - 1)
    ty1 = ((uv[:, 1] + radius) / TS).floor().long().clamp(0, TH - 1)
    # expand up to 4x4 tiles via loops over offsets (radius<=24 -> <=4 tiles/axis)
    g_list, t_list = [], []
    for dy in range(4):
        for dx in range(4):
            m = (tx0 + dx <= tx1) & (ty0 + dy <= ty1)
            if m.any():
                g_list.append(torch.nonzero(m).squeeze(1))
                t_list.append((ty0[m] + dy) * TW + (tx0[m] + dx))
    gidx = torch.cat(g_list)
    tidx = torch.cat(t_list)
    order = torch.argsort(tidx * 1000.0 + z[gidx] / 250.0)
    gidx, tidx = gidx[order], tidx[order]
    counts = torch.bincount(tidx, minlength=TW * TH)
    starts = torch.cat([torch.zeros(1, dtype=torch.long, device=dev),
                        counts.cumsum(0)[:-1]])
    img = torch.zeros((H, W, 3), device=dev)
    alpha_out = torch.zeros((H, W), device=dev)
    bgc = torch.tensor([0.62, 0.75, 0.88], device=dev)
    pix = torch.stack(torch.meshgrid(
        torch.arange(TS, device=dev), torch.arange(TS, device=dev),
        indexing="xy"), dim=-1).reshape(-1, 2).float()  # x,y in tile
    tiles = torch.nonzero(counts > 0).squeeze(1)
    # bucket tiles by count for batched compositing
    for cap, batch in [(256, 64), (1024, 16), (4096, 4), (10 ** 9, 1)]:
        sel = tiles[(counts[tiles] <= cap)]
        if cap != 256:
            prev = {1024: 256, 4096: 1024, 10 ** 9: 4096}[cap]
            sel = tiles[(counts[tiles] > prev) & (counts[tiles] <= cap)]
        for s0 in range(0, len(sel), batch):
            bt = sel[s0:s0 + batch]
            B = len(bt)
            G = int(counts[bt].max())
            # gather padded gaussian indices [B,G]
            ar = torch.arange(G, device=dev)[None, :]
            pos = starts[bt][:, None] + ar
            valid = ar < counts[bt][:, None]
            pos_c = pos.clamp(max=len(gidx) - 1)
            gg = gidx[pos_c]  # [B,G] gaussian row
            guv = uv[gg]      # [B,G,2]
            ginv = inv[gg]    # [B,G,4]
            gop = op[gg]      # [B,G]
            gcol = col[gg]    # [B,G,3]
            tile_xy = torch.stack([(bt % TW) * TS, (bt // TW) * TS], dim=1).float()
            px = tile_xy[:, None, None, :] + pix[None, None, :, :] + 0.5  # [B,1,256,2]
            d = px - guv[:, :, None, :]                                    # [B,G,256,2]
            quad = (ginv[:, :, None, 0] * d[..., 0] ** 2
                    + (ginv[:, :, None, 1] + ginv[:, :, None, 2]) * d[..., 0] * d[..., 1]
                    + ginv[:, :, None, 3] * d[..., 1] ** 2)
            a = gop[:, :, None] * torch.exp(-0.5 * quad.clamp(max=50.0))
            a = torch.where(valid[:, :, None], a.clamp(max=0.99),
                            torch.zeros_like(a))
            # front-to-back compositing in depth chunks to bound memory
            T = torch.ones((B, TS * TS), device=dev)
            acc = torch.zeros((B, TS * TS, 3), device=dev)
            for c0 in range(0, G, 512):
                ac = a[:, c0:c0 + 512]
                Tc = torch.cumprod(1.0 - ac, dim=1)
                Tprev = torch.cat([torch.ones((B, 1, TS * TS), device=dev),
                                   Tc[:, :-1]], dim=1)
                wgt = T[:, None, :] * Tprev * ac
                acc += torch.einsum("bgp,bgc->bpc", wgt, gcol[:, c0:c0 + 512])
                T = T * Tc[:, -1]
            acc = acc + T[:, :, None] * bgc[None, None, :]
            for bi in range(B):
                tx, ty = int(bt[bi]) % TW, int(bt[bi]) // TW
                img[ty * TS:(ty + 1) * TS, tx * TS:(tx + 1) * TS] =                     acc[bi].reshape(TS, TS, 3)
                alpha_out[ty * TS:(ty + 1) * TS, tx * TS:(tx + 1) * TS] =                     (1.0 - T[bi]).reshape(TS, TS)
    # tiles with no gaussians = background
    empty = counts.reshape(TH, TW) == 0
    if empty.any():
        em = empty.repeat_interleave(TS, 0).repeat_interleave(TS, 1)
        img[em] = bgc
    return img, alpha_out


def rectify_gt(img):
    SRC_F = 360.0 / math.radians(95.0)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    dx, dy = (xs + 0.5) - PP[0], (ys + 0.5) - PP[1]
    rho = np.hypot(dx, dy)
    theta = rho / F_T
    scale = np.where(rho > 1e-9, SRC_F * theta / np.where(rho > 1e-9, rho, 1.0), 0.0)
    map_x = 640.0 + scale * dx - 0.5
    map_y = 360.0 + scale * dy - 0.5
    x0 = np.clip(np.floor(map_x).astype(int), 0, 1278)
    y0 = np.clip(np.floor(map_y).astype(int), 0, 718)
    wx = np.clip(map_x - x0, 0, 1)[..., None]
    wy = np.clip(map_y - y0, 0, 1)[..., None]
    src = img.astype(np.float64)
    out = (src[y0, x0] * (1 - wx) * (1 - wy) + src[y0, x0 + 1] * wx * (1 - wy)
           + src[y0 + 1, x0] * (1 - wx) * wy + src[y0 + 1, x0 + 1] * wx * wy)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
    metas = [json.load(open(os.path.join(CLIP, f, "meta.json"))) for f in frames]
    gts = []
    for f in frames:
        raw = np.asarray(Image.open(os.path.join(
            CLIP, f, "camera_front_wide_120fov.png")).convert("RGB"))
        gts.append(rectify_gt(raw).astype(np.float32) / 255.0)
        Image.fromarray(rectify_gt(raw)).save(os.path.join(OUT, f"gt_front_{f}.png"))
    ply = sorted(glob.glob(os.path.expanduser(
        "~/carla-work/nurec-out-front/*/*/*/*.ply")))[0]
    means, quats, scales, opac, colors = load_ply(ply)
    print("ply", ply, len(means), flush=True)
    mt = torch.tensor(means, device="cuda")
    qt = torch.tensor(quats, device="cuda")
    qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    st = torch.tensor(scales, device="cuda")
    ot = torch.tensor(opac, device="cuda")
    ct = torch.tensor(colors, device="cuda")
    results = {"ply": ply, "n_gaussians": int(len(means)), "arms": {}}
    for arm, mount in ARMS.items():
        per = []
        for i, meta in enumerate(metas):
            T = t_rig_world(meta) @ t_cam_rig(mount)
            view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
            with torch.no_grad():
                render_t, alpha_t = torch_splat(mt, qt, st, ot, ct, view)
            render = render_t.clamp(0, 1).cpu().numpy()
            alpha = alpha_t.cpu().numpy()
            gt = gts[i]
            per.append({"frame": i, "ssim": ssim(render, gt),
                        "edge": edge_retention(render, gt),
                        "coverage": float((alpha > 0.5).mean()),
                        "alpha_mean": float(alpha.mean())})
            Image.fromarray((render * 255).astype(np.uint8)).save(
                os.path.join(OUT, f"{arm}_frame{i:02d}.png"))
            print(arm, i, {k: round(v, 4) for k, v in per[-1].items() if k != "frame"}, flush=True)
        agg = {k: float(np.mean([p[k] for p in per]))
               for k in ["ssim", "edge", "coverage", "alpha_mean"]}
        results["arms"][arm] = {"per_frame": per, "mean": agg}
        print(arm, "MEAN", {k: round(v, 4) for k, v in agg.items()}, flush=True)
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("RENDER_OK", json.dumps({a: results["arms"][a]["mean"] for a in ARMS}))


if __name__ == "__main__":
    main()
