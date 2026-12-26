#!/usr/bin/env python3
"""NuRec PLY 전면 핀홀 렌더 (front mount 1.70,0.01,1.44 pitch0, 1280x720 f640).
후방 GT 렌더와 같은 torch_splat 렌더러. GT는 전면 어안(등거리 190도)을
같은 핀홀 기하로 정확히 재투영한 이미지. 검증4x18."""
import argparse, glob, json, math, os, sys
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
import render_gt as R

FRONT_MOUNT = (1.70, 0.01, 1.44, 0.0, 0.0, 0.0)
SRC_F = (720 / 2.0) / math.radians(95.0)

def t_front_rig():
    x, y, z, pitch, yaw, roll = FRONT_MOUNT
    f, r, u = R.axes_carla(pitch, yaw, roll)
    Rm = np.stack([R.flip_y(r), R.flip_y(-u), R.flip_y(f)], axis=1)
    T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = [x, -y, z]
    return T

def rectify_front_gt(img):
    """등거리 어안 1280x720 -> 핀홀 f640 cx640 cy360, bilinear."""
    ys, xs = np.mgrid[0:720, 0:1280].astype(np.float64)
    dx, dy = xs + 0.5 - 640.0, ys + 0.5 - 360.0
    rho = np.hypot(dx, dy)
    theta = np.arctan(rho / 640.0)
    scale = np.where(rho > 1e-9, SRC_F * theta / np.where(rho > 1e-9, rho, 1.0), 0.0)
    mx, my = 640.0 + scale * dx - 0.5, 360.0 + scale * dy - 0.5
    x0 = np.clip(np.floor(mx).astype(int), 0, 1278)
    y0 = np.clip(np.floor(my).astype(int), 0, 718)
    wx = np.clip(mx - x0, 0, 1)[..., None]; wy = np.clip(my - y0, 0, 1)[..., None]
    src = img.astype(np.float64)
    out = (src[y0, x0] * (1 - wx) * (1 - wy) + src[y0, x0 + 1] * wx * (1 - wy)
           + src[y0 + 1, x0] * (1 - wx) * wy + src[y0 + 1, x0 + 1] * wx * wy)
    return np.clip(out, 0, 255).astype(np.uint8)

def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return -10 * math.log10(mse) if mse > 0 else 99.0

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True)
ap.add_argument("--clip", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
ply = sorted(glob.glob(os.path.expanduser(a.ply)))[0]
frames = sorted(d for d in os.listdir(a.clip) if d.startswith("frame"))
metas = [json.load(open(os.path.join(a.clip, f, "meta.json"))) for f in frames]
means, quats, scales, opac, colors = R.load_ply(ply)
print(a.tag, ply, len(means), "gaussians", flush=True)
mt = torch.tensor(means, device="cuda"); qt = torch.tensor(quats, device="cuda")
qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
st = torch.tensor(scales, device="cuda"); ot = torch.tensor(opac, device="cuda")
ct = torch.tensor(colors, device="cuda")
per = []
for i, meta in enumerate(metas):
    gt_src = np.asarray(Image.open(os.path.join(
        a.clip, frames[i], "camera_front_wide_120fov.png")).convert("RGB"))
    gt_u8 = rectify_front_gt(gt_src)
    gt = gt_u8.astype(np.float32) / 255.0
    T = R.t_rig_world(meta) @ t_front_rig()
    view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        render_t, alpha_t = R.torch_splat(mt, qt, st, ot, ct, view)
    render = render_t.clamp(0, 1).cpu().numpy(); alpha = alpha_t.cpu().numpy()
    per.append({"frame": i, "ssim": R.ssim(render, gt),
                "psnr": psnr(render, gt),
                "edge": R.edge_retention(render, gt),
                "coverage": float((alpha > 0.5).mean()),
                "alpha_mean": float(alpha.mean())})
    Image.fromarray((render * 255).astype(np.uint8)).save(
        os.path.join(a.out, f"{a.tag}_frame{i:02d}.png"))
    Image.fromarray(gt_u8).save(os.path.join(a.out, f"{a.tag}_gt_frame{i:02d}.png"))
    print(a.tag, i, {k: round(v, 4) for k, v in per[-1].items() if isinstance(v, float)}, flush=True)
agg = {k: float(np.mean([p[k] for p in per])) for k in
       ["ssim", "psnr", "edge", "coverage", "alpha_mean"]}
res = {"tag": a.tag, "ply": ply, "n_gaussians": int(len(means)),
       "view": "front pinhole 1280x720 f640 mount(1.70,0.01,1.44,pitch0)",
       "per_frame": per, "mean": agg}
with open(os.path.join(a.out, f"{a.tag}_metrics.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print("FRONT_EVAL_OK", a.tag, json.dumps({k: round(v, 4) for k, v in agg.items()}))
