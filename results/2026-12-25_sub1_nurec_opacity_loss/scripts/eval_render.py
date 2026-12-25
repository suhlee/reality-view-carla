#!/usr/bin/env python3
"""Render one NuRec PLY at GT viewpoint for one pilot val clip, metrics vs gt.png.
Reuses torch_splat/ssim/edge from ~/carla-work/nurec-prep/render_gt.py (same
renderer as zero-shot 0.4430 measurement, for fair paired comparison)."""
import argparse, glob, json, os, sys
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
import render_gt as R

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True, help="PLY path or glob")
ap.add_argument("--clip", required=True, help=".../val01/clip00")
ap.add_argument("--out", required=True, help="output dir")
ap.add_argument("--tag", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
ply = sorted(glob.glob(os.path.expanduser(a.ply)))[0]
frames = sorted(d for d in os.listdir(a.clip) if d.startswith("frame"))
metas = [json.load(open(os.path.join(a.clip, f, "meta.json"))) for f in frames]
gts = [np.asarray(Image.open(os.path.join(a.clip, f, "gt.png")).convert("RGB"),
                  dtype=np.float32) / 255.0 for f in frames]
means, quats, scales, opac, colors = R.load_ply(ply)
print(a.tag, ply, len(means), "gaussians", flush=True)
mt = torch.tensor(means, device="cuda"); qt = torch.tensor(quats, device="cuda")
qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
st = torch.tensor(scales, device="cuda"); ot = torch.tensor(opac, device="cuda")
ct = torch.tensor(colors, device="cuda")
per = []
for i, meta in enumerate(metas):
    T = R.t_rig_world(meta) @ R.t_cam_rig()
    view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        render_t, alpha_t = R.torch_splat(mt, qt, st, ot, ct, view)
    render = render_t.clamp(0, 1).cpu().numpy(); alpha = alpha_t.cpu().numpy()
    gt = gts[i]
    mask = np.ones((R.H, R.W), bool)
    mask[int(R.H*0.42):int(R.H*0.78), int(R.W*0.34):int(R.W*0.66)] = False
    r2 = render.copy(); r2[~mask] = gt[~mask]
    per.append({"frame": i, "ssim": R.ssim(render, gt),
                "ssim_ego_box_filled_gt": R.ssim(r2, gt),
                "edge": R.edge_retention(render, gt),
                "coverage": float((alpha > 0.5).mean()),
                "alpha_mean": float(alpha.mean())})
    Image.fromarray((render*255).astype(np.uint8)).save(
        os.path.join(a.out, f"{a.tag}_frame{i:02d}.png"))
    print(a.tag, i, {k: round(v, 4) for k, v in per[-1].items() if isinstance(v, float)}, flush=True)
agg = {k: float(np.mean([p[k] for p in per])) for k in
       ["ssim", "ssim_ego_box_filled_gt", "edge", "coverage", "alpha_mean"]}
res = {"tag": a.tag, "ply": ply, "n_gaussians": int(len(means)),
       "per_frame": per, "mean": agg}
with open(os.path.join(a.out, f"{a.tag}_metrics.json"), "w") as f:
    json.dump(res, f, indent=1)
print("EVAL_OK", a.tag, json.dumps({k: round(v, 4) for k, v in agg.items()}))
