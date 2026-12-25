#!/usr/bin/env python3
"""Post-hoc scale clamp diagnostic on existing bg05_200 PLYs (val01-04).
Renders GT viewpoint with scales clamped per-axis at caps, same renderer/metrics
as eval_render.py. Diagnostic only: informs cap choice before retraining."""
import glob, json, os, sys
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
import render_gt as R

BASE = os.path.expanduser("~/carla-work/nurec-stage2-3cam")
CAPS = [0.30, 0.20, 0.15, 0.10, 0.07, 0.05]
res = {}
for v in ["val01", "val02", "val03", "val04"]:
    ply = sorted(glob.glob(f"{BASE}/eval/out_expand_bg05_200_{v}/*/*/*/*.ply"))[0]
    clip = f"{BASE}/data-raw/{v}/clip00"
    frames = sorted(d for d in os.listdir(clip) if d.startswith("frame"))
    metas = [json.load(open(os.path.join(clip, f, "meta.json"))) for f in frames]
    gts = [np.asarray(Image.open(os.path.join(clip, f, "gt.png")).convert("RGB"),
                      dtype=np.float32) / 255.0 for f in frames]
    means, quats, scales, opac, colors = R.load_ply(ply)
    print(v, ply, len(means), "scale median", float(np.median(scales.max(axis=1))), flush=True)
    mt = torch.tensor(means, device="cuda"); qt = torch.tensor(quats, device="cuda")
    qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    ot = torch.tensor(opac, device="cuda"); ct = torch.tensor(colors, device="cuda")
    for cap in CAPS:
        st = torch.tensor(np.minimum(scales, cap), device="cuda")
        per = []
        for i, meta in enumerate(metas):
            T = R.t_rig_world(meta) @ R.t_cam_rig()
            view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
            with torch.no_grad():
                render_t, alpha_t = R.torch_splat(mt, qt, st, ot, ct, view)
            render = render_t.clamp(0, 1).cpu().numpy(); alpha = alpha_t.cpu().numpy()
            per.append({"ssim": R.ssim(render, gts[i]),
                        "edge": R.edge_retention(render, gts[i]),
                        "coverage": float((alpha > 0.5).mean())})
        agg = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        res.setdefault(str(cap), {})[v] = agg
        print(v, "cap", cap, {k: round(x, 4) for k, x in agg.items()}, flush=True)
for cap in CAPS:
    m = {k: float(np.mean([res[str(cap)][v][k] for v in res[str(cap)]]))
         for k in ["ssim", "edge", "coverage"]}
    res[str(cap)]["mean"] = m
    print("MEAN cap", cap, {k: round(x, 4) for k, x in m.items()})
json.dump(res, open(f"{BASE}/eval/clamp_diag_bg05_200.json", "w"), indent=1)
print("CLAMP_DIAG_OK")
