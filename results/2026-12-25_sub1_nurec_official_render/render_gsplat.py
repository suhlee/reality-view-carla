#!/usr/bin/env python3
"""Official gsplat re-render of Instant NuRec PLYs on sub1.

Arms:
- front input view (pa-front FTheta 784x448) vs rectified GT front frames
- rear GT view (pinhole 1280x720 f=640, mount -8,0,5 pitch-25) 5cam PLY vs gt.png
Same metrics as render_front.py / render_gt.py (SSIM, edge, coverage alpha>0.5).
Background matches pure-PyTorch renderer bg (0.62,0.75,0.88).
"""
import glob, json, math, os, sys
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
from render_front import load_ply, ssim, edge_retention, t_rig_world, t_cam_rig, FRONT_MOUNT, F_T, PP
# Load the manually linked gsplat extension directly; gsplat's JIT loader would
# otherwise regenerate build.ninja and rebuild all kernels.
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "gsplat_cuda",
    os.path.expanduser("~/.cache/torch_extensions/py311_cu128/gsplat_cuda/gsplat_cuda.so"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
sys.modules["gsplat.csrc"] = _mod
from gsplat.rendering import (rasterization, FThetaCameraDistortionParameters,
                              FThetaPolynomialType, UnscentedTransformParameters,
                              RendererConfig_ParallelBatch, RollingShutterType)

CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")
OUT = os.path.expanduser("~/carla-work/nurec-official-render")
BG = torch.tensor([[0.62, 0.75, 0.88]], dtype=torch.float32, device="cuda")

def load_tensors(ply):
    means, quats, scales, opac, colors = load_ply(ply)
    mt = torch.tensor(means, device="cuda")
    qt = torch.tensor(quats, device="cuda")
    qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return mt, qt, torch.tensor(scales, device="cuda"), torch.tensor(opac, device="cuda"), torch.tensor(colors, device="cuda"), len(means)

def evaluate(arm, ply, metas, gts, mount, W, H, K, camera_model, ftheta=None):
    mt, qt, st, ot, ct, n = load_tensors(ply)
    print(arm, ply, n, mt.shape, qt.shape, st.shape, ot.shape, ct.shape,
          bool(torch.isfinite(mt).all()), bool(torch.isfinite(st).all()),
          float(st.max()), float(ot.max()), flush=True)
    Kt = torch.tensor(K, dtype=torch.float32, device="cuda")[None]
    per = []
    for i, meta in enumerate(metas):
        T = t_rig_world(meta) @ t_cam_rig(mount)
        view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")[None]
        kw = {}
        if ftheta is not None:
            # Official Instant NuRec render_preview profile: 3DGUT unscented
            # transform + parallel-batch eval3d rasterizer + world rays.
            ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
            dx, dy = (xs + 0.5) - PP[0], (ys + 0.5) - PP[1]
            rho = np.hypot(dx, dy)
            theta = rho / F_T
            s = np.where(rho > 1e-9, np.sin(theta) / np.where(rho > 1e-9, rho, 1.0), 0.0)
            dirs_cam = np.stack([s * dx, s * dy, np.cos(theta)], axis=-1)
            dirs_world = dirs_cam @ T[:3, :3].T
            origins = np.broadcast_to(T[:3, 3], dirs_world.shape)
            rays = torch.tensor(np.concatenate([origins, dirs_world], axis=-1),
                                dtype=torch.float32, device="cuda")[None].contiguous()
            kw = {"ftheta_coeffs": ftheta, "with_ut": True,
                  "ut_params": UnscentedTransformParameters(
                      alpha=1.0, beta=2.0, kappa=0.0,
                      in_image_margin_factor=0.1,
                      require_all_sigma_points_valid=True),
                  "renderer_config": RendererConfig_ParallelBatch(),
                  "with_eval3d": True, "global_z_order": False,
                  "packed": False, "near_plane": 0.2,
                  "far_plane": 1e10,
                  "sh_degree": None, "render_mode": "RGB",
                  "rolling_shutter": RollingShutterType.GLOBAL,
                  "external_distortion_coeffs": None, "viewmats_rs": None,
                  "rays": rays}
        with torch.no_grad():
            out, alpha, _ = rasterization(mt, qt, st, ot, ct, view, Kt, W, H,
                                           camera_model=camera_model, **kw)
        out = out + (1.0 - alpha) * BG[0]
        render = out[0].clamp(0, 1).cpu().numpy()
        a = alpha[0, :, :, 0].cpu().numpy()
        gt = gts[i]
        per.append({"frame": i, "ssim": ssim(render, gt), "edge": edge_retention(render, gt),
                    "coverage": float((a > 0.5).mean()), "alpha_mean": float(a.mean())})
        Image.fromarray((render * 255).astype(np.uint8)).save(os.path.join(OUT, f"{arm}_frame{i:02d}.png"))
        print(arm, i, {k: round(v, 4) for k, v in per[-1].items() if k != "frame"}, flush=True)
    agg = {k: float(np.mean([p[k] for p in per])) for k in ["ssim", "edge", "coverage", "alpha_mean"]}
    print(arm, "MEAN", {k: round(v, 4) for k, v in agg.items()}, flush=True)
    del mt, qt, st, ot, ct
    torch.cuda.empty_cache()
    return {"ply": ply, "n_gaussians": int(n), "per_frame": per, "mean": agg}

def main():
    os.makedirs(OUT, exist_ok=True)
    frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
    metas = [json.load(open(os.path.join(CLIP, f, "meta.json"))) for f in frames]
    results = {}
    # front arm
    gts_front = [np.asarray(Image.open(os.path.expanduser(
        f"~/carla-work/nurec-ceiling-render/gt_front_{f}.png")).convert("RGB"), dtype=np.float32) / 255.0
        for f in frames]
    ply_front = sorted(glob.glob(os.path.expanduser("~/carla-work/nurec-out-front/*/*/*/*.ply")))[0]
    K_front = [[F_T, 0, PP[0]], [0, F_T, PP[1]], [0, 0, 1.0]]
    ftheta = FThetaCameraDistortionParameters(
        reference_poly=FThetaPolynomialType.ANGLE_TO_PIXELDIST,
        pixeldist_to_angle_poly=(0.0, 1.0 / F_T, 0.0, 0.0, 0.0, 0.0),
        angle_to_pixeldist_poly=(0.0, F_T, 0.0, 0.0, 0.0, 0.0),
        max_angle=math.radians(60.0),
        linear_cde=(1.0, 0.0, 0.0))
    results["front_input_gsplat"] = evaluate(
        "front_input_gsplat", ply_front, metas, gts_front, FRONT_MOUNT, 784, 448, K_front, "ftheta", ftheta)
    # rear arm 5cam
    gts_rear = [np.asarray(Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB"),
                           dtype=np.float32) / 255.0 for f in frames]
    ply5 = sorted(glob.glob(os.path.expanduser("~/carla-work/nurec-out5/*/*/*/*.ply")))[0]
    K_rear = [[640.0, 0, 640.0], [0, 640.0, 360.0], [0, 0, 1.0]]
    results["rear5_gsplat"] = evaluate(
        "rear5_gsplat", ply5, metas, gts_rear, (-8.0, 0.0, 5.0, -25.0, 0.0, 0.0), 1280, 720, K_rear, "pinhole")
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("OFFICIAL_RENDER_OK", json.dumps({a: results[a]["mean"] for a in results}))

if __name__ == "__main__":
    main()
