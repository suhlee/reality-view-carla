#!/usr/bin/env python3
"""4번 준비 탐침: VGGT native 출력(점 지도·신뢰도·자세) 확인.

기존 실험은 point_head를 지우고 depth_along_ray만 썼다. 여기서는
점 헤드를 살려 world_points/world_points_conf, depth_conf,
예측 카메라 위치를 한 프레임에서 확인한다.
"""
import os, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, os.path.join(ROOT, "vggt-fisheye3r-exp/fisheye3r"))
sys.path.insert(0, ROOT)
import torch
from inference import load_model
from models.external.vggt.utils.geometry import closed_form_inverse_se3
from models.external.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from da3_depth import CAMERAS, RIG

W, H = 392, 224
frame = os.path.join(ROOT, "geo-night-ped-data/town10_day/frame_000060")
model, cfg = load_model("vggt", os.path.join(
    ROOT, "vggt-fisheye3r-exp/model/vggt"), torch.device("cuda"))
del model.model.track_head
torch.cuda.empty_cache()
model.dtype = torch.float32
print("params M", sum(p.numel() for p in model.parameters()) / 1e6,
      "point_head M",
      sum(p.numel() for p in model.model.point_head.parameters()) / 1e6,
      flush=True)

imgs = []
for name in CAMERAS:
    im = Image.open(os.path.join(frame, f"{name}.png")).convert("RGB")
    arr = np.asarray(im.resize((W, H), Image.BILINEAR)).astype(np.float32) / 255
    imgs.append(torch.from_numpy(arr.transpose(2, 0, 1)))
images = torch.stack(imgs)[None].cuda()  # B=1,S=4,C,H,W
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
with torch.no_grad():
    tokens, ps_idx = model.model.aggregator(images)
    pose_enc = model.model.camera_head(tokens)[-1]
    depth, depth_conf = model.model.depth_head(tokens, images, ps_idx)
    pts, pts_conf = model.model.point_head(tokens, images, ps_idx)
torch.cuda.synchronize()
print("infer ms", round((time.perf_counter() - t0) * 1000),
      "peak MiB", torch.cuda.max_memory_allocated() // 1048576)
extri, intri = pose_encoding_to_extri_intri(pose_enc, (H, W))
print("extri", tuple(extri.shape), "intri", tuple(intri.shape))
cam2world = closed_form_inverse_se3(
    extri.reshape(-1, 3, 4))[:, :3, :].reshape(1, -1, 3, 4)
print("depth", tuple(depth.shape), "depth_conf", tuple(depth_conf.shape))
print("world_points", tuple(pts.shape), "conf", tuple(pts_conf.shape))
for i, name in enumerate(CAMERAS):
    dc = depth_conf[0, i].float().cpu().numpy()
    pc = pts_conf[0, i].float().cpu().numpy()
    d = depth[0, i, :, :, 0].float().cpu().numpy()
    p = pts[0, i].float().cpu().numpy()
    print(name, "cam_trans", np.round(cam2world[0, i, :3, 3].cpu().numpy(), 3),
          "rig", RIG[name]["pos"],
          "intri fx fy cx cy", np.round(
              [intri[0, i, 0, 0].item(), intri[0, i, 1, 1].item(),
               intri[0, i, 0, 2].item(), intri[0, i, 1, 2].item()], 1))
    print("  depth pct", np.round(np.percentile(d, [5, 50, 95]), 3),
          "depth_conf pct", np.round(np.percentile(dc, [5, 50, 95]), 3),
          "pts_conf pct", np.round(np.percentile(pc, [5, 50, 95]), 3))
    print("  pts norm pct", np.round(
        np.percentile(np.linalg.norm(p, axis=-1), [5, 50, 95]), 3),
        "pts mean", np.round(p.reshape(-1, 3).mean(0), 3))
# 깊이 신뢰도와 점 신뢰도 상관
dc = depth_conf.float().cpu().numpy().ravel()
pc = pts_conf.float().cpu().numpy().ravel()
print("depth_conf minmax uniq", float(dc.min()), float(dc.max()), len(np.unique(dc[:10000])))
print("pts_conf minmax uniq", float(pc.min()), float(pc.max()), len(np.unique(pc[:10000])))
print("conf corr", round(float(np.corrcoef(dc, pc)[0, 1]), 3))
