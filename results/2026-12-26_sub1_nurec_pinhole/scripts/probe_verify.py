#!/usr/bin/env python3
"""핀홀 ncore 프로브 검증: 로더/내재/레이 각도/깊이 aux/GT 쌍비교.

- SequenceLoaderV4로 val01을 열어 카메라 3대, 프레임 18, 해상도, pp/f 확인
- CameraModel 레이: 중심 픽셀 전방, 좌우 끝 픽셀 각도 약 60도 확인
- aux depth zarr: 키/형상/유효 비율
- 새 GT vs 기존 어안 수집 GT(val01) 프레임별 SSIM/MAE (같은 장면 쌍인지)
Run inside instant-nurec .venv.
"""
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

WORK = "/mnt/data/suhlee/nurec-pinhole-20261226"
BASE = os.path.expanduser("~/carla-work/nurec-stage2-3cam")
sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
import render_gt as R  # noqa: E402

seq = f"{WORK}/ncore/carla_sub1_val01_pinhole.json"
from instant_nurec.utils.ncore_utils import create_sequence_loader, parse_sequence_meta_file  # noqa: E402
from ncore.impl.sensors.camera import CameraModel  # noqa: E402
from upath import UPath  # noqa: E402

seq_id, interval, paths = parse_sequence_meta_file(UPath(seq))
print("seq", seq_id, interval, [str(p) for p in paths])
loader = create_sequence_loader(paths, True, "default", "default", "default", "default")
print("cameras:", list(loader.camera_ids))
for cam in loader.camera_ids:
    sensor = loader.get_camera_sensor(cam)
    p = sensor.model_parameters
    print(cam, type(p).__name__, "res", list(p.resolution),
          "pp", [round(float(x), 2) for x in p.principal_point],
          "focal", [round(float(x), 2) for x in p.focal_length],
          "frames", sensor.frames_count)
    model = CameraModel.from_parameters(p, device="cpu")
    pts = torch.tensor([[251.5, 139.5], [0.0, 139.5], [503.0, 139.5],
                        [251.5, 0.0], [251.5, 279.0]])
    rays = model.image_points_to_camera_rays(pts.float())
    rays = torch.nn.functional.normalize(rays, dim=-1).numpy()
    ang = [round(math.degrees(math.acos(max(-1.0, min(1.0, float(r[2]))))), 2)
           for r in rays]
    print("  ray angles deg center/left/right/top/bottom:", ang)

import zarr  # noqa: E402
root = zarr.open_group(f"{WORK}/ncore/carla_sub1_val01_pinhole.aux.depth.zarr", mode="r")
for cam in loader.camera_ids:
    g = root["annotations"]["depth"][cam]
    keys = sorted(g.array_keys(), key=int)
    a = g[keys[9]][:]
    print("aux depth", cam, "keys", len(keys), keys[:2], "shape", a.shape,
          "valid_frac", round(float(((a > 0.1) & (a < 300)).mean()), 4),
          "median_valid_m", round(float(np.median(a[(a > 0.1) & (a < 300)])), 2))

# GT 쌍비교: 새 수집 val01 gt vs 기존 val01 gt
ssims, maes = [], []
for i in range(18):
    new = np.asarray(Image.open(
        f"{WORK}/data-raw/val01/clip00/frame{i:02d}/gt.png").convert("RGB"),
        dtype=np.float32) / 255.0
    old = np.asarray(Image.open(
        f"{BASE}/data-raw/val01/clip00/frame{i:02d}/gt.png").convert("RGB"),
        dtype=np.float32) / 255.0
    ssims.append(R.ssim(new, old))
    maes.append(float(np.abs(new - old).mean()))
print("GT pairing val01 new-vs-old: ssim mean", round(float(np.mean(ssims)), 4),
      "min", round(float(np.min(ssims)), 4),
      "mae mean", round(float(np.mean(maes)), 4))
meta_new = [json.load(open(f"{WORK}/data-raw/val01/clip00/frame{i:02d}/meta.json"))
            for i in range(18)]
meta_old = [json.load(open(f"{BASE}/data-raw/val01/clip00/frame{i:02d}/meta.json"))
            for i in range(18)]
dpos = [math.hypot(a["ego_location"]["x"] - b["ego_location"]["x"],
                   a["ego_location"]["y"] - b["ego_location"]["y"])
        for a, b in zip(meta_new, meta_old)]
print("ego pos diff m mean/max:", round(float(np.mean(dpos)), 3),
      round(float(np.max(dpos)), 3))
print("PROBE_VERIFY_OK")
