#!/usr/bin/env python3
"""차량 라벨 양 비교: busy13(교통30) vs depth-data(교통12).

시맨틱 어안 태그(CARLA 1.0: Car14/Truck15/Bus16/Motorcycle18/Bicycle19)에서
프레임당 차량 태그 픽셀 수와, bev.make_bev(res=0.25, extent=15 — DINO LSS
BEV와 같은 격자) 기준 차량(dynamic_any, footprint 제외) 셀 수를 센다.
ego 차체도 Car 태그이므로 픽셀 수에는 ego 몫이 상수로 섞인다 —
데이터셋 간 비교로만 해석한다. BEV 셀은 footprint를 제외한다.
서버 venv-da3(numpy/PIL)에서 실행. bev.py/rig.yaml은 같은 폴더 기준.
"""
import json
import os
import statistics
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.expanduser("~/carla-work"))
import bev  # noqa: E402

VEHICLE_TAGS = (14, 15, 16, 18, 19)
CAMS = ("front", "rear", "left", "right")


def analyze(data_dir, stride=10):
    frames = sorted(d for d in os.listdir(data_dir) if d.startswith("frame_"))
    frames = frames[::stride]
    rig = bev.load_rig(os.path.expanduser("~/carla-work/rig.yaml"))
    pix, cells, shares, dom = [], [], [], []
    for fd in frames:
        masks, total = {}, 0
        for cam in CAMS:
            tag = np.asarray(Image.open(
                os.path.join(data_dir, fd, f"{cam}_semantic.png")))[:, :, 0]
            masks[cam] = np.isin(tag, VEHICLE_TAGS)
            total += int(masks[cam].sum())
        images = {cam: np.asarray(Image.open(
            os.path.join(data_dir, fd, f"{cam}.png")))[:, :, :3]
            for cam in CAMS}
        _, _, _, _, footprint, dyn = bev.make_bev(
            images, rig, extent=15.0, res=0.25, body_render=False,
            dynamic_masks=masks, return_dynamic=True)
        pix.append(total)
        shares.append(total / (4 * 640 * 360))
        cells.append(int((dyn["dynamic_any"] & ~footprint).sum()))
        dom.append(int(((dyn["dynamic_weight_frac"] > 0.5) & ~footprint).sum()))
    def summ(v):
        return {"median": statistics.median(v), "mean": sum(v) / len(v),
                "min": min(v), "max": max(v), "values": v}
    return {"dir": data_dir, "frames_sampled": len(frames),
            "vehicle_pixels_per_frame": summ(pix),
            "vehicle_pixel_share": summ(shares),
            "bev_vehicle_cells_025m": summ(cells),
            "bev_dominant_cells_frac_gt_0.5": summ(dom)}


if __name__ == "__main__":
    out = {name: analyze(os.path.expanduser(path))
           for name, path in (("busy13_async", "~/carla-work/busy13-data/async-default"),
                              ("depth_data_traffic12", "~/carla-work/depth-data"))}
    print(json.dumps(out, indent=2))
    with open(os.path.expanduser(
            "~/carla-work/busy13-data/vehicle_labels.json"), "w") as f:
        json.dump(out, f, indent=2)
