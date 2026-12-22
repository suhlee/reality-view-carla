#!/usr/bin/env python3
"""7번 프로브: MapAnything native 입력(광선/자세) 1프레임 검증."""
import os, sys, time
import numpy as np
from PIL import Image
ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, os.path.join(ROOT, "vggt-fisheye3r-exp/fisheye3r"))
sys.path.insert(0, ROOT)
from da3_depth import CAMERAS, RIG, camera_axes, fisheye_rays, ground_range
from geo_mapanything_fisheye3r import ground_scale
import torch
from inference import load_model

W, H = 392, 224
RUN = "geo-night-ped-data/town10_day"
IDX = 60

def quat_from_rot(R):
    # XYZW
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([(R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s,
                         (R[1,0]-R[0,1])/s, 0.25*s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = np.sqrt(1.0 + R[0,0]-R[1,1]-R[2,2]) * 2
        return np.array([0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s,
                         (R[2,1]-R[1,2])/s])
    if i == 1:
        s = np.sqrt(1.0 + R[1,1]-R[0,0]-R[2,2]) * 2
        return np.array([(R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s,
                         (R[0,2]-R[2,0])/s])
    s = np.sqrt(1.0 + R[2,2]-R[0,0]-R[1,1]) * 2
    return np.array([(R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s,
                     (R[1,0]-R[0,1])/s])

def cam_pose(cam):
    f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
    # OpenCV 카메라 프레임 x=오른쪽(r) y=아래(-u) z=전방(f), ego 좌표계 기준
    R = np.stack([r, -u, f], axis=1)
    return R, np.array(RIG[cam]["pos"], dtype=np.float64)

def ray_dirs_cam():
    local, _ = fisheye_rays(W, H)  # f,r,u 성분
    # -> OpenCV x=r, y=-u, z=f
    return np.stack([local[...,1], -local[...,2], local[...,0]], axis=-1).astype(np.float32)

def main():
    model, cfg = load_model("mapanything",
        os.path.join(ROOT, "vggt-fisheye3r-exp/model/mapanything"),
        torch.device("cuda"))
    try: model.dtype = torch.float32
    except AttributeError: pass
    print("data_norm", cfg.model.data_norm_type, flush=True)
    # 미세조정 토큰 로드
    ckpt = torch.load(os.path.join(ROOT,
        "mapanything-token-ft1000/calibration_tokens_mapanything_ft.pth"),
        map_location="cuda", weights_only=True)
    model.calib_tokens.load_state_dict(
        {k.removeprefix("calib_tokens."): v for k, v in ckpt.items()},
        strict=True)
    print("ft token loaded", flush=True)
    rays = torch.from_numpy(ray_dirs_cam())[None].cuda()
    views_base = []
    for cam in CAMERAS:
        img = Image.open(os.path.join(ROOT, RUN, f"frame_{IDX:06d}",
                                      f"{cam}.png")).convert("RGB")
        arr = np.asarray(img.resize((W, H), Image.BILINEAR)).astype(np.float32)/255.0
        mean = np.array([0.485,0.456,0.406], np.float32)
        std = np.array([0.229,0.224,0.225], np.float32)
        arr = (arr-mean)/std
        views_base.append({"img": torch.from_numpy(
            np.ascontiguousarray(arr.transpose(2,0,1)))[None].cuda(),
            "data_norm_type": [cfg.model.data_norm_type],
            "camera_model": ["OPENCV_FISHEYE"]})
    ground = [ground_range(c, W, H)[0] for c in CAMERAS]
    for mode in ("none", "rays", "pose", "rays_pose"):
        views = []
        for i, cam in enumerate(CAMERAS):
            v = dict(views_base[i])
            if "rays" in mode:
                v["ray_directions_cam"] = rays
            if "pose" in mode:
                R, t = cam_pose(cam)
                v["camera_pose_quats"] = torch.from_numpy(
                    quat_from_rot(R).astype(np.float32))[None].cuda()
                v["camera_pose_trans"] = torch.from_numpy(
                    t.astype(np.float32))[None].cuda()
                v["is_metric_scale"] = torch.ones(1, dtype=torch.bool).cuda()
            views.append(v)
        model._configure_geometric_input_config(
            use_calibration="rays" in mode, use_depth=False,
            use_pose="pose" in mode, use_depth_scale=False,
            use_pose_scale=True)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            preds = model(views, memory_efficient_inference=True)
        torch.cuda.synchronize()
        ms = (time.perf_counter()-t0)*1000
        model._restore_original_geometric_input_config()
        print(f"\n== {mode} {ms:.0f}ms keys={sorted(preds[0].keys())}")
        depths = []
        for i, cam in enumerate(CAMERAS):
            p = preds[i]
            d = p["depth_along_ray"][0,:,:,0].float().cpu().numpy()
            depths.append(d)
            conf = p["conf"][0].float().cpu().numpy() if "conf" in p else None
            pts = p["pts3d"][0].float().cpu().numpy() if "pts3d" in p else None
            ct = p["cam_trans"][0].float().cpu().numpy() if "cam_trans" in p else None
            print(cam, "depth med", round(float(np.median(d)),3),
                  "conf", None if conf is None else
                  (round(float(conf.min()),3), round(float(np.median(conf)),3),
                   round(float(conf.max()),3)),
                  "pts med", None if pts is None else
                  np.round(np.median(pts.reshape(-1,3),axis=0),2),
                  "cam_trans", None if ct is None else np.round(ct,2),
                  "rig", RIG[cam]["pos"],
                  "metric_factor", p.get("metric_scaling_factor"))
        scale, anchor = ground_scale(depths, ground)
        print("ground_scale", round(scale,4), "anchor", round(anchor,4))
    print("peak MiB", torch.cuda.max_memory_allocated()//1048576)

if __name__ == "__main__":
    main()
