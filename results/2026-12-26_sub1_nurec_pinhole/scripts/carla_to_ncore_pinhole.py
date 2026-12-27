#!/usr/bin/env python3
"""CARLA 핀홀 직접 수집 clip -> NCore V4 (Instant NuRec pa-multiview, 2026-12-26).

기존 carla_to_ncore.py와의 차이:
- 입력이 이미 504x280 핀홀 fov120 원본이라 정류/리샘플이 없다. PNG를 그대로 넣는다.
- 내재 파라미터는 FTheta가 아니라 NCore OpenCVPinhole로 진실하게 선언한다:
  f = (504/2)/tan(60deg) = 145.49px, pp = (251.5, 139.5)
  (NCore pp 원점은 첫 픽셀 중심; CARLA 투영 중심은 모서리 원점 (252,140)).
  왜곡 계수는 전부 0. instant-nurec ray_gen/renderer/encoder가
  OpenCVPinhole 경로를 지원하는 것을 코드로 확인했다(2026-12-26).
- 깊이 aux는 같은 자세 핀홀 depth를 디코딩해 쓴다(정류 없음). 단 CARLA
  핀홀 depth는 레이 거리가 아니라 광축 z다(2026-12-27 실측: 전면 카메라
  높이 1.44m, 지면 픽셀에서 depth*tan(하향각)=1.44로 정확히 일치,
  depth*sin(하향각)은 1.05-1.34로 어긋남). aux 규약이 레이 거리이므로
  ray = z * sqrt(1+(dx/f)^2+(dy/f)^2)로 변환한다.
  레이아웃은 기존과 동일: <seq>.aux.depth.zarr, annotations/depth/<cam>/<ts_end>,
  float32 (280,504) 레이 거리 m, 무효/하늘 0.0. 시맨틱 aux는 만들지 않는다.
- 자세 규약/ego 마스크 0/타임스탬프는 기존 변환기와 동일.
Run inside instant-nurec .venv.
"""
import argparse
import io
import json
import math
import os

import numpy as np
from PIL import Image

W, H = 504, 280
F_PX = (W / 2.0) / math.tan(math.radians(60.0))  # 145.49
PP = (W / 2.0 - 0.5, H / 2.0 - 0.5)              # ncore convention
FRAME_GAP_US = 500_000
EXPOSURE_US = 30_000
DEPTH_FAR_M = 999.0

MOUNTS = {
    "camera_front_wide_120fov": (1.70, 0.01, 1.44, 0, 0, 0),
    "camera_cross_left_120fov": (2.47, -0.94, 0.92, 0, -66, 0),
    "camera_cross_right_120fov": (2.48, 0.96, 0.93, 0, 66, 0),
}


def decode_carla_depth(rgb: np.ndarray) -> np.ndarray:
    """CARLA 핀홀 depth PNG -> 레이 거리 m (원본은 광축 z, 변환 필요)."""
    arr = rgb.astype(np.float64)
    norm = (arr[..., 0] + arr[..., 1] * 256 + arr[..., 2] * 256 ** 2) / (256 ** 3 - 1)
    z = norm * 1000.0
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    ray_factor = np.sqrt(1.0 + ((xs - PP[0]) / F_PX) ** 2
                         + ((ys - PP[1]) / F_PX) ** 2)
    return z * ray_factor


def write_aux_depth(out_dir, sequence_id, clip, frames, cameras):
    import zarr
    import zarr.storage
    from ncore.impl.data.stores import consolidate_compressed_metadata

    assert "." not in sequence_id
    path = os.path.join(out_dir, sequence_id + ".aux.depth.zarr")
    root = zarr.open_group(path, mode="w")
    root.attrs.update(sequence_id=sequence_id, shard_id=0, shard_count=1,
                      aux_root_group_name="annotations")
    depth_group = root.require_group("annotations").require_group("depth")
    try:
        from numcodecs import Blosc
        compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    except Exception:
        compressor = None
    stats = {}
    for cam in cameras:
        cam_group = depth_group.require_group(cam)
        cam_group.attrs.update(store_depth_as_png=False, units="m",
                               quantity="metric_distance_ray",
                               invalid_value=0.0,
                               source="carla pinhole depth z->ray, no rectification")
        valid = total = 0
        for i, frame in enumerate(frames):
            dep = np.asarray(Image.open(
                os.path.join(clip, frame, cam + "_depth.png")).convert("RGB"))
            assert dep.shape == (H, W, 3), (cam, frame, dep.shape)
            rect = decode_carla_depth(dep).astype(np.float32)
            rect[~np.isfinite(rect) | (rect <= 0.0) | (rect >= DEPTH_FAR_M)] = 0.0
            ts_end = i * FRAME_GAP_US + EXPOSURE_US
            cam_group.create_dataset(str(ts_end), data=rect,
                                     chunks=rect.shape, compressor=compressor)
            valid += int(((rect > 0.1) & (rect < 300.0)).sum())
            total += rect.size
        stats[cam] = valid / total
    consolidate_compressed_metadata(zarr.storage.DirectoryStore(path))
    print("wrote aux depth", path, "valid_frac(0.1-300m)",
          {c: round(v, 4) for c, v in stats.items()}, flush=True)
    return path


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


def t_sensor_rig(mount) -> np.ndarray:
    x, y, z, pitch, yaw, roll = mount
    f, r, u = axes_carla(pitch, yaw, roll)
    R = np.stack([flip_y(r), flip_y(-u), flip_y(f)], axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, -y, z]
    return T


def t_rig_world(meta) -> np.ndarray:
    loc, rot = meta["ego_location"], meta["ego_rotation"]
    f, r, u = axes_carla(rot["pitch"], rot["yaw"], rot["roll"])
    R = np.stack([flip_y(f), flip_y(-r), flip_y(u)], axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [loc["x"], -loc["y"], loc["z"]]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sequence-id", required=True)
    ap.add_argument("--declare", choices=["pinhole", "ftheta-poly"],
                    default="pinhole",
                    help="ftheta-poly: 같은 핀홀 기하를 FTheta 다항식"
                         "(rho=f*tan(theta) 5차 근사, 최대 오차 0.68px)으로 선언하는 대조군")
    args = ap.parse_args()
    cameras = list(MOUNTS)

    frames = sorted(d for d in os.listdir(args.clip) if d.startswith("frame"))
    assert frames, f"no frames in {args.clip}"
    metas = [json.load(open(os.path.join(args.clip, f, "meta.json"))) for f in frames]
    n = len(frames)
    interval_stop = n * FRAME_GAP_US

    from ncore.data.v4 import (CameraSensorComponent, CuboidsComponent,
                               IntrinsicsComponent, MasksComponent,
                               PosesComponent, SequenceComponentGroupsWriter)
    from ncore.impl.common.transformations import HalfClosedInterval
    from ncore.impl.data.types import (FThetaCameraModelParameters,
                                       OpenCVPinholeCameraModelParameters,
                                       ShutterType)
    from upath import UPath

    os.makedirs(args.out, exist_ok=True)
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(args.out), store_base_name=args.sequence_id,
        sequence_id=args.sequence_id,
        sequence_timestamp_interval_us=HalfClosedInterval(0, interval_stop),
        generic_meta_data={"source": "carla collect_pinhole.py direct pinhole 504x280 fov120",
                           "depth_input": "none (NuRec has no depth channel)",
                           "aux_depth": "metric distance sidecar .aux.depth.zarr",
                           "rectification": "none"})

    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    masks = writer.register_component_writer(MasksComponent.Writer, "default")
    cuboids = writer.register_component_writer(CuboidsComponent.Writer, "default")
    cuboids.store_observations([])

    # FTheta 다항식 대조군: rho = F_PX*tan(theta), theta = atan(rho/F_PX)의
    # 5차 최소자승 근사 (ncore 계수 상한 6개, theta<=63.25deg,
    # 최대 오차 0.68px / 0.052deg)
    fw_poly = [-0.35000221380328345, 157.8200188021071, -100.31100763702331,
               360.33060868330296, -415.8990247757377, 225.23111742474015]
    bw_poly = [-0.0008068662865341067, 0.006973622339764988,
               -2.3338883532213206e-06, -1.0735464882836603e-07,
               4.104234857528424e-10, -4.900413171582693e-13]
    for cam in cameras:
        if args.declare == "ftheta-poly":
            intrinsics.store_camera_intrinsics(cam, FThetaCameraModelParameters(
                resolution=np.array([W, H], dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                external_distortion_parameters=None,
                principal_point=np.array(PP, dtype=np.float32),
                reference_poly=FThetaCameraModelParameters.PolynomialType.ANGLE_TO_PIXELDIST,
                pixeldist_to_angle_poly=np.array(bw_poly, dtype=np.float32),
                angle_to_pixeldist_poly=np.array(fw_poly, dtype=np.float32),
                max_angle=float(math.radians(63.25)),
                linear_cde=np.array([1.0, 0.0, 0.0], dtype=np.float32)))
        else:
            intrinsics.store_camera_intrinsics(cam, OpenCVPinholeCameraModelParameters(
                resolution=np.array([W, H], dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                external_distortion_parameters=None,
                principal_point=np.array(PP, dtype=np.float32),
                focal_length=np.array([F_PX, F_PX], dtype=np.float32),
                radial_coeffs=np.zeros(6, dtype=np.float32),
                tangential_coeffs=np.zeros(2, dtype=np.float32),
                thin_prism_coeffs=np.zeros(4, dtype=np.float32)))
        poses.store_static_pose(cam, "rig", t_sensor_rig(MOUNTS[cam]))
        ego_mask = np.zeros((H, W), dtype=np.uint8)
        masks.store_camera_masks(cam, {"ego": Image.fromarray(ego_mask)})
        cam_writer = writer.register_component_writer(CameraSensorComponent.Writer, cam)
        for i, frame in enumerate(frames):
            img = np.asarray(Image.open(os.path.join(args.clip, frame, cam + ".png"))
                             .convert("RGB"))
            assert img.shape == (H, W, 3), (cam, frame, img.shape)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            t = i * FRAME_GAP_US
            cam_writer.store_frame(
                buf.getvalue(), "png",
                np.array([t, t + EXPOSURE_US], dtype=np.uint64), {}, {})

    pose_mats = [t_rig_world(m) for m in metas]
    last = pose_mats[-1].copy()
    if n > 1:
        last[:3, 3] = pose_mats[-1][:3, 3] + (pose_mats[-1][:3, 3] - pose_mats[-2][:3, 3])
    pose_mats.append(last)
    pose_ts = [i * FRAME_GAP_US for i in range(n)] + [interval_stop - 1]
    poses.store_dynamic_pose("rig", "world",
                             np.stack(pose_mats).astype(np.float64),
                             np.array(pose_ts, dtype=np.uint64))

    store_paths = writer.finalize()
    write_aux_depth(args.out, args.sequence_id, args.clip, frames, cameras)
    seq_json = {
        "version": "v4.0",
        "sequence_id": args.sequence_id,
        "sequence_timestamp_interval_us": {"start": 0, "stop": interval_stop},
        "component_stores": [{"path": os.path.relpath(str(p), args.out)}
                             for p in store_paths],
    }
    out_json = os.path.join(args.out, args.sequence_id + ".json")
    with open(out_json, "w") as f:
        json.dump(seq_json, f, indent=1)
    print("wrote", out_json, "cameras", cameras, "frames", n, flush=True)


if __name__ == "__main__":
    main()
