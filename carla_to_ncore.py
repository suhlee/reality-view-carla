#!/usr/bin/env python3
"""CARLA NuRec-rig clip -> NCore V4 sequence for Instant NuRec pa-multiview.

Source clip (collect_nurec.py): frame00..17/<camera>.png, equidistant fisheye
1280x720 fov190 (f_s=(720/2)/rad(95)=217.1px, pp=(640,360)), meta.json ego pose.
Depth images in the clip are NOT NuRec input (no depth channel). With aux depth
enabled (default) the same-pose depth_fisheye is rectified to the same FTheta
504x280 target and written as the training aux sidecar
`<sequence_id>.aux.depth.zarr` beside the component store, in the exact layout
instant-nurec's AuxShardDataLoader reads (verified 2026-12-25 against clone
20a3678, instant_nurec/utils/ncore_utils.py + datasets/instantnurec_ncore.py):
root attrs sequence_id/shard_id=0/shard_count=1/aux_root_group_name=
"annotations"; group annotations/depth/<camera_id>/<frame END timestamp_us>
float32 (280,504) metric distance in meters (ray distance, not optical-axis z);
invalid/sky = 0.0 (loss masks gt<=0.1 or gt>=300, dataset zeroes non-finite).
CARLA depth PNG encodes ray distance: (R+G*256+B*256^2)/(256^3-1)*1000 m
(da3_multiview.decode_carla_depth; ground-ray ratio validated there, and
re-checked on the converted clip). Depth rectification is nearest-neighbor to
preserve depth discontinuities (RGB stays bilinear).

Rectification target (training camera distribution, docs/camera_rectification.md
front-wide example 1280x720 pp=(640.5,501.2) f=639.8 max_angle=1.0472, scaled
to pa-multiview 504x280): f=251.9px, pp=(252.2,194.9). Equidistant source and
linear FTheta target share r=f*theta, so the remap is exact (no inpaint:
target corner theta=72.5deg < source 95deg half-angle, coverage 100%).
Rear 70fov cameras have no published target intrinsics; f=412.6px pp=(252,140)
is an estimate and must be labeled as such.

Coordinate conventions (verified by probe6_camera_rays.py):
- NCore camera frame: x right, y down, z forward.
- Rig frame FLU: x forward, y left, z up. World right-handed (CARLA y flipped).
- Pose graph: static <camera_id> -> rig, dynamic rig -> world.

Run inside instant-nurec .venv:
    python carla_to_ncore.py --clip nurec-data/town10_clear/clip00 \
        --out nurec-data/town10_clear_ncore --sequence-id carla_town10_clip00
    python carla_to_ncore.py --clip ... --cameras front,cross_left,cross_right
"""
import argparse
import io
import json
import math
import os

import numpy as np
from PIL import Image

SRC_W, SRC_H, SRC_FOV = 1280, 720, 190.0
SRC_F = (SRC_H / 2.0) / math.radians(SRC_FOV / 2.0)
SRC_PP = (SRC_W / 2.0, SRC_H / 2.0)
TGT_W, TGT_H = 504, 280
FRAME_GAP_US = 500_000
EXPOSURE_US = 30_000

# name: (x, y_right, z, pitch, yaw_carla, roll) mount in ego frame (collect_nurec.py)
MOUNTS = {
    "camera_front_wide_120fov": (1.70, 0.01, 1.44, 0, 0, 0),
    "camera_cross_left_120fov": (2.47, -0.94, 0.92, 0, -66, 0),
    "camera_cross_right_120fov": (2.48, 0.96, 0.93, 0, 66, 0),
    "camera_rear_left_70fov": (-1.80, -0.80, 1.20, 0, -140, 0),
    "camera_rear_right_70fov": (-1.80, 0.80, 1.20, 0, 140, 0),
}
# target FTheta: f_px, pp, max_angle_rad
TARGETS = {
    "camera_front_wide_120fov": (639.8 * TGT_W / 1280.0,
                                 (640.5 * TGT_W / 1280.0, 501.2 * TGT_H / 720.0), 1.0472),
    "camera_cross_left_120fov": (639.8 * TGT_W / 1280.0,
                                 (640.5 * TGT_W / 1280.0, 501.2 * TGT_H / 720.0), 1.0472),
    "camera_cross_right_120fov": (639.8 * TGT_W / 1280.0,
                                  (640.5 * TGT_W / 1280.0, 501.2 * TGT_H / 720.0), 1.0472),
    # estimate: no published rear target intrinsics
    "camera_rear_left_70fov": ((TGT_W / 2.0) / math.radians(35.0), (252.0, 140.0),
                               math.radians(35.0)),
    "camera_rear_right_70fov": ((TGT_W / 2.0) / math.radians(35.0), (252.0, 140.0),
                                math.radians(35.0)),
}


def source_map(f_t: float, pp_t):
    """Target pixel -> source pixel coordinates (float, pixel-center based)."""
    ys, xs = np.mgrid[0:TGT_H, 0:TGT_W].astype(np.float64)
    dx, dy = (xs + 0.5) - pp_t[0], (ys + 0.5) - pp_t[1]
    rho = np.hypot(dx, dy)
    theta = rho / f_t
    scale = np.where(rho > 1e-9, SRC_F * theta / np.where(rho > 1e-9, rho, 1.0), 0.0)
    return SRC_PP[0] + scale * dx - 0.5, SRC_PP[1] + scale * dy - 0.5


def rectify(img: np.ndarray, f_t: float, pp_t) -> np.ndarray:
    """Equidistant source -> linear FTheta target, bilinear, exact geometry."""
    map_x, map_y = source_map(f_t, pp_t)
    x0 = np.clip(np.floor(map_x).astype(int), 0, SRC_W - 2)
    y0 = np.clip(np.floor(map_y).astype(int), 0, SRC_H - 2)
    wx = np.clip(map_x - x0, 0, 1)[..., None]
    wy = np.clip(map_y - y0, 0, 1)[..., None]
    src = img.astype(np.float64)
    out = (src[y0, x0] * (1 - wx) * (1 - wy) + src[y0, x0 + 1] * wx * (1 - wy)
           + src[y0 + 1, x0] * (1 - wx) * wy + src[y0 + 1, x0 + 1] * wx * wy)
    return np.clip(out, 0, 255).astype(np.uint8)


DEPTH_FAR_M = 999.0  # CARLA far plane encodes ~1000 m (sky); aux invalid = 0


def decode_carla_depth(rgb: np.ndarray) -> np.ndarray:
    """CARLA depth PNG (RGB 24-bit) -> ray distance in meters (not optical z)."""
    arr = rgb.astype(np.float64)
    norm = (arr[..., 0] + arr[..., 1] * 256 + arr[..., 2] * 256 ** 2) / (256 ** 3 - 1)
    return norm * 1000.0


def rectify_depth(depth_m: np.ndarray, f_t: float, pp_t) -> np.ndarray:
    """Nearest-neighbor rectification; far/sky/invalid -> 0.0 (aux convention)."""
    map_x, map_y = source_map(f_t, pp_t)
    xi = np.clip(np.round(map_x).astype(int), 0, SRC_W - 1)
    yi = np.clip(np.round(map_y).astype(int), 0, SRC_H - 1)
    out = depth_m[yi, xi].astype(np.float32)
    out[~np.isfinite(out) | (out <= 0.0) | (out >= DEPTH_FAR_M)] = 0.0
    return out


def write_aux_depth(out_dir: str, sequence_id: str, clip: str, frames, cameras):
    """Write <sequence_id>.aux.depth.zarr in AuxShardDataLoader layout."""
    import zarr
    import zarr.storage
    from ncore.impl.data.stores import consolidate_compressed_metadata

    assert "." not in sequence_id, (
        "aux discovery keys on dataset stem before first '.', "
        f"sequence_id must not contain '.': {sequence_id}")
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
        f_t, pp_t, _ = TARGETS[cam]
        cam_group = depth_group.require_group(cam)
        cam_group.attrs.update(store_depth_as_png=False, units="m",
                               quantity="metric_distance_ray",
                               invalid_value=0.0,
                               source="carla depth_fisheye rectified nearest")
        valid = total = 0
        for i, frame in enumerate(frames):
            dep = np.asarray(Image.open(
                os.path.join(clip, frame, cam + "_depth.png")).convert("RGB"))
            assert dep.shape == (SRC_H, SRC_W, 3), (cam, frame, dep.shape)
            rect = rectify_depth(decode_carla_depth(dep), f_t, pp_t)
            # loader keys depth by frame END timestamp (dataset code), not start
            ts_end = i * FRAME_GAP_US + EXPOSURE_US
            cam_group.create_dataset(str(ts_end), data=rect,
                                     chunks=rect.shape, compressor=compressor)
            valid += int(((rect > 0.1) & (rect < 300.0)).sum())
            total += rect.size
        stats[cam] = valid / total
    # training configs use open_consolidated: true (.zmetadata.cbor.xz)
    consolidate_compressed_metadata(zarr.storage.DirectoryStore(path))
    print("wrote aux depth", path, "valid_frac(0.1-300m)",
          {c: round(v, 4) for c, v in stats.items()})
    return path


# ego Model3 measured dims (geo_ego.py): length 4.694, width 1.85, height 1.44
EGO_BOX = ((-2.347, 2.347), (-0.925, 0.925), (0.0, 1.44))  # x fwd, y right, z up
# body/cabin loft stations (x, half_w, z_bot, z_top) from geo_ego.py; union of
# station boxes approximates the silhouette (single box is too crude: rear
# cameras sit inside the bounding box but above the actual body surface)
EGO_STATIONS = [
    (-2.347, 0.80, 0.30, 0.92), (-2.28, 0.885, 0.20, 0.98),
    (-2.05, 0.915, 0.15, 1.01), (-1.60, 0.925, 0.13, 1.02),
    (-0.80, 0.925, 0.13, 1.00), (0.0, 0.92, 0.13, 0.985),
    (0.80, 0.92, 0.13, 0.96), (1.40, 0.915, 0.13, 0.90),
    (1.85, 0.895, 0.14, 0.82), (2.15, 0.845, 0.17, 0.74),
    (2.33, 0.75, 0.24, 0.66), (2.347, 0.68, 0.32, 0.62),
    (-1.52, 0.50, 0.99, 1.05), (-1.28, 0.60, 0.97, 1.22),
    (-0.92, 0.66, 0.96, 1.36), (-0.48, 0.685, 0.96, 1.44),
    (0.0, 0.69, 0.96, 1.435), (0.45, 0.675, 0.96, 1.36),
    (0.85, 0.635, 0.95, 1.20), (1.18, 0.57, 0.94, 1.02),
    (1.32, 0.50, 0.93, 0.95),
]


def ego_box_ray_interval(cam, f_t, pp_t):
    """Per-pixel ray vs ego box [t_enter, t_exit] in meters (ego frame)."""
    x, y, z, pitch, yaw, roll = MOUNTS[cam]
    f_ax, r_ax, u_ax = axes_carla(pitch, yaw, roll)
    ys, xs = np.mgrid[0:TGT_H, 0:TGT_W].astype(np.float64)
    dx, dy = (xs + 0.5) - pp_t[0], (ys + 0.5) - pp_t[1]
    rho = np.hypot(dx, dy)
    theta = rho / f_t
    phi = np.arctan2(dy, dx)
    d_cam = np.stack([np.sin(theta) * np.cos(phi),
                      np.sin(theta) * np.sin(phi),
                      np.cos(theta)], axis=-1)
    d_ego = (d_cam[..., 0:1] * r_ax + d_cam[..., 1:2] * (-u_ax)
             + d_cam[..., 2:3] * f_ax)
    origin = np.array([x, y, z], dtype=np.float64)
    t_enter = np.full((TGT_H, TGT_W), np.inf)
    t_exit = np.full((TGT_H, TGT_W), -np.inf)
    boxes = []
    for seq in (EGO_STATIONS[:12], EGO_STATIONS[12:]):
        for a, b in zip(seq, seq[1:]):
            boxes.append(((a[0], b[0]),
                          (-max(a[1], b[1]), max(a[1], b[1])),
                          (min(a[2], b[2]), max(a[3], b[3]))))
    for box in boxes:
        te = np.full((TGT_H, TGT_W), -np.inf)
        tx = np.full((TGT_H, TGT_W), np.inf)
        for ax in range(3):
            lo, hi = box[ax]
            d = d_ego[..., ax]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - origin[ax]) / d
                t2 = (hi - origin[ax]) / d
            t_near = np.minimum(t1, t2)
            t_far = np.maximum(t1, t2)
            parallel_out = (np.abs(d) < 1e-12) & ((origin[ax] < lo) | (origin[ax] > hi))
            t_near = np.where(parallel_out, np.inf, t_near)
            t_far = np.where(parallel_out, -np.inf, t_far)
            te = np.maximum(te, t_near)
            tx = np.minimum(tx, t_far)
        hit = (tx > 0.05) & (te < tx)
        t_enter = np.where(hit, np.minimum(t_enter, te), t_enter)
        t_exit = np.where(hit, np.maximum(t_exit, tx), t_exit)
    return t_enter, t_exit


def ego_mask_box(cam, f_t, pp_t):
    """Geometric ego silhouette: ray intersects the known ego box.

    NOTE (2026-12-26 measured): CARLA attached sensors do not render the
    ego body and this rig's mounts keep the body out of the rectified
    views, so depth-confirmed ego pixels are 0. This box mask therefore
    marks scene pixels the body *would* occlude on a real car; it is an
    explicit experiment arm, not a correction of visible body pixels.
    """
    t_enter, t_exit = ego_box_ray_interval(cam, f_t, pp_t)
    mask = (t_exit > 0.05) & (t_enter < t_exit) & (t_enter < 3.0)
    return mask.astype(np.uint8) * 255, float(mask.mean())


def ego_mask_depth(clip, frames, cam, f_t, pp_t, tol=0.20):
    """Static ego silhouette from same-pose depth (depth only, no semantic GT).

    Per target pixel, intersect the ray with the known ego bounding box.
    A pixel is ego when the measured ray distance lands inside the box
    interval [t_enter, t_exit] (within tol): the depth surface is the ego
    body itself, not the scene behind/around it. Vote >= half the frames
    (ego is static in camera frame; other objects are transient).
    Returns uint8 mask (255 = ego / masked-out, NCore convention !=0).
    """
    x, y, z, pitch, yaw, roll = MOUNTS[cam]
    f_ax, r_ax, u_ax = axes_carla(pitch, yaw, roll)
    ys, xs = np.mgrid[0:TGT_H, 0:TGT_W].astype(np.float64)
    dx, dy = (xs + 0.5) - pp_t[0], (ys + 0.5) - pp_t[1]
    rho = np.hypot(dx, dy)
    theta = rho / f_t
    phi = np.arctan2(dy, dx)
    # camera coords x right, y down, z fwd -> ego coords x fwd, y right, z up
    d_cam = np.stack([np.sin(theta) * np.cos(phi),
                      np.sin(theta) * np.sin(phi),
                      np.cos(theta)], axis=-1)
    d_ego = (d_cam[..., 0:1] * r_ax + d_cam[..., 1:2] * (-u_ax)
             + d_cam[..., 2:3] * f_ax)
    origin = np.array([x, y, z], dtype=np.float64)
    t_enter = np.full((TGT_H, TGT_W), np.inf)
    t_exit = np.full((TGT_H, TGT_W), -np.inf)
    boxes = []
    for seq in (EGO_STATIONS[:12], EGO_STATIONS[12:]):
        for a, b in zip(seq, seq[1:]):
            boxes.append(((a[0], b[0]),
                          (-max(a[1], b[1]), max(a[1], b[1])),
                          (min(a[2], b[2]), max(a[3], b[3]))))
    for box in boxes:
        te = np.full((TGT_H, TGT_W), -np.inf)
        tx = np.full((TGT_H, TGT_W), np.inf)
        for ax in range(3):
            lo, hi = box[ax]
            d = d_ego[..., ax]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - origin[ax]) / d
                t2 = (hi - origin[ax]) / d
            t_near = np.minimum(t1, t2)
            t_far = np.maximum(t1, t2)
            parallel_out = (np.abs(d) < 1e-12) & ((origin[ax] < lo) | (origin[ax] > hi))
            t_near = np.where(parallel_out, np.inf, t_near)
            t_far = np.where(parallel_out, -np.inf, t_far)
            te = np.maximum(te, t_near)
            tx = np.minimum(tx, t_far)
        hit = (tx > 0.05) & (te < tx)
        t_enter = np.where(hit, np.minimum(t_enter, te), t_enter)
        t_exit = np.where(hit, np.maximum(t_exit, tx), t_exit)
    votes = np.zeros((TGT_H, TGT_W), dtype=np.int32)
    for frame in frames:
        dep = np.asarray(Image.open(
            os.path.join(clip, frame, cam + "_depth.png")).convert("RGB"))
        depth = rectify_depth(decode_carla_depth(dep), f_t, pp_t).astype(np.float64)
        hit = ((t_exit > 0.05) & (depth > 0.0)
               & (depth >= np.maximum(t_enter, 0.0) - tol)
               & (depth <= t_exit + tol))
        votes += hit
    mask = votes >= max(1, len(frames) // 2)
    return (mask.astype(np.uint8) * 255), float(mask.mean())


def axes_carla(pitch_deg, yaw_deg, roll_deg):
    """Forward/right/up unit vectors in CARLA ego coords (x fwd, y right, z up)."""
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
    # sensor axes (x right, y down, z fwd) expressed in rig FLU (flip y)
    R = np.stack([flip_y(r), flip_y(-u), flip_y(f)], axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, -y, z]
    return T


def t_rig_world(meta) -> np.ndarray:
    loc, rot = meta["ego_location"], meta["ego_rotation"]
    f, r, u = axes_carla(rot["pitch"], rot["yaw"], rot["roll"])
    # rig axes (x fwd, y left, z up) in right-handed world (flip CARLA y)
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
    ap.add_argument("--cameras", default=",".join(MOUNTS),
                    help="comma-separated camera ids to include")
    ap.add_argument("--no-aux-depth", action="store_true",
                    help="skip writing the aux depth sidecar (default: write)")
    ap.add_argument("--ego-mask", choices=["none", "depth", "box", "band"], default="none",
                    help="fill NCore ego mask from same-pose depth + known "
                         "ego box (default none = all-zero, legacy)")
    ap.add_argument("--rear-pp-y", type=float, default=None,
                    help="rear camera principal-point y (rectify+declare)")
    ap.add_argument("--rear-f", type=float, default=None,
                    help="rear camera focal px (rectify+declare)")
    args = ap.parse_args()
    if args.rear_pp_y is not None or args.rear_f is not None:
        for cam in ("camera_rear_left_70fov", "camera_rear_right_70fov"):
            f_t, pp_t, max_angle = TARGETS[cam]
            TARGETS[cam] = (args.rear_f or f_t,
                            (pp_t[0], args.rear_pp_y or pp_t[1]), max_angle)
    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    for c in cameras:
        assert c in MOUNTS, f"unknown camera {c}"

    frames = sorted(d for d in os.listdir(args.clip) if d.startswith("frame"))
    assert frames, f"no frames in {args.clip}"
    metas = [json.load(open(os.path.join(args.clip, f, "meta.json"))) for f in frames]
    n = len(frames)
    interval_stop = n * FRAME_GAP_US

    from ncore.data.v4 import (CameraSensorComponent, CuboidsComponent,
                               IntrinsicsComponent, MasksComponent,
                               PosesComponent, SequenceComponentGroupsWriter)
    from ncore.impl.common.transformations import HalfClosedInterval
    from ncore.impl.data.types import FThetaCameraModelParameters, ShutterType
    from upath import UPath

    os.makedirs(args.out, exist_ok=True)
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(args.out), store_base_name=args.sequence_id,
        sequence_id=args.sequence_id,
        sequence_timestamp_interval_us=HalfClosedInterval(0, interval_stop),
        generic_meta_data={"source": "carla collect_nurec.py",
                           "depth_input": "none (NuRec has no depth channel)",
                           "aux_depth": "none" if args.no_aux_depth else
                           "metric distance sidecar .aux.depth.zarr"})

    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    masks = writer.register_component_writer(MasksComponent.Writer, "default")
    cuboids = writer.register_component_writer(CuboidsComponent.Writer, "default")
    cuboids.store_observations([])

    for cam in cameras:
        f_t, pp_t, max_angle = TARGETS[cam]
        intrinsics.store_camera_intrinsics(cam, FThetaCameraModelParameters(
            resolution=np.array([TGT_W, TGT_H], dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            external_distortion_parameters=None,
            principal_point=np.array(pp_t, dtype=np.float32),
            reference_poly=FThetaCameraModelParameters.PolynomialType.ANGLE_TO_PIXELDIST,
            pixeldist_to_angle_poly=np.array([0.0, 1.0 / f_t], dtype=np.float32),
            angle_to_pixeldist_poly=np.array([0.0, f_t], dtype=np.float32),
            max_angle=float(max_angle),
            linear_cde=np.array([1.0, 0.0, 0.0], dtype=np.float32)))
        poses.store_static_pose(cam, "rig", t_sensor_rig(MOUNTS[cam]))
        if args.ego_mask == "depth":
            ego_mask, frac = ego_mask_depth(args.clip, frames, cam, f_t, pp_t)
            print("ego mask", cam, "frac", round(frac, 4), flush=True)
        elif args.ego_mask == "box":
            ego_mask, frac = ego_mask_box(cam, f_t, pp_t)
            print("ego mask", cam, "frac", round(frac, 4), flush=True)
        elif args.ego_mask == "band":
            # positive control only: bottom 25% rows masked, proves whether
            # the inference path reads the ego mask at all
            ego_mask = np.zeros((TGT_H, TGT_W), dtype=np.uint8)
            ego_mask[int(TGT_H * 0.75):] = 255
            print("ego mask", cam, "frac 0.25 (band control)", flush=True)
        else:
            ego_mask = np.zeros((TGT_H, TGT_W), dtype=np.uint8)
        masks.store_camera_masks(cam, {"ego": Image.fromarray(ego_mask)})
        cam_writer = writer.register_component_writer(CameraSensorComponent.Writer, cam)
        for i, frame in enumerate(frames):
            img = np.asarray(Image.open(os.path.join(args.clip, frame, cam + ".png"))
                             .convert("RGB"))
            assert img.shape == (SRC_H, SRC_W, 3), (cam, frame, img.shape)
            rect = rectify(img, f_t, pp_t)
            buf = io.BytesIO()
            Image.fromarray(rect).save(buf, format="PNG")
            t = i * FRAME_GAP_US
            cam_writer.store_frame(
                buf.getvalue(), "png",
                np.array([t, t + EXPOSURE_US], dtype=np.uint64), {}, {})

    # dynamic rig->world, covering [0, interval_stop)
    pose_mats = [t_rig_world(m) for m in metas]
    # extrapolate one step past the last frame for full coverage
    last = pose_mats[-1].copy()
    if n > 1:
        last[:3, 3] = pose_mats[-1][:3, 3] + (pose_mats[-1][:3, 3] - pose_mats[-2][:3, 3])
    pose_mats.append(last)
    pose_ts = [i * FRAME_GAP_US for i in range(n)] + [interval_stop - 1]
    poses.store_dynamic_pose("rig", "world",
                             np.stack(pose_mats).astype(np.float64),
                             np.array(pose_ts, dtype=np.uint64))

    store_paths = writer.finalize()
    if not args.no_aux_depth:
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
    print("wrote", out_json, "cameras", cameras, "frames", n)
    print("stores", seq_json["component_stores"])


if __name__ == "__main__":
    main()
