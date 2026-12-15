#!/usr/bin/env python3
"""같은 장면에서 카메라 방식 3종을 비교한다 (2026-12-15 어안 방식 비교).

비교 대상 (전부 front rig 위치 x=2.0,y=0,z=1.5,pitch=-10, 정지 차량):
  1. official : CARLA 0.9.16 공식 어안 sensor.camera.rgb.wide_angle_lens,
                camera_model=equidistant, fov=190, 1280x720
                (+ fov_mask=true 변형, 720x720 정사각 변형)
  2. pinhole  : sensor.camera.rgb 광각 fov=120 / 140 (렌즈 왜곡 끔)
  3. cubemap  : 6면 핀홀 90도(512x512) 렌더 후 등거리 어안 190도로 재투영
  + GT 관전 카메라(핀홀 90) 참고 이미지
  + 수집 속도: 공식 어안 4대 / 핀홀140 4대 동시 수집 tick 시간

각 단계는 센서를 새로 스폰하고 warmup 후 N tick 시간을 재며,
마지막 프레임을 PNG로 저장하고 report.json에 지표를 남긴다.

사용법 (CARLA 서버 실행 중):
    python compare_cameras.py --out results/2026-12-15_camera_compare
"""

import argparse
import json
import math
import os
import queue
import struct
import subprocess
import time
import zlib

import numpy as np

import carla

FRONT = (2.0, 0.0, 1.5, -10, 0, 0)
RIG4 = {
    "front": (2.0, 0.0, 1.5, -10, 0, 0),
    "rear": (-2.2, 0.0, 1.5, -10, 180, 0),
    "left": (0.0, -1.0, 1.5, -15, -90, 0),
    "right": (0.0, 1.0, 1.5, -15, 90, 0),
}
GT = (-8.0, 0.0, 5.0, -25, 0, 0)
# 큐브맵 6면: ego 축 정렬. (pitch, yaw) — 위/아래는 pitch +-90.
CUBE_FACES = {
    "front": (0, 0), "right": (0, 90), "back": (0, 180),
    "left": (0, -90), "up": (90, 0), "down": (-90, 0),
}


def write_png(path, rgb):
    """numpy uint8 HxWx3 -> PNG (PIL 없는 환경용 최소 인코더)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def gpu_mem_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=10)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def image_stats(img):
    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(
        img.height, img.width, 4)[:, :, :3].astype(np.int32)  # BGRA
    black = float(np.mean(np.all(arr < 8, axis=2)))
    corners = [arr[:40, :40], arr[:40, -40:], arr[-40:, :40], arr[-40:, -40:]]
    return {
        "width": img.width, "height": img.height,
        "mean_rgb_bgr": [round(float(arr[:, :, i].mean()), 1) for i in range(3)],
        "black_fraction": round(black, 4),
        "corner_mean": [round(float(c.mean()), 1) for c in corners],
        "center_mean": round(float(
            arr[img.height // 2 - 20:img.height // 2 + 20,
                img.width // 2 - 20:img.width // 2 + 20].mean()), 1),
    }


def spawn_cam(world, ego, bp_id, pose, width, height, attrs):
    bp = world.get_blueprint_library().find(bp_id)
    bp.set_attribute("image_size_x", str(width))
    bp.set_attribute("image_size_y", str(height))
    for k, v in attrs.items():
        bp.set_attribute(k, str(v))
    x, y, z, pitch, yaw, roll = pose
    tf = carla.Transform(carla.Location(x=x, y=y, z=z),
                         carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
    sensor = world.spawn_actor(bp, tf, attach_to=ego,
                               attachment_type=carla.AttachmentType.Rigid)
    q = queue.Queue()
    sensor.listen(q.put)
    return sensor, q


def run_phase(world, ego, name, cam_specs, out_dir, ticks=20, warmup=3):
    """cam_specs: {저장명: (bp_id, pose, w, h, attrs)}"""
    sensors, queues = [], {}
    try:
        for cname, (bp_id, pose, w, h, attrs) in cam_specs.items():
            s, q = spawn_cam(world, ego, bp_id, pose, w, h, attrs)
            sensors.append(s)
            queues[cname] = q
        last = {}
        for _ in range(warmup):
            frame = world.tick()
            last = {n: q.get(timeout=30) for n, q in queues.items()}
            assert all(i.frame == frame for i in last.values())
        times = []
        for _ in range(ticks):
            t0 = time.perf_counter()
            frame = world.tick()
            last = {n: q.get(timeout=30) for n, q in queues.items()}
            times.append(time.perf_counter() - t0)
            assert all(i.frame == frame for i in last.values())
        saved = {}
        for cname, img in last.items():
            path = os.path.join(out_dir, f"{name}_{cname}.png")
            img.save_to_disk(path)
            saved[cname] = {"file": os.path.basename(path),
                            "stats": image_stats(img)}
        times_ms = sorted(t * 1000 for t in times)
        result = {
            "cameras": saved,
            "tick_ms_mean": round(sum(times_ms) / len(times_ms), 1),
            "tick_ms_median": round(times_ms[len(times_ms) // 2], 1),
            "tick_ms_min": round(times_ms[0], 1),
            "ticks": ticks,
            "gpu_mem_mib": gpu_mem_mib(),
        }
        print(f"[{name}] median tick {result['tick_ms_median']}ms "
              f"gpu {result['gpu_mem_mib']}MiB", flush=True)
        return result, last
    finally:
        for s in sensors:
            s.destroy()
        world.tick()  # 파괴 반영


def cubemap_to_fisheye(face_imgs, width=1280, height=720, fov_deg=190.0,
                       pitch_deg=-10.0):
    """6면 큐브맵(ego 축 정렬) -> 등거리 어안. 원은 높이에 내접 가정(rig.yaml).

    좌표계: x=전방, y=오른쪽, z=위. 어안 광축은 pitch_deg만큼 숙여져 있다.
    """
    faces = {}
    for name, img in face_imgs.items():
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(
            img.height, img.width, 4)[:, :, :3][:, :, ::-1]  # BGRA->RGB
        faces[name] = arr.astype(np.float32)
    # 각 면의 (forward, right, up) 기저 (ego 좌표)
    basis = {
        "front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "right": ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
        "back": ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
        "left": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        "up": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
        "down": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    }
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    r_max = height / 2.0
    theta_max = math.radians(fov_deg / 2.0)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx, dy = xx - cx, yy - cy  # dy: 아래 방향
    r = np.hypot(dx, dy)
    theta = r / r_max * theta_max
    phi = np.arctan2(dy, dx)  # 오른쪽 축에서 아래쪽으로 잰 각
    # 카메라 좌표 방향 (x=광축, y=오른쪽, z=위)
    d_cam = np.stack([np.cos(theta),
                      np.sin(theta) * np.cos(phi),
                      -np.sin(theta) * np.sin(phi)], axis=-1)
    # pitch 회전으로 ego 좌표로
    p = math.radians(pitch_deg)
    f_cam = np.array([math.cos(p), 0, math.sin(p)], dtype=np.float32)
    r_cam = np.array([0, 1, 0], dtype=np.float32)
    u_cam = np.array([-math.sin(p), 0, math.cos(p)], dtype=np.float32)
    d = (d_cam[..., 0:1] * f_cam + d_cam[..., 1:2] * r_cam
         + d_cam[..., 2:3] * u_cam)
    out = np.zeros((height, width, 3), dtype=np.float32)
    valid = r <= r_max
    axis = np.argmax(np.abs(d), axis=-1)
    face_of = {(0, 1): "front", (0, -1): "back", (1, 1): "right",
               (1, -1): "left", (2, 1): "up", (2, -1): "down"}
    for (ax, sign), fname in face_of.items():
        sel = valid & (axis == ax) & (np.sign(d[..., ax]) == sign)
        if not sel.any():
            continue
        fwd, rgt, up = [np.array(v, dtype=np.float32) for v in basis[fname]]
        dd = d[sel]
        c = dd @ fwd
        a = (dd @ rgt) / c
        b = (dd @ up) / c
        fh, fw = faces[fname].shape[:2]
        u = np.clip((a * 0.5 + 0.5) * (fw - 1), 0, fw - 1)
        v = np.clip((0.5 - b * 0.5) * (fh - 1), 0, fh - 1)
        u0, v0 = u.astype(np.int32), v.astype(np.int32)
        u1, v1 = np.minimum(u0 + 1, fw - 1), np.minimum(v0 + 1, fh - 1)
        fu, fv = (u - u0)[:, None], (v - v0)[:, None]
        img = faces[fname]
        out[sel] = (img[v0, u0] * (1 - fu) * (1 - fv)
                    + img[v0, u1] * fu * (1 - fv)
                    + img[v1, u0] * (1 - fu) * fv
                    + img[v1, u1] * fu * fv)
    return out.astype(np.uint8), float(np.mean(~valid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", default="camera-compare")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    report = {"map": world.get_map().name,
              "client_version": client.get_client_version(),
              "server_version": client.get_server_version(),
              "gpu_mem_mib_start": gpu_mem_mib(), "phases": {}}

    # 공식 어안 블루프린트 속성 덤프 (0.9.16 실제 속성 확인)
    bp_lib = world.get_blueprint_library()
    wide = [b.id for b in bp_lib.filter("sensor.camera.*wide*")]
    report["wide_angle_blueprints"] = wide
    if wide:
        bp = bp_lib.find("sensor.camera.rgb.wide_angle_lens")
        report["wide_angle_attrs"] = {
            a.id: a.as_str() for a in bp}
        print("wide_angle attrs:", report["wide_angle_attrs"], flush=True)

    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    ego = None
    try:
        ego_bp = bp_lib.find("vehicle.tesla.model3")
        spawn = world.get_map().get_spawn_points()[0]
        ego = world.spawn_actor(ego_bp, spawn)
        ego.apply_control(carla.VehicleControl(hand_brake=True))
        world.tick()
        report["ego_location"] = {"x": ego.get_location().x,
                                  "y": ego.get_location().y,
                                  "z": ego.get_location().z}
        report["weather"] = str(world.get_weather())

        def phase(name, specs, ticks=20):
            try:
                res, last = run_phase(world, ego, name, specs, args.out,
                                      ticks=ticks)
                report["phases"][name] = res
                return last
            except Exception as e:  # 한 단계 실패가 전체를 막지 않게
                report["phases"][name] = {"error": f"{type(e).__name__}: {e}"}
                print(f"[{name}] ERROR {e}", flush=True)
                return None

        # GT 참고
        phase("gt", {"gt": ("sensor.camera.rgb", GT, 1280, 720,
                            {"fov": 90})}, ticks=5)
        # 1) 공식 어안 equidistant 190
        phase("official", {"front": (
            "sensor.camera.rgb.wide_angle_lens", FRONT, 1280, 720,
            {"camera_model": "equidistant", "fov": 190})})
        phase("official_mask", {"front": (
            "sensor.camera.rgb.wide_angle_lens", FRONT, 1280, 720,
            {"camera_model": "equidistant", "fov": 190,
             "fov_mask": "true"})}, ticks=5)
        phase("official_square", {"front": (
            "sensor.camera.rgb.wide_angle_lens", FRONT, 720, 720,
            {"camera_model": "equidistant", "fov": 190})}, ticks=5)
        # 2) 핀홀 광각
        phase("pinhole120", {"front": (
            "sensor.camera.rgb", FRONT, 1280, 720, {"fov": 120})})
        phase("pinhole140", {"front": (
            "sensor.camera.rgb", FRONT, 1280, 720, {"fov": 140})})
        # 3) 큐브맵 6면 -> 재투영
        cube_specs = {
            fname: ("sensor.camera.rgb",
                    (FRONT[0], FRONT[1], FRONT[2], pitch, yaw, 0),
                    512, 512, {"fov": 90})
            for fname, (pitch, yaw) in CUBE_FACES.items()}
        last = phase("cubemap", cube_specs)
        if last:
            t0 = time.perf_counter()
            reproj, outside = cubemap_to_fisheye(last)
            reproj_ms = (time.perf_counter() - t0) * 1000
            write_png(os.path.join(args.out, "cubemap_reproj_front.png"),
                      reproj)
            report["phases"]["cubemap"]["reprojection"] = {
                "file": "cubemap_reproj_front.png",
                "ms": round(reproj_ms, 1),
                "outside_circle_fraction": round(outside, 4),
                "black_fraction": round(
                    float(np.mean(np.all(reproj < 8, axis=2))), 4),
            }
            print(f"[cubemap] reprojection {reproj_ms:.0f}ms", flush=True)
        # 수집 속도: 4대 동시
        phase("official4", {
            n: ("sensor.camera.rgb.wide_angle_lens", pose, 1280, 720,
                {"camera_model": "equidistant", "fov": 190})
            for n, pose in RIG4.items()})
        phase("pinhole140_4", {
            n: ("sensor.camera.rgb", pose, 1280, 720, {"fov": 140})
            for n, pose in RIG4.items()})
    finally:
        if ego is not None:
            ego.destroy()
        world.apply_settings(original)
        report["gpu_mem_mib_end"] = gpu_mem_mib()
        with open(os.path.join(args.out, "report.json"), "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
