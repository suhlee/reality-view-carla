#!/usr/bin/env python3
"""핀홀 리그 vs 어안 4대 같은 장면 수집 (2026-12-17).

같은 ego(Model3 autopilot)에 어안 190° 4대와 핀홀 리그(pin4 140° /
pin8 120° 전방위 / pin6 140°, pin_rigs.py)를 달아 찍는다. 라벨용
시맨틱/깊이 어안 4대씩 + GT 1대 포함. pin8/pin6 수집은 VRAM 때문에
어안 RGB를 빼고(--no-fisheye-rgb) 같은 seed/spawn/tick 순서로
재수집해 장면을 맞춘다(ego 궤적 로그로 동일성 확인).

조건은 busy13과 동일 계열: CARLA 1.0, Town10HD_Opt(현재 맵 유지),
교통 30대 seed 42, PoolSize=1000, prewarm 유지. busy13 장면 자체의
재현은 아니며(교통/ego 궤적 재현 불가), 두 리그가 같은 장면을
동시에 보는 것이 이 수집의 핵심이다.

실행 (서버 venv10, CARLA 1.0 기동 후):
    python dual_collect.py --frames 120 --out ~/carla-work/dual-data
"""

import argparse
import json
import os
import queue
import random
import time

import carla

from collect import RIGS, make_camera
from pin_rigs import PIN_RIGS
CAMS = ("front", "rear", "left", "right")


def make_pinhole(world, ego, pose, fov, width=1280, height=720):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("fov", str(fov))
    bp.set_attribute("image_size_x", str(width))
    bp.set_attribute("image_size_y", str(height))
    x, y, z, pitch, yaw, roll = pose
    transform = carla.Transform(
        carla.Location(x=x, y=y, z=z),
        carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
    sensor = world.spawn_actor(
        bp, transform, attach_to=ego,
        attachment_type=carla.AttachmentType.Rigid)
    q = queue.Queue()
    sensor.listen(q.put)
    return sensor, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--out", default="~/carla-work/dual-data")
    ap.add_argument("--traffic", type=int, default=30)
    ap.add_argument("--traffic-seed", type=int, default=42)
    ap.add_argument("--spawn-index", type=int, default=0)
    ap.add_argument("--pin-rig", choices=sorted(PIN_RIGS), default="pin4")
    ap.add_argument("--no-fisheye-rgb", action="store_true")
    ap.add_argument("--map", dest="map_name", default=None,
                    help="수집 전 로드할 맵 (collect.py와 같은 EmptyMap 경유)")
    ap.add_argument("--weather", default=None,
                    help="날씨 프리셋 이름 (carla.WeatherParameters 속성명)")
    ap.add_argument("--traffic-radius", type=float, default=0.0,
                    help="교통 스폰 후보를 ego에서 이 거리(m) 이내로 제한")
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if args.map_name:
        # collect.py와 동일: 직접 전환은 Vulkan OOM 크래시, EmptyMap 경유
        try:
            current_map = world.get_map().name
        except Exception:  # noqa: BLE001
            current_map = None
        if current_map and (current_map == args.map_name
                            or current_map.endswith("/" + args.map_name)):
            print(f"map already loaded: {current_map}", flush=True)
        else:
            client.set_timeout(300.0)
            try:
                if args.map_name != "EmptyMap":
                    client.load_world("EmptyMap")
                    time.sleep(5)
                world = client.load_world(args.map_name)
            finally:
                client.set_timeout(60.0)
            print(f"map loaded: {args.map_name} (via EmptyMap)", flush=True)
    if args.weather:
        preset = getattr(carla.WeatherParameters, args.weather, None)
        if preset is None:
            ap.error(f"unknown weather preset: {args.weather}")
        world.set_weather(preset)
        print(f"weather set: {args.weather}", flush=True)
    print("map:", world.get_map().name, flush=True)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    actors = []
    try:
        bp_lib = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        spawn = spawn_points[args.spawn_index % len(spawn_points)]
        ego = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"), spawn)
        actors.append(ego)
        ego.set_autopilot(True)

        # prewarm (collect.py와 동일: 더미 GT -> 더미 front 어안)
        for dummy, dw, dh in (("gt", 1280, 720), ("front", 1280, 720),
                              ("front_semantic", 640, 360)):
            pose = RIGS["surface"][dummy.replace("_semantic", "")]
            sensor, q = make_camera(world, ego, dummy, pose, dw, dh,
                                    mode="fisheye10",
                                    face_size=256 if "semantic" in dummy else 512,
                                    role_name="prewarm")
            for _ in range(15):
                world.tick()
                q.get(timeout=30.0)
            sensor.destroy()
            world.tick()

        queues = {}
        for name in CAMS:
            pose = RIGS["surface"][name]
            if not args.no_fisheye_rgb:
                s, q = make_camera(world, ego, name, pose, 1280, 720,
                                   mode="fisheye10", face_size=512)
                actors.append(s); queues[name] = q
            s, q = make_camera(world, ego, f"{name}_semantic", pose,
                               640, 360, mode="fisheye10", face_size=256)
            actors.append(s); queues[f"{name}_semantic"] = q
            s, q = make_camera(world, ego, f"{name}_depth", pose,
                               640, 360, mode="fisheye10", face_size=256)
            actors.append(s); queues[f"{name}_depth"] = q
        for prefix, pos, pitch, yaw, fov in PIN_RIGS[args.pin_rig]:
            s, q = make_pinhole(world, ego,
                                (pos[0], pos[1], pos[2], pitch, yaw, 0), fov)
            actors.append(s); queues[prefix] = q
        s, q = make_camera(world, ego, "gt", RIGS["surface"]["gt"],
                           1280, 720, mode="fisheye10", face_size=512)
        actors.append(s); queues["gt"] = q
        print(f"sensors: {len(queues)}", flush=True)

        def drain(count):
            for _ in range(count):
                world.tick()
                for q in queues.values():
                    q.get(timeout=30.0)

        drain(10)

        # 교통 (collect.py와 같은 방식/seed)
        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.traffic_seed)
        rng = random.Random(args.traffic_seed)
        vehicle_bps = [bp for bp in bp_lib.filter("vehicle.*")
                       if bp.get_attribute("number_of_wheels").as_int() == 4][:6]
        candidates = [p for p in spawn_points
                      if p.location.distance(spawn.location) > 15.0
                      and (args.traffic_radius <= 0
                           or p.location.distance(spawn.location)
                           <= args.traffic_radius)]
        rng.shuffle(candidates)
        spawned = 0
        for point in candidates:
            if spawned >= args.traffic:
                break
            bp = rng.choice(vehicle_bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(
                    bp.get_attribute("color").recommended_values))
            vehicle = world.try_spawn_actor(bp, point)
            if vehicle is None:
                continue
            vehicle.set_autopilot(True, tm.get_port())
            actors.append(vehicle)
            spawned += 1
            drain(2)
        print(f"traffic spawned: {spawned}/{args.traffic}", flush=True)
        drain(10)

        meta = {"pin_rig": args.pin_rig,
                "fisheye_rgb": not args.no_fisheye_rgb, "traffic": spawned,
                "traffic_seed": args.traffic_seed,
                "traffic_radius": args.traffic_radius,
                "spawn_index": args.spawn_index,
                "weather": args.weather,
                "map": world.get_map().name, "frames": args.frames,
                "sensors": sorted(queues)}
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        t0 = time.time()
        ego_log = []
        for i in range(args.frames):
            frame = world.tick()
            images = {n: q.get(timeout=30.0) for n, q in queues.items()}
            assert all(img.frame == frame for img in images.values()), \
                f"frame mismatch at {frame}"
            fdir = os.path.join(out, f"frame_{i:06d}")
            os.makedirs(fdir, exist_ok=True)
            for n, img in images.items():
                img.save_to_disk(os.path.join(fdir, f"{n}.png"))
            loc = ego.get_location()
            rot = ego.get_transform().rotation
            ego_log.append({"frame": i, "x": loc.x, "y": loc.y,
                            "z": loc.z, "yaw": rot.yaw})
            if i % 10 == 0:
                print(f"frame {i} ego=({loc.x:.1f},{loc.y:.1f}) "
                      f"{time.time() - t0:.0f}s", flush=True)
        with open(os.path.join(out, "ego_log.json"), "w") as f:
            json.dump(ego_log, f)
        print(f"done {args.frames} frames in {time.time() - t0:.0f}s",
              flush=True)
    finally:
        for a in reversed(actors):
            try:
                a.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    main()
