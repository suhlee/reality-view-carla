#!/usr/bin/env python3
"""rig 비교 수집: 정지 ego + 앞뒤 가림 띠 안/밖 콘 마커 (2026-12-15).

같은 spawn point에서 rig(current|surface)만 바꿔 수집한다.
콘 위치(ego 좌표): 앞 가림 띠(0.62m) 안 x=2.67, 밖 x=3.20,
뒤 가림 띠(0.26m) 안 x=-2.55, 밖 x=-3.00. 각 y=±0.45.
서버에서 CARLA 1.0 venv로 실행: python collect_rig_compare.py --rig surface --out out-surface
"""
import argparse
import json
import math
import os
import queue
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carla  # noqa: E402
from collect import RIGS, make_camera, location_dict, rotation_dict  # noqa: E402

CONES = [(2.67, -0.45), (2.67, 0.45), (3.20, -0.45), (3.20, 0.45),
         (-2.55, -0.45), (-2.55, 0.45), (-3.00, -0.45), (-3.00, 0.45)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rig", choices=sorted(RIGS), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=5)
    args = p.parse_args()

    client = carla.Client("localhost", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    actors = []
    try:
        bp_lib = world.get_blueprint_library()
        ego = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"),
                                world.get_map().get_spawn_points()[0])
        actors.append(ego)
        bb = ego.bounding_box
        print(f"ego bbox extent x={bb.extent.x:.3f} y={bb.extent.y:.3f} "
              f"z={bb.extent.z:.3f} loc z={bb.location.z:.3f}", flush=True)
        ego_tf = ego.get_transform()
        yaw = math.radians(ego_tf.rotation.yaw)

        def ego_to_world(x, y, z=0.0):
            return carla.Location(
                x=ego_tf.location.x + x * math.cos(yaw) - y * math.sin(yaw),
                y=ego_tf.location.y + x * math.sin(yaw) + y * math.cos(yaw),
                z=ego_tf.location.z + z)

        cone_bp = None
        for cand in ("static.prop.trafficcone", "static.prop.trafficwarning"):
            found = bp_lib.filter(cand)
            if found:
                cone_bp = found[0]
                break
        if cone_bp is None:
            props = [b.id for b in bp_lib.filter("static.prop.*")]
            print("NO_CONE_BLUEPRINT", props[:40], flush=True)
        else:
            print(f"cone blueprint: {cone_bp.id}", flush=True)
            for cx, cy in CONES:
                cone = world.try_spawn_actor(
                    cone_bp, carla.Transform(ego_to_world(cx, cy, 0.3)))
                if cone is None:
                    print(f"cone spawn failed at {cx},{cy}", flush=True)
                else:
                    actors.append(cone)

        # prewarm (VRAM 8GiB OOM 회피, collect.py와 동일)
        for dummy in ("gt", "front"):
            sensor, q = make_camera(world, ego, dummy, RIGS[args.rig][dummy],
                                    1280, 720, role_name="prewarm")
            for _ in range(15):
                world.tick()
                q.get(timeout=30.0)
            sensor.destroy()
            world.tick()

        queues = {}
        for name, pose in RIGS[args.rig].items():
            sensor, q = make_camera(world, ego, name, pose, 1280, 720)
            actors.append(sensor)
            queues[name] = q
        for _ in range(10):
            world.tick()
            for q in queues.values():
                q.get(timeout=30.0)

        os.makedirs(args.out, exist_ok=True)
        tick_times = []
        for i in range(args.frames):
            t0 = time.perf_counter()
            frame = world.tick()
            images = {n: q.get(timeout=30.0) for n, q in queues.items()}
            tick_times.append(time.perf_counter() - t0)
            assert all(img.frame == frame for img in images.values()), \
                f"frame mismatch {frame}"
            fd = os.path.join(args.out, f"frame_{i:06d}")
            os.makedirs(fd, exist_ok=True)
            for name, img in images.items():
                img.save_to_disk(os.path.join(fd, f"{name}.png"))
            meta = {"frame": frame, "index": i, "rig": args.rig,
                    "ego_location": location_dict(ego.get_location()),
                    "ego_rotation": rotation_dict(ego.get_transform().rotation),
                    "cones_ego_xy": CONES,
                    "cameras": {n: {"location": location_dict(im.transform.location),
                                    "rotation": rotation_dict(im.transform.rotation)}
                                for n, im in images.items()}}
            with open(os.path.join(fd, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            print(f"saved {args.rig} frame {i}", flush=True)
        ms = sorted(t * 1000 for t in tick_times)
        print(f"tick ms median={ms[len(ms)//2]:.1f} frames={len(ms)}", flush=True)
    finally:
        for actor in reversed(actors):
            actor.destroy()
        world.apply_settings(original)


if __name__ == "__main__":
    main()
