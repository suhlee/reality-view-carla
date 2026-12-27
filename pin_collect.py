#!/usr/bin/env python3
"""핀홀 pin8 RGB+depth 수집 (B/C 핀홀 재실험 공용, 2026-12-27).
어안 B 수집(b-depth-collect.sh)과 같은 런/선택 규칙, 입력만 pin8
(120도 8대, pin_rigs.py) RGB 1280x720 + depth 640x360으로 교체.
GT는 기존과 같은 핀홀 fov90. 시맨틱 없음."""
import argparse, json, os, queue, random, time
import carla
from collect import RIGS, make_camera
from pin_rigs import PIN_RIGS

def make_pin(world, ego, pose, fov, width, height, depth=False):
    bp = world.get_blueprint_library().find(
        "sensor.camera.depth" if depth else "sensor.camera.rgb")
    bp.set_attribute("fov", str(fov))
    bp.set_attribute("image_size_x", str(width))
    bp.set_attribute("image_size_y", str(height))
    x, y, z, pitch, yaw, roll = pose
    tr = carla.Transform(carla.Location(x=x, y=y, z=z),
                         carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
    s = world.spawn_actor(bp, tr, attach_to=ego,
                          attachment_type=carla.AttachmentType.Rigid)
    q = queue.Queue(); s.listen(q.put); return s, q

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--traffic", type=int, default=12)
    ap.add_argument("--traffic-seed", type=int, default=42)
    ap.add_argument("--traffic-radius", type=float, default=0.0)
    ap.add_argument("--spawn-index", type=int, default=0)
    ap.add_argument("--map", dest="map_name", default=None)
    ap.add_argument("--weather", default=None)
    ap.add_argument("--save-stride", type=int, default=1)
    ap.add_argument("--save-skip-first", type=int, default=0)
    ap.add_argument("--save-min-dist", type=float, default=0.0)
    ap.add_argument("--save-min-yaw-deg", type=float, default=10.0)
    args = ap.parse_args()
    out = os.path.expanduser(args.out); os.makedirs(out, exist_ok=True)
    client = carla.Client("localhost", 2000); client.set_timeout(60.0)
    world = client.get_world()
    if args.map_name:
        cur = world.get_map().name
        if True:  # 기본 로드 Town10 상태 Vulkan OOM, EmptyMap 경유 강제
            client.set_timeout(300.0)
            try:
                if args.map_name != "EmptyMap":
                    client.load_world("EmptyMap"); time.sleep(5)
                world = client.load_world(args.map_name)
            finally:
                client.set_timeout(60.0)
            print(f"map loaded: {args.map_name} (via EmptyMap)", flush=True)
        else:
            print(f"map already loaded: {cur}", flush=True)
    if args.weather:
        world.set_weather(getattr(carla.WeatherParameters, args.weather))
        print(f"weather set: {args.weather}", flush=True)
    print("map:", world.get_map().name, flush=True)
    st = world.get_settings(); st.synchronous_mode = True
    st.fixed_delta_seconds = 0.05; world.apply_settings(st)
    actors = []
    try:
        bp_lib = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        spawn = spawn_points[args.spawn_index % len(spawn_points)]
        print(f"spawn_index {args.spawn_index % len(spawn_points)}", flush=True)
        ego = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"), spawn)
        actors.append(ego); ego.set_autopilot(True)
        # prewarm dummy GT (collect.py와 동일 취지)
        s, q = make_camera(world, ego, "gt", RIGS["surface"]["gt"],
                           1280, 720, mode="fisheye10", face_size=512,
                           role_name="prewarm")
        for _ in range(15):
            world.tick(); q.get(timeout=30.0)
        s.destroy(); world.tick()
        queues = {}
        for prefix, pos, pitch, yaw, fov in PIN_RIGS["pin8"]:
            pose = (pos[0], pos[1], pos[2], pitch, yaw, 0)
            s, q = make_pin(world, ego, pose, fov, 1280, 720)
            actors.append(s); queues[prefix] = q
            s, q = make_pin(world, ego, pose, fov, 640, 360, depth=True)
            actors.append(s); queues[f"{prefix}_depth"] = q
        s, q = make_camera(world, ego, "gt", RIGS["surface"]["gt"],
                           1280, 720, mode="fisheye10", face_size=512)
        actors.append(s); queues["gt"] = q
        print(f"sensors: {len(queues)}", flush=True)
        def drain(n):
            for _ in range(n):
                world.tick()
                for q in queues.values(): q.get(timeout=30.0)
        drain(10)
        tm = client.get_trafficmanager(8000); tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.traffic_seed)
        rng = random.Random(args.traffic_seed)
        vehicle_bps = [bp for bp in bp_lib.filter("vehicle.*")
                       if bp.get_attribute("number_of_wheels").as_int() == 4][:6]
        cand = [p for p in spawn_points
                if p.location.distance(spawn.location) > 15.0
                and (args.traffic_radius <= 0
                     or p.location.distance(spawn.location) <= args.traffic_radius)]
        rng.shuffle(cand); spawned = 0
        for point in cand:
            if spawned >= args.traffic: break
            bp = rng.choice(vehicle_bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(
                    bp.get_attribute("color").recommended_values))
            v = world.try_spawn_actor(bp, point)
            if v is None: continue
            v.set_autopilot(True, tm.get_port()); actors.append(v)
            spawned += 1; drain(2)
        print(f"traffic vehicles spawned: {spawned}/{args.traffic}", flush=True)
        drain(10)
        meta = {"pin_rig": "pin8", "traffic": spawned,
                "traffic_seed": args.traffic_seed,
                "spawn_index": args.spawn_index, "weather": args.weather,
                "map": world.get_map().name, "frames": args.frames,
                "sensors": sorted(queues)}
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
        t0 = time.time(); saved = 0; last = None; ego_log = []
        for i in range(args.frames):
            frame = world.tick()
            images = {n: q.get(timeout=30.0) for n, q in queues.items()}
            assert all(im.frame == frame for im in images.values())
            loc = ego.get_location(); yaw = ego.get_transform().rotation.yaw
            ego_log.append({"frame": i, "x": loc.x, "y": loc.y, "yaw": yaw})
            cand_save = (i >= args.save_skip_first and
                         (i - args.save_skip_first) % args.save_stride == 0)
            if cand_save and args.save_min_dist > 0 and last is not None:
                dist = ((loc.x-last[0])**2 + (loc.y-last[1])**2) ** 0.5
                dyaw = abs((yaw-last[2]+180.0) % 360.0 - 180.0)
                cand_save = dist >= args.save_min_dist or dyaw >= args.save_min_yaw_deg
            if not cand_save: continue
            last = (loc.x, loc.y, yaw); saved += 1
            fdir = os.path.join(out, f"frame_{i:06d}")
            os.makedirs(fdir, exist_ok=True)
            for n, im in images.items():
                im.save_to_disk(os.path.join(fdir, f"{n}.png"))
            json.dump({"frame": frame, "index": i,
                       "ego_location": {"x": loc.x, "y": loc.y, "z": loc.z},
                       "ego_yaw": yaw},
                      open(os.path.join(fdir, "meta.json"), "w"))
            if saved % 20 == 0:
                print(f"saved {saved} frame {i} {time.time()-t0:.0f}s", flush=True)
        json.dump(ego_log, open(os.path.join(out, "ego_log.json"), "w"))
        print(f"done frames={args.frames} saved={saved} "
              f"in {time.time()-t0:.0f}s", flush=True)
    finally:
        for a in reversed(actors):
            try: a.destroy()
            except Exception: pass

if __name__ == "__main__":
    main()
