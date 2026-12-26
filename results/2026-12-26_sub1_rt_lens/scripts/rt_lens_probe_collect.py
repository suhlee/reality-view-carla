#!/usr/bin/env python3
"""(깊이센서·서브1) CARLA rt_lens 프로브+수집 (2026-12-26, venv10).

메인 8GiB에서 kannala_brandt 190도 1280x720 spp8 1대도 Vulkan OOM
크래시였던 sensor.camera.rt_lens를 서브1 97.9GB에서 시도한다.
단계: 속성 덤프 -> 1대/4대 타이밍(해상도·spp·camera_model 변형)
-> 수집 2패스(등거리 어안 vs rt_lens, 같은 초기 자세·같은 제어,
주차 차량 배치, 깊이센서 4대+GT 동시). 시맨틱 수집 없음.
서버 기동/종료는 드라이버 셸이 담당하고 반드시 중지한다.
"""
import argparse, json, os, queue, subprocess, time
import carla

RIG = {
    "front": (2.40, 0.0, 0.75, -10, 0, 0),
    "rear": (-2.40, 0.0, 0.85, -10, 180, 0),
    "left": (0.0, -1.0, 1.5, -15, -90, 0),
    "right": (0.0, 1.0, 1.5, -15, 90, 0),
}
GT = (-8.0, 0.0, 5.0, -25, 0, 0)


def gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=10)
        m, u = out.strip().splitlines()[0].split(",")
        return {"mem_mib": int(m), "util_pct": int(u)}
    except Exception:
        return None


def spawn_cam(world, ego, bp_id, pose, w, h, attrs):
    bp = world.get_blueprint_library().find(bp_id)
    bp.set_attribute("image_size_x", str(w))
    bp.set_attribute("image_size_y", str(h))
    for k, v in attrs.items():
        bp.set_attribute(k, str(v))
    x, y, z, pitch, yaw, roll = pose
    tf = carla.Transform(carla.Location(x=x, y=y, z=z),
                         carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
    s = world.spawn_actor(bp, tf, attach_to=ego,
                          attachment_type=carla.AttachmentType.Rigid)
    q = queue.Queue()
    s.listen(q.put)
    return s, q


def run_phase(world, ego, name, specs, out, ticks=10, warmup=3):
    sensors, queues = [], {}
    try:
        for n, (bp_id, pose, w, h, attrs) in specs.items():
            s, q = spawn_cam(world, ego, bp_id, pose, w, h, attrs)
            sensors.append(s)
            queues[n] = q
        last = {}
        for _ in range(warmup):
            f = world.tick()
            last = {n: q.get(timeout=180) for n, q in queues.items()}
        times = []
        for _ in range(ticks):
            t0 = time.perf_counter()
            f = world.tick()
            last = {n: q.get(timeout=180) for n, q in queues.items()}
            times.append(time.perf_counter() - t0)
            assert all(i.frame == f for i in last.values()), "frame mismatch"
        files = {}
        for n, img in last.items():
            p = os.path.join(out, f"{name}_{n}.png")
            img.save_to_disk(p)
            files[n] = {"file": os.path.basename(p), "width": img.width,
                        "height": img.height, "frame": img.frame}
        ms = sorted(t * 1000 for t in times)
        res = {"cameras": files, "tick_ms_median": round(ms[len(ms) // 2], 1),
               "tick_ms_mean": round(sum(ms) / len(ms), 1), "ticks": ticks,
               "gpu": gpu()}
        print(f"[{name}] median {res['tick_ms_median']}ms gpu {res['gpu']}",
              flush=True)
        return res
    finally:
        for s in sensors:
            s.destroy()
        try:
            world.tick()
        except Exception:
            pass


def collect_pass(world, ego, mode, out, frames=60):
    """mode: equi | rt_kannala | rt_equidistant. 같은 제어 반복."""
    os.makedirs(out, exist_ok=True)
    specs = {}
    for n, pose in RIG.items():
        if mode == "equi":
            specs[n] = ("sensor.camera.rgb_fisheye", pose, 1280, 720,
                        {"camera_model": "equidistant", "fov": 190,
                         "face_size": 512})
        elif mode == "rt_kannala":
            specs[n] = ("sensor.camera.rt_lens", pose, 1280, 720,
                        {"camera_model": "kannala_brandt", "fov": 190,
                         "samples_per_pixel": 8})
        elif mode == "rt_equidistant":
            specs[n] = ("sensor.camera.rt_lens", pose, 1280, 720,
                        {"camera_model": "equidistant", "fov": 190,
                         "samples_per_pixel": 8})
        elif mode == "rt_fx":
            specs[n] = ("sensor.camera.rt_lens", pose, 1280, 720,
                        {"camera_model": "equidistant", "fx": 0.16964,
                         "fy": 0.16964, "cx": 0.5, "cy": 0.5,
                         "theta_max_deg": 95,
                         "samples_per_pixel": 8})
        specs[n + "_depth"] = ("sensor.camera.depth_fisheye", pose, 640, 360,
                               {"camera_model": "equidistant", "fov": 190,
                                "face_size": 256})
    specs["gt"] = ("sensor.camera.rgb", GT, 1280, 720, {"fov": 90})
    sensors, queues = [], {}
    try:
        for n, (bp_id, pose, w, h, attrs) in specs.items():
            s, q = spawn_cam(world, ego, bp_id, pose, w, h, attrs)
            sensors.append(s)
            queues[n] = q
        ego.apply_control(carla.VehicleControl(hand_brake=True))
        for _ in range(5):
            f = world.tick()
            _ = {n: q.get(timeout=180) for n, q in queues.items()}
        times = []
        for i in range(frames):
            ego.apply_control(carla.VehicleControl(
                throttle=0.35, steer=0.0, hand_brake=False))
            t0 = time.perf_counter()
            f = world.tick()
            last = {n: q.get(timeout=180) for n, q in queues.items()}
            times.append(time.perf_counter() - t0)
            fd = os.path.join(out, f"frame_{i:06d}")
            os.makedirs(fd, exist_ok=True)
            for n, img in last.items():
                img.save_to_disk(os.path.join(fd, f"{n}.png"))
            loc = ego.get_location()
            vel = ego.get_velocity()
            with open(os.path.join(fd, "meta.json"), "w") as fh:
                json.dump({"frame": f, "index": i,
                           "ego_loc": [loc.x, loc.y, loc.z],
                           "ego_vel": [vel.x, vel.y, vel.z]}, fh)
        ms = sorted(t * 1000 for t in times)
        res = {"mode": mode, "frames": frames,
               "tick_ms_median": round(ms[len(ms) // 2], 1),
               "tick_ms_mean": round(sum(ms) / len(ms), 1), "gpu": gpu()}
        print(f"[collect {mode}] median {res['tick_ms_median']}ms "
              f"gpu {res['gpu']}", flush=True)
        return res
    finally:
        ego.apply_control(carla.VehicleControl(hand_brake=True))
        for s in sensors:
            s.destroy()
        try:
            world.tick()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--rt-mode", default="rt_kannala",
                    choices=["rt_kannala", "rt_equidistant", "rt_fx"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    client = carla.Client("localhost", args.port)
    client.set_timeout(120.0)
    world = client.get_world()
    report = {"map": world.get_map().name,
              "client_version": client.get_client_version(),
              "server_version": client.get_server_version(),
              "gpu_start": gpu(), "phases": {}, "collect": {}}
    bp_lib = world.get_blueprint_library()
    for bp_id in ("sensor.camera.rgb_fisheye", "sensor.camera.rt_lens",
                  "sensor.camera.depth_fisheye"):
        try:
            bp = bp_lib.find(bp_id)
            attrs = {}
            for a in bp:
                try:
                    attrs[a.id] = {"value": a.as_str(),
                                   "recommended": [str(v) for v in
                                                   a.recommended_values]}
                except Exception as e:
                    attrs[a.id] = {"error": str(e)}
            report[bp_id + "_attrs"] = attrs
        except Exception as e:
            report[bp_id + "_attrs"] = {"error": f"{type(e).__name__}: {e}"}
    print("rt_lens attrs:", json.dumps(
        report.get("sensor.camera.rt_lens_attrs"), ensure_ascii=False),
        flush=True)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)
    ego = None
    parked = []
    spawn0 = world.get_map().get_spawn_points()[0]
    try:
        ego = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"), spawn0)
        ego.apply_control(carla.VehicleControl(hand_brake=True))
        world.tick()
        # 주변 주차 차량 (장면 내용 확보, 두 패스 공통)
        import math
        yaw0 = math.radians(spawn0.rotation.yaw)
        fwd = (math.cos(yaw0), math.sin(yaw0))
        right = (-math.sin(yaw0), math.cos(yaw0))
        veh_bps = [b for b in bp_lib.filter("vehicle.*")
                   if int(b.get_attribute("number_of_wheels")) == 4]
        offsets = [(12, 3.5, 0), (20, -3.5, 180), (-10, 4.0, 0),
                   (-16, -4.0, 180), (6, -6.0, 90), (28, 3.5, 0)]
        for i, (dx, dy, dyaw) in enumerate(offsets):
            loc = carla.Location(
                x=spawn0.location.x + fwd[0] * dx + right[0] * dy,
                y=spawn0.location.y + fwd[1] * dx + right[1] * dy,
                z=spawn0.location.z + 0.5)
            rot = carla.Rotation(yaw=spawn0.rotation.yaw + dyaw)
            try:
                v = world.try_spawn_actor(veh_bps[i % len(veh_bps)],
                                          carla.Transform(loc, rot))
                if v is not None:
                    v.apply_control(carla.VehicleControl(hand_brake=True))
                    parked.append(v)
            except Exception as e:
                print("parked spawn fail", i, e, flush=True)
        print("parked", len(parked), flush=True)
        world.tick()

        def phase(name, specs, ticks=10):
            try:
                report["phases"][name] = run_phase(
                    world, ego, name, specs, args.out, ticks=ticks)
            except Exception as e:
                report["phases"][name] = {
                    "error": f"{type(e).__name__}: {e}", "gpu": gpu()}
                print(f"[{name}] ERROR {e}", flush=True)
            with open(os.path.join(args.out, "report.json"), "w") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)

        equi = {"camera_model": "equidistant", "fov": 190, "face_size": 512}
        phase("equi1", {"front": ("sensor.camera.rgb_fisheye",
                                  RIG["front"], 1280, 720, equi)})
        phase("equi4", {n: ("sensor.camera.rgb_fisheye", p, 1280, 720, equi)
                        for n, p in RIG.items()})
        for spp in (1, 4, 8, 16):
            phase(f"rt1_kannala_spp{spp}",
                  {"front": ("sensor.camera.rt_lens", RIG["front"], 1280, 720,
                             {"camera_model": "kannala_brandt", "fov": 190,
                              "samples_per_pixel": spp})}, ticks=5)
        phase("rt1_equidistant_spp8",
              {"front": ("sensor.camera.rt_lens", RIG["front"], 1280, 720,
                         {"camera_model": "equidistant", "fov": 190,
                          "samples_per_pixel": 8})}, ticks=5)
        phase("rt1_kannala_640_spp8",
              {"front": ("sensor.camera.rt_lens", RIG["front"], 640, 360,
                         {"camera_model": "kannala_brandt", "fov": 190,
                          "samples_per_pixel": 8})}, ticks=5)
        phase("rt4_kannala_spp8",
              {n: ("sensor.camera.rt_lens", p, 1280, 720,
                   {"camera_model": "kannala_brandt", "fov": 190,
                    "samples_per_pixel": 8}) for n, p in RIG.items()},
              ticks=5)
        phase("rt4_equidistant_spp8",
              {n: ("sensor.camera.rt_lens", p, 1280, 720,
                   {"camera_model": "equidistant", "fov": 190,
                    "samples_per_pixel": 8}) for n, p in RIG.items()},
              ticks=5)
        for fov in (270, 360):
            phase(f"rt1_equidistant_fov{fov}_spp8",
                  {"front": ("sensor.camera.rt_lens", RIG["front"], 1280, 720,
                             {"camera_model": "equidistant", "fov": fov,
                              "samples_per_pixel": 8})}, ticks=5)
        phase("rt1_equidistant_fx217_spp8",
              {"front": ("sensor.camera.rt_lens", RIG["front"], 1280, 720,
                         {"camera_model": "equidistant", "fx": 0.16964,
                          "fy": 0.16964, "cx": 0.5, "cy": 0.5,
                          "theta_max_deg": 95,
                          "samples_per_pixel": 8})}, ticks=5)
        phase("rt4_equidistant_fx217_spp8",
              {n: ("sensor.camera.rt_lens", p, 1280, 720,
                   {"camera_model": "equidistant", "fx": 0.16964,
                    "fy": 0.16964, "cx": 0.5, "cy": 0.5,
                    "theta_max_deg": 95,
                    "samples_per_pixel": 8}) for n, p in RIG.items()},
              ticks=5)
        if args.collect:
            for mode in ("equi", args.rt_mode):
                ego.set_transform(spawn0)
                ego.set_target_velocity(carla.Vector3D(0, 0, 0))
                ego.apply_control(carla.VehicleControl(hand_brake=True))
                world.tick()
                try:
                    report["collect"][mode] = collect_pass(
                        world, ego, mode, os.path.join(args.out, mode))
                except Exception as e:
                    report["collect"][mode] = {
                        "error": f"{type(e).__name__}: {e}", "gpu": gpu()}
                    print(f"[collect {mode}] ERROR {e}", flush=True)
                with open(os.path.join(args.out, "report.json"), "w") as fh:
                    json.dump(report, fh, indent=2, ensure_ascii=False)
    finally:
        for v in parked:
            v.destroy()
        if ego is not None:
            ego.destroy()
        try:
            world.apply_settings(original)
        except Exception:
            pass
        report["gpu_end"] = gpu()
        with open(os.path.join(args.out, "report.json"), "w") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(json.dumps(report["phases"], indent=2, ensure_ascii=False))
        print("DONE rt_lens probe", flush=True)


if __name__ == "__main__":
    main()
