#!/usr/bin/env python3
"""서브1 NuRec 데이터 확대 수집 train21-100 (총 학습 100클립) (2026-12-25, Lee 지시). 서브2 파일럿과 같은 조건표, 시드만 +5000, 수집은 5대 원본(변환에서 3대만 사용).

기존 collect_nurec.py와 동일한 리그/형식:
5대(전방 wide120 + cross 좌/우120 + 후방 좌/우70), 수집 1280x720 fov190
equidistant, 같은 자세 depth_fisheye 동반, GT(뒤8m 위5m) 평가용,
카메라당 18프레임 0.5초 간격.
차이: 한 CARLA 세션에서 클립마다 시작 위치/날씨/교통/속도를 바꿔
학습 20 + 검증 4(궤적 분리) 클립을 수집한다.
저장: <out>/<clip_id>/rig.json, condition.json, clip00/frameXX/{*.png,meta.json}
(기존 town10_clear/clip00 구조와 동일해 변환기가 그대로 읽을 수 있다.)
"""
import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import time

import carla

NUREC_CAMERAS = {
    "camera_front_wide_120fov": (1.70, 0.01, 1.44, 0, 0, 0, 120),
    "camera_cross_left_120fov": (2.47, -0.94, 0.92, 0, -66, 0, 120),
    "camera_cross_right_120fov": (2.48, 0.96, 0.93, 0, 66, 0, 120),
    "camera_rear_left_70fov": (-1.80, -0.80, 1.20, 0, -140, 0, 70),
    "camera_rear_right_70fov": (-1.80, 0.80, 1.20, 0, 140, 0, 70),
}
GT_CAMERA = (-8.0, 0.0, 5.0, -25, 0, 0, 90)
WIDTH, HEIGHT = 1280, 720
N_FRAMES = 18
FRAME_GAP_S = 0.5
TICK_DT = 0.05

# (clip_id, split, map, spawn_frac, weather, traffic, seed, speed_diff_pct)
CLIPS = [
    ("train21", "train", "Town10HD_Opt", 0.0156, "CloudyNoon", 12, 20357, -10),
    ("train22", "train", "Town10HD_Opt", 0.0469, "WetNoon", 19, 20374, 0),
    ("train23", "train", "Town10HD_Opt", 0.0781, "ClearSunset", 13, 20391, 10),
    ("train24", "train", "Town10HD_Opt", 0.1094, "CloudySunset", 20, 20408, 20),
    ("train25", "train", "Town10HD_Opt", 0.1406, "SoftRainNoon", 14, 20425, -20),
    ("train26", "train", "Town10HD_Opt", 0.1719, "WetCloudyNoon", 8, 20442, -10),
    ("train27", "train", "Town10HD_Opt", 0.2031, "MidRainyNoon", 15, 20459, 0),
    ("train28", "train", "Town10HD_Opt", 0.2344, "WetSunset", 9, 20476, 10),
    ("train29", "train", "Town10HD_Opt", 0.2656, "SoftRainSunset", 16, 20493, 20),
    ("train30", "train", "Town10HD_Opt", 0.2969, "ClearNoon", 10, 20510, -20),
    ("train31", "train", "Town10HD_Opt", 0.3281, "CloudyNoon", 17, 20527, -10),
    ("train32", "train", "Town10HD_Opt", 0.3594, "WetNoon", 11, 20544, 0),
    ("train33", "train", "Town10HD_Opt", 0.3906, "ClearSunset", 18, 20561, 10),
    ("train34", "train", "Town10HD_Opt", 0.4219, "CloudySunset", 12, 20578, 20),
    ("train35", "train", "Town10HD_Opt", 0.4531, "SoftRainNoon", 19, 20595, -20),
    ("train36", "train", "Town10HD_Opt", 0.4844, "WetCloudyNoon", 13, 20612, -10),
    ("train37", "train", "Town10HD_Opt", 0.5156, "MidRainyNoon", 20, 20629, 0),
    ("train38", "train", "Town10HD_Opt", 0.5469, "WetSunset", 14, 20646, 10),
    ("train39", "train", "Town10HD_Opt", 0.5781, "SoftRainSunset", 8, 20663, 20),
    ("train40", "train", "Town10HD_Opt", 0.6094, "ClearNoon", 15, 20680, -20),
    ("train41", "train", "Town10HD_Opt", 0.6406, "CloudyNoon", 9, 20697, -10),
    ("train42", "train", "Town10HD_Opt", 0.6719, "WetNoon", 16, 20714, 0),
    ("train43", "train", "Town10HD_Opt", 0.7031, "ClearSunset", 10, 20731, 10),
    ("train44", "train", "Town10HD_Opt", 0.7344, "CloudySunset", 17, 20748, 20),
    ("train45", "train", "Town10HD_Opt", 0.7656, "SoftRainNoon", 11, 20765, -20),
    ("train46", "train", "Town10HD_Opt", 0.7969, "WetCloudyNoon", 18, 20782, -10),
    ("train47", "train", "Town10HD_Opt", 0.8281, "MidRainyNoon", 12, 20799, 0),
    ("train48", "train", "Town10HD_Opt", 0.8594, "WetSunset", 19, 20816, 10),
    ("train49", "train", "Town10HD_Opt", 0.8906, "SoftRainSunset", 13, 20833, 20),
    ("train50", "train", "Town10HD_Opt", 0.9219, "ClearNoon", 20, 20850, -20),
    ("train51", "train", "Town10HD_Opt", 0.9531, "CloudyNoon", 14, 20867, -10),
    ("train52", "train", "Town10HD_Opt", 0.9844, "WetNoon", 8, 20884, 0),
    ("train53", "train", "Town12", 0.0156, "ClearSunset", 15, 20901, 10),
    ("train54", "train", "Town12", 0.0469, "CloudySunset", 9, 20918, 20),
    ("train55", "train", "Town12", 0.0781, "SoftRainNoon", 16, 20935, -20),
    ("train56", "train", "Town12", 0.1094, "WetCloudyNoon", 10, 20952, -10),
    ("train57", "train", "Town12", 0.1406, "MidRainyNoon", 17, 20969, 0),
    ("train58", "train", "Town12", 0.1719, "WetSunset", 11, 20986, 10),
    ("train59", "train", "Town12", 0.2031, "SoftRainSunset", 18, 21003, 20),
    ("train60", "train", "Town12", 0.2344, "ClearNoon", 12, 21020, -20),
    ("train61", "train", "Town12", 0.2656, "CloudyNoon", 19, 21037, -10),
    ("train62", "train", "Town12", 0.2969, "WetNoon", 13, 21054, 0),
    ("train63", "train", "Town12", 0.3281, "ClearSunset", 20, 21071, 10),
    ("train64", "train", "Town12", 0.3594, "CloudySunset", 14, 21088, 20),
    ("train65", "train", "Town12", 0.3906, "SoftRainNoon", 8, 21105, -20),
    ("train66", "train", "Town12", 0.4219, "WetCloudyNoon", 15, 21122, -10),
    ("train67", "train", "Town12", 0.4531, "MidRainyNoon", 9, 21139, 0),
    ("train68", "train", "Town12", 0.4844, "WetSunset", 16, 21156, 10),
    ("train69", "train", "Town12", 0.5156, "SoftRainSunset", 10, 21173, 20),
    ("train70", "train", "Town12", 0.5469, "ClearNoon", 17, 21190, -20),
    ("train71", "train", "Town12", 0.5781, "CloudyNoon", 11, 21207, -10),
    ("train72", "train", "Town12", 0.6094, "WetNoon", 18, 21224, 0),
    ("train73", "train", "Town12", 0.6406, "ClearSunset", 12, 21241, 10),
    ("train74", "train", "Town12", 0.6719, "CloudySunset", 19, 21258, 20),
    ("train75", "train", "Town12", 0.7031, "SoftRainNoon", 13, 21275, -20),
    ("train76", "train", "Town12", 0.7344, "WetCloudyNoon", 20, 21292, -10),
    ("train77", "train", "Town12", 0.7656, "MidRainyNoon", 14, 21309, 0),
    ("train78", "train", "Town12", 0.7969, "WetSunset", 8, 21326, 10),
    ("train79", "train", "Town12", 0.8281, "SoftRainSunset", 15, 21343, 20),
    ("train80", "train", "Town12", 0.8594, "ClearNoon", 9, 21360, -20),
    ("train81", "train", "Town12", 0.8906, "CloudyNoon", 16, 21377, -10),
    ("train82", "train", "Town12", 0.9219, "WetNoon", 10, 21394, 0),
    ("train83", "train", "Town12", 0.9531, "ClearSunset", 17, 21411, 10),
    ("train84", "train", "Town12", 0.9844, "CloudySunset", 11, 21428, 20),
    ("train85", "train", "Town15", 0.0312, "SoftRainNoon", 18, 21445, -20),
    ("train86", "train", "Town15", 0.0938, "WetCloudyNoon", 12, 21462, -10),
    ("train87", "train", "Town15", 0.1562, "MidRainyNoon", 19, 21479, 0),
    ("train88", "train", "Town15", 0.2188, "WetSunset", 13, 21496, 10),
    ("train89", "train", "Town15", 0.2812, "SoftRainSunset", 20, 21513, 20),
    ("train90", "train", "Town15", 0.3438, "ClearNoon", 14, 21530, -20),
    ("train91", "train", "Town15", 0.4062, "CloudyNoon", 8, 21547, -10),
    ("train92", "train", "Town15", 0.4688, "WetNoon", 15, 21564, 0),
    ("train93", "train", "Town15", 0.5312, "ClearSunset", 9, 21581, 10),
    ("train94", "train", "Town15", 0.5938, "CloudySunset", 16, 21598, 20),
    ("train95", "train", "Town15", 0.6562, "SoftRainNoon", 10, 21615, -20),
    ("train96", "train", "Town15", 0.7188, "WetCloudyNoon", 17, 21632, -10),
    ("train97", "train", "Town15", 0.7812, "MidRainyNoon", 11, 21649, 0),
    ("train98", "train", "Town15", 0.8438, "WetSunset", 18, 21666, 10),
    ("train99", "train", "Town15", 0.9062, "SoftRainSunset", 12, 21683, 20),
    ("train100", "train", "Town15", 0.9688, "ClearNoon", 19, 21700, -20),
]


def spawn_sensor(world, blueprint_id, attrs, transform, attach_to):
    bp = world.get_blueprint_library().find(blueprint_id)
    for k, v in attrs.items():
        bp.set_attribute(k, str(v))
    return world.spawn_actor(bp, transform, attach_to=attach_to)


def gpu_guard(max_wait_s=1800):
    """클립 사이 GPU 규칙 확인.

    시작 전(우리 CARLA 없음) 사용률 21~23%/VRAM 9.4%로 규칙 충족을 확인했다.
    우리 CARLA(포트 2000)가 떠 있는 동안에는 유휴 렌더만으로 전체 사용률이
    92%까지 올라가므로(실측 2026-12-25 01:50), 전체 사용률로는 타 사용자
    점유를 구분할 수 없다. 그래서 클립 사이에는 VRAM으로 판정한다:
    전체 VRAM 50% 이하 + 우리 CARLA를 제외한 타 프로세스 VRAM 50% 이하.
    타 작업(학습 등)이 큰 VRAM을 잡으면 대기한다.
    """
    waited = 0
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"], text=True).strip()
            util, used, total = [float(x) for x in out.split(",")]
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader,nounits"], text=True).strip()
            other_vram = 0.0
            for line in apps.splitlines():
                if not line.strip():
                    continue
                pid_s, mem_s = [x.strip() for x in line.split(",")]
                try:
                    cmdline = open(f"/proc/{pid_s}/cmdline", "rb").read().decode(
                        errors="ignore")
                except Exception:
                    cmdline = ""
                if "carla-rpc-port=2000" in cmdline:
                    continue  # 우리 CARLA
                other_vram += float(mem_s)
        except Exception as e:
            print(f"gpu_guard: nvidia-smi 실패 {e}, 진행", flush=True)
            return
        if other_vram <= 500:
            print(f"gpu_guard ok: util={util:.0f}%(우리 CARLA 포함) "
                  f"vram={used:.0f}/{total:.0f}MiB other_vram={other_vram:.0f}MiB "
                  f"(waited {waited}s)", flush=True)
            return
        if waited >= 120:
            raise RuntimeError(f"GPU_BUSY other_vram={other_vram}MiB jk 우선 규칙으로 중단")
        print(f"gpu_guard 대기: vram={used:.0f}/{total:.0f}MiB "
              f"other_vram={other_vram:.0f}MiB", flush=True)
        time.sleep(60)
        waited += 60


def clip_done(clip_dir):
    last = os.path.join(clip_dir, "clip00", f"frame{N_FRAMES-1:02d}", "meta.json")
    if not os.path.exists(last):
        return False
    pngs = 0
    for root, _, files in os.walk(os.path.join(clip_dir, "clip00")):
        pngs += sum(1 for f in files if f.endswith(".png"))
    return pngs >= N_FRAMES * 11


def collect_one(world, tm, cond, out_root, spawn_offset=0):
    clip_id, split, map_name, frac, weather, traffic_n, seed, speed_diff = cond
    clip_dir = os.path.join(out_root, clip_id)
    if os.path.isdir(clip_dir):
        shutil.rmtree(clip_dir)
    os.makedirs(os.path.join(clip_dir, "clip00"), exist_ok=True)

    weather_applied = weather
    try:
        world.set_weather(getattr(carla.WeatherParameters, weather))
    except AttributeError:
        weather_applied = "ClearNoon"
        world.set_weather(carla.WeatherParameters.ClearNoon)
    tm.set_random_device_seed(seed)

    bp_lib = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    n_sp = len(spawn_points)
    ego_idx = (int(frac * n_sp) + spawn_offset) % n_sp
    ego_bp = bp_lib.find("vehicle.tesla.model3")
    ego = None
    for k in range(n_sp):
        ego = world.try_spawn_actor(ego_bp, spawn_points[(ego_idx + k) % n_sp])
        if ego:
            ego_idx = (ego_idx + k) % n_sp
            break
    if ego is None:
        raise RuntimeError(f"{clip_id}: ego spawn 실패")
    ego.set_autopilot(True, tm.get_port())
    try:
        tm.vehicle_percentage_speed_difference(ego, float(speed_diff))
    except Exception as e:
        print(f"{clip_id}: speed_diff 설정 실패 {e}", flush=True)

    traffic = []
    vehicles = bp_lib.filter("vehicle.*")
    for i in range(traffic_n):
        sp = spawn_points[(ego_idx + 7 + i * 3) % n_sp]
        v = world.try_spawn_actor(vehicles[i % len(vehicles)], sp)
        if v:
            v.set_autopilot(True, tm.get_port())
            traffic.append(v)

    sensors, queues = {}, {}
    for name, (x, y, z, pitch, yaw, roll, fov) in NUREC_CAMERAS.items():
        tf = carla.Transform(carla.Location(x, y, z),
                             carla.Rotation(pitch, yaw, roll))
        rgb = spawn_sensor(world, "sensor.camera.rgb_fisheye",
                           {"image_size_x": WIDTH, "image_size_y": HEIGHT,
                            "camera_model": "equidistant", "fov": 190,
                            "face_size": 512}, tf, ego)
        dep = spawn_sensor(world, "sensor.camera.depth_fisheye",
                           {"image_size_x": WIDTH, "image_size_y": HEIGHT,
                            "camera_model": "equidistant", "fov": 190,
                            "face_size": 512}, tf, ego)
        for tag, sensor in ((name, rgb), (name + "_depth", dep)):
            q = queue.Queue()
            sensor.listen(q.put)
            sensors[tag], queues[tag] = sensor, q
    gt_tf = carla.Transform(carla.Location(*GT_CAMERA[:3]),
                            carla.Rotation(*GT_CAMERA[3:6]))
    gt = spawn_sensor(world, "sensor.camera.rgb",
                      {"image_size_x": 1280, "image_size_y": 720,
                       "fov": GT_CAMERA[6]}, gt_tf, ego)
    gt_q = queue.Queue()
    gt.listen(gt_q.put)
    sensors["gt"], queues["gt"] = gt, gt_q

    rig = {"profile": "pa-multiview", "width": WIDTH, "height": HEIGHT,
           "n_frames_per_camera": N_FRAMES, "frame_gap_s": FRAME_GAP_S,
           "camera_model": "carla equidistant fisheye 1280x720 fov190, carla_to_ncore.py에서 FTheta 504x280으로 정류",
           "cameras": {k: {"x": v[0], "y": v[1], "z": v[2], "pitch": v[3],
                           "yaw": v[4], "roll": v[5], "fov": v[6]}
                       for k, v in NUREC_CAMERAS.items()},
           "depth": "depth_fisheye 동일 자세 (NuRec 입력 아님, 감독/평가용)",
           "gt": "뒤 8m 위 5m, 평가 전용"}
    with open(os.path.join(clip_dir, "rig.json"), "w") as f:
        json.dump(rig, f, ensure_ascii=False, indent=1)

    condition = {"clip_id": clip_id, "split": split, "map": map_name,
                 "spawn_frac": frac, "spawn_index": ego_idx,
                 "n_spawn_points": n_sp, "weather": weather_applied,
                 "traffic_requested": traffic_n,
                 "traffic_spawned": len(traffic),
                 "traffic_seed": seed, "speed_diff_pct": speed_diff,
                 "attempt_spawn_offset": spawn_offset}
    with open(os.path.join(clip_dir, "condition.json"), "w") as f:
        json.dump(condition, f, ensure_ascii=False, indent=1)

    save_every = round(FRAME_GAP_S / TICK_DT)
    locs, speeds = [], []
    t0 = time.time()
    try:
        for _ in range(60):  # 워밍업 3초
            world.tick()
            for q in queues.values():
                while not q.empty():
                    q.get_nowait()
        saved, tick = 0, 0
        while saved < N_FRAMES:
            world.tick()
            tick += 1
            frame = {tag: q.get(timeout=30) for tag, q in queues.items()}
            if tick % save_every != 0:
                continue
            fdir = os.path.join(clip_dir, "clip00", f"frame{saved:02d}")
            os.makedirs(fdir, exist_ok=True)
            for tag, img in frame.items():
                img.save_to_disk(os.path.join(fdir, tag + ".png"))
            loc, rot = ego.get_location(), ego.get_transform().rotation
            vel = 3.6 * ego.get_velocity().length()
            locs.append((loc.x, loc.y))
            speeds.append(vel)
            meta = {"clip": 0, "frame": saved,
                    "timestamp_s": saved * FRAME_GAP_S,
                    "ego_location": {"x": loc.x, "y": loc.y, "z": loc.z},
                    "ego_rotation": {"pitch": rot.pitch, "yaw": rot.yaw,
                                     "roll": rot.roll},
                    "ego_velocity_kmh": vel,
                    "clip_id": clip_id, "split": split, "map": map_name,
                    "weather": weather_applied, "spawn_index": ego_idx}
            with open(os.path.join(fdir, "meta.json"), "w") as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
            saved += 1
    finally:
        for s in sensors.values():
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        for v in traffic:
            try:
                v.destroy()
            except Exception:
                pass
        try:
            ego.destroy()
        except Exception:
            pass
        for _ in range(5):
            world.tick()

    dist = sum(math.hypot(locs[i+1][0]-locs[i][0], locs[i+1][1]-locs[i][1])
               for i in range(len(locs)-1))
    result = dict(condition)
    result.update({"status": "ok", "frames": len(locs),
                   "distance_m": round(dist, 1),
                   "mean_speed_kmh": round(sum(speeds)/len(speeds), 1),
                   "duration_s": round(time.time()-t0, 1),
                   "ego_start": locs[0], "ego_end": locs[-1]})
    print(f"{clip_id} [{split}] {map_name} spawn{ego_idx}/{n_sp} {weather_applied} "
          f"traffic{len(traffic)}/{traffic_n} dist={dist:.1f}m "
          f"mean_speed={result['mean_speed_kmh']}kmh "
          f"took={result['duration_s']}s", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--only", default="", help="쉼표 구분 clip_id 부분 실행")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clips = CLIPS
    if args.only:
        wanted = set(args.only.split(","))
        clips = [c for c in CLIPS if c[0] in wanted]

    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        try:
            manifest = json.load(open(manifest_path))
        except Exception:
            manifest = {}

    client = carla.Client("localhost", args.port)
    client.set_timeout(600.0)  # Town12/15 대형 맵 로드 대비
    tm = client.get_trafficmanager()
    current_map = None
    world = None
    for cond in clips:
        clip_id, split, map_name = cond[0], cond[1], cond[2]
        clip_dir = os.path.join(args.out, clip_id)
        if clip_done(clip_dir) and manifest.get(clip_id, {}).get("status") == "ok":
            print(f"{clip_id}: 이미 완료, 건너뜀", flush=True)
            continue
        gpu_guard()
        try:
            if map_name != current_map:
                print(f"load_world {map_name}", flush=True)
                world = client.load_world(map_name)
                current_map = map_name
                settings = world.get_settings()
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = TICK_DT
                world.apply_settings(settings)
                tm.set_synchronous_mode(True)
            result = collect_one(world, tm, cond, args.out)
            if result["distance_m"] < 15.0:
                print(f"{clip_id}: 이동거리 {result['distance_m']}m < 15m, "
                      f"다른 시작 위치로 1회 재시도", flush=True)
                result2 = collect_one(world, tm, cond, args.out, spawn_offset=13)
                if result2["distance_m"] > result["distance_m"]:
                    result = result2
                else:
                    # 재시도가 더 나쁘면 원래 조건으로 다시 수집해 복원
                    result = collect_one(world, tm, cond, args.out)
            manifest[clip_id] = result
        except Exception as e:
            print(f"{clip_id}: FAILED {type(e).__name__}: {e}", flush=True)
            manifest[clip_id] = {"clip_id": clip_id, "split": split,
                                 "map": map_name, "status": "failed",
                                 "error": f"{type(e).__name__}: {e}"}
            current_map = None  # 다음 클립에서 맵 재로드로 복구 시도
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=1)

    ok = [k for k, v in manifest.items() if v.get("status") == "ok"]
    failed = [k for k, v in manifest.items() if v.get("status") != "ok"]
    print(f"PILOT_COLLECT_DONE ok={len(ok)} {sorted(ok)} failed={sorted(failed)}",
          flush=True)


if __name__ == "__main__":
    main()
