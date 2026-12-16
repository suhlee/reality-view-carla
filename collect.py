#!/usr/bin/env python3
"""CARLA 동기 모드 데이터 수집 (CARLA 1.0 공식 어안 기준, 2026-12-15 전환).

차량 카메라 4개(front/rear/left/right)와 정답(GT) 관전 카메라를
같은 시뮬레이션 프레임으로 수집해 프레임별 폴더에 저장한다.

사용법 (CARLA 1.0 클라이언트 venv에서):
    python collect.py --frames 200 --out data/run1

카메라 모델:
- 기본(--camera-mode fisheye10): CARLA 1.0 공식 어안
  sensor.camera.rgb_fisheye, camera_model=equidistant, fov=190,
  face_size=512, 1280x720 풀프레임. GT는 sensor.camera.rgb 핀홀 fov 90.
- 레거시(--camera-mode legacy0916): CARLA 0.9.16 방식. sensor.camera.rgb
  핀홀 fov 190 + 렌즈 왜곡 속성(lens_k 등)으로 어안 근사. 왜곡이 심해
  지평선이 뒤집히는 것이 확인돼(2026-12-14) 기본값이 아니다. 비교/재현용.

서버 기동 (VRAM 8GiB 서버에서는 아래 옵션이 사실상 필수 — 기본값은
어안 4대 스폰 시 Vulkan OOM 크래시, 2026-12-15 검증):
    DISPLAY=:0 ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
        -carla-rpc-port=2000 -nosound \
        '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000'
  face_size 기본값(1280)도 VRAM을 크게 먹으므로 512를 유지할 것.

주의: carla 파이썬 패키지 버전이 서버 버전과 맞아야 한다
(1.0 서버 ↔ carla-1.0 wheel, 0.9.16 서버 ↔ carla==0.9.16).
mock 검증: tests/test_collect_mock.py.
"""

import argparse
import json
import os
import queue
import random
import time

import carla

CAMERAS = {
    # name: (x, y, z, pitch, yaw, roll)  # rig.yaml과 동일하게 유지할 것
    "front": (2.0, 0.0, 1.5, -10, 0, 0),
    "rear": (-2.2, 0.0, 1.5, -10, 180, 0),
    "left": (0.0, -1.0, 1.5, -15, -90, 0),
    "right": (0.0, 1.0, 1.5, -15, 90, 0),
    "gt": (-8.0, 0.0, 5.0, -25, 0, 0),  # 정답 화면 전용, 입력 아님
}

# rig 선택: surface=앞뒤 범퍼 끝(기본값, 2026-12-15 Lee 승인), current=기존(앞뒤 안쪽, 비교용)
RIGS = {
    "current": CAMERAS,
    "surface": {
        "front": (2.40, 0.0, 0.75, -10, 0, 0),
        "rear": (-2.40, 0.0, 0.85, -10, 180, 0),
        "left": (0.0, -1.0, 1.5, -15, -90, 0),
        "right": (0.0, 1.0, 1.5, -15, 90, 0),
        "gt": CAMERAS["gt"],
    },
}

# CARLA 1.0 공식 어안 속성 (rig.yaml image 섹션과 동일하게 유지할 것)
FISHEYE10_ATTRS = {
    "camera_model": "equidistant",
    "fov": "190",
    "face_size": "512",
}

# 시맨틱 세그멘테이션 어안 (동적 잔상 제거용, --semantic).
# RGB 어안과 같은 자세/모델로 붙여 픽셀 정렬을 맞춘다. 해상도는 절반
# (640x360, face_size 256)으로 낮춰 VRAM을 아낀다 — 마스크 용도라 충분하고,
# bev.make_bev가 uv를 마스크 해상도로 스케일한다. 태그는 PNG R 채널.
SEMANTIC_BLUEPRINT = "sensor.camera.semantic_segmentation_fisheye"
SEMANTIC_ATTRS = {"camera_model": "equidistant", "fov": "190", "face_size": "256"}

# 깊이 GT 어안 (--depth, 2026-12-15 추가): RGB/시맨틱과 같은 자세·모델.
# 해상도는 640x360 face256. CARLA depth 인코딩은 RGB 24비트 정규화값
# (R + G*256 + B*256^2)/(256^3-1) * 1000m 가 기본이며, 실제 프레임에서
# 지면 광선 거리와 대조해 검증한다 (da3_multiview.py decode_carla_depth).
DEPTH_BLUEPRINT = "sensor.camera.depth_fisheye"
DEPTH_ATTRS = {"camera_model": "equidistant", "fov": "190", "face_size": "256"}

# 레거시 0.9.16 어안 근사 속성 (CARLA 렌즈 왜곡). 비교/재현용으로만 남긴다.
FISHEYE_LENS_ATTRS = {
    "lens_circle_multiplier": "1.0",
    "lens_circle_falloff": "1.0",
    "lens_k": "-1.0",
    "lens_kcube": "0.0",
    "lens_x_size": "0.08",
    "lens_y_size": "0.08",
}


def location_dict(loc):
    # carla.Location은 __dict__가 없을 수 있어 vars() 대신 명시적으로 뽑는다.
    return {"x": loc.x, "y": loc.y, "z": loc.z}


def rotation_dict(rot):
    return {"pitch": rot.pitch, "yaw": rot.yaw, "roll": rot.roll}


def make_camera(world, ego, name, pose, width, height, mode="fisheye10",
                face_size=512, role_name=None):
    """카메라 1대를 스폰한다. GT는 모드와 무관하게 핀홀 rgb fov 90."""
    if name == "gt":
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("fov", "90")
    elif name.endswith(("_semantic", "_depth")):
        if mode != "fisheye10":
            raise ValueError("semantic/depth fisheye는 fisheye10 모드에서만 지원")
        is_depth = name.endswith("_depth")
        bp = world.get_blueprint_library().find(
            DEPTH_BLUEPRINT if is_depth else SEMANTIC_BLUEPRINT)
        attrs = dict(DEPTH_ATTRS if is_depth else SEMANTIC_ATTRS)
        attrs["face_size"] = str(face_size)
        for key, value in attrs.items():
            bp.set_attribute(key, value)
    elif mode == "fisheye10":
        bp = world.get_blueprint_library().find("sensor.camera.rgb_fisheye")
        attrs = dict(FISHEYE10_ATTRS)
        attrs["face_size"] = str(face_size)
        for key, value in attrs.items():
            bp.set_attribute(key, value)
    elif mode == "legacy0916":
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("fov", "190")
        for key, value in FISHEYE_LENS_ATTRS.items():
            bp.set_attribute(key, value)
    else:
        raise ValueError(f"unknown camera mode: {mode}")
    if role_name:
        bp.set_attribute("role_name", role_name)
    bp.set_attribute("image_size_x", str(width))
    bp.set_attribute("image_size_y", str(height))
    x, y, z, pitch, yaw, roll = pose
    transform = carla.Transform(
        carla.Location(x=x, y=y, z=z),
        carla.Rotation(pitch=pitch, yaw=yaw, roll=roll),
    )
    sensor = world.spawn_actor(
        bp, transform, attach_to=ego, attachment_type=carla.AttachmentType.Rigid
    )
    q = queue.Queue()
    sensor.listen(q.put)
    return sensor, q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--out", default="data/run1")
    parser.add_argument("--vehicle", default="vehicle.tesla.model3")
    parser.add_argument("--camera-mode", choices=["fisheye10", "legacy0916"],
                        default="fisheye10",
                        help="fisheye10=CARLA 1.0 공식 어안(기본), "
                             "legacy0916=0.9.16 핀홀+렌즈왜곡 근사")
    parser.add_argument("--rig", choices=sorted(RIGS), default="surface",
                        help="surface=앞뒤 범퍼 끝 rig(기본, 2026-12-15 Lee 승인), current=기존 rig")
    parser.add_argument("--stationary", action="store_true",
                        help="autopilot 없이 정지 상태로 수집 (같은 장면 비교용)")
    parser.add_argument("--face-size", type=int, default=512,
                        help="어안 큐브면 해상도. 8GiB VRAM에서는 512 유지")
    parser.add_argument("--warmup", type=int, default=10,
                        help="저장 전 버리는 tick 수 (셰이더/텍스처 워밍업)")
    parser.add_argument("--sensor-timeout", type=float, default=30.0,
                        help="센서 프레임 대기 제한(초). 초과 시 중단한다.")
    parser.add_argument("--semantic", action="store_true",
                        help="카메라별 시맨틱 세그멘테이션 어안 동시 수집 "
                             "({name}_semantic.png, 640x360, 동적 잔상 제거용)")
    parser.add_argument("--semantic-face-size", type=int, default=256)
    parser.add_argument("--depth", action="store_true",
                        help="카메라별 깊이 GT 어안 동시 수집 "
                             "({name}_depth.png, 640x360, 깊이 평가 기준 강화용)")
    parser.add_argument("--depth-face-size", type=int, default=256)
    parser.add_argument("--traffic", type=int, default=0,
                        help="autopilot 교통 차량 수 (동적 물체 장면 검증용)")
    parser.add_argument("--traffic-seed", type=int, default=42)
    parser.add_argument("--pedestrians", type=int, default=0,
                        help="정지 보행자 수 (내비게이션 위치에 스폰, 태그 확인용)")
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()

    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 FPS 시뮬레이션 시간
    world.apply_settings(settings)

    actors = []
    traffic_manager = None
    try:
        bp_lib = world.get_blueprint_library()
        ego_bp = bp_lib.find(args.vehicle)
        spawn_points = world.get_map().get_spawn_points()
        spawn = spawn_points[0]
        ego = world.spawn_actor(ego_bp, spawn)
        actors.append(ego)
        ego.set_autopilot(not args.stationary)

        if args.camera_mode == "fisheye10":
            # VRAM 8GiB에서는 첫 어안 tick에서 VRAM이 상한(약 7.8GiB)까지
            # 차올라, 그 상태에서 센서를 추가 스폰하면 Vulkan OOM 크래시가
            # 난다(2026-12-15 재현). 더미 센서로 먼저 워밍업하고 destroy한
            # 뒤 본 센서를 한 번에 스폰하면 안정적임을 검증했다.
            dummies = [("gt", 1280, 720, args.face_size),
                       ("front", 1280, 720, args.face_size)]
            if args.semantic:
                dummies.append(("front_semantic", 640, 360,
                                args.semantic_face_size))
            # depth 더미는 넣지 않는다: 2026-12-15 실측, depth prewarm
            # 단계에서 Vulkan OOM 크래시 (semantic 더미로 어안 경로는
            # 이미 워밍업됨). 본 depth 센서는 일괄 스폰에 포함된다.
            for dummy, dw, dh, dfs in dummies:
                pose = RIGS[args.rig][dummy.replace("_semantic", "")
                                      .replace("_depth", "")]
                sensor, q = make_camera(world, ego, dummy, pose,
                                        dw, dh, mode=args.camera_mode,
                                        face_size=dfs,
                                        role_name="prewarm")
                for _ in range(15):
                    world.tick()
                    q.get(timeout=args.sensor_timeout)
                sensor.destroy()
                world.tick()

        queues = {}
        for name, pose in RIGS[args.rig].items():
            sensor, q = make_camera(world, ego, name, pose, 1280, 720,
                                    mode=args.camera_mode,
                                    face_size=args.face_size)
            actors.append(sensor)
            queues[name] = q
        if args.semantic:
            for name in ("front", "rear", "left", "right"):
                sensor, q = make_camera(
                    world, ego, f"{name}_semantic", RIGS[args.rig][name],
                    640, 360, mode=args.camera_mode,
                    face_size=args.semantic_face_size)
                actors.append(sensor)
                queues[f"{name}_semantic"] = q
        if args.depth:
            for name in ("front", "rear", "left", "right"):
                sensor, q = make_camera(
                    world, ego, f"{name}_depth", RIGS[args.rig][name],
                    640, 360, mode=args.camera_mode,
                    face_size=args.depth_face_size)
                actors.append(sensor)
                queues[f"{name}_depth"] = q

        def drain_ticks(count):
            for _ in range(count):
                world.tick()
                for q in queues.values():
                    q.get(timeout=args.sensor_timeout)

        drain_ticks(args.warmup)

        # 교통 차량/보행자는 센서 워밍업 뒤에 스폰한다. 먼저 스폰하면
        # 차량 텍스처 로딩과 어안 첫 tick VRAM 스파이크가 겹쳐 OOM이
        # 났다 (2026-12-15 ghost probe). 스폰 사이 tick으로 점진 로딩.
        if args.traffic > 0:
            # 동적 물체(다른 차량)가 있는 장면: TrafficManager autopilot 차량.
            traffic_manager = client.get_trafficmanager(8000)
            traffic_manager.set_synchronous_mode(True)
            traffic_manager.set_random_device_seed(args.traffic_seed)
            rng = random.Random(args.traffic_seed)
            vehicle_bps = [bp for bp in bp_lib.filter("vehicle.*")
                           if bp.get_attribute("number_of_wheels").as_int() == 4][:6] \
                if hasattr(bp_lib, "filter") else []
            candidates = [p for p in spawn_points[1:]
                          if p.location.distance(spawn.location) > 15.0]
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
                vehicle.set_autopilot(True, traffic_manager.get_port())
                actors.append(vehicle)
                spawned += 1
                drain_ticks(2)
            print(f"traffic vehicles spawned: {spawned}/{args.traffic}", flush=True)

        if args.pedestrians > 0:
            rng = random.Random(args.traffic_seed + 1)
            walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
            spawned = 0
            for _ in range(args.pedestrians * 5):
                if spawned >= args.pedestrians:
                    break
                loc = world.get_random_location_from_navigation()
                if loc is None or loc.distance(spawn.location) < 10.0 \
                        or loc.distance(spawn.location) > 60.0:
                    continue
                walker = world.try_spawn_actor(
                    rng.choice(walker_bps),
                    carla.Transform(loc, carla.Rotation(yaw=rng.uniform(0, 360))))
                if walker is None:
                    continue
                actors.append(walker)
                spawned += 1
                drain_ticks(1)
            print(f"pedestrians spawned: {spawned}/{args.pedestrians}", flush=True)

        if args.traffic > 0 or args.pedestrians > 0:
            drain_ticks(10)

        os.makedirs(args.out, exist_ok=True)
        tick_times = []
        for i in range(args.frames):
            t0 = time.perf_counter()
            frame = world.tick()
            # timeout 없이 기다리면 센서 하나가 멈췄을 때 영원히 매달린다.
            images = {name: q.get(timeout=args.sensor_timeout)
                      for name, q in queues.items()}
            tick_times.append(time.perf_counter() - t0)
            # 모든 카메라가 같은 프레임인지 확인 — 어긋나면 데이터가 오염된다.
            assert all(img.frame == frame for img in images.values()), (
                f"frame mismatch at tick {frame}: "
                f"{ {n: img.frame for n, img in images.items()} }"
            )

            frame_dir = os.path.join(args.out, f"frame_{i:06d}")
            os.makedirs(frame_dir, exist_ok=True)
            for name, img in images.items():
                img.save_to_disk(os.path.join(frame_dir, f"{name}.png"))

            velocity = ego.get_velocity()
            meta = {
                "frame": frame,
                "index": i,
                "camera_mode": args.camera_mode,
                "rig": args.rig,
                "semantic": bool(args.semantic),
                "depth": bool(args.depth),
                "traffic": args.traffic,
                "ego_location": location_dict(ego.get_location()),
                "ego_rotation": rotation_dict(ego.get_transform().rotation),
                "ego_velocity": location_dict(velocity),
                "cameras": {
                    name: {
                        "location": location_dict(img.transform.location),
                        "rotation": rotation_dict(img.transform.rotation),
                    }
                    for name, img in images.items()
                },
            }
            with open(os.path.join(frame_dir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2, default=str)
            print(f"saved frame {i} (sim frame {frame})", flush=True)

        if tick_times:
            raw_ms = [t * 1000 for t in tick_times]
            ms = sorted(raw_ms)

            def pct(sorted_ms, q):
                return sorted_ms[min(len(sorted_ms) - 1,
                                     int(len(sorted_ms) * q))]

            # 장시간 수집에서 속도가 구간별로 저하되는지 보기 위한 100프레임 구간 통계.
            segments = []
            for start in range(0, len(raw_ms), 100):
                seg = sorted(raw_ms[start:start + 100])
                segments.append({
                    "start": start, "end": start + len(seg),
                    "median_ms": seg[len(seg) // 2],
                    "mean_ms": sum(seg) / len(seg),
                    "p90_ms": pct(seg, 0.9), "max_ms": seg[-1],
                })
            stats = {
                "frames": len(ms),
                "median_ms": ms[len(ms) // 2],
                "mean_ms": sum(ms) / len(ms),
                "p90_ms": pct(ms, 0.9), "p99_ms": pct(ms, 0.99),
                "max_ms": ms[-1], "min_ms": ms[0],
                "segments_100": segments,
                "tick_ms": raw_ms,
            }
            with open(os.path.join(args.out, "tick_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)
            print(f"tick ms median={stats['median_ms']:.1f} "
                  f"mean={stats['mean_ms']:.1f} p90={stats['p90_ms']:.1f} "
                  f"p99={stats['p99_ms']:.1f} max={stats['max_ms']:.1f} "
                  f"frames={len(ms)}", flush=True)
            for seg in segments:
                print(f"segment {seg['start']}-{seg['end']} "
                      f"median_ms={seg['median_ms']:.1f} "
                      f"mean_ms={seg['mean_ms']:.1f} "
                      f"p90_ms={seg['p90_ms']:.1f}", flush=True)
    finally:
        if traffic_manager is not None:
            traffic_manager.set_synchronous_mode(False)
        for actor in reversed(actors):
            actor.destroy()
        # 동기 모드를 되돌리지 않으면 시뮬레이터가 멈춘 상태로 남는다.
        world.apply_settings(original)


if __name__ == "__main__":
    main()
