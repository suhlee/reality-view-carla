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
    try:
        bp_lib = world.get_blueprint_library()
        ego_bp = bp_lib.find(args.vehicle)
        spawn = world.get_map().get_spawn_points()[0]
        ego = world.spawn_actor(ego_bp, spawn)
        actors.append(ego)
        ego.set_autopilot(not args.stationary)

        if args.camera_mode == "fisheye10":
            # VRAM 8GiB에서는 첫 어안 tick에서 VRAM이 상한(약 7.8GiB)까지
            # 차올라, 그 상태에서 센서를 추가 스폰하면 Vulkan OOM 크래시가
            # 난다(2026-12-15 재현). 더미 센서로 먼저 워밍업하고 destroy한
            # 뒤 본 센서를 한 번에 스폰하면 안정적임을 검증했다.
            for dummy in ("gt", "front"):
                sensor, q = make_camera(world, ego, dummy, RIGS[args.rig][dummy],
                                        1280, 720, mode=args.camera_mode,
                                        face_size=args.face_size,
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

        for _ in range(args.warmup):
            world.tick()
            for q in queues.values():
                q.get(timeout=args.sensor_timeout)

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
            ms = sorted(t * 1000 for t in tick_times)
            print(f"tick ms median={ms[len(ms)//2]:.1f} "
                  f"mean={sum(ms)/len(ms):.1f} p90={ms[int(len(ms)*0.9)]:.1f} "
                  f"frames={len(ms)}", flush=True)
    finally:
        for actor in reversed(actors):
            actor.destroy()
        # 동기 모드를 되돌리지 않으면 시뮬레이터가 멈춘 상태로 남는다.
        world.apply_settings(original)


if __name__ == "__main__":
    main()
