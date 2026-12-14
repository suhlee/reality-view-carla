#!/usr/bin/env python3
"""CARLA 동기 모드 데이터 수집 골격.

차량 카메라 4개(front/rear/left/right)와 정답(GT) 관전 카메라를
같은 시뮬레이션 프레임으로 수집해 프레임별 폴더에 저장한다.

사용법:
    python collect.py --frames 200 --out data/run1

카메라 모델: 입력 4개는 어안(fisheye, rig.yaml 참조)이다. CARLA rgb 카메라는
핀홀 + 렌즈 왜곡 속성(lens_k 등)으로 어안을 근사하므로, 아래 왜곡 속성은
실제 CARLA에서 아직 검증되지 않은 근사값이다. GT 카메라는 핀홀 그대로다.

주의: CARLA 서버가 먼저 떠 있어야 하고, carla 파이썬 패키지 버전이
서버 버전과 맞아야 한다. 이 스크립트는 아직 실제 CARLA에서 검증되지 않았다.
(mock CARLA API 실행 검증: tests/test_collect_mock.py, 2026-12-13 통과)
"""

import argparse
import json
import os
import queue

import carla

CAMERAS = {
    # name: (x, y, z, pitch, yaw, roll)  # rig.yaml과 동일하게 유지할 것
    "front": (2.0, 0.0, 1.5, -10, 0, 0),
    "rear": (-2.2, 0.0, 1.5, -10, 180, 0),
    "left": (0.0, -1.0, 1.5, -15, -90, 0),
    "right": (0.0, 1.0, 1.5, -15, 90, 0),
    "gt": (-8.0, 0.0, 5.0, -25, 0, 0),  # 정답 화면 전용, 입력 아님
}


def location_dict(loc):
    # carla.Location은 __dict__가 없을 수 있어 vars() 대신 명시적으로 뽑는다.
    return {"x": loc.x, "y": loc.y, "z": loc.z}


def rotation_dict(rot):
    return {"pitch": rot.pitch, "yaw": rot.yaw, "roll": rot.roll}


# 어안 근사 속성 (CARLA 렌즈 왜곡). 실물 캘리브레이션·실제 CARLA 검증 전 근사.
FISHEYE_LENS_ATTRS = {
    "lens_circle_multiplier": "1.0",
    "lens_circle_falloff": "1.0",
    "lens_k": "-1.0",
    "lens_kcube": "0.0",
    "lens_x_size": "0.08",
    "lens_y_size": "0.08",
}


def make_camera(world, ego, name, pose, width, height, fov, fisheye=False):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(width))
    bp.set_attribute("image_size_y", str(height))
    bp.set_attribute("fov", str(fov))
    if fisheye:
        for key, value in FISHEYE_LENS_ATTRS.items():
            bp.set_attribute(key, value)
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
    parser.add_argument("--sensor-timeout", type=float, default=10.0,
                        help="센서 프레임 대기 제한(초). 초과 시 중단한다.")
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()

    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 FPS
    world.apply_settings(settings)

    actors = []
    try:
        bp_lib = world.get_blueprint_library()
        ego_bp = bp_lib.find(args.vehicle)
        spawn = world.get_map().get_spawn_points()[0]
        ego = world.spawn_actor(ego_bp, spawn)
        actors.append(ego)
        ego.set_autopilot(True)

        queues = {}
        for name, pose in CAMERAS.items():
            # 입력 4개: 어안 FOV 190 (rig.yaml). GT: 핀홀 90.
            fov = 90 if name == "gt" else 190
            sensor, q = make_camera(world, ego, name, pose, 1280, 720, fov,
                                    fisheye=(name != "gt"))
            actors.append(sensor)
            queues[name] = q

        os.makedirs(args.out, exist_ok=True)
        for i in range(args.frames):
            frame = world.tick()
            # timeout 없이 기다리면 센서 하나가 멈췄을 때 영원히 매달린다.
            images = {name: q.get(timeout=args.sensor_timeout)
                      for name, q in queues.items()}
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
                "ego_location": location_dict(ego.get_location()),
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
            print(f"saved frame {i} (sim frame {frame})")
    finally:
        for actor in reversed(actors):
            actor.destroy()
        # 동기 모드를 되돌리지 않으면 시뮬레이터가 멈춘 상태로 남는다.
        world.apply_settings(original)


if __name__ == "__main__":
    main()
