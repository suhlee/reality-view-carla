#!/usr/bin/env python3
"""Instant NuRec(pa-multiview) 규격에 맞춘 CARLA 수집 (2026-12-24, 깊이센서 조건).

기존 어안4(190도 서라운드)와 달리 NuRec 학습 리그(Hyperion 계열)에 맞춘다:
- camera_front_wide_120fov : 전방 120도, 504x280
- camera_cross_left_120fov : 좌전방 120도 (yaw -66도, CARLA 부호)
- camera_cross_right_120fov: 우전방 120도 (yaw +66도)
- (선택 수집) camera_rear_left_70fov / camera_rear_right_70fov: 후방 좌/우 70도
  -> pa-multiview 5대 팔을 같은 데이터로 돌리기 위해 함께 수집한다.
- 카메라당 18프레임, 0.5초 간격 (NuRec 학습 계약과 동일)
- 깊이센서 조건: 각 RGB와 같은 자세의 depth_fisheye를 함께 수집한다.
  단, NuRec 입력 채널에는 깊이가 없다. 깊이는 학습 감독/후처리/평가용이다.
- GT 관전 카메라(뒤 8m 위 5m)는 평가 전용, 입력 아님.

카메라 모델: 수집은 CARLA rgb_fisheye equidistant 1280x720 fov=190으로 넓게 받고,
carla_to_ncore.py가 NuRec 학습 카메라 규격(FTheta 504x280, 전방/좌/우
f=251.9px pp=(252.2,194.9))으로 정류한다. 504x280 fov120으로 직접 수집하면
등거리 f=(280/2)/rad(60)=133.7px라 학습 카메라(f=251.9px)와 분포가 크게 다르다.
등거리 원본과 선형 FTheta 타깃은 둘 다 r=f*theta라 정류는 기하학적으로 정확하다.

사용법 (CARLA 1.0 venv):
    python collect_nurec.py --out nurec-data/town10_clear --map Town10HD_Opt \
        --weather ClearNoon --traffic 12 --clips 1
서버 기동 옵션은 collect.py와 동일 (PoolSize 제한 필수, 8GiB 기준).
"""
import argparse
import json
import os
import queue
import time

import carla

# name: (x, y, z, pitch, yaw, roll, fov)  CARLA 좌표: x 전방, y 오른쪽, z 위.
# 전방 3대 마운트는 Hyperion 계열 공개 수치(FLU)를 CARLA 부호로 변환한 값,
# 후방 2대는 공개 마운트 미확인이라 추정값이다(보고서에 명시).
NUREC_CAMERAS = {
    "camera_front_wide_120fov": (1.70, 0.01, 1.44, 0, 0, 0, 120),
    "camera_cross_left_120fov": (2.47, -0.94, 0.92, 0, -66, 0, 120),
    "camera_cross_right_120fov": (2.48, 0.96, 0.93, 0, 66, 0, 120),
    "camera_rear_left_70fov": (-1.80, -0.80, 1.20, 0, -140, 0, 70),
    "camera_rear_right_70fov": (-1.80, 0.80, 1.20, 0, 140, 0, 70),
}
GT_CAMERA = (-8.0, 0.0, 5.0, -25, 0, 0, 90)  # 평가 전용
WIDTH, HEIGHT = 1280, 720         # 수집 해상도 (정류 후 504x280)
N_FRAMES = 18                     # 카메라당 프레임 수
FRAME_GAP_S = 0.5                 # 프레임 간격
TICK_DT = 0.05                    # 시뮬레이션 틱 (20Hz)


def spawn_sensor(world, blueprint_id, attrs, transform, attach_to):
    bp = world.get_blueprint_library().find(blueprint_id)
    for k, v in attrs.items():
        bp.set_attribute(k, str(v))
    return world.spawn_actor(bp, transform, attach_to=attach_to)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", default="Town10HD_Opt")
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--spawn-index", type=int, default=0)
    ap.add_argument("--traffic", type=int, default=12)
    ap.add_argument("--traffic-seed", type=int, default=42)
    ap.add_argument("--clips", type=int, default=1)
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--no-rear", action="store_true",
                    help="후방 2대를 빼고 기본 3대만 수집")
    args = ap.parse_args()

    client = carla.Client("localhost", args.port)
    client.set_timeout(60.0)
    world = client.load_world(args.map)
    world.set_weather(getattr(carla.WeatherParameters, args.weather))
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = TICK_DT
    world.apply_settings(settings)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.traffic_seed)

    bp_lib = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    ego_bp = bp_lib.find("vehicle.tesla.model3")
    ego = world.spawn_actor(ego_bp, spawn_points[args.spawn_index % len(spawn_points)])
    ego.set_autopilot(True, tm.get_port())

    traffic = []
    for i in range(args.traffic):
        sp = spawn_points[(args.spawn_index + 7 + i * 3) % len(spawn_points)]
        v = world.try_spawn_actor(bp_lib.filter("vehicle.*")[i % 10], sp)
        if v:
            v.set_autopilot(True, tm.get_port())
            traffic.append(v)

    cams = {k: v for k, v in NUREC_CAMERAS.items()
            if not (args.no_rear and "rear" in k)}
    sensors, queues = {}, {}
    for name, (x, y, z, pitch, yaw, roll, fov) in cams.items():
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
                       for k, v in cams.items()},
           "depth": "depth_fisheye 동일 자세 (NuRec 입력 아님, 감독/평가용)",
           "gt": "뒤 8m 위 5m, 평가 전용"}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "rig.json"), "w") as f:
        json.dump(rig, f, ensure_ascii=False, indent=1)

    save_every = round(FRAME_GAP_S / TICK_DT)
    try:
        for clip in range(args.clips):
            clip_dir = os.path.join(args.out, f"clip{clip:02d}")
            os.makedirs(clip_dir, exist_ok=True)
            saved, tick = 0, 0
            # 워밍업 2초 (자차 가속/교통 안정화)
            for _ in range(40):
                world.tick()
                for q in queues.values():
                    while not q.empty():
                        q.get()
            while saved < N_FRAMES:
                world.tick()
                tick += 1
                frame = {tag: q.get(timeout=10) for tag, q in queues.items()}
                if tick % save_every != 0:
                    continue
                fdir = os.path.join(clip_dir, f"frame{saved:02d}")
                os.makedirs(fdir, exist_ok=True)
                for tag, img in frame.items():
                    img.save_to_disk(os.path.join(fdir, tag + ".png"))
                loc, rot = ego.get_location(), ego.get_transform().rotation
                meta = {"clip": clip, "frame": saved,
                        "timestamp_s": saved * FRAME_GAP_S,
                        "ego_location": {"x": loc.x, "y": loc.y, "z": loc.z},
                        "ego_rotation": {"pitch": rot.pitch, "yaw": rot.yaw,
                                         "roll": rot.roll},
                        "ego_velocity_kmh": 3.6 * ego.get_velocity().length()}
                with open(os.path.join(fdir, "meta.json"), "w") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
                saved += 1
            print(f"clip{clip:02d}: {saved} frames x {len(cams)} cams saved")
    finally:
        for s in sensors.values():
            s.stop()
            s.destroy()
        for v in traffic:
            v.destroy()
        ego.destroy()
        settings.synchronous_mode = False
        world.apply_settings(settings)


if __name__ == "__main__":
    main()
