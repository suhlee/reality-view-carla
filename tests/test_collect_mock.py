#!/usr/bin/env python3
"""collect.py를 mock CARLA API로 실제 실행해 검증한다.

이 VM에는 GPU가 없어 CARLA 서버를 띄울 수 없으므로, carla 모듈을
가짜 구현으로 바꿔치기한 뒤 collect.main()을 그대로 실행한다.

검증 항목:
1. 정상 수집: 5프레임 × 카메라 5개 PNG + meta.json 생성, PNG 크기/유효성
2. 카메라 블루프린트 속성: 입력 4개 sensor.camera.rgb_fisheye equidistant FOV 190 face_size 512 (CARLA 1.0 공식 어안), GT rgb FOV 90
3. rig.yaml ↔ collect.CAMERAS 좌표 일치 (드리프트 방지)
4. 동기 모드 설정 적용 → 종료 시 원래 설정 복원, 액터 전부 destroy
5. 프레임 불일치 주입 시 AssertionError로 중단되고 그래도 복원/정리됨
6. meta.json 직렬화 (ego 위치/속도, 카메라별 location/rotation)

사용법:
    python3 tests/test_collect_mock.py [--out results/2026-12-13_mock_collect]

종료 코드 0 = 전부 통과. 결과 요약을 <out>/report.json 에 남긴다.
주의: 이 검증은 실제 CARLA 서버 동작(렌더링, 실제 센서 타이밍,
차량 물리)을 검증하지 않는다.
"""

import argparse
import importlib
import json
import os
import sys
import tempfile
import types

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

CAMERA_COLORS = {
    "front": (200, 60, 60), "rear": (60, 60, 200), "left": (60, 180, 60),
    "right": (220, 160, 40), "gt": (140, 60, 180),
}


# ---------------------------------------------------------------- mock carla
class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Location()
        self.rotation = rotation or Rotation()


class Vector3D(Location):
    pass


class Settings:
    def __init__(self):
        self.synchronous_mode = False
        self.fixed_delta_seconds = None


class Blueprint:
    def __init__(self, bp_id):
        self.id = bp_id
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


class Image:
    def __init__(self, frame, transform, name, width, height):
        self.frame = frame
        self.transform = transform
        self._name, self._w, self._h = name, width, height

    def save_to_disk(self, path):
        from PIL import Image as PILImage, ImageDraw
        img = PILImage.new("RGB", (self._w, self._h),
                           CAMERA_COLORS.get(self._name, (128, 128, 128)))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 340, 60], fill=(0, 0, 0))
        d.text((10, 10), f"MOCK {self._name} frame={self.frame}", fill=(255, 255, 255))
        img.save(path)


class Actor:
    def __init__(self, world, bp, transform, attach_to=None):
        self.world, self.bp, self.transform = world, bp, transform
        self.attach_to = attach_to
        self.destroyed = False
        self.autopilot = None
        self._callback = None

    def listen(self, callback):
        self._callback = callback

    def set_autopilot(self, flag):
        self.autopilot = flag

    def get_location(self):
        return self.transform.location

    def get_transform(self):
        return self.transform

    def get_velocity(self):
        return Vector3D(x=3.0, y=0.0, z=0.0)

    def destroy(self):
        self.destroyed = True


class Map:
    def get_spawn_points(self):
        return [Transform(Location(x=10.0, y=20.0, z=0.5), Rotation(yaw=90))]


class BlueprintLibrary:
    def find(self, bp_id):
        return Blueprint(bp_id)


class World:
    """mismatch_camera가 지정되면 그 카메라만 프레임 번호를 어긋나게 보낸다."""

    def __init__(self, mismatch_camera=None):
        self.frame = 1000
        self.actors = []
        self.applied_settings = []
        self.mismatch_camera = mismatch_camera

    def get_settings(self):
        return Settings()

    def apply_settings(self, settings):
        self.applied_settings.append(
            (settings.synchronous_mode, settings.fixed_delta_seconds))

    def get_blueprint_library(self):
        return BlueprintLibrary()

    def get_map(self):
        return Map()

    def spawn_actor(self, bp, transform, attach_to=None, attachment_type=None):
        actor = Actor(self, bp, transform, attach_to)
        actor.attachment_type = attachment_type
        self.actors.append(actor)
        return actor

    def tick(self):
        self.frame += 1
        ego = self.actors[0]
        for actor in self.actors[1:]:
            if actor._callback is None:
                continue
            name = actor.mock_name
            frame = self.frame - 1 if name == self.mismatch_camera else self.frame
            # 월드 변환 = ego 스폰 위치 + 리그 상대 위치 (회전 합성은 생략한 단순화)
            world_tf = Transform(
                Location(ego.transform.location.x + actor.transform.location.x,
                         ego.transform.location.y + actor.transform.location.y,
                         ego.transform.location.z + actor.transform.location.z),
                actor.transform.rotation,
            )
            actor._callback(Image(frame, world_tf, name,
                                  int(actor.bp.attributes["image_size_x"]),
                                  int(actor.bp.attributes["image_size_y"])))
        return self.frame


def make_mock_carla(world):
    carla = types.ModuleType("carla")
    carla.Location, carla.Rotation, carla.Transform = Location, Rotation, Transform
    carla.AttachmentType = types.SimpleNamespace(Rigid="Rigid")

    class Client:
        def __init__(self, host, port):
            self.host, self.port, self.timeout = host, port, None
            world.client = self

        def set_timeout(self, t):
            self.timeout = t

        def get_world(self):
            return world

    carla.Client = Client
    return carla


def run_collect(world, out_dir, frames):
    """mock carla를 주입하고 collect.main()을 실행한다.

    카메라 이름은 spawn 순서(collect.CAMERAS 순서)로 mock 액터에 붙인다.
    """
    sys.modules["carla"] = make_mock_carla(world)
    if "collect" in sys.modules:
        collect = importlib.reload(sys.modules["collect"])
    else:
        collect = importlib.import_module("collect")

    orig_spawn = world.spawn_actor
    names = iter(collect.CAMERAS.keys())

    def spawn_with_name(bp, transform, attach_to=None, attachment_type=None):
        actor = orig_spawn(bp, transform, attach_to, attachment_type)
        if attach_to is not None:
            # prewarm 더미 센서는 CAMERAS 이름 순서를 소비하지 않는다
            actor.mock_name = ("prewarm" if bp.attributes.get("role_name") == "prewarm"
                               else next(names))
        return actor

    world.spawn_actor = spawn_with_name
    argv = sys.argv
    sys.argv = ["collect.py", "--frames", str(frames), "--out", out_dir]
    try:
        collect.main()
    finally:
        sys.argv = argv
    return collect


# ---------------------------------------------------------------- checks
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(
        PROJECT_DIR, "results", "2026-12-13_mock_collect"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    # --- 1. 정상 수집 실행 (결과 샘플은 out/sample_run 에 남긴다)
    sample_out = os.path.join(args.out, "sample_run")
    world = World()
    collect = run_collect(world, sample_out, frames=5)

    frame_dirs = sorted(d for d in os.listdir(sample_out) if d.startswith("frame_"))
    check("프레임 폴더 5개 생성", len(frame_dirs) == 5, str(frame_dirs))

    from PIL import Image as PILImage
    png_count, sizes_ok = 0, True
    for d in frame_dirs:
        for cam in collect.CAMERAS:
            p = os.path.join(sample_out, d, f"{cam}.png")
            with PILImage.open(p) as im:
                im.verify()
            with PILImage.open(p) as im:
                sizes_ok &= im.size == (1280, 720)
            png_count += 1
    check("PNG 25개(5프레임×5카메라) 유효 + 1280×720",
          png_count == 25 and sizes_ok, f"count={png_count}")

    with open(os.path.join(sample_out, "frame_000000", "meta.json")) as f:
        meta = json.load(f)
    check("meta.json 구조 (frame/ego/카메라 5개 변환)",
          meta["frame"] == 1043  # prewarm 32 tick + warmup 10 tick 후 첫 저장 프레임
          and meta["ego_location"] == {"x": 10.0, "y": 20.0, "z": 0.5}
          and meta["ego_velocity"] == {"x": 3.0, "y": 0.0, "z": 0.0}
          and set(meta["cameras"]) == set(collect.CAMERAS)
          and meta["rig"] == "surface"  # 기본 rig surface (2026-12-15 Lee 승인)
          and meta["cameras"]["front"]["location"] == {"x": 12.4, "y": 20.0, "z": 1.25}
          and meta["cameras"]["rear"]["rotation"]["yaw"] == 180,
          json.dumps(meta["cameras"]["front"], ensure_ascii=False))

    sensors = [a for a in world.actors[1:] if a.mock_name != "prewarm"]
    def attrs_ok_one(s):
        if s.bp.attributes["image_size_x"] != "1280": return False
        if s.bp.attributes["image_size_y"] != "720": return False
        if s.attachment_type != "Rigid": return False
        if s.mock_name == "gt":
            return s.bp.id == "sensor.camera.rgb" and s.bp.attributes["fov"] == "90"
        return (s.bp.id == "sensor.camera.rgb_fisheye"
                and s.bp.attributes["camera_model"] == "equidistant"
                and s.bp.attributes["fov"] == "190"
                and s.bp.attributes["face_size"] == "512"
                and "lens_k" not in s.bp.attributes)
    attrs_ok = all(attrs_ok_one(s) for s in sensors)
    check("카메라 속성 (입력 1.0 공식 어안 rgb_fisheye equidistant 190 face512 / GT rgb 90, Rigid)",
          attrs_ok and len(sensors) == 5,
          str({s.mock_name: (s.bp.id, s.bp.attributes.get("fov")) for s in sensors}))

    check("동기 모드 적용 후 원래 설정 복원",
          world.applied_settings == [(True, 0.05), (False, None)],
          str(world.applied_settings))
    check("액터 전부 destroy + ego autopilot",
          all(a.destroyed for a in world.actors) and world.actors[0].autopilot is True,
          f"actors={len(world.actors)} (prewarm 더미 2 포함)")

    # --- 2. rig.yaml ↔ collect.CAMERAS 일치
    import yaml
    with open(os.path.join(PROJECT_DIR, "rig.yaml")) as f:
        rig = yaml.safe_load(f)
    rig_poses = {name: (c["x"], c["y"], c["z"], c["pitch"], c["yaw"], c["roll"])
                 for name, c in rig["cameras"].items()}
    g = rig["gt_camera"]
    rig_poses["gt"] = (g["x"], g["y"], g["z"], g["pitch"], g["yaw"], g["roll"])
    surface_poses = {name: (c["x"], c["y"], c["z"], c["pitch"], c["yaw"], c["roll"])
                     for name, c in rig["cameras_surface"].items()}
    surface_poses["gt"] = rig_poses["gt"]
    check("rig.yaml ↔ collect 좌표 일치 (기존 cameras + 기본 surface)",
          rig_poses == {k: tuple(v) for k, v in collect.CAMERAS.items()}
          and surface_poses == {k: tuple(v) for k, v in collect.RIGS["surface"].items()}
          and rig["image"]["width"] == 1280 and rig["image"]["fov_deg"] == 190
          and rig["image"]["model"] == "fisheye_equidistant"
          and rig["image"]["frame_type"] == "full_frame"
          and rig["image"]["blueprint"] == "sensor.camera.rgb_fisheye"
          and rig["image"]["face_size"] == 512
          and g["fov_deg"] == 90,
          str(rig_poses))

    # --- 3. 프레임 불일치 주입 → 중단되되 복원/정리는 수행
    bad_world = World(mismatch_camera="left")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            run_collect(bad_world, os.path.join(tmp, "bad"), frames=3)
            raised = False
        except AssertionError as e:
            raised = True
            msg = str(e)
    check("프레임 불일치 시 AssertionError 중단",
          raised, msg if raised else "예외 없음")
    check("불일치 중단 후에도 설정 복원 + 액터 정리",
          bad_world.applied_settings == [(True, 0.05), (False, None)]
          and all(a.destroyed for a in bad_world.actors),
          str(bad_world.applied_settings))

    # --- 4. 프레임 0 샘플 컨택트시트
    sheet = PILImage.new("RGB", (1280, 360 * 3), (20, 20, 20))
    order = ["front", "left", "right", "rear", "gt"]
    for i, cam in enumerate(order):
        with PILImage.open(os.path.join(sample_out, "frame_000000", f"{cam}.png")) as im:
            thumb = im.resize((640, 360))
        sheet.paste(thumb, ((i % 2) * 640, (i // 2) * 360))
    sheet_path = os.path.join(args.out, "contact_sheet_frame0.png")
    sheet.save(sheet_path)
    check("컨택트시트 생성", os.path.exists(sheet_path), sheet_path)

    report = {
        "date": "2026-12-13",
        "method": "mock CARLA API로 collect.main() 실제 실행 (실제 CARLA 서버 미사용)",
        "checks": checks,
        "passed": sum(c["ok"] for c in checks),
        "total": len(checks),
        "unverified": [
            "실제 CARLA 서버 렌더링/센서 타이밍/차량 물리",
            "carla 패키지 실제 API와의 호환성 (버전 일치 필요)",
            "실제 이미지 내용과 사각지대",
        ],
    }
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n{report['passed']}/{report['total']} 통과 → {args.out}/report.json")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
