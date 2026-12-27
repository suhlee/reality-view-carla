#!/usr/bin/env python3
"""CARLA 동기 모드 데이터 수집 (CARLA 1.0 공식 어안 기준, 2026-12-15 전환).

차량 카메라 4개(front/rear/left/right)와 정답(GT) 관전 카메라를
같은 시뮬레이션 프레임으로 수집해 프레임별 폴더에 저장한다.

사용법 (CARLA 1.0 클라이언트 venv에서):
    python collect.py --frames 200 --out data/run1
    # 맵/날씨/시작 위치를 바꿔 수집 (2026-12-16 LoRA 데이터셋용 추가,
    # 생략 시 기존 동작: 현재 월드/날씨, spawn_points[0])
    python collect.py --frames 900 --out data/town12_clear \
        --map Town12 --weather ClearNoon --spawn-index 40 \
        --traffic 15 --traffic-radius 150

카메라 모델:
- 기본(--camera-mode fisheye10): CARLA 1.0 공식 어안
  sensor.camera.rgb_fisheye, camera_model=equidistant, fov=190,
  face_size=512, 1280x720 풀프레임. GT는 sensor.camera.rgb 핀홀 fov 90.
- 레거시(--camera-mode legacy0916): CARLA 0.9.16 방식. 코드는 보존하되
  0.9.16 설치본은 2026-12-17 Lee 승인으로 메인 서버에서 삭제됐다(필요 시 재설치). sensor.camera.rgb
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

저장 방식 (--save-mode, 2026-12-16 병목 분리 실험으로 추가,
기본 async 전환은 2026-12-16 Lee 승인):
- async(기본): 워커 스레드에서 img.save_to_disk 병렬 저장.
- sync: 메인 스레드에서 img.save_to_disk 순차 저장 (기존 방식).
- async-zlib: 메인 스레드는 raw_data만 복사하고, 워커가 stdlib zlib로
  PNG 인코딩 (venv10에 numpy/PIL이 없어 의존성 없이 구현).
- raw: raw BGRA 바이트를 비동기 저장 ({name}.bgra, 변환은 오프라인).
- none: 저장 생략 (tick 병목 분리 측정용).
모든 모드에서 프레임별 단계 시간(tick 호출/센서 대기/저장/meta/루프)을
profile.json에 남긴다.
"""

import argparse
import json
import os
import queue
import random
import struct
import sys
import threading
import time
import zlib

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


def encode_png_bgra(raw_bgra, width, height, level=6):
    """CARLA Image.raw_data(BGRA)를 PNG 바이트로 인코딩한다 (stdlib만 사용).

    venv10에는 numpy/PIL이 없어 채널 스왑과 행 필터 바이트 삽입을
    bytes 슬라이스 대입(C 속도)으로 처리한다. 필터는 None(0) 고정 —
    libpng 적응 필터보다 파일이 커질 수 있어 level과 함께 실측한다.
    시맨틱 태그(R 채널)·깊이 인코딩(RGB)은 채널 순서만 바로잡으므로 보존된다.
    """
    rgba = bytearray(len(raw_bgra))
    rgba[0::4] = raw_bgra[2::4]
    rgba[1::4] = raw_bgra[1::4]
    rgba[2::4] = raw_bgra[0::4]
    rgba[3::4] = raw_bgra[3::4]
    stride = width * 4
    filtered = bytearray(height * (stride + 1))
    for y in range(height):
        dst = y * (stride + 1)
        filtered[dst + 1:dst + 1 + stride] = rgba[y * stride:(y + 1) * stride]
    comp = zlib.compress(bytes(filtered), level)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", comp) + chunk(b"IEND", b""))


class AsyncSaver:
    """PNG 저장을 워커 스레드로 겹치는 저장기.

    큐가 차면 submit이 블록된다(backpressure). 그 대기 시간도 submit
    반환값(초)에 포함되므로 프로파일의 save 단계에 드러난다.
    워커 오류는 모아 두었다가 close()에서 RuntimeError로 올린다 —
    저장 실패를 조용히 넘기면 데이터 오염을 놓친다.
    """

    def __init__(self, mode, workers, max_jobs, png_level=6):
        if mode not in ("async", "async-zlib", "raw"):
            raise ValueError(f"unknown async save mode: {mode}")
        self.mode = mode
        self.png_level = png_level
        self.q = queue.Queue(maxsize=max_jobs)
        self.errors = []
        self.encode_ms = []
        self.max_depth = 0
        self._lock = threading.Lock()
        self.threads = [threading.Thread(target=self._worker, daemon=True)
                        for _ in range(workers)]
        for t in self.threads:
            t.start()

    def submit(self, path, img):
        """이미지 1장 저장 작업을 큐에 넣고 소요 시간(초)을 반환한다."""
        t0 = time.perf_counter()
        if self.mode == "async":
            job = (path, img, None, None, None)
        else:
            # raw_data 복사는 메인 스레드에서 — 워커가 인코딩하는 동안
            # 다음 tick이 진행돼도 버퍼가 바뀌지 않게 분리한다.
            job = (path, None, bytes(img.raw_data), img.width, img.height)
        self.q.put(job)
        depth = self.q.qsize()
        with self._lock:
            self.max_depth = max(self.max_depth, depth)
        return time.perf_counter() - t0

    def _worker(self):
        while True:
            job = self.q.get()
            if job is None:
                self.q.task_done()
                return
            path, img, raw, width, height = job
            t0 = time.perf_counter()
            try:
                if self.mode == "async":
                    img.save_to_disk(path)
                elif self.mode == "async-zlib":
                    with open(path, "wb") as f:
                        f.write(encode_png_bgra(raw, width, height,
                                                self.png_level))
                else:  # raw
                    with open(path, "wb") as f:
                        f.write(raw)
            except Exception as e:  # noqa: BLE001 - close에서 모아 올린다
                with self._lock:
                    self.errors.append(f"{path}: {type(e).__name__}: {e}")
            finally:
                with self._lock:
                    self.encode_ms.append((time.perf_counter() - t0) * 1000)
                self.q.task_done()

    def close(self):
        """남은 작업을 모두 마치고 워커를 종료한다. drain 시간(초) 반환."""
        t0 = time.perf_counter()
        for _ in self.threads:
            self.q.put(None)
        for t in self.threads:
            t.join()
        drain_s = time.perf_counter() - t0
        if self.errors:
            raise RuntimeError(
                f"async save failed {len(self.errors)}건: {self.errors[:5]}")
        return drain_s


def adjusted_rig(rig_name, height_delta=0.0, pitch_delta=0.0):
    """기본 rig에서 어안 4대 높이/기울기만 바꾼 pose dict.

    GT 관전 카메라는 평가 기준이라 바꾸지 않는다.
    """
    out = {}
    for name, (x, y, z, pitch, yaw, roll) in RIGS[rig_name].items():
        if name == "gt":
            out[name] = (x, y, z, pitch, yaw, roll)
        else:
            out[name] = (x, y, z + height_delta,
                         pitch + pitch_delta, yaw, roll)
    return out


def make_camera(world, ego, name, pose, width, height, mode="fisheye10",
                face_size=512, role_name=None, fisheye_attrs=None,
                fisheye_fov=190.0):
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
        attrs["fov"] = str(fisheye_fov)
        attrs["face_size"] = str(face_size)
        for key, value in attrs.items():
            bp.set_attribute(key, value)
    elif mode == "fisheye10":
        bp = world.get_blueprint_library().find("sensor.camera.rgb_fisheye")
        attrs = dict(FISHEYE10_ATTRS)
        if fisheye_attrs:
            attrs.update(fisheye_attrs)
        attrs["fov"] = str(fisheye_fov)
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
    parser.add_argument("--fisheye-fov", type=float, default=190.0,
                        help="어안 화각 도 (기본 190, 세팅 조정 실험용)")
    parser.add_argument("--camera-height-delta", type=float,
                        default=0.0,
                        help="어안 4대 높이 변화 m (GT 제외)")
    parser.add_argument("--camera-pitch-delta", type=float,
                        default=0.0,
                        help="어안 4대 기울기 변화 도 (음수=더 아래)")
    parser.add_argument("--face-size", type=int, default=512,
                        help="어안 큐브면 해상도. 8GiB VRAM에서는 512 유지")
    parser.add_argument("--fisheye-exposure-compensation", type=float,
                        default=None,
                        help="RGB 어안 exposure_compensation. 기본값 "
                             "0에서는 ClearNight 어안 평균 밝기가 약 "
                             "2/255로 거의 검다 (2026-12-20 실측, "
                             "GT 핀홀은 약 48). 생략하면 센서 기본값")
    parser.add_argument("--fisheye-exposure-min-bright", type=float,
                        default=None,
                        help="RGB 어안 exposure_min_bright (기본 10)")
    parser.add_argument("--fisheye-exposure-max-bright", type=float,
                        default=None,
                        help="RGB 어안 exposure_max_bright (기본 12)")
    parser.add_argument("--fisheye-attr", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="RGB 어안 블루프린트 속성 추가 지정 "
                             "(반복 가능, 예: exposure_mode=manual)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="저장 전 버리는 tick 수 (셰이더/텍스처 워밍업)")
    parser.add_argument("--sensor-timeout", type=float, default=30.0,
                        help="센서 프레임 대기 제한(초). 초과 시 중단한다.")
    parser.add_argument("--semantic", action="store_true",
                        help="카메라별 시맨틱 세그멘테이션 어안 동시 수집 "
                             "({name}_semantic.png, 640x360, 동적 잔상 제거용)")
    parser.add_argument("--semantic-face-size", type=int, default=256)
    parser.add_argument("--no-semantic-prewarm", action="store_true",
                        help="시맨틱 더미 워밍업 생략. B안(depth만) 수집과 "
                             "틱 구조를 맞춰 같은 궤적 재수집이 필요할 때 "
                             "(D안 깊이센서 재실험, 2026-12-25)")
    parser.add_argument("--skip-rgb", action="store_true",
                        help="RGB 어안 4대 생략(GT+시맨틱/깊이만). VRAM "
                             "8GiB에서 13센서 Vulkan OOM 회피용. 더미는 "
                             "gt+front_semantic으로 B안과 틱 수 동일 "
                             "(D안 깊이센서 재실험, 2026-12-25)")
    parser.add_argument("--depth", action="store_true",
                        help="카메라별 깊이 GT 어안 동시 수집 "
                             "({name}_depth.png, 640x360, 깊이 평가 기준 강화용)")
    parser.add_argument("--depth-face-size", type=int, default=256)
    parser.add_argument("--rgb-width", type=int, default=1280,
                        help="어안 RGB 가로 해상도 (기본 1280, GT는 1280 고정)")
    parser.add_argument("--rgb-height", type=int, default=720,
                        help="어안 RGB 세로 해상도 (기본 720)")
    parser.add_argument("--depth-width", type=int, default=640,
                        help="깊이 어안 가로 해상도 (기본 640)")
    parser.add_argument("--depth-height", type=int, default=360,
                        help="깊이 어안 세로 해상도 (기본 360)")
    parser.add_argument("--ego-desired-speed", type=float, default=None,
                        help="ego 목표 속도 km/h (TrafficManager "
                             "set_desired_speed, 없으면 속도 차이 %%로 대체). "
                             "고속 구간 수집용 (2026-12-19). 생략하면 기존 동작")
    parser.add_argument("--ego-speed-pct", type=float, default=None,
                        help="ego 제한속도 대비 차이 %% (음수=더 빠르게, "
                             "vehicle_percentage_speed_difference)")
    parser.add_argument("--ego-ignore-lights", type=float, default=None,
                        help="ego 신호 무시 확률 0~100 (고속·급회전 수집용)")
    parser.add_argument("--ego-ignore-signs", type=float, default=None,
                        help="ego 표지 무시 확률 0~100")
    parser.add_argument("--ego-auto-lane-change", choices=["on", "off"],
                        default=None,
                        help="ego 자동 차선 변경 on/off (고속도로 직진 유지용)")
    parser.add_argument("--traffic", type=int, default=0,
                        help="autopilot 교통 차량 수 (동적 물체 장면 검증용)")
    parser.add_argument("--traffic-seed", type=int, default=42)
    parser.add_argument("--force-map-load", action="store_true",
                        help="현재 맵과 같아도 EmptyMap 경유로 강제 재로드. "
                             "기본 맵(Town10HD_Opt) 첫 렌더 Vulkan OOM "
                             "회피용 (D안 깊이센서 재실험, 2026-12-25)")
    parser.add_argument("--map", dest="map_name", default=None,
                        help="수집 전 로드할 맵 이름 (예: Town10HD_Opt, Town12, "
                             "Town15). 생략하면 현재 월드를 그대로 쓴다 (기존 동작)")
    parser.add_argument("--weather", default=None,
                        help="날씨 프리셋 이름 (예: ClearNoon, CloudyNoon, "
                             "ClearSunset, MidRainyNoon). carla.WeatherParameters의 "
                             "속성명. 생략하면 현재 날씨 유지 (기존 동작)")
    parser.add_argument("--fog-density", type=float, default=None,
                        help="날씨 프리셋 적용 후 fog_density 덮어쓰기 0~100 "
                             "(안개 다양화 수집용, 2026-12-25). 생략하면 프리셋 값")
    parser.add_argument("--spawn-index", type=int, default=0,
                        help="ego 스폰 지점 인덱스 (spawn_points 기준, 범위를 "
                             "넘으면 모듈로 순환). 기본 0 (기존 동작)")
    parser.add_argument("--traffic-radius", type=float, default=0.0,
                        help="교통 차량 스폰 후보를 ego에서 이 거리(m) 이내로 "
                             "제한한다. 0=제한 없음 (기존 동작). Town12/15 같은 "
                             "큰 맵에서 교통이 ego 근처에 있게 할 때 쓴다")
    parser.add_argument("--pedestrians", type=int, default=0,
                        help="보행자 수 (내비게이션 위치에 스폰). 기본은 "
                             "정지 상태 (태그 확인용 기존 동작)")
    parser.add_argument("--pedestrian-ai", action="store_true",
                        help="보행자에 AI 컨트롤러를 붙여 걷게 한다 "
                             "(야간·보행자 일반화 검증용, 2026-12-20). "
                             "생략하면 기존 정지 보행자")
    parser.add_argument("--save-mode",
                        choices=["sync", "async", "async-zlib", "raw", "none"],
                        default="async",
                        help="async=워커에서 save_to_disk(기본, 2026-12-16 Lee 승인), "
                             "sync=메인 스레드 순차 저장, async-zlib=raw 복사 후 워커 zlib PNG, "
                             "raw=BGRA 비동기 저장, none=저장 생략(병목 측정)")
    parser.add_argument("--save-workers", type=int, default=4,
                        help="비동기 저장 워커 스레드 수")
    parser.add_argument("--save-queue-frames", type=int, default=16,
                        help="비동기 저장 큐에 쌓을 수 있는 프레임 수 (backpressure)")
    parser.add_argument("--save-stride", type=int, default=1,
                        help="저장 후보 간격(프레임). 1=전부 후보(기본)")
    parser.add_argument("--save-skip-first", type=int, default=0,
                        help="저장 후보에서 제외할 앞 프레임 수")
    parser.add_argument("--save-min-dist", type=float, default=0.0,
                        help="직전 저장 프레임 대비 최소 이동 거리(m). "
                             "0=필터 끔(기본). 깊이센서 재실험 디스크 절약용")
    parser.add_argument("--save-min-yaw-deg", type=float, default=10.0,
                        help="이동이 부족해도 저장할 최소 yaw 변화(도)")
    parser.add_argument("--png-level", type=int, default=6,
                        help="async-zlib PNG zlib 압축 레벨 0~9")
    args = parser.parse_args()
    fisheye_attrs = {}
    if args.fisheye_exposure_compensation is not None:
        fisheye_attrs["exposure_compensation"] = str(
            args.fisheye_exposure_compensation)
    if args.fisheye_exposure_min_bright is not None:
        fisheye_attrs["exposure_min_bright"] = str(
            args.fisheye_exposure_min_bright)
    if args.fisheye_exposure_max_bright is not None:
        fisheye_attrs["exposure_max_bright"] = str(
            args.fisheye_exposure_max_bright)
    for item in args.fisheye_attr:
        if "=" not in item:
            parser.error(f"--fisheye-attr는 KEY=VALUE 형식: {item}")
        key, value = item.split("=", 1)
        fisheye_attrs[key] = value
    if args.save_workers < 1 or args.save_queue_frames < 1:
        parser.error("--save-workers/--save-queue-frames는 1 이상이어야 한다")

    rig_poses = adjusted_rig(args.rig, args.camera_height_delta,
                             args.camera_pitch_delta)
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if args.map_name:
        # 맵 로드는 동기 모드 적용 전에 한다. load_world는 월드를 새로
        # 만들므로 이후 설정/액터는 새 월드 기준으로 진행된다.
        # 큰 맵(Town12)은 고부하에서 로드가 60초를 넘어 기본 클라이언트
        # 타임아웃으로 실패했다(2026-12-16 probe). 로드 동안만 늘린다.
        # 또 현재 맵 텍스처가 상주한 채 다른 맵을 로드하면 VRAM 8GiB에서
        # Vulkan OOM으로 서버가 크래시했다(Town10 재로드/Town12 직접 로드,
        # PoolSize 500~1000 모두 재현). EmptyMap을 거쳐 이전 맵을 비운 뒤
        # 로드하면 성공한다(2026-12-16 probe5). 이미 목표 맵이면 로드 생략.
        try:
            current_map = world.get_map().name
        except Exception:  # noqa: BLE001
            current_map = None
        if not args.force_map_load and current_map and (
                current_map == args.map_name
                or current_map.endswith("/" + args.map_name)):
            print(f"map already loaded: {current_map} (load 생략)",
                  flush=True)
        else:
            client.set_timeout(300.0)
            try:
                if args.map_name != "EmptyMap":
                    client.load_world("EmptyMap")
                    time.sleep(5)
                world = client.load_world(args.map_name)
            finally:
                client.set_timeout(60.0)
            print(f"map loaded: {args.map_name} (via EmptyMap)",
                  flush=True)
    if args.weather:
        preset = getattr(carla.WeatherParameters, args.weather, None)
        if preset is None:
            presets = sorted(n for n in dir(carla.WeatherParameters)
                             if n[:1].isupper())
            parser.error(f"unknown weather preset: {args.weather} "
                         f"(available: {', '.join(presets)})")
        if args.fog_density is not None:
            preset.fog_density = args.fog_density
            preset.fog_distance = 15.0
            preset.fog_falloff = 0.8
        world.set_weather(preset)
        print(f"weather set: {args.weather} fog={args.fog_density}",
              flush=True)
    try:
        map_name_actual = world.get_map().name
    except Exception:  # noqa: BLE001 - 메타 기록용, 실패해도 수집은 계속
        map_name_actual = args.map_name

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
        spawn_index_actual = args.spawn_index % len(spawn_points)
        spawn = spawn_points[spawn_index_actual]
        print(f"spawn_index={spawn_index_actual}/{len(spawn_points)} "
              f"map={map_name_actual} weather={args.weather}", flush=True)
        ego = world.spawn_actor(ego_bp, spawn)
        actors.append(ego)
        ego_tm = any(v is not None for v in (
            args.ego_desired_speed, args.ego_speed_pct,
            args.ego_ignore_lights, args.ego_ignore_signs,
            args.ego_auto_lane_change))
        if ego_tm and not args.stationary:
            # 고속 수집: ego를 TrafficManager(교통 관리자)에 붙이고
            # 목표 속도/신호 무시/차선 변경을 건다. 기본 autopilot은
            # 제한속도(약 30km/h)에서 멈춰 고속 구간이 안 나온다.
            traffic_manager = client.get_trafficmanager(8000)
            traffic_manager.set_synchronous_mode(True)
            ego.set_autopilot(True, traffic_manager.get_port())
            applied = []
            if args.ego_desired_speed is not None:
                setter = getattr(traffic_manager, "set_desired_speed",
                                 None)
                if setter is not None:
                    setter(ego, args.ego_desired_speed)
                    applied.append(
                        f"desired_speed={args.ego_desired_speed}km/h")
                else:
                    traffic_manager.vehicle_percentage_speed_difference(
                        ego, -60.0)
                    applied.append("desired_speed API 없음 -> pct=-60")
            if args.ego_speed_pct is not None:
                traffic_manager.vehicle_percentage_speed_difference(
                    ego, args.ego_speed_pct)
                applied.append(f"speed_pct={args.ego_speed_pct}")
            if args.ego_ignore_lights is not None:
                traffic_manager.ignore_lights_percentage(
                    ego, args.ego_ignore_lights)
                applied.append(f"ignore_lights={args.ego_ignore_lights}")
            if args.ego_ignore_signs is not None:
                traffic_manager.ignore_signs_percentage(
                    ego, args.ego_ignore_signs)
                applied.append(f"ignore_signs={args.ego_ignore_signs}")
            if args.ego_auto_lane_change is not None:
                traffic_manager.auto_lane_change(
                    ego, args.ego_auto_lane_change == "on")
                applied.append(
                    f"auto_lane_change={args.ego_auto_lane_change}")
            print("ego TM: " + ", ".join(applied), flush=True)
        else:
            ego.set_autopilot(not args.stationary)

        if args.camera_mode == "fisheye10":
            # VRAM 8GiB에서는 첫 어안 tick에서 VRAM이 상한(약 7.8GiB)까지
            # 차올라, 그 상태에서 센서를 추가 스폰하면 Vulkan OOM 크래시가
            # 난다(2026-12-15 재현). 더미 센서로 먼저 워밍업하고 destroy한
            # 뒤 본 센서를 한 번에 스폰하면 안정적임을 검증했다.
            if args.skip_rgb and args.semantic:
                # RGB 더미 대신 시맨틱 더미: 더미 2개 x 16틱으로
                # B안(gt+front)과 틱 구조 동일.
                dummies = [("gt", 1280, 720, args.face_size),
                           ("front_semantic", args.depth_width, args.depth_height,
                            args.semantic_face_size)]
            elif args.skip_rgb:
                dummies = [("gt", 1280, 720, args.face_size)]
            else:
                dummies = [("gt", 1280, 720, args.face_size),
                           ("front", args.rgb_width, args.rgb_height,
                            args.face_size)]
                if args.semantic and not args.no_semantic_prewarm:
                    dummies.append(("front_semantic", args.depth_width,
                                    args.depth_height,
                                    args.semantic_face_size))
            # depth 더미는 넣지 않는다: 2026-12-15 실측, depth prewarm
            # 단계에서 Vulkan OOM 크래시 (semantic 더미로 어안 경로는
            # 이미 워밍업됨). 본 depth 센서는 일괄 스폰에 포함된다.
            for dummy, dw, dh, dfs in dummies:
                pose = rig_poses[dummy.replace("_semantic", "")
                                      .replace("_depth", "")]
                sensor, q = make_camera(world, ego, dummy, pose,
                                        dw, dh, mode=args.camera_mode,
                                        face_size=dfs,
                                        role_name="prewarm",
                                        fisheye_attrs=fisheye_attrs,
                                        fisheye_fov=args.fisheye_fov)
                for _ in range(15):
                    world.tick()
                    q.get(timeout=args.sensor_timeout)
                sensor.destroy()
                world.tick()

        queues = {}
        for name, pose in rig_poses.items():
            if args.skip_rgb and name != "gt":
                continue
            sw, sh = (1280, 720) if name == "gt" else \
                (args.rgb_width, args.rgb_height)
            sensor, q = make_camera(world, ego, name, pose, sw, sh,
                                    mode=args.camera_mode,
                                    face_size=args.face_size,
                                    fisheye_attrs=fisheye_attrs,
                                    fisheye_fov=args.fisheye_fov)
            actors.append(sensor)
            queues[name] = q
        if args.semantic:
            for name in ("front", "rear", "left", "right"):
                sensor, q = make_camera(
                    world, ego, f"{name}_semantic", rig_poses[name],
                    args.depth_width, args.depth_height, mode=args.camera_mode,
                    face_size=args.semantic_face_size,
                    fisheye_fov=args.fisheye_fov)
                actors.append(sensor)
                queues[f"{name}_semantic"] = q
        if args.depth:
            for name in ("front", "rear", "left", "right"):
                sensor, q = make_camera(
                    world, ego, f"{name}_depth", rig_poses[name],
                    args.depth_width, args.depth_height, mode=args.camera_mode,
                    face_size=args.depth_face_size,
                    fisheye_fov=args.fisheye_fov)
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
                vehicle.set_autopilot(True, traffic_manager.get_port())
                actors.append(vehicle)
                spawned += 1
                drain_ticks(2)
            print(f"traffic vehicles spawned: {spawned}/{args.traffic}", flush=True)

        if args.pedestrians > 0:
            rng = random.Random(args.traffic_seed + 1)
            walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
            # 내비게이션 무작위 위치는 맵 전역에서 뽑혀 ego 근처
            # (10~60m) 비율이 낮다. 2026-12-20 실측: 200회 시도에
            # 2명만 스폰됐다. 후보를 많이 뽑아 ego에서 가까운 순으로
            # 정렬하고, 보행자끼리 2m 이상 띄워 스폰한다.
            candidates = []
            for _ in range(args.pedestrians * 200):
                loc = world.get_random_location_from_navigation()
                if loc is None:
                    continue
                dist = loc.distance(spawn.location)
                if 8.0 <= dist <= 80.0:
                    candidates.append((dist, loc))
            candidates.sort(key=lambda kv: kv[0])
            print(f"pedestrian candidates: {len(candidates)} "
                  f"(8~80m)", flush=True)
            spawned = 0
            chosen = []
            for _dist, loc in candidates:
                if spawned >= args.pedestrians:
                    break
                if any(loc.distance(c) < 2.0 for c in chosen):
                    continue
                walker = world.try_spawn_actor(
                    rng.choice(walker_bps),
                    carla.Transform(loc, carla.Rotation(yaw=rng.uniform(0, 360))))
                if walker is None:
                    continue
                chosen.append(loc)
                actors.append(walker)
                if args.pedestrian_ai:
                    # AI 컨트롤러를 보행자에 붙여 내비게이션 경로를
                    # 걷게 한다. 컨트롤러는 actors 뒤쪽에 들어가므로
                    # 종료 시 역순 destroy에서 보행자보다 먼저 지워진다.
                    try:
                        ctrl_bp = bp_lib.find("controller.ai.walker")
                        ctrl = world.spawn_actor(
                            ctrl_bp, carla.Transform(), walker)
                        actors.append(ctrl)
                        ctrl.start()
                        dest = world.get_random_location_from_navigation()
                        if dest is not None:
                            ctrl.go_to_location(dest)
                        ctrl.set_max_speed(rng.uniform(0.8, 1.8))
                    except Exception as exc:  # noqa: BLE001
                        print(f"pedestrian AI failed: {exc}", flush=True)
                spawned += 1
                drain_ticks(1)
            print(f"pedestrians spawned: {spawned}/{args.pedestrians} "
                  f"ai={args.pedestrian_ai}", flush=True)

        if args.traffic > 0 or args.pedestrians > 0:
            drain_ticks(10)

        os.makedirs(args.out, exist_ok=True)
        tick_times = []
        # 단계별 프로파일: tick_call(world.tick 호출) / wait_images(센서 큐 수신)
        # / save(동기 저장 또는 비동기 enqueue+복사) / meta / loop(프레임 전체)
        phases = {k: [] for k in ("tick_call", "wait_images", "save",
                                  "meta", "loop")}
        saver = None
        if args.save_mode in ("async", "async-zlib", "raw"):
            saver = AsyncSaver(args.save_mode, args.save_workers,
                               max_jobs=args.save_queue_frames * len(queues),
                               png_level=args.png_level)
        drain_s = 0.0
        saved_count = 0
        last_saved = None  # (x, y, yaw)
        wall_start = time.perf_counter()
        try:
            for i in range(args.frames):
                loop_t0 = time.perf_counter()
                t0 = time.perf_counter()
                frame = world.tick()
                phases["tick_call"].append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                # timeout 없이 기다리면 센서 하나가 멈췄을 때 영원히 매달린다.
                images = {name: q.get(timeout=args.sensor_timeout)
                          for name, q in queues.items()}
                phases["wait_images"].append(time.perf_counter() - t0)
                tick_times.append(phases["tick_call"][-1]
                                  + phases["wait_images"][-1])
                # 모든 카메라가 같은 프레임인지 확인 — 어긋나면 데이터가 오염된다.
                assert all(img.frame == frame for img in images.values()), (
                    f"frame mismatch at tick {frame}: "
                    f"{ {n: img.frame for n, img in images.items()} }"
                )

                # 저장 선택 필터: stride 후보 중 이동/yaw가 충분한 것만 저장.
                # 틱/센서 수신은 전 프레임 수행해 시뮬레이션 진행은 동일하다.
                loc_now = ego.get_location()
                yaw_now = ego.get_transform().rotation.yaw
                candidate = (i >= args.save_skip_first and
                             (i - args.save_skip_first) % args.save_stride == 0)
                if candidate and args.save_min_dist > 0 and last_saved is not None:
                    dist = ((loc_now.x - last_saved[0]) ** 2
                            + (loc_now.y - last_saved[1]) ** 2) ** 0.5
                    dyaw = abs((yaw_now - last_saved[2] + 180.0) % 360.0 - 180.0)
                    candidate = dist >= args.save_min_dist or dyaw >= args.save_min_yaw_deg
                if not candidate:
                    phases["loop"].append(time.perf_counter() - loop_t0)
                    continue
                last_saved = (loc_now.x, loc_now.y, yaw_now)
                saved_count += 1
                frame_dir = os.path.join(args.out, f"frame_{i:06d}")
                os.makedirs(frame_dir, exist_ok=True)
                t0 = time.perf_counter()
                if args.save_mode == "sync":
                    for name, img in images.items():
                        img.save_to_disk(os.path.join(frame_dir, f"{name}.png"))
                elif saver is not None:
                    ext = "bgra" if args.save_mode == "raw" else "png"
                    for name, img in images.items():
                        saver.submit(os.path.join(frame_dir, f"{name}.{ext}"),
                                     img)
                # none: 저장 생략 (병목 분리 측정)
                phases["save"].append(time.perf_counter() - t0)

                t0 = time.perf_counter()
                velocity = ego.get_velocity()
                meta = {
                    "frame": frame,
                    "index": i,
                    "camera_mode": args.camera_mode,
                    "rig": args.rig,
                    "fisheye_fov": args.fisheye_fov,
                    "camera_height_delta": args.camera_height_delta,
                    "camera_pitch_delta": args.camera_pitch_delta,
                    "save_mode": args.save_mode,
                    "semantic": bool(args.semantic),
                    "depth": bool(args.depth),
                    "rgb_size": [args.rgb_width, args.rgb_height],
                    "depth_size": [args.depth_width, args.depth_height],
                    "face_size": args.face_size,
                    "depth_face_size": args.depth_face_size,
                    "traffic": args.traffic,
                    "pedestrians": args.pedestrians,
                    "pedestrian_ai": bool(args.pedestrian_ai),
                    "fisheye_attrs": fisheye_attrs,
                    "ego_desired_speed": args.ego_desired_speed,
                    "ego_speed_pct": args.ego_speed_pct,
                    "ego_ignore_lights": args.ego_ignore_lights,
                    "map": map_name_actual,
                    "weather": args.weather,
                    "spawn_index": spawn_index_actual,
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
                phases["meta"].append(time.perf_counter() - t0)
                print(f"saved frame {i} (sim frame {frame})", flush=True)
                phases["loop"].append(time.perf_counter() - loop_t0)
        finally:
            if saver is not None:
                try:
                    drain_s = saver.close()
                except Exception:
                    if sys.exc_info()[0] is None:
                        raise
        wall_s = time.perf_counter() - wall_start

        def phase_summary(values_s):
            if not values_s:
                return None
            ms = sorted(v * 1000 for v in values_s)
            return {
                "median_ms": ms[len(ms) // 2],
                "mean_ms": sum(ms) / len(ms),
                "p90_ms": ms[min(len(ms) - 1, int(len(ms) * 0.9))],
                "max_ms": ms[-1],
                "values_ms": [v * 1000 for v in values_s],
            }

        profile = {
            "map": map_name_actual,
            "weather": args.weather,
            "spawn_index": spawn_index_actual,
            "traffic": args.traffic,
            "pedestrians": args.pedestrians,
            "pedestrian_ai": bool(args.pedestrian_ai),
            "fisheye_attrs": fisheye_attrs,
            "traffic_seed": args.traffic_seed,
            "save_mode": args.save_mode,
            "save_workers": args.save_workers if saver else None,
            "png_level": args.png_level if args.save_mode == "async-zlib" else None,
            "frames": len(tick_times),
            "saved_frames": saved_count,
            "save_stride": args.save_stride,
            "save_skip_first": args.save_skip_first,
            "save_min_dist": args.save_min_dist,
            "sensors_per_frame": len(queues),
            "stationary": bool(args.stationary),
            "wall_s": wall_s,
            "drain_s": drain_s,
            "effective_fps_wall": (len(tick_times) / wall_s) if wall_s else None,
            "effective_fps_incl_drain": (
                len(tick_times) / (wall_s + drain_s)) if wall_s else None,
            "phases": {k: phase_summary(v) for k, v in phases.items()},
            "worker_encode": phase_summary(
                [ms / 1000 for ms in saver.encode_ms]) if saver else None,
            "max_queue_depth": saver.max_depth if saver else None,
        }
        with open(os.path.join(args.out, "profile.json"), "w") as f:
            json.dump(profile, f, indent=2)
        print(f"profile save_mode={args.save_mode} frames={len(tick_times)} "
              f"wall_s={wall_s:.1f} drain_s={drain_s:.1f} "
              f"fps_wall={profile['effective_fps_wall']:.3f} "
              f"fps_incl_drain={profile['effective_fps_incl_drain']:.3f}",
              flush=True)
        for name in ("tick_call", "wait_images", "save", "meta", "loop"):
            summ = profile["phases"][name]
            if summ:
                print(f"phase {name} median_ms={summ['median_ms']:.1f} "
                      f"mean_ms={summ['mean_ms']:.1f} "
                      f"p90_ms={summ['p90_ms']:.1f}", flush=True)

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
                "save_mode": args.save_mode,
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
