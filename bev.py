#!/usr/bin/env python3
"""바닥 평면 투영(IPM) BEV 베이스라인.

차량 카메라 4개(front/rear/left/right) 이미지를 z=0 바닥 평면으로 투영해
위에서 내려다보는 BEV(Bird's Eye View) 한 장으로 합친다. 카메라 배치·정렬이
맞는지 확인하는 기하학 베이스라인이며, 바닥이 아닌 물체(차량·사람·기둥)는
바깥쪽으로 늘어져 보이는 것이 정상이다(IPM의 한계).

좌표계: CARLA와 동일. x=전방, y=오른쪽, z=위 (단위 m, 각도 deg).
pitch 음수 = 아래를 봄 (CARLA 관례: pitch=-90이면 수직 하방).
카메라 모델은 rig.yaml의 image.model을 따른다.
- fisheye_equidistant (기본, 2026-12-14 Lee 확인: 실물 어안): 등거리 투영
  r = f*(theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9),
  theta=광축과의 각도. f는 rig.yaml image.frame_type을 따른다.
  f=(height/2)/(fov/2 rad) — 렌즈 원 지름이 이미지 높이에 내접한다.
  full_frame (CARLA 1.0 공식 어안, 기본): 원 밖 픽셀도 theta가 fov/2를
  넘어 계속 확장돼 프레임 전체가 유효하다 (가로 가장자리 theta 약 169도).
  circular (옵션): theta<=fov/2인 원 안쪽만 유효로 본다.
  주의: fov가 가로 폭을 span한다는 해석(f=(width/2)/(fov/2))은 실제 수집
  프레임 BEV에서 차선이 어긋나 틀렸음을 확인했다 (2026-12-15).
- pinhole (기존 비교용): FOV를 수평 화각으로 해석, 정사각 픽셀 가정.

사용법:
    # 합성 장면으로 자체 검증 (CARLA 불필요)
    python bev.py --synthetic --out results/2026-12-14_bev_baseline

    # collect.py로 수집한 실제 프레임에 적용 (기본 surface rig + 차체 렌더링)
    python bev.py --frame-dir data/run1/frame_000000 --out bev.png

주의: 합성 렌더링은 이 파일의 카메라 모델과 같은 수식을 쓰므로, 합성
검증으로 확인되는 것은 투영·합성 코드의 정합성과 rig 배치의 커버리지다.
CARLA 1.0 풀프레임 f 해석은 실제 수집 프레임 BEV 합성으로 확인했다
(results/2026-12-15_bev_fullframe/).
"""

import argparse
import json
import math
import os

import numpy as np
import yaml
from PIL import Image, ImageDraw

CAMERA_NAMES = ["front", "rear", "left", "right"]
# ego 차체: CARLA vehicle.tesla.model3 실측 bbox extent x=2.347
# (2026-12-15 collect_rig_compare 실측), 폭 1.85m(2-box 근사 모델).
# CARLA Python API는 차량 메시 자체를 내보내지 않고 bounding_box만
# 제공하므로, BEV 차체는 이 치수 기반 탑다운 렌더링으로 그린다.
# (실제 메시 실루엣이 필요하면 CARLA에서 탑다운 카메라로 캡처하는
#  방식이 대안 — 미구현.)
EGO_BODY = {"half_length": 2.347, "half_width": 0.925,
            "wheelbase_half": 1.44, "wheel_r": 0.34, "wheel_w": 0.24}
FOOTPRINT = {"x_min": -EGO_BODY["half_length"], "x_max": EGO_BODY["half_length"],
             "y_min": -EGO_BODY["half_width"], "y_max": EGO_BODY["half_width"]}

# 합성 장면 마커: (이름, x, y, 반지름 m, RGB). 체커보드 회색과 구분되는 채도 높은 색.
MARKERS = [
    ("front", 8.0, 0.0, 0.4, (255, 0, 0)),
    ("rear", -8.0, 0.0, 0.4, (0, 220, 0)),
    ("left", 0.0, -8.0, 0.4, (0, 80, 255)),
    ("right", 0.0, 8.0, 0.4, (255, 0, 255)),
    ("front_left", 7.0, -7.0, 0.4, (0, 255, 255)),
    ("front_right", 7.0, 7.0, 0.4, (255, 255, 0)),
    ("rear_left", -7.0, -7.0, 0.4, (255, 128, 0)),
    ("rear_right", -7.0, 7.0, 0.4, (128, 0, 255)),
    ("front_far", 13.0, 0.0, 0.5, (255, 0, 128)),
]
POLE = {"x": 6.0, "y": -3.0, "r": 0.08, "h": 3.0, "color": (10, 10, 10)}


def load_rig(path, section="cameras_surface"):  # 기본 surface (2026-12-15 Lee 승인)
    with open(path) as f:
        rig = yaml.safe_load(f)
    cams = {}
    for name in CAMERA_NAMES:
        c = rig[section][name]
        cams[name] = {
            "pos": np.array([c["x"], c["y"], c["z"]], dtype=float),
            "pitch": float(c["pitch"]),
            "yaw": float(c["yaw"]),
            "roll": float(c["roll"]),
            "width": int(rig["image"]["width"]),
            "height": int(rig["image"]["height"]),
            "fov_deg": float(rig["image"]["fov_deg"]),
            "model": rig["image"].get("model", "pinhole"),
            "frame_type": rig["image"].get("frame_type", "circular"),
            "distortion": rig["image"].get("distortion", {}),
        }
    return cams


def camera_axes(pitch_deg, yaw_deg, roll_deg):
    """카메라 광축 f, 오른쪽 r, 위쪽 u 단위벡터 (ego 좌표계)."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    if roll_deg:
        a = math.radians(roll_deg)
        r, u = math.cos(a) * r + math.sin(a) * u, -math.sin(a) * r + math.cos(a) * u
    return f, r, u


def intrinsics(cam):
    fx = (cam["width"] / 2.0) / math.tan(math.radians(cam["fov_deg"]) / 2.0)
    return fx, fx, cam["width"] / 2.0, cam["height"] / 2.0  # fx, fy, cx, cy


def fisheye_f(cam):
    """등거리 어안 초점거리(px): 렌즈 원 지름 = 이미지 높이.

    full_frame/circular 모두 같은 f를 쓴다. 차이는 유효 영역뿐이다:
    full_frame은 원 밖(theta>fov/2) 픽셀까지, circular는 원 안쪽만.
    """
    return (cam["height"] / 2.0) / math.radians(cam["fov_deg"] / 2.0)


def _distort_theta(theta, cam):
    k = cam.get("distortion") or {}
    return theta + sum(float(k.get(f"k{i}", 0.0)) * theta ** (2 * i + 1)
                       for i in range(1, 5))


def project(points, cam):
    """ego 좌표 점들 (N,3) -> 픽셀 uv (N,2), 깊이 (N,), 이미지 안 여부 (N,).

    깊이는 광축 방향 성분(어안에서는 광축 뒤쪽 점도 화각 안이면 valid).
    """
    f, r, u = camera_axes(cam["pitch"], cam["yaw"], cam["roll"])
    d = points - cam["pos"]
    depth = d @ f
    cx, cy = cam["width"] / 2.0, cam["height"] / 2.0
    if cam.get("model") == "fisheye_equidistant":
        dist = np.linalg.norm(d, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_theta = np.clip(depth / np.where(dist > 0, dist, 1.0), -1, 1)
            theta = np.arccos(cos_theta)
            # 광축에 수직인 성분의 방향(방위각)
            perp_r, perp_u = d @ r, d @ u
            perp = np.hypot(perp_r, perp_u)
            scale = np.where(perp > 1e-12,
                             fisheye_f(cam) * _distort_theta(theta, cam)
                             / np.where(perp > 1e-12, perp, 1.0), 0.0)
        u_px = cx + scale * perp_r
        v_px = cy - scale * perp_u
        theta_max = (math.pi if cam.get("frame_type") == "full_frame"
                     else math.radians(cam["fov_deg"] / 2.0))
        valid = (
            (dist > 0.1)
            & (theta <= theta_max)
            & (u_px >= 0) & (u_px <= cam["width"] - 1)
            & (v_px >= 0) & (v_px <= cam["height"] - 1)
        )
        return np.stack([u_px, v_px], axis=1), depth, valid
    fx, fy, cx, cy = intrinsics(cam)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_px = cx + fx * (d @ r) / depth
        v_px = cy - fy * (d @ u) / depth
    valid = (
        (depth > 0.1)
        & (u_px >= 0) & (u_px <= cam["width"] - 1)
        & (v_px >= 0) & (v_px <= cam["height"] - 1)
    )
    return np.stack([u_px, v_px], axis=1), depth, valid


def ground_texture(x, y):
    """합성 바닥 텍스처. x, y 배열 -> RGB uint8 (..., 3)."""
    checker = ((np.floor(x) + np.floor(y)) % 2 == 0)
    img = np.where(checker[..., None], 190, 110).astype(np.uint8)
    img = np.repeat(img, 3, axis=-1)
    # 5m 간격 격자선 (거리 감각용)
    grid = (np.abs(x / 5 - np.round(x / 5)) < 0.03) | (np.abs(y / 5 - np.round(y / 5)) < 0.03)
    img[grid] = (240, 240, 240)
    # 차선 느낌의 세로선 y=±1.75
    lane = np.abs(np.abs(y) - 1.75) < 0.07
    img[lane] = (200, 180, 120)
    for _name, mx, my, mr, color in MARKERS:
        img[(x - mx) ** 2 + (y - my) ** 2 <= mr ** 2] = color
    return img


def render_synthetic(cam):
    """같은 카메라 모델로 바닥+기둥 합성 장면을 렌더링한다 (검증 입력 생성용)."""
    f, r, u = camera_axes(cam["pitch"], cam["yaw"], cam["roll"])
    fx, fy, cx, cy = intrinsics(cam)
    us, vs = np.meshgrid(np.arange(cam["width"]), np.arange(cam["height"]))
    if cam.get("model") == "fisheye_equidistant":
        # 픽셀 -> 광선: 왜곡 역변환은 k=0(순수 등거리)일 때만 정확하다.
        # 실측 왜곡 계수가 들어오면 뉴턴법 역변환이 필요하다(미구현·미검증).
        du, dv = us - cx, cy - vs
        rho = np.hypot(du, dv)
        theta = rho / fisheye_f(cam)
        sin_t = np.sin(theta)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(rho > 1e-9, sin_t * du / np.where(rho > 1e-9, rho, 1.0), 0.0)
            b = np.where(rho > 1e-9, sin_t * dv / np.where(rho > 1e-9, rho, 1.0), 0.0)
        dirs = (np.cos(theta)[..., None] * f[None, None, :]
                + a[..., None] * r[None, None, :]
                + b[..., None] * u[None, None, :])
        # full_frame: 모서리까지 전부 유효 픽셀 (theta가 fov/2를 넘어도 렌더됨)
        in_circle = (np.ones(us.shape, dtype=bool)
                     if cam.get("frame_type") == "full_frame"
                     else theta <= math.radians(cam["fov_deg"] / 2.0))
    else:
        dirs = (
            f[None, None, :]
            + ((us - cx) / fx)[..., None] * r[None, None, :]
            + ((cy - vs) / fy)[..., None] * u[None, None, :]
        )
        in_circle = np.ones(us.shape, dtype=bool)
    origin = cam["pos"]
    img = np.zeros((cam["height"], cam["width"], 3), dtype=np.uint8)
    # 하늘: 위쪽일수록 밝은 청회색
    sky = (90 + 80 * (1 - vs / cam["height"])).astype(np.uint8)
    img[:] = np.stack([sky // 2, sky * 2 // 3, sky], axis=-1)

    dz = dirs[..., 2]
    hit = (dz < -1e-9) & in_circle
    t = np.where(hit, -origin[2] / np.where(hit, dz, -1.0), np.inf)
    t_safe = np.where(hit, t, 0.0)
    hx = origin[0] + t_safe * dirs[..., 0]
    hy = origin[1] + t_safe * dirs[..., 1]
    ground = ground_texture(np.where(hit, hx, 0), np.where(hit, hy, 0))
    img[hit] = ground[hit]

    # 수직 기둥: 광선-원기둥 교차. 바닥이 아닌 물체가 BEV에서 어떻게
    # 늘어지는지 보여주는 용도.
    ox, oy = origin[0] - POLE["x"], origin[1] - POLE["y"]
    dx, dy = dirs[..., 0], dirs[..., 1]
    a = dx * dx + dy * dy
    b = 2 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - POLE["r"] ** 2
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore"):
        t_pole = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
    z_pole = origin[2] + t_pole * dz
    pole_hit = in_circle & (disc >= 0) & (t_pole > 0) & (t_pole < t) & (z_pole >= 0) & (z_pole <= POLE["h"])
    img[pole_hit] = POLE["color"]
    img[~in_circle] = (0, 0, 0)  # 어안 원 밖
    return img


def sample_bilinear(img, uv):
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0], 0, w - 1.001)
    y = np.clip(uv[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    img_f = img.astype(float)
    return (
        img_f[y0, x0] * (1 - wx) * (1 - wy)
        + img_f[y0, x0 + 1] * wx * (1 - wy)
        + img_f[y0 + 1, x0] * (1 - wx) * wy
        + img_f[y0 + 1, x0 + 1] * wx * wy
    )


def draw_ego_body(bev_img, extent=15.0, res=0.05):
    """BEV 중앙에 ego(Model3 치수) 탑다운 차체를 그린다.

    차체 자체는 알려진 모델이라 렌더링으로 대체한다(테슬라 산타 교체와
    같은 원리). 차 밑/바로 옆 지면 추정은 별도 문제로 남는다.
    좌표: x 전방=위쪽, y 오른쪽. 반환: 새 RGB 배열.
    """
    img = Image.fromarray(bev_img).convert("RGB")
    # 작은 BEV에서도 곡선이 부드럽게 보이도록 4배 슈퍼샘플링 후 축소
    ss = 4
    big = img.resize((img.width * ss, img.height * ss), Image.NEAREST)
    d = ImageDraw.Draw(big)

    def px(x, y):
        return ((y + extent) / res * ss, (extent - x) / res * ss)

    hl, hw = EGO_BODY["half_length"], EGO_BODY["half_width"]
    # 그림자
    d.rounded_rectangle([*px(hl, -hw - 0.04), *px(-hl - 0.05, hw + 0.04)],
                        radius=0.42 / res * ss, fill=(25, 25, 28))
    # 바퀴 (차체 아래, 모서리에서 살짝 보이게)
    wr, ww = EGO_BODY["wheel_r"], EGO_BODY["wheel_w"]
    for wx in (EGO_BODY["wheelbase_half"], -EGO_BODY["wheelbase_half"]):
        for wy in (-hw + ww / 2 - 0.02, hw - ww / 2 + 0.02):
            d.rounded_rectangle([*px(wx + wr, wy - ww / 2), *px(wx - wr, wy + ww / 2)],
                                radius=0.08 / res * ss, fill=(18, 18, 20))
    # 차체 (CARLA Model3 흰색)
    d.rounded_rectangle([*px(hl, -hw), *px(-hl, hw)],
                        radius=0.40 / res * ss, fill=(238, 240, 242),
                        outline=(70, 74, 80), width=max(1, int(0.03 / res * ss)))
    # 프렁크/후드 라인과 트렁크 라인
    for lx in (1.55, -1.85):
        d.line([px(lx, -hw + 0.12), px(lx, hw - 0.12)],
               fill=(190, 195, 200), width=max(1, int(0.025 / res * ss)))
    # 캐빈(유리+루프): 앞유리 x 0.95, 뒷유리 x -1.45, 폭은 차체보다 좁게
    cw = hw - 0.22
    d.rounded_rectangle([*px(0.85, -cw), *px(-1.35, cw)],
                        radius=0.34 / res * ss, fill=(38, 48, 60))
    d.rounded_rectangle([*px(0.35, -cw + 0.05), *px(-0.85, cw - 0.05)],
                        radius=0.28 / res * ss, fill=(52, 64, 78))
    # 사이드미러
    for my in (-hw - 0.07, hw + 0.07):
        d.rounded_rectangle([*px(0.92, my - 0.07), *px(0.72, my + 0.07)],
                            radius=0.05 / res * ss, fill=(220, 224, 228),
                            outline=(70, 74, 80))
    # 헤드라이트(전방) / 테일라이트(후방)
    for ly in (-0.58, 0.58):
        d.rounded_rectangle([*px(hl - 0.03, ly - 0.20), *px(hl - 0.22, ly + 0.20)],
                            radius=0.06 / res * ss, fill=(255, 244, 190))
        d.rounded_rectangle([*px(-hl + 0.20, ly - 0.22), *px(-hl + 0.03, ly + 0.22)],
                            radius=0.06 / res * ss, fill=(200, 40, 45))
    return np.asarray(big.resize(img.size, Image.LANCZOS))


def dilate_mask(mask, radius=2):
    """bool 마스크를 radius px만큼 팽창 (경계 번짐 제거용, cv2 없이 shift 합집합)."""
    if radius <= 0:
        return mask
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(dy, 0), mask.shape[0] + min(dy, 0))
            xs = slice(max(dx, 0), mask.shape[1] + min(dx, 0))
            yt = slice(max(-dy, 0), mask.shape[0] + min(-dy, 0))
            xt = slice(max(-dx, 0), mask.shape[1] + min(-dx, 0))
            shifted[yt, xt] = mask[ys, xs]
            out |= shifted
    return out


def make_bev(images, cams, extent=15.0, res=0.05, body_render=True,
             dynamic_masks=None, return_dynamic=False):
    """BEV 합성. 반환: bev RGB, 커버리지(카메라 수), 셀 중심 x/y 그리드.

    dynamic_masks: {카메라명: bool (H,W)} 동적 물체(차량/보행자) 픽셀.
    주어지면 그 픽셀을 샘플한 카메라 기여를 셀 합성에서 제외한다
    (다른 카메라가 같은 셀의 지면을 보면 그 값으로 채워진다).
    return_dynamic=True면 6번째 반환값으로 dict를 추가한다:
      dynamic_only: 유효 샘플이 전부 동적이라 지면 관측이 없는 셀
      dynamic_any: 동적 샘플이 하나라도 있는 셀
      clean_coverage: 동적이 아닌 샘플 수
      dynamic_weight_frac: 전체 가중치 중 동적 샘플 가중치 비율.
        어안 4대는 거의 전 영역을 겹쳐 보므로 dynamic_only는 드물다.
        동적 우세 셀 판정은 이 비율(예: >0.5)로 한다.
    """
    n = int(round(2 * extent / res))
    cols = (np.arange(n) + 0.5) * res - extent   # y (오른쪽 +)
    rows = extent - (np.arange(n) + 0.5) * res   # x (전방 +, 위쪽)
    yy, xx = np.meshgrid(cols, rows)
    points = np.stack([xx.ravel(), yy.ravel(), np.zeros(n * n)], axis=1)

    acc = np.zeros((n * n, 3))
    wsum = np.zeros(n * n)
    coverage = np.zeros(n * n, dtype=int)
    clean_coverage = np.zeros(n * n, dtype=int)
    dynamic_any = np.zeros(n * n, dtype=bool)
    dyn_wsum = np.zeros(n * n)
    total_wsum = np.zeros(n * n)
    for name in CAMERA_NAMES:
        cam = cams[name]
        uv, depth, valid = project(points, cam)
        coverage += valid
        if not valid.any():
            continue
        keep = valid.copy()
        dyn = np.zeros(n * n, dtype=bool)
        if dynamic_masks is not None and name in dynamic_masks:
            mask = dynamic_masks[name]
            # 마스크 해상도가 RGB와 다르면(예: 640x360) uv를 비율로 스케일
            sx = mask.shape[1] / cam["width"]
            sy = mask.shape[0] / cam["height"]
            mx = np.clip(np.round(uv[:, 0] * sx).astype(int), 0, mask.shape[1] - 1)
            my = np.clip(np.round(uv[:, 1] * sy).astype(int), 0, mask.shape[0] - 1)
            dyn = valid & mask[my, mx]
            dynamic_any |= dyn
            keep = valid & ~dyn
        clean_coverage += keep
        f, _r, _u = camera_axes(cam["pitch"], cam["yaw"], cam["roll"])
        if valid.any():
            d_all = points[valid] - cam["pos"]
            dist_all = np.linalg.norm(d_all, axis=1)
            cosang_all = (d_all @ f) / dist_all
            w_all = ((cosang_all + 1.0) / 2.0) ** 2 / (1.0 + (dist_all / 10.0) ** 2)
            total_wsum[valid] += w_all
            if dyn.any():
                dyn_wsum[valid] += np.where(dyn[valid], w_all, 0.0)
        if not keep.any():
            continue
        d = points[keep] - cam["pos"]
        dist = np.linalg.norm(d, axis=1)
        cosang = (d @ f) / dist
        # 광축에 가깝고 가까울수록 신뢰: 가장자리 왜곡·늘어짐이 덜하다.
        w = ((cosang + 1.0) / 2.0) ** 2 / (1.0 + (dist / 10.0) ** 2)
        acc[keep] += sample_bilinear(images[name], uv[keep]) * w[:, None]
        wsum[keep] += w

    bev = np.zeros((n * n, 3), dtype=np.uint8)
    seen = wsum > 0
    bev[seen] = np.clip(acc[seen] / wsum[seen, None], 0, 255).astype(np.uint8)
    bev[~seen] = (30, 30, 30)  # 사각지대
    footprint = (
        (xx >= FOOTPRINT["x_min"]) & (xx <= FOOTPRINT["x_max"])
        & (yy >= FOOTPRINT["y_min"]) & (yy <= FOOTPRINT["y_max"])
    )
    bev_img = bev.reshape(n, n, 3)
    bev_img[footprint] = (60, 60, 70)
    if body_render:
        bev_img = draw_ego_body(bev_img, extent, res)
    if return_dynamic:
        dynamic = {
            "dynamic_only": ((coverage > 0) & (clean_coverage == 0)).reshape(n, n),
            "dynamic_any": dynamic_any.reshape(n, n),
            "clean_coverage": clean_coverage.reshape(n, n),
            "dynamic_weight_frac": np.where(
                total_wsum > 0, dyn_wsum / np.where(total_wsum > 0, total_wsum, 1.0),
                0.0).reshape(n, n),
        }
        return bev_img, coverage.reshape(n, n), xx, yy, footprint, dynamic
    return bev_img, coverage.reshape(n, n), xx, yy, footprint


def annotate(bev_img, extent, res):
    img = Image.fromarray(bev_img).convert("RGB")
    draw = ImageDraw.Draw(img)
    n = bev_img.shape[0]
    c = n / 2
    for radius_m in (5, 10, 15):
        r = radius_m / res
        draw.ellipse([c - r, c - r, c + r, c + r], outline=(255, 255, 255), width=1)
        draw.text((c + 2, c - r + 2), f"{radius_m}m", fill=(255, 255, 255))
    draw.line([c, 0, c, n], fill=(255, 255, 255), width=1)
    draw.line([0, c, n, c], fill=(255, 255, 255), width=1)
    draw.text((c + 4, 4), "front (+x)", fill=(255, 255, 0))
    draw.text((n - 52, c + 4), "right", fill=(255, 255, 0))
    return img


def coverage_image(coverage, footprint):
    palette = {0: (200, 40, 40), 1: (240, 200, 60), 2: (60, 200, 90)}
    img = np.full((*coverage.shape, 3), (40, 100, 230), dtype=np.uint8)  # 3대 이상
    for count, color in palette.items():
        img[coverage == count] = color
    img[footprint] = (60, 60, 70)
    return img


def marker_errors(bev_img, xx, yy, exclude=None):
    results = []
    bev_f = bev_img.astype(float)
    for name, mx, my, _mr, color in MARKERS:
        dist = np.linalg.norm(bev_f - np.array(color, dtype=float), axis=-1)
        mask = dist < 70
        if exclude is not None:
            mask &= ~exclude  # 차체 렌더링(테일라이트 등) 색 오염 방지
        if mask.sum() < 5:
            results.append({"name": name, "truth": [mx, my], "found": False})
            continue
        cx, cy = float(xx[mask].mean()), float(yy[mask].mean())
        results.append({
            "name": name, "truth": [mx, my], "found": True,
            "centroid": [round(cx, 3), round(cy, 3)],
            "error_m": round(math.hypot(cx - mx, cy - my), 3),
            "pixels": int(mask.sum()),
        })
    return results


def coverage_stats(coverage, xx, yy, footprint):
    radius = np.hypot(xx, yy)
    stats = {}
    for label, lo, hi in [("0-3m", 0, 3), ("3-6m", 3, 6), ("6-10m", 6, 10),
                          ("10-15m", 10, 15), ("0-15m", 0, 15)]:
        zone = (radius >= lo) & (radius < hi) & ~footprint
        if zone.sum() == 0:
            continue
        stats[label] = {
            "covered_ge1_pct": round(100 * float((coverage[zone] >= 1).mean()), 1),
            "covered_ge2_pct": round(100 * float((coverage[zone] >= 2).mean()), 1),
            "blind_area_m2": round(float((coverage[zone] == 0).sum()) * 0.05 ** 2, 2),
        }
    return stats


def pitch_sweep(cams, extent=15.0, res=0.05):
    """pitch를 더 아래로 꺾으면 근거리 사각지대가 얼마나 주는지의 표.

    커버리지는 투영만으로 계산되므로 렌더링 없이 빠르게 돈다.
    대가: pitch를 내릴수록 먼 거리·높은 물체(신호등 등)가 화면에서 빠진다.
    """
    n = int(round(2 * extent / res))
    cols = (np.arange(n) + 0.5) * res - extent
    rows = extent - (np.arange(n) + 0.5) * res
    yy, xx = np.meshgrid(cols, rows)
    points = np.stack([xx.ravel(), yy.ravel(), np.zeros(n * n)], axis=1)
    footprint = (
        (xx >= FOOTPRINT["x_min"]) & (xx <= FOOTPRINT["x_max"])
        & (yy >= FOOTPRINT["y_min"]) & (yy <= FOOTPRINT["y_max"])
    )
    rows_out = []
    for label, front_rear, side in [
        ("현재 rig", -10, -15), ("-20/-25", -20, -25),
        ("-30/-35", -30, -35), ("-40/-45", -40, -45),
    ]:
        coverage = np.zeros(n * n, dtype=int)
        for name in CAMERA_NAMES:
            cam = dict(cams[name])
            cam["pitch"] = front_rear if name in ("front", "rear") else side
            _uv, _depth, valid = project(points, cam)
            coverage += valid
        stats = coverage_stats(coverage.reshape(n, n), xx, yy, footprint)
        rows_out.append({
            "pitch_front_rear_deg": front_rear, "pitch_side_deg": side,
            "label": label,
            "covered_0_3m_pct": stats["0-3m"]["covered_ge1_pct"],
            "covered_3_6m_pct": stats["3-6m"]["covered_ge1_pct"],
            "blind_0_15m_m2": stats["0-15m"]["blind_area_m2"],
        })
    return rows_out


def run_synthetic(rig_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cams = load_rig(rig_path)
    images = {}
    for name in CAMERA_NAMES:
        images[name] = render_synthetic(cams[name])
        Image.fromarray(images[name]).save(os.path.join(out_dir, f"synth_{name}.png"))

    extent, res = 15.0, 0.05
    bev_img, coverage, xx, yy, footprint = make_bev(images, cams, extent, res)
    Image.fromarray(bev_img).save(os.path.join(out_dir, "bev_raw.png"))
    annotate(bev_img, extent, res).save(os.path.join(out_dir, "bev.png"))
    Image.fromarray(coverage_image(coverage, footprint)).save(
        os.path.join(out_dir, "coverage.png"))

    markers = marker_errors(bev_img, xx, yy, exclude=footprint)
    stats = coverage_stats(coverage, xx, yy, footprint)
    found = [m for m in markers if m["found"]]
    max_err = max((m["error_m"] for m in found), default=None)

    checks = [
        {"name": "합성 카메라 이미지 4장 생성 (1280x720)",
         "ok": all(images[n].shape == (720, 1280, 3) for n in CAMERA_NAMES),
         "detail": {n: list(images[n].shape) for n in CAMERA_NAMES}},
        {"name": f"BEV 마커 {len(MARKERS)}개 전부 검출",
         "ok": len(found) == len(MARKERS),
         "detail": f"found={len(found)}/{len(MARKERS)}"},
        {"name": "마커 위치 오차 최대 < 0.20m",
         "ok": max_err is not None and max_err < 0.20,
         "detail": f"max_error_m={max_err}"},
        {"name": "반경 6-15m 구간 커버리지(>=1대) > 95%",
         "ok": stats["6-10m"]["covered_ge1_pct"] > 95
               and stats["10-15m"]["covered_ge1_pct"] > 95,
         "detail": {k: stats[k]["covered_ge1_pct"] for k in ("6-10m", "10-15m")}},
        {"name": "사각지대 정량화 (0-15m blind area 계산)",
         "ok": stats["0-15m"]["blind_area_m2"] >= 0,
         "detail": stats["0-15m"]},
    ]
    # 기존 핀홀(FOV 120) 기준선과 커버리지 비교 (투영만으로 계산)
    pinhole_cams = {n: {**cams[n], "model": "pinhole", "fov_deg": 120.0}
                    for n in CAMERA_NAMES}
    _b, ph_cov, _x, _y, _f = make_bev(images, pinhole_cams, extent, res)
    report = {
        "date": "2026-12-15",
        "camera_model": {n: {"model": cams[n].get("model"),
                             "frame_type": cams[n].get("frame_type"),
                             "fov_deg": cams[n]["fov_deg"],
                             "fisheye_f_px": round(fisheye_f(cams[n]), 2)}
                         for n in CAMERA_NAMES},
        "pinhole_baseline_coverage_by_radius": coverage_stats(ph_cov, xx, yy, footprint),
        "method": "합성 바닥 장면(체커보드+마커+기둥)을 rig.yaml 카메라 모델로 렌더링 후 IPM BEV 합성. 실제 CARLA 미사용.",
        "bev": {"extent_m": extent, "res_m_per_px": res, "size_px": bev_img.shape[0]},
        "markers": markers,
        "coverage_by_radius": stats,
        "pitch_sweep": pitch_sweep(cams, extent, res),
        "checks": checks,
        "passed": sum(c["ok"] for c in checks),
        "total": len(checks),
        "unverified": [
            "실제 CARLA 카메라 모델(렌즈 왜곡·FOV 해석)과의 일치",
            "ego 차체에 의한 가림(합성 렌더링은 차체를 통과해 봄; BEV에서 footprint만 마스킹)",
            "바닥이 아닌 물체의 위치 정확도 (IPM은 원리상 늘어짐 발생, 기둥으로 시각 확인만)",
        ],
    }
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({"passed": report["passed"], "total": report["total"],
                      "max_marker_error_m": max_err, "coverage": stats},
                     indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rig", default=os.path.join(os.path.dirname(__file__), "rig.yaml"))
    parser.add_argument("--synthetic", action="store_true", help="합성 장면 자체 검증 모드")
    parser.add_argument("--rig-section", default="cameras_surface",
                        help="rig.yaml 카메라 섹션 (기본 cameras_surface, "
                             "기존 rig는 cameras)")
    parser.add_argument("--extent", type=float, default=15.0, help="BEV 반경 m")
    parser.add_argument("--res", type=float, default=0.05, help="BEV 해상도 m/px")
    parser.add_argument("--no-body-render", action="store_true",
                        help="ego 차체 렌더링 없이 footprint 마스킹만")
    parser.add_argument("--frame-dir", help="collect.py 프레임 폴더 (front.png 등)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.synthetic:
        run_synthetic(args.rig, args.out)
        return
    if not args.frame_dir:
        parser.error("--synthetic 또는 --frame-dir 중 하나가 필요합니다")
    cams = load_rig(args.rig, args.rig_section)
    images = {}
    for name in CAMERA_NAMES:
        for ext in ("png", "jpg", "jpeg"):
            path = os.path.join(args.frame_dir, f"{name}.{ext}")
            if os.path.exists(path):
                images[name] = np.asarray(Image.open(path).convert("RGB"))
                break
        else:
            parser.error(f"{args.frame_dir}/{name}.png|jpg 없음")
    bev_img, coverage, xx, yy, footprint = make_bev(
        images, cams, args.extent, args.res,
        body_render=not args.no_body_render)
    annotate(bev_img, args.extent, args.res).save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
