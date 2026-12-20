#!/usr/bin/env python3
"""ego 차체 렌더 품질 개선 (2026-12-19, Lee 결정).

기존 draw_ego는 흰 박스(하부 차체)+어두운 박스(캐빈) 2개라
GT의 둥근 흰 세단과 실루엣·음영이 크게 달랐다. CARLA Python
API는 차량 메시를 내보내지 않으므로(2026-12-15 확인), 실측
치수(길이 4.694m, 폭 1.85m, 휠베이스 반경 1.44m, 바퀴 반경
0.34m) 안에서 절차적(parametric) 메시를 만들어 그린다.

구성:
- 차체: 길이 방향 스테이션마다 폭·상단 높이가 변하는 로프트
  (loft) 메시. 단면은 둥근 어깨+수직 측면+안쪽으로 말린 하부.
- 캐빈: 앞유리-루프-뒷유리가 한 곡선으로 이어지는 유리
  글라스하우스 로프트. 차체보다 좁고 뒤로 갈수록 낮아진다.
- 바퀴: 타이어 실린더+허브 디스크, 휠아치 어두운 디스크.
- 디테일: 후면 라이트바, 번호판, 하부 범퍼, 사이드미러.
- 셰이딩: 정점 법선 스무스 셰이딩(Gouraud) + 확산/스펙큘러.
  유리는 어두운 기본색에 스펙큘러 하이라이트를 강하게 준다.
- 접지 그림자: 차체 풋프린트 타원을 지면(z=0)에 투영해
  배경이 지면보다 뒤에 있는 픽셀만 어둡게 한다.
- 합성: ego 레이어만 2배 슈퍼샘플링해 배경 z-버퍼와
  비교하며 알파 합성한다(실루엣 계단 현상 완화).

실측이 아닌 값(캐빈 위치, 벨트라인 높이, 바퀴 폭 등)은
Model3 관례 비율로 둔 근사이며, 보고서에 명시한다.
"""

import math
import os

import numpy as np

from geo_reproject import GT_POS, project_gt

# 실측 치수 (2026-12-15 bbox extent + bev.EGO_BODY)
HALF_LENGTH = 2.347
HALF_WIDTH = 0.925
WHEELBASE_HALF = 1.44
WHEEL_R = 0.34
WHEEL_W = 0.24
HEIGHT = 1.44  # Model3 전고 관례값 (기존 캐빈 상단 1.50보다 낮음)

PAINT = np.array([233.0, 236.0, 240.0])
GLASS = np.array([54.0, 64.0, 74.0])
TIRE = np.array([18.0, 18.0, 20.0])
HUB = np.array([150.0, 155.0, 160.0])
ARCH = np.array([30.0, 30.0, 33.0])
LIGHT_RED = np.array([165.0, 22.0, 28.0])
PLATE = np.array([205.0, 208.0, 210.0])
BUMPER = np.array([52.0, 54.0, 58.0])

# 단면 반쪽 프로파일 (y_frac, z_frac): 상단 중앙 -> 하단 중앙
SECTION = [(0.0, 1.0), (0.42, 0.998), (0.72, 0.972), (0.90, 0.905),
           (0.985, 0.76), (1.0, 0.52), (0.985, 0.30), (0.93, 0.12),
           (0.78, 0.03), (0.45, 0.0), (0.0, 0.0)]


def _ring(x, half_w, z_bot, z_top):
    """스테이션 하나의 닫힌 단면 링 정점들 (y 양쪽 대칭)."""
    pts = []
    for yf, zf in SECTION:
        pts.append((x, yf * half_w, z_bot + zf * (z_top - z_bot)))
    for yf, zf in reversed(SECTION[1:-1]):
        pts.append((x, -yf * half_w, z_bot + zf * (z_top - z_bot)))
    return pts


def _loft(stations):
    """stations: [(x, half_w, z_bot, z_top)] -> (verts, faces).

    양 끝은 중심점으로 팬(fan) 캡을 닫는다.
    """
    rings = [_ring(*s) for s in stations]
    verts = [p for ring in rings for p in ring]
    n = len(rings[0])
    faces = []
    for i in range(len(rings) - 1):
        a0, b0 = i * n, (i + 1) * n
        for j in range(n):
            j1 = (j + 1) % n
            faces.append((a0 + j, b0 + j, b0 + j1))
            faces.append((a0 + j, b0 + j1, a0 + j1))
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        c = tuple(np.mean(np.array(ring), axis=0))
        ci = len(verts)
        verts.append(c)
        base = 0 if flip else (len(rings) - 1) * n
        for j in range(n):
            j1 = (j + 1) % n
            if flip:
                faces.append((ci, base + j1, base + j))
            else:
                faces.append((ci, base + j, base + j1))
    return np.array(verts, dtype=float), faces


def _cylinder_y(center, radius, width, seg=20):
    """y축 실린더 (바퀴). 반환 (verts, faces, cap_faces)."""
    cx, cy, cz = center
    verts = []
    for sy in (-width / 2, width / 2):
        for i in range(seg):
            a = 2 * math.pi * i / seg
            verts.append((cx + radius * math.cos(a), cy + sy,
                          cz + radius * math.sin(a)))
    faces = []
    for i in range(seg):
        i1 = (i + 1) % seg
        faces.append((i, seg + i, seg + i1))
        faces.append((i, seg + i1, i1))
    caps = []
    for side, flip in ((0, True), (1, False)):
        ci = len(verts)
        verts.append((cx, cy + (-width / 2 if side == 0 else width / 2), cz))
        base = side * seg
        for i in range(seg):
            i1 = (i + 1) % seg
            caps.append((ci, base + i1, base + i) if flip
                        else (ci, base + i, base + i1))
    return np.array(verts, dtype=float), faces, caps


def _box(center, size):
    cx, cy, cz = center
    hx, hy, hz = (s / 2 for s in size)
    v = [(cx + sx * hx, cy + sy * hy, cz + sz * hz)
         for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = []
    for a, b, c, d in quads:
        faces += [(a, b, c), (a, c, d)]
    return np.array(v, dtype=float), faces


def ego_mesh():
    """절차적 ego 메시 부품 목록.

    반환: [(verts (N,3), faces, base_color, specular_strength,
            specular_power)] — 부품마다 재질이 다르다.
    """
    parts = []
    # 차체 로프트: (x, half_w, z_bot, z_top) 뒤 -> 앞
    body = [
        (-HALF_LENGTH, 0.80, 0.30, 0.92),
        (-2.28, 0.885, 0.20, 0.98),
        (-2.05, 0.915, 0.15, 1.01),
        (-1.60, HALF_WIDTH, 0.13, 1.02),
        (-0.80, HALF_WIDTH, 0.13, 1.00),
        (0.0, 0.92, 0.13, 0.985),
        (0.80, 0.92, 0.13, 0.96),
        (1.40, 0.915, 0.13, 0.90),
        (1.85, 0.895, 0.14, 0.82),
        (2.15, 0.845, 0.17, 0.74),
        (2.33, 0.75, 0.24, 0.66),
        (HALF_LENGTH, 0.68, 0.32, 0.62),
    ]
    v, f = _loft(body)
    parts.append((v, f, PAINT, 0.35, 28.0))
    # 캐빈 글라스하우스: 벨트라인(z_bot) 위로 솟은 유리 곡면
    cabin = [
        (-1.52, 0.50, 0.99, 1.05),
        (-1.28, 0.60, 0.97, 1.22),
        (-0.92, 0.66, 0.96, 1.36),
        (-0.48, 0.685, 0.96, HEIGHT),
        (0.0, 0.69, 0.96, HEIGHT - 0.005),
        (0.45, 0.675, 0.96, 1.36),
        (0.85, 0.635, 0.95, 1.20),
        (1.18, 0.57, 0.94, 1.02),
        (1.32, 0.50, 0.93, 0.95),
    ]
    v, f = _loft(cabin)
    parts.append((v, f, GLASS, 0.9, 60.0))
    # 루프레일: 유리 양옆 차체색 띠 (GT의 흰 A/C 필러+레일 근사)
    for wy in (-0.695, 0.695):
        v, f = _box((-0.25, wy, 1.35), (1.45, 0.07, 0.06))
        parts.append((v, f, PAINT, 0.35, 28.0))
    # 바퀴 + 휠아치
    for wx in (WHEELBASE_HALF, -WHEELBASE_HALF):
        for wy in (-(HALF_WIDTH - WHEEL_W / 2 - 0.01),
                   HALF_WIDTH - WHEEL_W / 2 - 0.01):
            v, f, caps = _cylinder_y((wx, wy, WHEEL_R + 0.035), WHEEL_R + 0.035,
                                     0.02, seg=24)
            # 아치 디스크는 차체 표면 바로 안쪽에 둔다
            v[:, 1] = np.sign(wy) * (HALF_WIDTH - 0.015) + (v[:, 1] - wy) * 0.1
            parts.append((v, f + caps, ARCH, 0.0, 1.0))
            v, f, caps = _cylinder_y((wx, wy, WHEEL_R), WHEEL_R, WHEEL_W)
            parts.append((v, f, TIRE, 0.08, 12.0))
            parts.append((v, caps, HUB, 0.25, 24.0))
    # 후면 라이트바 (뒤쪽 곡면을 따라 5조각)
    for i, wy in enumerate(np.linspace(-0.66, 0.66, 5)):
        x = -HALF_LENGTH - 0.005 + 0.06 * (abs(wy) / 0.66) ** 2
        v, f = _box((x, wy, 0.84), (0.03, 0.27, 0.055))
        parts.append((v, f, LIGHT_RED, 0.5, 40.0))
    # 번호판 + 하부 범퍼
    v, f = _box((-HALF_LENGTH - 0.008, 0.0, 0.56), (0.025, 0.44, 0.13))
    parts.append((v, f, PLATE, 0.1, 16.0))
    v, f = _box((-2.32, 0.0, 0.27), (0.10, 1.38, 0.24))
    parts.append((v, f, BUMPER, 0.12, 16.0))
    # 사이드미러
    for wy in (-1.0, 1.0):
        v, f = _box((0.92, wy * (HALF_WIDTH + 0.055), 1.04),
                    (0.16, 0.09, 0.10))
        parts.append((v, f, PAINT, 0.35, 28.0))
    return parts


def _vertex_normals(verts, faces):
    normals = np.zeros_like(verts)
    tri = verts[np.array(faces)]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(normals, np.array(faces)[:, k], fn)
    n = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(n, 1e-12)


SUN = np.array([-0.65, -0.30, 1.0])
SUN = SUN / np.linalg.norm(SUN)


def _shade(verts, normals, base, spec_strength, spec_power,
           brightness=1.0):
    """정점 색: ambient + diffuse + Blinn 스펙큘러."""
    view = GT_POS[None, :] - verts
    view = view / np.linalg.norm(view, axis=1, keepdims=True)
    diff = np.clip(normals @ SUN, 0.0, 1.0)
    half = SUN[None, :] + view
    half = half / np.linalg.norm(half, axis=1, keepdims=True)
    spec = np.clip(np.sum(normals * half, axis=1), 0.0, 1.0) ** spec_power
    # 하늘 반사 근사: 위를 향한 면은 밝게
    sky = 0.10 * np.clip(normals[:, 2], 0.0, 1.0)
    light = 0.46 + 0.62 * diff + sky
    col = base[None, :] * light[:, None] \
        + 255.0 * spec_strength * spec[:, None]
    # brightness: 야간처럼 장면 조명이 약할 때 ego 전체 밝기를
    # 낮추는 배율 (1.0=주간 기본, 색 비율은 유지).
    return np.clip(col * brightness, 0, 255)


def _rasterize(parts, width, height, brightness=1.0):
    """ego 레이어를 (width,height)로 래스터화.

    반환: color float (H,W,3), depth (H,W) inf=없음.
    삼각형마다 무게중심 보간(Gouraud)으로 정점 색/깊이를 채운다.
    """
    color = np.zeros((height, width, 3), dtype=np.float64)
    depth_buf = np.full((height, width), np.inf, dtype=np.float64)
    for verts, faces, base, ss, sp in parts:
        normals = _vertex_normals(verts, faces)
        vcol = _shade(verts, normals, base, ss, sp, brightness)
        uv, depth, valid = project_gt(verts, width, height)
        for face in faces:
            idx = list(face)
            if not valid[idx].all():
                continue
            tri_uv = uv[idx]
            u0 = max(0, int(math.floor(tri_uv[:, 0].min())))
            u1 = min(width - 1, int(math.ceil(tri_uv[:, 0].max())))
            v0 = max(0, int(math.floor(tri_uv[:, 1].min())))
            v1 = min(height - 1, int(math.ceil(tri_uv[:, 1].max())))
            if u1 < u0 or v1 < v0:
                continue
            us, vs = np.meshgrid(np.arange(u0, u1 + 1),
                                 np.arange(v0, v1 + 1))
            (ax, ay), (bx, by), (cx, cy) = tri_uv
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-9:
                continue
            w0 = ((by - cy) * (us - cx) + (cx - bx) * (vs - cy)) / den
            w1 = ((cy - ay) * (us - cx) + (ax - cx) * (vs - cy)) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not inside.any():
                continue
            # 원근 보정 보간 (1/depth 가중)
            inv = 1.0 / depth[idx]
            iw = w0 * inv[0] + w1 * inv[1] + w2 * inv[2]
            dep = 1.0 / np.maximum(iw, 1e-12)
            sub_z = depth_buf[v0:v1 + 1, u0:u1 + 1]
            closer = inside & (dep < sub_z)
            if not closer.any():
                continue
            pw = np.stack([w0 * inv[0], w1 * inv[1], w2 * inv[2]],
                          axis=-1) / np.maximum(iw, 1e-12)[..., None]
            tri_col = pw @ vcol[idx]
            sub_c = color[v0:v1 + 1, u0:u1 + 1]
            sub_c[closer] = tri_col[closer]
            sub_z[closer] = dep[closer]
    return color, depth_buf


def _contact_shadow(img, zbuf, alpha=0.38):
    """풋프린트 타원 그림자를 지면 투영으로 배경에 얹는다."""
    height, width = img.shape[:2]
    # 그림자 중심은 태양 반대쪽(오른쪽 뒤)으로 살짝 이동
    cx, cy = 0.15, 0.35
    rx, ry = HALF_LENGTH + 0.35, HALF_WIDTH + 0.30
    # 타원 경계 다각형 -> 내부 픽셀 판정은 투영 후 점-다각형 대신
    # 지면 격자 샘플을 투영해 마스크를 만든다
    gx, gy = np.meshgrid(np.linspace(cx - rx, cx + rx, 160),
                         np.linspace(cy - ry, cy + ry, 80))
    inside = ((gx - cx) / rx) ** 2 + ((gy - cy) / ry) ** 2 <= 1.0
    pts = np.stack([gx[inside], gy[inside],
                    np.full(inside.sum(), 0.02)], axis=1)
    fall = 1.0 - (((gx[inside] - cx) / rx) ** 2
                  + ((gy[inside] - cy) / ry) ** 2)
    uv, depth, valid = project_gt(pts, width, height)
    uv, depth, fall = uv[valid], depth[valid], fall[valid]
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, depth, fall = u[ok], v[ok], depth[ok], fall[ok]
    # 배경이 그림자 지면보다 앞에 있으면(가까운 물체) 칠하지 않는다
    ok = zbuf[v, u] >= depth - 0.6
    u, v, fall = u[ok], v[ok], fall[ok]
    strength = np.zeros((height, width), dtype=np.float64)
    np.maximum.at(strength, (v, u), fall)
    # 경계 부드럽게: 3x3 평균 2회
    for _ in range(2):
        p = np.pad(strength, 1, mode="edge")
        strength = sum(p[dy:dy + height, dx:dx + width]
                       for dy in range(3) for dx in range(3)) / 9.0
    factor = 1.0 - alpha * np.clip(strength * 1.6, 0.0, 1.0)
    out = img.astype(np.float64) * factor[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_ego_v2(img, zbuf, supersample=2, shadow=True, brightness=1.0):
    """절차적 ego 메시를 배경 이미지+z버퍼에 합성한다.

    기존 draw_ego와 같은 인터페이스: (img, zbuf) -> (img, zbuf).
    배경 점이 ego보다 앞에 있으면 그 픽셀은 배경이 이긴다.
    """
    height, width = img.shape[:2]
    out = _contact_shadow(img, zbuf) if shadow else img.copy()
    ss = supersample
    color, depth = _rasterize(ego_mesh(), width * ss, height * ss,
                              brightness=brightness)
    # 배경 깊이를 슈퍼샘플 격자로 복제해 서브픽셀 단위 가림 판정
    bg_depth = np.repeat(np.repeat(zbuf, ss, axis=0), ss, axis=1)
    visible = depth < bg_depth
    color = np.where(visible[..., None], color, 0.0)
    cov = visible.reshape(height, ss, width, ss).mean(axis=(1, 3))
    col_sum = color.reshape(height, ss, width, ss, 3).sum(axis=(1, 3))
    ego_col = np.where(cov[..., None] > 0,
                       col_sum / np.maximum(cov * ss * ss, 1e-9)[..., None],
                       0.0)
    blended = out.astype(np.float64) * (1.0 - cov[..., None]) \
        + ego_col * cov[..., None]
    out = np.clip(blended, 0, 255).astype(np.uint8)
    # z버퍼 갱신: 커버리지가 절반 이상인 픽셀은 ego 깊이로
    ego_depth = np.where(visible, depth, np.inf) \
        .reshape(height, ss, width, ss).min(axis=(1, 3))
    upd = cov >= 0.5
    zbuf = zbuf.copy()
    zbuf[upd] = np.minimum(zbuf[upd], ego_depth[upd].astype(zbuf.dtype))
    return out, zbuf


def ego_mask(width=768, height=432):
    """GT 시점에서 ego 실루엣 마스크 (지표 크롭용)."""
    _color, depth = _rasterize(ego_mesh(), width, height)
    return np.isfinite(depth)


# --- 기본 ego 렌더러 (2026-12-19 Lee 결정) ---
# 로컬 기본은 추출 Model3 v2(geo_ego_extracted, ego 크롭 SSIM
# 0.6207)다. 단 Tesla 형상이라 로컬 개인 연구용으로만 쓰고,
# 에셋은 GitHub에 올리지 않는다. 에셋/CUDA가 없으면 절차적
# 메시(그림자 없음, 크롭 SSIM 0.5116)로 폴백한다. 박스는
# 명시 선택으로만 남긴다.
# 선택: 인자 renderer 또는 환경변수 EGO_RENDERER
#   auto(기본) / extracted / procedural / box
EGO_RENDERER_DEFAULT = "auto"

# 야간 ego 밝기 기본 배율 (2026-12-20 Lee 결정: ego 야간 밝기
# 조정). 주간 텍스처·조명 그대로인 ego는 야간 화면에서 혼자
# 밝았다(ego 영역 평균 밝기 129.8 vs GT 76.7). 같은 야간
# 6프레임(야간 톤 매핑 감마0.45+0.60배 적용)에서 배율을 쓸어
# 0.5가 전체 SSIM(0.3683->0.3750)과 ego 영역 MAE(61.7->20.5)
# 양쪽 최적이었다. 야간 전용이며 주간은 1.0 그대로다.
# 근거: results/2026-12-20_geo_ego_night/
DEFAULT_NIGHT_EGO_BRIGHTNESS = 0.5
_ego_default_last_used = None


def ego_renderer_status(renderer=None):
    """기본 ego 렌더러가 실제로 무엇을 쓸지 보고한다."""
    choice = (renderer or os.environ.get("EGO_RENDERER")
              or EGO_RENDERER_DEFAULT).lower()
    status = {"choice": choice, "last_used": _ego_default_last_used}
    if choice in ("auto", "extracted"):
        try:
            from geo_ego_extracted import (DEFAULT_ASSET_DIR,
                                           assets_available)
            status["extracted_assets"] = assets_available()
            status["extracted_asset_dir"] = DEFAULT_ASSET_DIR
        except Exception as exc:  # 모듈/의존성 문제도 폴백 사유로 기록
            status["extracted_assets"] = False
            status["extracted_error"] = repr(exc)
    if choice == "auto":
        status["will_use"] = ("extracted" if status.get("extracted_assets")
                              else "procedural")
    else:
        status["will_use"] = choice
    return status


def draw_ego_default(img, zbuf, renderer=None, brightness=1.0):
    """기본 ego 렌더러로 그린다. (img, zbuf) -> (img, zbuf).

    auto: 추출 Model3 v2를 시도하고, 에셋/CUDA가 없으면 절차적
    메시(그림자 없음)로 폴백한다. extracted/procedural/box를
    명시하면 그 렌더러만 쓰며 실패 시 예외를 던진다(조용한
    교체 방지). 마지막으로 실제 사용한 렌더러는
    ego_renderer_status()["last_used"]로 확인할 수 있다.
    """
    global _ego_default_last_used
    if brightness <= 0:
        raise ValueError(f"ego brightness는 양수여야 한다: {brightness}")
    choice = (renderer or os.environ.get("EGO_RENDERER")
              or EGO_RENDERER_DEFAULT).lower()
    if choice == "procedural":
        _ego_default_last_used = "procedural"
        return draw_ego_v2(img, zbuf, shadow=False,
                           brightness=brightness)
    if choice == "box":
        from geo_reproject import draw_ego
        _ego_default_last_used = "box"
        return draw_ego(img, zbuf, brightness=brightness)
    if choice == "extracted":
        from geo_ego_extracted import draw_ego_extracted
        out = draw_ego_extracted(img, zbuf, brightness=brightness)
        _ego_default_last_used = "extracted"
        return out
    if choice != "auto":
        raise ValueError(f"알 수 없는 ego 렌더러: {choice!r} "
                         "(auto/extracted/procedural/box)")
    try:
        from geo_ego_extracted import draw_ego_extracted
        out = draw_ego_extracted(img, zbuf, brightness=brightness)
        _ego_default_last_used = "extracted"
        return out
    except Exception:
        _ego_default_last_used = "procedural"
        return draw_ego_v2(img, zbuf, shadow=False,
                           brightness=brightness)
