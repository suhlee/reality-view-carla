#!/usr/bin/env python3
"""기존 carla_to_ncore.py에서 핀홀 소스 변환기를 생성한다.

선언 내재값(FTheta 504x280)과 자세는 원본과 동일하게 유지하고,
소스 샘플링만 equidistant 어안에서 핀홀 1920x1080 fov150으로 바꾼다.
"""
import os

base = os.path.expanduser("~/carla-work/nurec-stage2-3cam/scripts")
s = open(os.path.join(base, "carla_to_ncore.py")).read()

def rep(a, b):
    global s
    assert a in s, a[:80]
    s = s.replace(a, b)

rep("SRC_W, SRC_H, SRC_FOV = 1280, 720, 190.0\n"
    "SRC_F = (SRC_H / 2.0) / math.radians(SRC_FOV / 2.0)",
    "SRC_W, SRC_H, SRC_FOV = 1920, 1080, 150.0\n"
    "# pinhole fx=fy (square pixels, CARLA fov is horizontal)\n"
    "SRC_F = (SRC_W / 2.0) / math.tan(math.radians(SRC_FOV / 2.0))")
rep('''    rho = np.hypot(dx, dy)
    theta = rho / f_t
    scale = np.where(rho > 1e-9, SRC_F * theta / np.where(rho > 1e-9, rho, 1.0), 0.0)
    return SRC_PP[0] + scale * dx - 0.5, SRC_PP[1] + scale * dy - 0.5''',
    '''    rho = np.hypot(dx, dy)
    theta = rho / f_t
    # target FTheta ray -> pinhole tangent-plane coordinates
    tan_theta = np.tan(theta)
    safe_rho = np.where(rho > 1e-9, rho, 1.0)
    tx = np.where(rho > 1e-9, tan_theta * dx / safe_rho, 0.0)
    ty = np.where(rho > 1e-9, tan_theta * dy / safe_rho, 0.0)
    map_x = SRC_PP[0] + SRC_F * tx - 0.5
    map_y = SRC_PP[1] + SRC_F * ty - 0.5
    assert map_x.min() >= 0 and map_x.max() <= SRC_W - 1, (map_x.min(), map_x.max())
    assert map_y.min() >= 0 and map_y.max() <= SRC_H - 1, (map_y.min(), map_y.max())
    return map_x, map_y''')
rep('"""Equidistant source -> linear FTheta target, bilinear, exact geometry."""',
    '"""Pinhole source -> linear FTheta target, bilinear, exact geometry."""')
rep('source="carla depth_fisheye rectified nearest"',
    'source="carla pinhole depth z->ray remapped nearest"')
# CARLA pinhole depth encodes optical-axis z, fisheye depth encodes ray
# distance (verified 2026-12-27: aux depth median ratio pin/fish ~= 0.83
# = mean cos(theta)). Aux convention is ray distance, so scale by sec(theta).
rep('''    out = depth_m[yi, xi].astype(np.float32)''',
    '''    out = depth_m[yi, xi].astype(np.float64)
    ys, xs = np.mgrid[0:TGT_H, 0:TGT_W].astype(np.float64)
    rho = np.hypot((xs + 0.5) - pp_t[0], (ys + 0.5) - pp_t[1])
    out = (out / np.cos(rho / f_t)).astype(np.float32)''')
rep('"source": "carla collect_nurec.py"',
    '"source": "carla collect_pinhole3.py pinhole 1920x1080 fov150"')
out = "/mnt/data/suhlee/nurec-pinhole3-20261226/scripts/carla_to_ncore_pinhole.py"
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w").write(s)
print("CONVERTER_PINHOLE_OK", out, len(s))
