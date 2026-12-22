#!/usr/bin/env python3
"""3DGS(3D 가우시안 스플래팅) 렌더 초안 (2026-12-21, 조합 실험 준비).

목적: 기존 점구름 파이프라인의 마지막 렌더 단계만 3DGS로 바꿔
같은 점구름으로 기존 소프트 스플랫(geo_nosem.splat_gpu_offset)과
공정하게 비교할 수 있게 한다. 깊이 추정·시간 누적·동적 제외는
전부 기존 것을 그대로 쓰고, 이 파일은 (점 위치, 색) -> 가우시안
-> GT 관전 시점 이미지 변환만 담당한다.

기존 스플랫과 3DGS의 차이 (왜 바꿔 볼 가치가 있는가):
- 기존: 점을 화면 픽셀에 2D 가우시안 가중으로 번지게 찍고,
  중심 픽셀 최근접 깊이 + 허용오차(depth_tol) 안의 점만 가중
  평균한다. 가림(occlusion)은 허용오차 규칙으로 근사한다.
- 3DGS: 점마다 3D 타원체(중심·크기·회전·불투명도·색)를 두고
  앞쪽부터 알파 합성(alpha compositing, 앞 물체가 뒤를 가리는
  누적)한다. 가림이 규칙이 아니라 합성 순서로 자연히 처리되고,
  표면에 납작하게 붙인 타원체(법선 정렬)를 쓰면 벽·지면이
  화면 방향 번짐이 아니라 표면 방향으로 퍼진다.

단계 구분 (이 파일은 1단계 + 2단계 입력口까지):
1. 학습 없는(feed-forward) 등방성 가우시안: 점 위치=중심,
   크기=거리 기반 추정, 불투명도=상수. 이 파일의 기본 경로.
2. 법선 정렬 납작 가우시안: normals를 넘기면 표면에 붙인다.
   법선 자체는 아직 만들지 않는다(깊이 지도 기울기에서 뽑는
   것이 다음 작업, 메모 참조).
3. 장면별 최적화(같은 장면을 여러 시점 이미지로 가우시안을
   학습)는 오프라인 상한 측정용이라 이 파일 범위 밖이다.

입력 규약 (geo_nosem.PointCacheGpu.collect_gpu 반환과 동일):
- points: (N,3) float, ego 좌표계 미터. x 전방, y 오른쪽,
  z 위. torch CUDA 텐서 또는 numpy 둘 다 받는다.
- colors: (N,3) uint8 0~255 (float면 0~1 또는 0~255 자동 판정).
출력 규약 (geo_nosem.render의 soft_r2 항목과 동일 + info):
- (채워진 이미지 uint8 (432,768,3), 커버리지 float,
   z버퍼 float32 (432,768), info dict)
  ego 합성과 구멍 채움(harmonic_fast)은 기존 함수를 재사용한다.

라이선스: 렌더러는 gsplat(Apache-2.0, 상업 가능 본선)만 쓴다.
INRIA 원본 3DGS와 diff-gaussian-rasterization은 비상업 조건이라
쓰지 않고, gsplat의 inria 래퍼(rasterization_inria_wrapper)도
그 패키지를 끌어오므로 금지한다. 자세한 내용은
geo_3dgs_memo.md 참조.

로컬 검증: torch/gsplat 없이도 numpy 부분(카메라 변환·크기
추정·복셀 축소·참조 렌더러)은 동작한다. 참조 렌더러
(render_reference)는 느린 순수 numpy 알파 합성으로, gsplat
결과와 대조하는 검증용이지 실사용 경로가 아니다.

사용법:
    # 합성 장면 자가 점검 (로컬 가능)
    python geo_3dgs_render.py selftest --out /tmp/gs_selftest.png
    # 서버에서 덤프한 점구름 렌더 (gsplat 필요)
    python geo_3dgs_render.py render --points-npz pts.npz \
        --out out.png --scale-mode iso_dist --opacity 0.85
"""
import argparse
import json
import math
import os
import time

import numpy as np

# GT 관전 카메라 (geo_reproject.py의 GT_POS/GT_PITCH/GT_YAW/GT_FOV,
# geo_nosem.py의 W/H와 같은 값. geo_reproject는 SDXL 모듈을 끌어와
# 무겁기 때문에 상수만 복제했다. 원본이 바뀌면 여기도 같이 바꿀 것.)
W, H = 768, 432
GT_POS = np.array([-8.0, 0.0, 5.0], dtype=np.float64)
GT_PITCH, GT_YAW, GT_FOV = -25.0, 0.0, 90.0

SCALE_MODES = ("iso_const", "iso_dist", "iso_screen")
BACKENDS = ("gsplat", "reference")

# 스윕 프리셋. 이름은 평이하게: 크기 방식 + 불투명도.
# screen30은 기존 기본 scale30_tol15와 화면 번짐이 같아지도록
# 맞춘 대조군이다 (아래 estimate_scales 설명 참조).
VARIANTS = {
    "gs_screen30_op085": dict(scale_mode="iso_screen", opacity=0.85),
    "gs_const007_op085": dict(scale_mode="iso_const",
                               const_scale=0.07, opacity=0.85),
    "gs_dist_op085": dict(scale_mode="iso_dist", opacity=0.85),
    "gs_dist_op060": dict(scale_mode="iso_dist", opacity=0.60),
    "gs_dist_vox005_op085": dict(scale_mode="iso_dist", opacity=0.85,
                                 voxel=0.05),
    "gs_flat_dist_op085": dict(scale_mode="iso_dist", opacity=0.85,
                               flat_ratio=0.25),  # normals 필요
}


def _to_numpy(arr):
    """torch 텐서(CUDA 포함)나 numpy를 numpy로 내린다."""
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


# ---------- GT 카메라 변환 ----------

def gt_camera(width=W, height=H, pos=GT_POS, pitch_deg=GT_PITCH,
              yaw_deg=GT_YAW, fov_deg=GT_FOV):
    """기존 투영과 같은 GT 카메라를 gsplat 규약으로 바꾼다.

    기존 geo_nosem.splat_gpu_offset의 투영:
        f = 전방 축, r = 오른쪽 축(y+), u = 위쪽 축(f x r)
        depth = (p-pos).f
        u_px = W/2 + fx*(p-pos).r/depth
        v_px = H/2 - fx*(p-pos).u/depth,  fx = (W/2)/tan(FOV/2)
    gsplat/OpenCV 카메라는 x 오른쪽, y 아래, z 전방이므로
    회전 행렬의 행이 (r, -u, f)가 된다. 주점(cx,cy)은 기존과
    같은 (W/2, H/2)를 써서 픽셀 위치가 기존 렌더와 어긋나지
    않게 한다((W-1)/2가 아님에 주의).
    반환: (viewmat 4x4 float32 월드->카메라, K 3x3 float32)
    """
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    f = np.array([math.cos(p) * math.cos(y),
                  math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    rot = np.stack([r, -u, f])              # 행 = 카메라 축
    viewmat = np.eye(4, dtype=np.float64)
    viewmat[:3, :3] = rot
    viewmat[:3, 3] = -rot @ np.asarray(pos, dtype=np.float64)
    fx = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    k = np.array([[fx, 0.0, width / 2.0],
                  [0.0, fx, height / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return viewmat.astype(np.float32), k.astype(np.float32)


def project_gt_reference(points, width=W, height=H):
    """기존 splat_gpu_offset 투영식의 numpy 복제 (검증용).

    반환 (u_px, v_px, depth) float64. gt_camera의 viewmat/K로
    투영한 값과 일치해야 한다(단위 테스트에서 확인).
    """
    pts = _to_numpy(points).astype(np.float64)
    p, y = math.radians(GT_PITCH), math.radians(GT_YAW)
    f = np.array([math.cos(p) * math.cos(y),
                  math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    d = pts - GT_POS
    depth = d @ f
    fx = (width / 2.0) / math.tan(math.radians(GT_FOV) / 2.0)
    u_px = width / 2.0 + fx * (d @ r) / depth
    v_px = height / 2.0 - fx * (d @ u) / depth
    return u_px, v_px, depth


# ---------- 가우시안 파라미터 만들기 ----------

def estimate_scales(points, mode="iso_dist", const_scale=0.07,
                    dist_coef=0.006, scale_min=0.03, scale_max=0.30,
                    radius_scale=3.0, radius_cap=4, sigma_div=1.5):
    """점마다 등방성 크기(표준편차, 미터) 추정. 반환 (N,) float32.

    - iso_const: 전부 const_scale. 기본 0.07m는 기존 기본
      scale30_tol15의 화면 번짐과 대략 같은 값이다(아래 참조).
    - iso_dist: ego 원점 거리 비례. 어안 깊이 지도가 640px/190도
      라 각도 간격이 약 0.3도(0.0052rad)이고, 점 간격은 거리
      d에서 약 0.0052*d m다. 구멍 없이 덮으려면 표준편차가
      점 간격과 비슷해야 해서 계수 0.006을 기본으로 둔다.
      단, 점의 원래 관측 거리가 아니라 ego 원점 거리를 쓰는
      근사다(누적된 과거 점은 실제 관측 거리와 다를 수 있다).
    - iso_screen: 기존 스플랫 반경식
      radius_px = clamp(round(14/depth*radius_scale), 1, cap),
      sigma_px = radius_px/sigma_div 를 월드 크기로 되돌린 값
      sigma_m = sigma_px*depth/fx. radius_scale=3.0이면
      상한에 걸리지 않는 구간에서 sigma_m = 14*3/1.5/384
      = 0.073m로 거의 상수가 된다. 즉 기존 튜닝이 이미
      "약 7cm 등방성 번짐"과 비슷했다는 뜻이고, 3DGS 등방성
      만으로는 큰 이득을 기대하기 어렵다는 가설의 근거다.
      이득은 알파 합성 가림 처리와 법선 정렬에서 나와야 한다.
    """
    pts = _to_numpy(points).astype(np.float64)
    if mode == "iso_const":
        s = np.full(len(pts), float(const_scale))
    elif mode == "iso_dist":
        dist = np.linalg.norm(pts, axis=1)
        s = np.clip(dist_coef * dist, scale_min, scale_max)
    elif mode == "iso_screen":
        _, _, depth = project_gt_reference(pts)
        depth = np.maximum(depth, 0.5)
        fx = (W / 2.0) / math.tan(math.radians(GT_FOV) / 2.0)
        radius = np.clip(np.round(14.0 / depth * radius_scale),
                         1, radius_cap)
        s = (radius / sigma_div) * depth / fx
        s = np.clip(s, 0.01, scale_max)
    else:
        raise ValueError(f"unknown scale mode: {mode}")
    return s.astype(np.float32)


def voxel_downsample(points, colors, voxel):
    """같은 복셀(한 변 voxel m) 안 점들을 위치·색 평균으로 합친다.

    기존 사전 집계(preagg: 같은 중심 픽셀·반경 점 합치기)의
    3D판이다. 시간 누적으로 겹친 중복점을 줄여 가우시안 수를
    묶는 용도. 반환 (점, 색 float64, 복셀당 점 수).
    """
    pts = _to_numpy(points).astype(np.float64)
    cols = _to_numpy(colors).astype(np.float64)
    if voxel is None or voxel <= 0 or len(pts) == 0:
        return pts, cols, np.ones(len(pts), dtype=np.int64)
    keys = np.floor(pts / voxel).astype(np.int64)
    # 좌표 범위가 대략 +-128m 안이라 오프셋+진법 인코딩이 안전하다.
    enc = ((keys[:, 0] + 4096) * 8192 + (keys[:, 1] + 4096)) * 8192 \
        + (keys[:, 2] + 4096)
    _, inv, counts = np.unique(enc, return_inverse=True,
                                return_counts=True)
    out_pts = np.zeros((len(counts), 3))
    out_cols = np.zeros((len(counts), 3))
    np.add.at(out_pts, inv, pts)
    np.add.at(out_cols, inv, cols)
    out_pts /= counts[:, None]
    out_cols /= counts[:, None]
    return out_pts, out_cols, counts


def quat_from_normals(normals):
    """법선 방향으로 z축을 돌리는 쿼터니언 (w,x,y,z) (N,4).

    납작 가우시안의 얇은 축(scales의 z)을 표면 법선에 맞추는
    용도. 법선이 (0,0,-1) 근처면 반대 방향 회전이 불안정해
    x축 180도 회전으로 처리한다.
    """
    n = _to_numpy(normals).astype(np.float64)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(norm, 1e-9)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(np.broadcast_to(z, n.shape), n)
    cosang = n @ z
    quats = np.zeros((len(n), 4))
    quats[:, 0] = 1.0 + cosang
    quats[:, 1:] = axis
    flip = cosang < -0.999999
    quats[flip] = np.array([0.0, 1.0, 0.0, 0.0])
    qn = np.linalg.norm(quats, axis=1, keepdims=True)
    return (quats / np.maximum(qn, 1e-9)).astype(np.float32)


def build_gaussians(points, colors, normals=None,
                    scale_mode="iso_dist", const_scale=0.07,
                    dist_coef=0.006, scale_min=0.03, scale_max=0.30,
                    radius_scale=3.0, opacity=0.85,
                    flat_ratio=None, voxel=None, max_gaussians=None,
                    opacity_by_count=False):
    """(점, 색) -> 가우시안 파라미터 dict (전부 numpy).

    - flat_ratio: normals가 있을 때 얇은 축 비율(예 0.25면
      법선 방향 두께가 표면 방향 크기의 1/4). normals 없으면
      무시하고 등방성+항등 회전.
    - voxel: 복셀 축소 한 변(m). max_gaussians를 넘으면 복셀을
      키워 가며 다시 줄인다(시작 0.03m, 1.5배씩).
    - opacity_by_count: 복셀에 합쳐진 점이 많을수록 불투명하게
      1-(1-opacity)^count (상한 0.99). 누적 중복이 많은 표면이
      더 단단해지는 효과. 기본 끔(비교 변수로만).
    반환 dict: means (N,3), quats (N,4) wxyz, scales (N,3),
    opacities (N,), colors (N,3) 0~1, stats dict.
    """
    pts = _to_numpy(points).astype(np.float64)
    cols = _to_numpy(colors).astype(np.float64)
    if len(pts) != len(cols):
        raise ValueError("points/colors 길이 불일치")
    finite = np.isfinite(pts).all(axis=1)
    pts, cols = pts[finite], cols[finite]
    n_in = len(pts)
    counts = np.ones(len(pts), dtype=np.int64)
    used_voxel = voxel
    if voxel:
        pts, cols, counts = voxel_downsample(pts, cols, voxel)
    if max_gaussians and len(pts) > max_gaussians:
        # 상한을 넘으면 복셀을 키워 다시 줄인다. 원본이 필요해
        # 이 경로는 voxel 미지정 입력에서만 정확하다.
        src_pts, src_cols = _to_numpy(points).astype(np.float64), \
            _to_numpy(colors).astype(np.float64)
        src_pts, src_cols = src_pts[finite], src_cols[finite]
        v = max(voxel or 0.03, 0.03)
        while len(pts) > max_gaussians and v < 2.0:
            v *= 1.5
            pts, cols, counts = voxel_downsample(src_pts, src_cols, v)
        used_voxel = v
    if cols.size and cols.max() > 1.5:
        cols = cols / 255.0
    cols = np.clip(cols, 0.0, 1.0)
    s = estimate_scales(pts, mode=scale_mode,
                        const_scale=const_scale, dist_coef=dist_coef,
                        scale_min=scale_min, scale_max=scale_max,
                        radius_scale=radius_scale)
    scales = np.repeat(s[:, None], 3, axis=1)
    quats = np.zeros((len(pts), 4), dtype=np.float32)
    quats[:, 0] = 1.0
    if normals is not None and flat_ratio:
        nrm = _to_numpy(normals).astype(np.float64)[finite]
        if voxel or (max_gaussians and len(nrm) != len(pts)):
            # 복셀 축소 뒤에는 법선 대응이 깨진다. 법선 평균을
            # 같은 복셀로 합치는 것은 다음 단계 작업이라,
            # 지금은 조용히 틀리는 대신 명시적으로 막는다.
            raise ValueError(
                "normals+voxel/max_gaussians 동시 사용은 미지원 "
                "(법선 복셀 평균 미구현)")
        scales[:, 2] = s * float(flat_ratio)
        quats = quat_from_normals(nrm)
    if opacity_by_count:
        opac = 1.0 - (1.0 - opacity) ** counts
        opac = np.minimum(opac, 0.99)
    else:
        opac = np.full(len(pts), float(opacity))
    return {
        "means": pts.astype(np.float32),
        "quats": quats,
        "scales": scales.astype(np.float32),
        "opacities": opac.astype(np.float32),
        "colors": cols.astype(np.float32),
        "stats": {"points_in": int(n_in),
                  "gaussians": int(len(pts)),
                  "voxel": used_voxel,
                  "scale_mode": scale_mode,
                  "scale_median": float(np.median(s)) if len(s) else 0.0},
    }


# ---------- 렌더 ----------

def _finish(render_rgba_depth, alpha, alpha_threshold, normalize):
    """합성 결과 (H,W,4: RGB+깊이채널) + 알파 -> 이미지/구멍/z버퍼.

    깊이는 색상 4번째 채널에 카메라 깊이를 실어 같은 알파
    합성으로 얻는다(gsplat 버전별 깊이 렌더 옵션에 의존하지
    않기 위함). 알파로 나누면 가중 평균 깊이가 된다.
    normalize=True면 RGB도 알파로 나눠, 반투명 가장자리가
    검은 배경 쪽으로 어두워지는 테두리를 없앤다(기존 가중
    평균 스플랫과 같은 성격). 구멍은 알파 임계값으로 정하는데,
    기존 커버리지(가중합>0)와 정의가 달라 임계값 자체가 비교
    변수다. 기본 0.5, 스윕에서 0.1/0.3/0.5/0.8 확인 권장.
    """
    alpha = np.asarray(alpha, dtype=np.float64)[..., 0] \
        if np.asarray(alpha).ndim == 3 else np.asarray(alpha,
                                                       dtype=np.float64)
    rgba = np.asarray(render_rgba_depth, dtype=np.float64)
    hole = alpha < alpha_threshold
    rgb = rgba[..., :3]
    if normalize:
        rgb = rgb / np.maximum(alpha[..., None], 1e-6)
    img = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    zbuf = np.full(alpha.shape, np.inf, dtype=np.float32)
    ok = ~hole
    zbuf[ok] = (rgba[..., 3][ok] / np.maximum(alpha[ok], 1e-6)) \
        .astype(np.float32)
    return img, hole, zbuf, alpha.astype(np.float32)


def render_gsplat(gaussians, width=W, height=H, device="cuda",
                  alpha_threshold=0.5, normalize=True,
                  rasterize_fn=None):
    """gsplat rasterization으로 렌더. 반환 (img, hole, zbuf, alpha).

    rasterize_fn을 주면 그 함수를 쓴다(단위 테스트에서 가짜
    렌더러 주입용). 실제 경로는 gsplat.rasterization이며,
    means/quats(wxyz)/scales/opacities/colors/viewmats/Ks
    규약은 gsplat 공식 API를 따른다. 색상 4채널(RGB+깊이)을
    실어 보내므로 SH(구면 조화, 시점별 색 변화)는 쓰지 않는다
    (sh_degree=None, 색은 그대로 합성됨).
    """
    viewmat, k = gt_camera(width, height)
    means = gaussians["means"].astype(np.float64)
    rot = viewmat[:3, :3].astype(np.float64)
    cam_pos = -rot.T @ viewmat[:3, 3].astype(np.float64)
    cam_depth = (means - cam_pos) @ rot[2]  # 전방 축 성분
    colors4 = np.concatenate(
        [gaussians["colors"], cam_depth[:, None].astype(np.float32)],
        axis=1)
    if rasterize_fn is not None:
        renders, alphas, _meta = rasterize_fn(
            gaussians["means"], gaussians["quats"],
            gaussians["scales"], gaussians["opacities"], colors4,
            viewmat[None], k[None], width, height)
        return _finish(_to_numpy(renders)[0], _to_numpy(alphas)[0],
                       alpha_threshold, normalize)
    try:
        import torch
        from gsplat import rasterization
    except ImportError as exc:
        raise RuntimeError(
            "gsplat/torch 없음. 서버 venv에 gsplat 설치 필요 "
            "(Apache-2.0). 로컬 검증은 backend='reference' 사용. "
            f"원인: {exc}") from exc
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a),
                                  device=device)
    with torch.no_grad():
        renders, alphas, _meta = rasterization(
            t(gaussians["means"]), t(gaussians["quats"]),
            t(gaussians["scales"]), t(gaussians["opacities"]),
            t(colors4), t(viewmat[None]), t(k[None]),
            width, height, near_plane=0.5, far_plane=200.0)
    return _finish(renders[0].cpu().numpy(), alphas[0].cpu().numpy(),
                   alpha_threshold, normalize)


def render_reference(gaussians, width=W, height=H,
                     alpha_threshold=0.5, normalize=True,
                     max_gaussians=20000):
    """순수 numpy 알파 합성 참조 렌더러 (검증용, 느림).

    3D 공분산을 화면 2D 공분산으로 투영해 앞쪽부터 합성한다.
    gsplat 결과와 같은 입력에서 대조해 카메라 변환·채널 규약이
    맞는지 확인하는 용도다. 점이 많으면 max_gaussians개까지
    입력 순서에서 균일 간격으로 뽑아 쓴다(앞부분만 쓰면 장면이
    한쪽으로 잘린다).
    """
    viewmat, k = gt_camera(width, height)
    rot = viewmat[:3, :3].astype(np.float64)
    means_all = gaussians["means"].astype(np.float64)
    if len(means_all) > max_gaussians:
        sel = np.linspace(0, len(means_all) - 1,
                          max_gaussians).astype(np.int64)
    else:
        sel = np.arange(len(means_all))
    cam_all = means_all @ rot.T + viewmat[:3, 3].astype(np.float64)
    cam = cam_all[sel]
    depth = cam[:, 2]
    valid = depth > 0.5
    idx = sel[valid]
    idx = idx[np.argsort(cam_all[idx, 2])]  # 앞쪽부터
    cam_by_idx = cam_all
    fx = k[0, 0]
    acc = np.zeros((height, width, 4))
    trans = np.ones((height, width))  # 남은 투과율
    alpha_acc = np.zeros((height, width))
    quats = gaussians["quats"].astype(np.float64)
    scales = gaussians["scales"].astype(np.float64)
    for i in idx:
        wq, xq, yq, zq = quats[i] / max(np.linalg.norm(quats[i]), 1e-9)
        r_mat = np.array([
            [1 - 2 * (yq * yq + zq * zq), 2 * (xq * yq - wq * zq),
             2 * (xq * zq + wq * yq)],
            [2 * (xq * yq + wq * zq), 1 - 2 * (xq * xq + zq * zq),
             2 * (yq * zq - wq * xq)],
            [2 * (xq * zq - wq * yq), 2 * (yq * zq + wq * xq),
             1 - 2 * (xq * xq + yq * yq)]])
        cov3 = r_mat @ np.diag(scales[i] ** 2) @ r_mat.T
        cx, cy, cz = cam_by_idx[i]
        jac = np.array([[fx / cz, 0, -fx * cx / cz ** 2],
                        [0, fx / cz, -fx * cy / cz ** 2]])
        cov2 = jac @ rot @ cov3 @ rot.T @ jac.T
        cov2 += np.eye(2) * 0.3  # gsplat eps2d와 같은 성격의 하한
        det = cov2[0, 0] * cov2[1, 1] - cov2[0, 1] ** 2
        if det <= 1e-12:
            continue
        inv = np.array([[cov2[1, 1], -cov2[0, 1]],
                        [-cov2[1, 0], cov2[0, 0]]]) / det
        u0 = width / 2.0 + fx * cx / cz
        v0 = height / 2.0 + fx * cy / cz
        rad = int(min(64, max(1, math.ceil(
            3.0 * math.sqrt(max(cov2[0, 0], cov2[1, 1]))))))
        x0, x1 = max(0, int(u0) - rad), min(width, int(u0) + rad + 1)
        y0, y1 = max(0, int(v0) - rad), min(height, int(v0) + rad + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx, dy = xs - u0, ys - v0
        power = -0.5 * (inv[0, 0] * dx * dx
                        + (inv[0, 1] + inv[1, 0]) * dx * dy
                        + inv[1, 1] * dy * dy)
        a = np.minimum(0.999, gaussians["opacities"][i]
                       * np.exp(power))
        weight = trans[y0:y1, x0:x1] * a
        col4 = np.array([*gaussians["colors"][i], cz])
        acc[y0:y1, x0:x1] += weight[..., None] * col4
        alpha_acc[y0:y1, x0:x1] += weight
        trans[y0:y1, x0:x1] *= (1.0 - a)
    return _finish(acc, alpha_acc, alpha_threshold, normalize)


def render_3dgs(points, colors, normals=None, backend="gsplat",
                ego=True, ego_brightness=1.0,
                hole_fill="harmonic_fast", alpha_threshold=0.5,
                normalize=True, device="cuda", **build_kwargs):
    """기존 render()와 같은 모양의 최종 렌더.

    반환 (이미지, 커버리지, z버퍼, info). ego 합성·구멍 채움은
    geo_nosem.draw_ego_gpu_or_default / geo_inpaint.fill_holes를
    재사용해 기존 경로와 후처리가 완전히 같게 한다. ego=False면
    후처리 없이 원본 합성 결과만(구멍은 검정) 반환한다.
    build_kwargs는 build_gaussians 인자(scale_mode, opacity 등).
    """
    if backend not in BACKENDS:
        raise ValueError(backend)
    t0 = time.perf_counter()
    gaussians = build_gaussians(points, colors, normals=normals,
                                **build_kwargs)
    t1 = time.perf_counter()
    if backend == "gsplat":
        img, hole, zbuf, alpha = render_gsplat(
            gaussians, device=device,
            alpha_threshold=alpha_threshold, normalize=normalize)
    else:
        img, hole, zbuf, alpha = render_reference(
            gaussians, alpha_threshold=alpha_threshold,
            normalize=normalize)
    t2 = time.perf_counter()
    info = dict(gaussians["stats"])
    info.update(backend=backend, alpha_threshold=alpha_threshold,
                hole_frac_before_ego=float(hole.mean()),
                build_ms=round((t1 - t0) * 1000, 1),
                render_ms=round((t2 - t1) * 1000, 1))
    if ego:
        from geo_inpaint import fill_holes
        from geo_nosem import draw_ego_gpu_or_default
        img, zbuf = draw_ego_gpu_or_default(
            img, zbuf, brightness=ego_brightness)
        hole = ~np.isfinite(zbuf)
        img = fill_holes(img, hole, hole_fill)
    coverage = float((np.isfinite(zbuf)).mean())
    return img, coverage, zbuf, info


def save_points_npz(points, colors, path, normals=None):
    """collect_gpu 결과를 파일로 덤프 (서버에서 단독 재현용)."""
    data = {"points": _to_numpy(points).astype(np.float32),
            "colors": _to_numpy(colors)}
    if normals is not None:
        data["normals"] = _to_numpy(normals).astype(np.float32)
    np.savez_compressed(path, **data)
    return path


def gsplat_status():
    """설치 여부·버전 확인 (없어도 예외 없이 상태만 반환)."""
    try:
        import gsplat
        return {"installed": True,
                "version": getattr(gsplat, "__version__", "unknown"),
                "license": "Apache-2.0"}
    except ImportError as exc:
        return {"installed": False, "reason": str(exc),
                "license": "Apache-2.0 (설치 시)"}


def _synthetic_scene():
    """지면 격자 + 앞쪽 박스 앞면. 자가 점검용 합성 점구름."""
    xs, ys = np.meshgrid(np.arange(-5, 40, 0.15),
                         np.arange(-15, 15, 0.15))
    ground = np.stack([xs.ravel(), ys.ravel(),
                       np.zeros(xs.size)], axis=1)
    gcol = np.tile(np.array([90, 90, 90], dtype=np.uint8),
                   (len(ground), 1))
    lane = np.abs(ground[:, 1]) < 0.1
    gcol[lane] = [240, 240, 240]
    by, bz = np.meshgrid(np.arange(-1, 1, 0.1), np.arange(0, 1.6, 0.1))
    box = np.stack([np.full(by.size, 12.0), by.ravel(), bz.ravel()],
                   axis=1)
    bcol = np.tile(np.array([200, 60, 60], dtype=np.uint8),
                   (len(box), 1))
    return (np.concatenate([ground, box]).astype(np.float32),
            np.concatenate([gcol, bcol]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("selftest")
    st.add_argument("--out", default=None)
    st.add_argument("--backend", default="reference",
                    choices=BACKENDS)
    rd = sub.add_parser("render")
    rd.add_argument("--points-npz", required=True)
    rd.add_argument("--out", required=True)
    rd.add_argument("--backend", default="gsplat", choices=BACKENDS)
    rd.add_argument("--scale-mode", default="iso_dist",
                    choices=SCALE_MODES)
    rd.add_argument("--opacity", type=float, default=0.85)
    rd.add_argument("--voxel", type=float, default=None)
    rd.add_argument("--alpha-threshold", type=float, default=0.5)
    rd.add_argument("--no-ego", action="store_true")
    args = ap.parse_args()

    if args.cmd == "selftest":
        points, colors = _synthetic_scene()
        # 합성 격자는 실제 점구름보다 성기므로 크기를 고정해
        # 형태 확인이 되게 한다(실제 비교는 iso_dist 등 사용).
        img, cov, _z, info = render_3dgs(
            points, colors, backend=args.backend, ego=False,
            scale_mode="iso_const", const_scale=0.10)
        print(json.dumps({"coverage": round(cov, 4), **info},
                         ensure_ascii=False))
        out = args.out
    else:
        data = np.load(args.points_npz)
        img, cov, _z, info = render_3dgs(
            data["points"], data["colors"],
            normals=data["normals"] if "normals" in data else None,
            backend=args.backend, ego=not args.no_ego,
            alpha_threshold=args.alpha_threshold,
            scale_mode=args.scale_mode, opacity=args.opacity,
            voxel=args.voxel)
        print(json.dumps({"coverage": round(cov, 4), **info},
                         ensure_ascii=False))
        out = args.out
    if out:
        from PIL import Image
        os.makedirs(os.path.dirname(os.path.abspath(out)),
                    exist_ok=True)
        Image.fromarray(img).save(out)
        print("saved", out)


if __name__ == "__main__":
    main()
