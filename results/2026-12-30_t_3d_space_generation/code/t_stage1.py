#!/usr/bin/env python3
"""T안 1단계: 오라클 상한 + 고전 채움 기준선 (2026-12-30, Lee 지시 병렬 준비).

구조 (T-O): 자차 중심 +-15m 월드 정렬 지면 텍스처 아틀라스(512/768).
어안4 RGB+깊이센서 점을 지면(z in [-0.4,0.3])만 아틀라스에 투영해
관측 색/높이/마스크를 만들고, 미관측 셀만 채운 뒤, O안 메시 렌더의
구멍 중 지면 광선(z=0 평면 교차, +-15m 안) 픽셀만 아틀라스 색으로
교체한다. 관측 픽셀과 비지면(옆차/건물/하늘) 구멍은 건드리지 않는다
(비지면 구멍은 기준선 채움 유지). 자차 Model3 합성은 전 팔 동일.

조건: 깊이센서 모드 어안4 RGB + 깊이만, 시맨틱 GT 메인라인 금지.
오라클 팔(atlas*_oracle, oracle_screen)은 GT를 쓰는 진단 상한 전용이며
제품/메인라인이 아니다. 오라클 아틀라스는 GT 화면에서 셀 중심으로
투영한 색이라, 지면을 가린 옆차 색이 셀에 묻을 수 있다(같은 시점
렌더에서는 그게 오히려 정답처럼 보여 상한을 부풀린다). 그래서
oracle_screen(구멍에 GT 직접) 절대 천장과 나란히 읽어야 한다.

팔:
  base_harmonic            O 메시 픽셀텍스처(트라이리니어)+화면 조화 채움
  base_hybridG             (G 캐시 있을 때만) 구멍 G 렌더+포아송+-30
                           = O안 최종본 재현 (대표15 0.6746, 서브2 데이터)
  atlas{512,768}_harmonic  현재 프레임 관측 + 조화 채움 아틀라스
  atlas{512,768}_nearest   현재 관측 + 최근접 채움
  atlas768_accum8_harmonic 과거 8장(3틱 간격) 지면 누적 + 조화 채움
  atlas{512,768}_oracle    현재 관측 고정 + 미관측만 GT 아틀라스 (진단)
  atlas768_accum8_oracle   누적 관측 고정 + 나머지만 GT (진단, 생성 여지)
  atlas768_accum8_harm_hybridG / atlas768_oracle_hybridG
                           비지면 구멍은 하이브리드G, 지면 구멍만 아틀라스
  oracle_screen_hole_gt    구멍 전부 GT (진단 절대 천장)

게이트: 대표15 ΔSSIM>=+0.01 (기준 O 0.6746 / 같은 데이터 base),
엣지 유지>=80%, 표시50 하락 없음. 오라클이 +0.01 미달이면 구조 재검토.

CPU 전용 (CUDA_VISIBLE_DEVICES=""), 워커/스레드 제한 가능, 프레임별
체크포인트(rows/*.json) 재개 가능. 삭제 없음.
사용:
  python t_stage1.py --data <b-depth-data-1080> --code <carla-work code>
      --out <out_dir> [--g-img <G 렌더 img dir>] [--frames eval15|disp50|all|smoke]
      [--workers 4]
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw
import cv2

EVAL15 = [("town15_clear", 10), ("town15_clear", 82), ("town15_clear", 124),
          ("town15_clear", 163), ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34), ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
REP = ["town15_clear_frame_000010", "town15_clear_frame_000124",
       "town10_rain_frame_000064", "town10_rain_frame_000121",
       "town12_clear_frame_000034", "town12_cloudy_frame_000199"]
BANDS = {"far_top": (0, 144), "mid": (144, 288), "near_bottom": (288, 432)}
CAMERAS = ["front", "rear", "left", "right"]
RIG = {"front": {"pos": (2.40, 0.0, 0.75), "pitch": -10.0, "yaw": 0.0},
       "rear": {"pos": (-2.40, 0.0, 0.85), "pitch": -10.0, "yaw": 180.0},
       "left": {"pos": (0.0, -1.0, 1.5), "pitch": -15.0, "yaw": -90.0},
       "right": {"pos": (0.0, 1.0, 1.5), "pitch": -15.0, "yaw": 90.0}}
EGO_HALF = (2.347, 0.925, 1.55)
ATLAS_HALF = 15.0
# O안 mesh_cond 사양 (맑음, 비)
SPECS = (dict(stride=1, cut=0.05, accum=0, min_depth=2.0),
         dict(stride=1, cut=0.01, accum=0, min_depth=5.0))
CFG = {}


# ---------- 기하 기본 (da3_depth/da3_multiview 규약 복사, 자립형) ----------
def camera_axes(pitch_deg, yaw_deg):
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y),
                  math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    return f, r, np.cross(f, r)


_ray_cache = {}


def cam_dirs(cam, w, h):
    key = (cam, w, h)
    if key not in _ray_cache:
        f_px = (h / 2.0) / math.radians(190.0 / 2.0)
        us, vs = np.meshgrid(np.arange(w), np.arange(h))
        du, dv = us - w / 2.0, h / 2.0 - vs
        rho = np.hypot(du, dv)
        theta = rho / f_px
        sin_t = np.sin(theta)
        a = np.where(rho > 1e-9, sin_t * du / np.where(rho > 1e-9, rho, 1), 0)
        b = np.where(rho > 1e-9, sin_t * dv / np.where(rho > 1e-9, rho, 1), 0)
        local = np.stack([np.cos(theta), a, b], -1)
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        dirs = local[..., 0:1] * f + local[..., 1:2] * r + local[..., 2:3] * u
        _ray_cache[key] = (dirs, theta)
    return _ray_cache[key]


def decode_depth(rgb):
    arr = rgb.astype(np.float64)
    return (arr[..., 0] + arr[..., 1] * 256 + arr[..., 2] * 256 ** 2) \
        / (256 ** 3 - 1) * 1000.0


def frame_path(run, idx):
    return os.path.join(CFG["data"], run, f"frame_{idx:06d}")


def load_gt(run, idx):
    return np.asarray(Image.open(os.path.join(frame_path(run, idx), "gt.png"))
                      .convert("RGB").resize((768, 432), Image.LANCZOS))


def rain_detect(run, idx):
    sats, lums = [], []
    for cam in CAMERAS:
        im = Image.open(os.path.join(frame_path(run, idx), f"{cam}.png")) \
            .convert("RGB").resize((320, 180), Image.BILINEAR)
        a = np.asarray(im).astype(np.float32) / 255.0
        lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        mx, mn = a.max(2), a.min(2)
        sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
        sats.append(np.percentile(sat, 50)); lums.append(np.percentile(lum, 50))
    return bool(np.mean(sats) <= 0.04401169251650572
                and np.mean(lums) >= 0.3631)


def rot_carla(pitch, yaw, roll):
    p, y, r = map(math.radians, (pitch, yaw, roll))
    cp, sp, cy, sy, cr, sr = (math.cos(p), math.sin(p), math.cos(y),
                              math.sin(y), math.cos(r), math.sin(r))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
                     [sp, -cp * sr, cp * cr]])


_pose_cache = {}


def pose(run, idx):
    if (run, idx) not in _pose_cache:
        m = json.load(open(os.path.join(frame_path(run, idx), "meta.json")))
        R = rot_carla(m["ego_rotation"]["pitch"], m["ego_rotation"]["yaw"],
                      m["ego_rotation"]["roll"])
        t = np.array([m["ego_location"][k] for k in "xyz"])
        _pose_cache[(run, idx)] = (R, t)
    return _pose_cache[(run, idx)]


def past_indices(run, idx, n):
    d = os.path.join(CFG["data"], run)
    inds = sorted(int(x.split("_")[1]) for x in os.listdir(d)
                  if x.startswith("frame_"))
    inds = [i for i in inds if i < idx]
    out = []
    for k in range(1, n + 1):
        cand = [i for i in inds if i <= idx - 3 * k]
        if cand and cand[-1] not in out:
            out.append(cand[-1])
    return out


# ---------- O안 메시 (픽셀 텍스처) ----------
def cam_grid(run, idx, cam, stride, min_depth):
    fd = frame_path(run, idx)
    depth = decode_depth(np.asarray(Image.open(
        os.path.join(fd, f"{cam}_depth.png")).convert("RGB")))
    tex = np.asarray(Image.open(os.path.join(fd, f"{cam}.png")).convert("RGB"))
    h, w = depth.shape
    dirs, theta = cam_dirs(cam, w, h)
    pts = np.array(RIG[cam]["pos"])[None, None, :] + dirs * depth[..., None]
    valid = (np.isfinite(depth) & (depth > min_depth) & (depth < 80.0)
             & (theta <= math.radians(95.0)))
    valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
               & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
               & (pts[..., 2] < EGO_HALF[2]))
    sl = (slice(None, None, stride), slice(None, None, stride))
    return (pts[sl], depth[sl], valid[sl], tex,
            np.arange(0, h, stride), np.arange(0, w, stride), (h, w))


def grid_tris(verts, depth, valid, cut):
    H, W = depth.shape
    idx = np.arange(H * W).reshape(H, W)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    tris = np.stack([np.stack([a, b, d], -1),
                     np.stack([a, d, c], -1)]).reshape(-1, 3)
    dv = depth.reshape(-1)[tris]
    rel = (dv.max(1) - dv.min(1)) / np.maximum(dv.min(1), 1e-6)
    keep = (rel <= cut) & valid.reshape(-1)[tris].all(1)
    return tris[keep]


def build_mesh_uv(run, idx, spec):
    Vs, Ts, UVs, TCs, off, textures = [], [], [], [], 0, []
    for ci, cam in enumerate(CAMERAS):
        verts, depth, valid, tex, ys, xs, (h, w) = cam_grid(
            run, idx, cam, spec["stride"], spec["min_depth"])
        textures.append(tex)
        tris = grid_tris(verts, depth, valid, spec["cut"])
        if len(tris) == 0:
            continue
        th, tw = tex.shape[:2]
        ry = np.minimum((ys * th / h).astype(int), th - 1)
        rx = np.minimum((xs * tw / w).astype(int), tw - 1)
        uu, vv = np.meshgrid(rx + 0.5, ry + 0.5)
        Vs.append(verts.reshape(-1, 3).astype(np.float32))
        Ts.append(tris + off)
        UVs.append(np.stack([uu, vv], -1).reshape(-1, 2).astype(np.float32))
        TCs.append(np.full(len(tris), ci, dtype=np.int64))
        off += verts.reshape(-1, 3).shape[0]
    verts = np.concatenate(Vs); tris = np.concatenate(Ts)
    uvs = np.concatenate(UVs); tri_cam = np.concatenate(TCs)
    u, inv = np.unique(tris, return_inverse=True)
    return verts[u], inv.reshape(-1, 3), uvs[u], tri_cam, textures


class FragRenderer:
    """O안 CPU 래스터라이저와 같은 수식 (GT 눈 -8,0,5 pitch-25 fx384)."""
    def __init__(self):
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        p = math.radians(-25.0)
        self.f = np.array([math.cos(p), 0.0, math.sin(p)])
        self.rvec = np.array([0.0, 1.0, 0.0])
        self.u = np.cross(self.f, self.rvec)
        self.eye = np.array([-8.0, 0.0, 5.0])

    def fragments(self, verts, tris, uvs):
        torch = self.torch
        v = torch.as_tensor(verts, dtype=torch.float32)
        t = torch.as_tensor(tris, dtype=torch.int64)
        d = v - torch.as_tensor(self.eye, dtype=torch.float32)
        f = torch.as_tensor(self.f, dtype=torch.float32)
        rvec = torch.as_tensor(self.rvec, dtype=torch.float32)
        uax = torch.as_tensor(self.u, dtype=torch.float32)
        depth = d @ f
        pu = 384.0 + 384.0 * (d @ rvec) / depth.clamp(min=1e-6)
        pv = 216.0 - 384.0 * (d @ uax) / depth.clamp(min=1e-6)
        tri_depth = depth[t]
        keep = tri_depth.min(1).values > 0.5
        tu, tv = pu[t], pv[t]
        keep &= (tu.max(1).values >= 0) & (tu.min(1).values < 768)
        keep &= (tv.max(1).values >= 0) & (tv.min(1).values < 432)
        t, tu, tv, tri_depth = t[keep], tu[keep], tv[keep], tri_depth[keep]
        kept_idx = torch.nonzero(keep).reshape(-1)
        uv_t = torch.as_tensor(uvs, dtype=torch.float32)[t]
        area_uv = 0.5 * ((uv_t[:, 1, 0] - uv_t[:, 0, 0])
                         * (uv_t[:, 2, 1] - uv_t[:, 0, 1])
                         - (uv_t[:, 2, 0] - uv_t[:, 0, 0])
                         * (uv_t[:, 1, 1] - uv_t[:, 0, 1])).abs()
        area_sc = 0.5 * ((tu[:, 1] - tu[:, 0]) * (tv[:, 2] - tv[:, 0])
                         - (tu[:, 2] - tu[:, 0])
                         * (tv[:, 1] - tv[:, 0])).abs()
        lod = (0.5 * torch.log2((area_uv + 1e-6)
                                / (area_sc + 1e-6))).clamp(0, 3)
        x0 = tu.min(1).values.floor().clamp(0, 767).long()
        x1 = tu.max(1).values.ceil().clamp(0, 767).long()
        y0 = tv.min(1).values.floor().clamp(0, 431).long()
        y1 = tv.max(1).values.ceil().clamp(0, 431).long()
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        area = bw * bh
        ok = area <= 768 * 432 // 2
        t, tu, tv, tri_depth = t[ok], tu[ok], tv[ok], tri_depth[ok]
        kept_idx, lod = kept_idx[ok], lod[ok]
        x0, y0, bw, bh, area = x0[ok], y0[ok], bw[ok], bh[ok], area[ok]
        total = int(area.sum())
        tri_id = torch.repeat_interleave(torch.arange(len(t)), area)
        starts = torch.zeros(len(t), dtype=torch.int64)
        starts[1:] = torch.cumsum(area, 0)[:-1]
        offs = torch.arange(total) - starts[tri_id]
        px = x0[tri_id] + offs % bw[tri_id]
        py = y0[tri_id] + offs // bw[tri_id]
        ax, ay = tu[tri_id, 0], tv[tri_id, 0]
        bx, by = tu[tri_id, 1], tv[tri_id, 1]
        cx, cy = tu[tri_id, 2], tv[tri_id, 2]
        fx_, fy_ = px.float() + 0.5, py.float() + 0.5
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        w0 = ((by - cy) * (fx_ - cx) + (cx - bx) * (fy_ - cy)) / den
        w1 = ((cy - ay) * (fx_ - cx) + (ax - cx) * (fy_ - cy)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) \
            & (den.abs() > 1e-9)
        tri_id, px, py = tri_id[inside], px[inside], py[inside]
        w0, w1, w2 = w0[inside], w1[inside], w2[inside]
        inv_d = 1.0 / tri_depth[tri_id]
        pw = torch.stack([w0, w1, w2], 1) * inv_d
        pw = pw / pw.sum(1, keepdim=True)
        frag_depth = 1.0 / (pw * inv_d).sum(1)
        pix = py * 768 + px
        order = torch.argsort(pix.double() * 1000.0
                              + frag_depth.double().clamp(max=999.0))
        pix_s = pix[order]
        first = torch.ones(len(pix_s), dtype=torch.bool)
        first[1:] = pix_s[1:] != pix_s[:-1]
        sel = order[first]
        return {"pix": pix[sel], "pw": pw[sel],
                "tri": kept_idx[tri_id[sel]], "lod": lod[tri_id[sel]],
                "t_kept": t[tri_id[sel]]}


def make_mips(textures):
    levels = [np.stack(textures)]
    for _ in range(3):
        prev = levels[-1]
        levels.append(np.stack([
            cv2.resize(prev[i], (prev.shape[2] // 2, prev.shape[1] // 2),
                       interpolation=cv2.INTER_AREA)
            for i in range(prev.shape[0])]))
    return levels


def sample_bilinear(level, uv, cam, scale=1.0):
    import torch
    tex = torch.as_tensor(level)
    _, H, W, _ = level.shape
    x = (uv[:, 0] * scale - 0.5).clamp(0, W - 1.001)
    y = (uv[:, 1] * scale - 0.5).clamp(0, H - 1.001)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
    fx = (x - x0.float()).unsqueeze(-1)
    fy = (y - y0.float()).unsqueeze(-1)
    top = tex[cam, y0, x0].float() * (1 - fx) + tex[cam, y0, x1].float() * fx
    bot = tex[cam, y1, x0].float() * (1 - fx) + tex[cam, y1, x1].float() * fx
    return top * (1 - fy) + bot * fy


def pixtex_raw(frag, uvs, tri_cam, textures):
    import torch
    uv_t = torch.as_tensor(uvs, dtype=torch.float32)[frag["t_kept"]]
    uv = (frag["pw"].unsqueeze(-1) * uv_t).sum(1)
    cam = torch.as_tensor(tri_cam, dtype=torch.int64)[frag["tri"]]
    levels = make_mips(textures)
    lod = frag["lod"].clamp(0, 3)
    l0 = lod.floor().long()
    frac = (lod - l0.float()).unsqueeze(-1)
    col = torch.zeros(len(uv), 3)
    for lv in range(4):
        m = l0 == lv
        if m.any():
            col[m] += sample_bilinear(levels[lv], uv[m], cam[m],
                                      0.5 ** lv) * (1 - frac[m])
        m2 = (l0 + 1 == lv) & (frac.reshape(-1) > 0)
        if m2.any():
            col[m2] += sample_bilinear(levels[lv], uv[m2], cam[m2],
                                       0.5 ** lv) * frac[m2]
    img = torch.zeros(432 * 768, 3)
    img[frag["pix"]] = col.clamp(0, 255)
    hole = torch.ones(432 * 768, dtype=torch.bool)
    hole[frag["pix"]] = False
    return (img.reshape(432, 768, 3).numpy().astype(np.uint8),
            hole.reshape(432, 768).numpy())


# ---------- 조화 채움 (CG, 기존 fast_harmonic_solve 동일 방정식) ----------
def harmonic_solve(hole, boundary_val, tol=1e-4, maxiter=4000):
    H, W = hole.shape
    bv = np.where(hole[..., None], 0.0, boundary_val).astype(np.float32)
    rhs = np.zeros((H, W, 3), np.float32)
    diag = np.zeros((H, W), np.float32)
    dirs = [((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
            ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))]
    for dst, src in dirs:
        diag[dst] += 1.0
        rhs[dst] += np.where((~hole[src])[..., None], bv[src], 0.0)
    rhs[~hole] = 0.0
    diag_h = np.where(hole, diag, 1.0).astype(np.float32)

    def A(u):
        out = diag[..., None] * u
        for dst, src in dirs:
            out[dst] -= u[src]
        out[~hole] = 0.0
        return out

    u = np.zeros((H, W, 3), np.float32)
    if hole.any():
        band = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        obs_band = band & ~hole
        if obs_band.any():
            u[hole] = boundary_val[obs_band].mean(axis=0).astype(np.float32)
    r = rhs - A(u)
    z = r / diag_h[..., None]
    p = z.copy()
    rz = float((r * z).sum(dtype=np.float64))
    rhs_norm = math.sqrt(float((rhs * rhs).sum(dtype=np.float64))) + 1e-12
    it = 0
    for it in range(1, maxiter + 1):
        Ap = A(p)
        alpha = rz / max(float((p * Ap).sum(dtype=np.float64)), 1e-30)
        u += np.float32(alpha) * p
        r -= np.float32(alpha) * Ap
        if math.sqrt(float((r * r).sum(dtype=np.float64))) / rhs_norm < tol:
            break
        z = r / diag_h[..., None]
        rz_new = float((r * z).sum(dtype=np.float64))
        p = z + np.float32(rz_new / rz) * p
        rz = rz_new
    return u, it


def harmonic_fill(raw, hole):
    if not hole.any():
        return raw.copy()
    field, _ = harmonic_solve(hole, raw.astype(np.float32))
    img = raw.copy()
    img[hole] = np.clip(np.rint(field[hole]), 0, 255).astype(np.uint8)
    return img


def hybrid_poisson(raw, hole, g):
    img = raw.copy()
    if hole.any():
        corr, _ = harmonic_solve(hole, raw.astype(np.float32)
                                 - g.astype(np.float32))
        field = np.clip(corr, -30, 30)
        img[hole] = np.clip(np.rint(g[hole].astype(np.float32)
                                    + field[hole]), 0, 255).astype(np.uint8)
    return img


# ---------- 아틀라스 ----------
def ground_points(run, idx, rel=None, stride=2, min_depth=0.3):
    """지면 점 (pts Nx3 ego좌표, cols Nx3 float, w N). 시맨틱 미사용."""
    fd = frame_path(run, idx)
    Ps, Cs, Ws = [], [], []
    for cam in CAMERAS:
        depth = decode_depth(np.asarray(Image.open(
            os.path.join(fd, f"{cam}_depth.png")).convert("RGB")))
        tex = np.asarray(Image.open(os.path.join(fd, f"{cam}.png"))
                         .convert("RGB"))
        h, w = depth.shape
        dirs, theta = cam_dirs(cam, w, h)
        pts = np.array(RIG[cam]["pos"])[None, None, :] \
            + dirs * depth[..., None]
        valid = (np.isfinite(depth) & (depth > min_depth) & (depth < 80.0)
                 & (theta <= math.radians(95.0))
                 & (pts[..., 2] >= -0.4) & (pts[..., 2] <= 0.3))
        valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.1)
                   & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.1))
        sl = (slice(None, None, stride), slice(None, None, stride))
        p = pts[sl][valid[sl]]
        th, tw = tex.shape[:2]
        ys = np.arange(0, h, stride); xs = np.arange(0, w, stride)
        ry = np.minimum((ys * th / h).astype(int), th - 1)
        rx = np.minimum((xs * tw / w).astype(int), tw - 1)
        col = tex[np.ix_(ry, rx)][valid[sl]].astype(np.float32)
        rng = depth[sl][valid[sl]]
        thv = theta[sl][valid[sl]]
        wgt = (np.cos(np.minimum(thv, 1.5)) ** 2
               / (1.0 + 0.15 * rng)).astype(np.float32)
        if rel is not None:
            Rrel, trel = rel
            p = p @ Rrel.T + trel
            keep = (np.abs(p[:, 0]) <= ATLAS_HALF) \
                & (np.abs(p[:, 1]) <= ATLAS_HALF) & (p[:, 2] >= -0.6) \
                & (p[:, 2] <= 0.5)
            p, col, wgt = p[keep], col[keep], wgt[keep]
        Ps.append(p); Cs.append(col); Ws.append(wgt)
    return np.concatenate(Ps), np.concatenate(Cs), np.concatenate(Ws)


def build_atlas(point_sets, res):
    """point_sets: [(pts,cols,w)] -> (color resxresx3 float, observed, height, count)"""
    cell = 2 * ATLAS_HALF / res
    acc = np.zeros((res * res, 3), np.float64)
    wsum = np.zeros(res * res, np.float64)
    hsum = np.zeros(res * res, np.float64)
    cnt = np.zeros(res * res, np.int64)
    for pts, cols, w in point_sets:
        ix = np.floor((pts[:, 0] + ATLAS_HALF) / cell).astype(int)
        iy = np.floor((pts[:, 1] + ATLAS_HALF) / cell).astype(int)
        m = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        flat = iy[m] * res + ix[m]
        for ch in range(3):
            acc[:, ch] += np.bincount(flat, weights=w[m] * cols[m, ch],
                                      minlength=res * res)
        wsum += np.bincount(flat, weights=w[m], minlength=res * res)
        hsum += np.bincount(flat, weights=w[m] * pts[m, 2],
                            minlength=res * res)
        cnt += np.bincount(flat, minlength=res * res)
    obs = (cnt > 0).reshape(res, res)
    color = np.zeros((res, res, 3), np.float32)
    height = np.zeros((res, res), np.float32)
    nz = wsum > 0
    color.reshape(-1, 3)[nz] = (acc[nz] / wsum[nz, None]).astype(np.float32)
    height.reshape(-1)[nz] = (hsum[nz] / wsum[nz]).astype(np.float32)
    return color, obs, height, cnt.reshape(res, res)


def atlas_harmonic(color, obs):
    hole = ~obs
    if not hole.any():
        return color.copy()
    field, _ = harmonic_solve(hole, color, tol=1e-3)
    out = color.copy()
    out[hole] = field[hole]
    return np.clip(out, 0, 255)


def atlas_nearest(color, obs):
    hole = (~obs).astype(np.uint8)
    if not hole.any():
        return color.copy()
    _, labels = cv2.distanceTransformWithLabels(
        hole, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    obs_idx = np.flatnonzero(obs)
    # labels: 관측 픽셀 래스터 순서 고유번호 (1..N), 0=관측 자신
    flat = color.reshape(-1, 3)
    out = color.copy().reshape(-1, 3)
    lab = labels.reshape(-1)
    m = lab > 0
    out[m] = flat[obs_idx[lab[m] - 1]]
    return out.reshape(color.shape)


def atlas_oracle(color, obs, gt):
    """미관측 셀만 GT 투영 색 (진단 상한). GT 밖 셀은 조화 채움."""
    res = color.shape[0]
    cell = 2 * ATLAS_HALF / res
    xs = -ATLAS_HALF + (np.arange(res) + 0.5) * cell
    X, Y = np.meshgrid(xs, xs)  # X: 전방, Y: 오른쪽 (행=iy)
    eye = np.array([-8.0, 0.0, 5.0])
    p = math.radians(-25.0)
    f = np.array([math.cos(p), 0.0, math.sin(p)])
    rvec = np.array([0.0, 1.0, 0.0])
    u = np.cross(f, rvec)
    d = np.stack([X - eye[0], Y - eye[1], np.zeros_like(X) - eye[2]], -1)
    dep = d @ f
    pu = 384.0 + 384.0 * (d @ rvec) / np.maximum(dep, 1e-6)
    pv = 216.0 - 384.0 * (d @ u) / np.maximum(dep, 1e-6)
    inframe = (dep > 0.5) & (pu >= 0) & (pu < 768) & (pv >= 0) & (pv < 432)
    sampled = cv2.remap(gt, pu.astype(np.float32), pv.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    out = color.copy()
    fill = (~obs) & inframe
    out[fill] = sampled[fill].astype(np.float32)
    rest = (~obs) & (~inframe)
    if rest.any():
        harm = atlas_harmonic(out, ~rest)
        out[rest] = harm[rest]
    return np.clip(out, 0, 255), float(fill.mean()), float(rest.mean())


def ground_hole_map(hole):
    """구멍 픽셀 -> 지면점 (x,y) + 유효 마스크 (z=0, +-15m)."""
    p = math.radians(-25.0)
    f = np.array([math.cos(p), 0.0, math.sin(p)])
    rvec = np.array([0.0, 1.0, 0.0])
    u = np.cross(f, rvec)
    eye = np.array([-8.0, 0.0, 5.0])
    px, py = np.meshgrid(np.arange(768), np.arange(432))
    a = (px + 0.5 - 384.0) / 384.0
    b = (216.0 - (py + 0.5)) / 384.0
    dirs = f[None, None, :] + a[..., None] * rvec + b[..., None] * u
    dz = dirs[..., 2]
    t = np.where(dz < -1e-6, -eye[2] / np.where(dz < -1e-6, dz, -1), np.inf)
    gx = eye[0] + t * dirs[..., 0]
    gy = eye[1] + t * dirs[..., 1]
    valid = hole & np.isfinite(t) & (np.abs(gx) <= ATLAS_HALF) \
        & (np.abs(gy) <= ATLAS_HALF)
    return gx, gy, valid


def apply_atlas_obs_only(base_img, atlas_color, obs, gx, gy, gvalid):
    """관측 셀인 지면 구멍만 아틀라스 색으로 교체, 미관측은 기준선 유지."""
    res = atlas_color.shape[0]
    cell = 2 * ATLAS_HALF / res
    mx = ((gx + ATLAS_HALF) / cell - 0.5).astype(np.float32)
    my = ((gy + ATLAS_HALF) / cell - 0.5).astype(np.float32)
    sampled = cv2.remap(np.clip(atlas_color, 0, 255).astype(np.uint8),
                        mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    obs_s = cv2.remap((obs * 255).astype(np.uint8), mx, my,
                      cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    img = base_img.copy()
    m = gvalid & (obs_s > 127)
    img[m] = sampled[m]
    return img, float(m.sum() / max(gvalid.sum(), 1))


def apply_atlas(base_img, atlas_color, gx, gy, gvalid):
    res = atlas_color.shape[0]
    cell = 2 * ATLAS_HALF / res
    mx = ((gx + ATLAS_HALF) / cell - 0.5).astype(np.float32)
    my = ((gy + ATLAS_HALF) / cell - 0.5).astype(np.float32)
    sampled = cv2.remap(np.clip(atlas_color, 0, 255).astype(np.uint8),
                        mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    img = base_img.copy()
    img[gvalid] = sampled[gvalid]
    return img


# ---------- 자차 합성 / 지표 ----------
_EGO = None


def apply_ego(img):
    global _EGO
    if _EGO is None:
        sys.path.insert(0, CFG["code"])
        import ast
        import geo_ego_extracted as E
        src = open(os.path.join(CFG["code"], "geo_ego_extracted.py")).read()
        fn = [n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef)
              and n.name == "rasterize_torch"][0]
        seg = ast.get_source_segment(src, fn).replace(
            'dev = "cuda"', 'dev = "cpu"')
        exec(seg, E.__dict__)
        _EGO = E.get_parts()
    from geo_ego_extracted import draw_extracted
    zbuf = np.full(img.shape[:2], np.inf, dtype=np.float32)
    out, _ = draw_extracted(_EGO, img.copy(), zbuf, supersample=2,
                            brightness=1.0)
    return out


def _box_blur(x, win=7):
    pad = win // 2
    xp = np.pad(x, pad, mode="reflect")
    c = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = x.shape
    return (c[win:win + h, win:win + w] - c[0:h, win:win + w]
            - c[win:win + h, 0:w] + c[0:h, 0:w]) / (win * win)


def ssim_gray(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = _box_blur(a), _box_blur(b)
    var_a = np.maximum(_box_blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(_box_blur(b * b) - mu_b ** 2, 0)
    cov = _box_blur(a * b) - mu_a * mu_b
    return float(np.mean((2 * mu_a * mu_b + c1) * (2 * cov + c2)
                         / ((mu_a ** 2 + mu_b ** 2 + c1)
                            * (var_a + var_b + c2))))


def edge_f1(gen, gt, tol=2):
    def edges(img):
        return cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 100, 200) > 0
    eg, et = edges(gen), edges(gt)
    if eg.sum() == 0 or et.sum() == 0:
        return 0.0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    et_d = cv2.dilate(et.astype(np.uint8), k) > 0
    eg_d = cv2.dilate(eg.astype(np.uint8), k) > 0
    prec = float((eg & et_d).sum() / eg.sum())
    rec = float((et & eg_d).sum() / et.sum())
    return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0


def metrics(final, gt, hole):
    mse = float(np.mean((final.astype(np.float64)
                         - gt.astype(np.float64)) ** 2))
    m = {"ssim_gt": round(ssim_gray(final.mean(-1), gt.mean(-1)), 4),
         "psnr_gt": round(10 * math.log10(255.0 ** 2 / max(mse, 1e-9)), 3),
         "edge_f1_gt": round(edge_f1(final, gt), 4)}
    if hole.any():
        d = final[hole].astype(np.float64) - gt[hole].astype(np.float64)
        m["hole_psnr"] = round(10 * math.log10(
            255.0 ** 2 / max(float((d ** 2).mean()), 1e-9)), 3)
        m["hole_mae"] = round(float(np.abs(d).mean()), 3)
    return m


def label(img, text):
    out = Image.fromarray(img).copy()
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, 8 + 7 * len(text), 20], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(out)


# ---------- 프레임 처리 ----------
def process_frame(job):
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    row_path = os.path.join(CFG["out"], "rows", pid + ".json")
    if os.path.isfile(row_path):
        return json.load(open(row_path))
    t_all = time.perf_counter()
    gt = load_gt(run, idx)
    rain = rain_detect(run, idx)
    spec = SPECS[1 if rain else 0]
    verts, tris, uvs, tri_cam, textures = build_mesh_uv(run, idx, spec)
    frag = FragRenderer().fragments(verts, tris, uvs)
    raw, hole = pixtex_raw(frag, uvs, tri_cam, textures)
    gx, gy, gvalid = ground_hole_map(hole)

    imgs = {}
    imgs["base_harmonic"] = harmonic_fill(raw, hole)
    g_img = None
    if CFG.get("g_img"):
        p = os.path.join(CFG["g_img"], f"{pid}_g_ctrl_s0.png")
        if os.path.isfile(p):
            g_img = np.asarray(Image.open(p).convert("RGB")
                               .resize((768, 432), Image.LANCZOS))
            imgs["base_hybridG"] = hybrid_poisson(raw, hole, g_img)

    cur_pts = ground_points(run, idx, min_depth=spec["min_depth"])
    past_sets = []
    R_cur, t_cur = pose(run, idx)
    for pi in past_indices(run, idx, 8):
        R_p, t_p = pose(run, pi)
        rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
        past_sets.append(ground_points(run, pi, rel=rel,
                                       min_depth=spec["min_depth"]))

    atlas_info = {}
    filled = {}
    obs_maps = {}
    for res in (512, 768):
        color, obs, height, cnt = build_atlas([cur_pts], res)
        obs_maps[res] = (color, obs)
        atlas_info[f"cur{res}"] = {
            "observed_frac": round(float(obs.mean()), 4),
            "height_mean_obs": round(float(height[obs].mean()), 4)
            if obs.any() else None,
            "cnt_median_obs": float(np.median(cnt[obs])) if obs.any() else 0}
        filled[f"atlas{res}_harmonic"] = atlas_harmonic(color, obs)
        filled[f"atlas{res}_nearest"] = atlas_nearest(color, obs)
        ora, ofill, orest = atlas_oracle(color, obs, gt)
        filled[f"atlas{res}_oracle"] = ora
        atlas_info[f"cur{res}"]["oracle_gt_fill_frac"] = round(ofill, 4)
        atlas_info[f"cur{res}"]["oracle_rest_harmonic_frac"] = round(orest, 4)
        if pid in REP:
            adir = os.path.join(CFG["out"], "atlas")
            os.makedirs(adir, exist_ok=True)
            Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).save(
                os.path.join(adir, f"{pid}_atlas{res}_obs.png"))
            Image.fromarray((obs * 255).astype(np.uint8)).save(
                os.path.join(adir, f"{pid}_atlas{res}_mask.png"))
            Image.fromarray(np.clip(ora, 0, 255).astype(np.uint8)).save(
                os.path.join(adir, f"{pid}_atlas{res}_oracle.png"))
    color_a, obs_a, height_a, cnt_a = build_atlas([cur_pts] + past_sets, 768)
    atlas_info["accum8_768"] = {
        "observed_frac": round(float(obs_a.mean()), 4),
        "n_past": len(past_sets),
        "height_mean_obs": round(float(height_a[obs_a].mean()), 4)
        if obs_a.any() else None}
    filled["atlas768_accum8_harmonic"] = atlas_harmonic(color_a, obs_a)
    ora_a, ofill_a, orest_a = atlas_oracle(color_a, obs_a, gt)
    filled["atlas768_accum8_oracle"] = ora_a
    atlas_info["accum8_768"]["oracle_gt_fill_frac"] = round(ofill_a, 4)

    for name, atlas in filled.items():
        imgs[name] = apply_atlas(imgs["base_harmonic"], atlas, gx, gy, gvalid)
    for res in (512, 768):
        c_, o_ = obs_maps[res]
        imgs[f"atlas{res}_obs_only"], frac_ = apply_atlas_obs_only(
            imgs["base_harmonic"], c_, o_, gx, gy, gvalid)
        atlas_info[f"cur{res}"]["ground_hole_obs_frac"] = round(frac_, 4)
    imgs["atlas768_accum8_obs_only"], frac_a = apply_atlas_obs_only(
        imgs["base_harmonic"], color_a, obs_a, gx, gy, gvalid)
    atlas_info["accum8_768"]["ground_hole_obs_frac"] = round(frac_a, 4)
    if g_img is not None:
        imgs["atlas768_accum8_harm_hybridG"] = apply_atlas(
            imgs["base_hybridG"], filled["atlas768_accum8_harmonic"],
            gx, gy, gvalid)
        imgs["atlas768_oracle_hybridG"] = apply_atlas(
            imgs["base_hybridG"], filled["atlas768_oracle"], gx, gy, gvalid)
        imgs["atlas768_accum8_obs_only_hybridG"], _ = apply_atlas_obs_only(
            imgs["base_hybridG"], color_a, obs_a, gx, gy, gvalid)
    # 진단: 관측 고정 없이 전 셀 GT 아틀라스 (구조+양자화 순수 상한,
    # 비 관측 오염과 분리). 고전 팔 비 폴백: 비에서는 기준선 유지.
    c768, o768 = obs_maps[768]
    ora_all, _, _ = atlas_oracle(c768, np.zeros_like(o768), gt)
    imgs["atlas768_oracle_allcells"] = apply_atlas(
        imgs["base_harmonic"], ora_all, gx, gy, gvalid)
    imgs["atlas768_accum8_harm_clearonly"] = (
        imgs["base_harmonic"] if rain
        else imgs["atlas768_accum8_harmonic"])
    scr = imgs["base_harmonic"].copy()
    scr[hole] = gt[hole]
    imgs["oracle_screen_hole_gt"] = scr

    res, bands = {}, {}
    img_dir = os.path.join(CFG["out"], "img")
    for name, img in imgs.items():
        final = apply_ego(img)
        res[name] = metrics(final, gt, hole)
        bands[name] = {b: round(ssim_gray(final[y0:y1].mean(-1),
                                          gt[y0:y1].mean(-1)), 4)
                       for b, (y0, y1) in BANDS.items()}
        if pid in REP or run == "town10_disp":
            os.makedirs(img_dir, exist_ok=True)
            Image.fromarray(final).save(
                os.path.join(img_dir, f"{pid}_{name}.png"))
    if pid in REP or run == "town10_disp":
        Image.fromarray(gt).save(os.path.join(img_dir, f"{pid}_gt.png"))
        Image.fromarray((gvalid * 255).astype(np.uint8)).save(
            os.path.join(img_dir, f"{pid}_ground_hole.png"))
        Image.fromarray((hole * 255).astype(np.uint8)).save(
            os.path.join(img_dir, f"{pid}_hole.png"))

    row = {"id": pid, "run": run, "index": idx, "rain_spec": bool(rain),
           "arms": res, "bands": bands, "atlas": atlas_info,
           "hole_frac": round(float(hole.mean()), 4),
           "ground_hole_frac_of_hole": round(
               float(gvalid.sum() / max(hole.sum(), 1)), 4),
           "ground_hole_frac": round(float(gvalid.mean()), 4),
           "tris": int(len(tris)),
           "sec": round(time.perf_counter() - t_all, 1)}
    os.makedirs(os.path.dirname(row_path), exist_ok=True)
    with open(row_path, "w") as f:
        json.dump(row, f, ensure_ascii=False, indent=1)
    print(pid, "rain" if rain else "clear",
          {a: res[a]["ssim_gt"] for a in res}, flush=True)
    return row


def aggregate(rows):
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
    }
    out = {}
    for key, pred in subsets.items():
        sub = [r for r in rows if pred(r)]
        if not sub:
            continue
        arms = {}
        for a in sub[0]["arms"]:
            if any(a not in r["arms"] for r in sub):
                continue
            arms[a] = {k: round(float(np.mean(
                [r["arms"][a][k] for r in sub if k in r["arms"][a]])), 4)
                for k in ("ssim_gt", "psnr_gt", "edge_f1_gt", "hole_psnr")}
            arms[a]["bands"] = {b: round(float(np.mean(
                [r["bands"][a][b] for r in sub])), 4) for b in BANDS}
            for base in ("base_harmonic", "base_hybridG"):
                if base in sub[0]["arms"]:
                    arms[a][f"delta_vs_{base}"] = round(
                        arms[a]["ssim_gt"] - float(np.mean(
                            [r["arms"][base]["ssim_gt"] for r in sub])), 4)
                    arms[a][f"edge_ret_vs_{base}"] = round(
                        arms[a]["edge_f1_gt"] / max(float(np.mean(
                            [r["arms"][base]["edge_f1_gt"] for r in sub])),
                            1e-9), 4)
        out[key] = {"n": len(sub), "arms": arms,
                    "hole_frac": round(float(np.mean(
                        [r["hole_frac"] for r in sub])), 4),
                    "ground_hole_frac_of_hole": round(float(np.mean(
                        [r["ground_hole_frac_of_hole"] for r in sub])), 4),
                    "atlas_obs_frac": {
                        k: round(float(np.mean(
                            [r["atlas"][k]["observed_frac"] for r in sub])), 4)
                        for k in sub[0]["atlas"]}}
    return out


def make_media(arms):
    img_dir = os.path.join(CFG["out"], "img")
    for arm in arms:
        rows = []
        for pid in REP:
            cells = []
            for suffix, tag in (("gt", "GT"), ("base_harmonic", "O harmonic"),
                                (arm, arm)):
                p = os.path.join(img_dir, f"{pid}_{suffix}.png")
                if not os.path.isfile(p):
                    cells = None
                    break
                im = np.asarray(Image.open(p).convert("RGB")
                                .resize((512, 288), Image.LANCZOS))
                cells.append(label(im, f"{pid} {tag}"))
            if cells:
                rows.append(np.hstack(cells))
        if rows:
            Image.fromarray(np.vstack(rows)).save(
                os.path.join(CFG["out"], f"contact_{arm}.jpg"), quality=88)
        fdir = os.path.join(CFG["out"], f"frames_{arm}")
        os.makedirs(fdir, exist_ok=True)
        ok = True
        for n, (run, idx) in enumerate(DISP):
            pid = f"{run}_frame_{idx:06d}"
            gp = os.path.join(img_dir, f"{pid}_gt.png")
            ap = os.path.join(img_dir, f"{pid}_{arm}.png")
            if not (os.path.isfile(gp) and os.path.isfile(ap)):
                ok = False
                break
            gt = np.asarray(Image.open(gp).convert("RGB")
                            .resize((512, 288), Image.LANCZOS))
            im = np.asarray(Image.open(ap).convert("RGB")
                            .resize((512, 288), Image.LANCZOS))
            Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                       label(im, f"{arm} {pid}")])).save(
                os.path.join(fdir, f"{n:03d}.png"))
        if ok:
            ffmpeg = CFG.get("ffmpeg") or "ffmpeg"
            subprocess.run([ffmpeg, "-y", "-framerate", "10", "-i",
                            os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "18",
                            "-movflags", "+faststart",
                            os.path.join(CFG["out"], f"gt_vs_{arm}.mp4")],
                           check=False, capture_output=True)


def _init(cfg):
    CFG.update(cfg)
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--g-img", default="")
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--frames", default="all",
                    choices=("smoke", "eval15", "disp50", "all"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out),
           "g_img": os.path.abspath(args.g_img) if args.g_img else "",
           "ffmpeg": args.ffmpeg}
    _init(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    frames = {"smoke": EVAL15[:2], "eval15": EVAL15, "disp50": DISP,
              "all": EVAL15 + DISP}[args.frames]
    t0 = time.time()
    if args.workers > 1 and len(frames) > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
            rows = pool.map(process_frame, frames)
    else:
        rows = [process_frame(f) for f in frames]
    agg = aggregate(rows)
    summary = {"condition": "fisheye4 RGB+depth sensor only, no semantic GT "
                            "in mainline; oracle arms are GT diagnostic "
                            "upper bounds only; ego Model3 rear8m up5m, "
                            "eval 768x432, CPU only",
               "experiment": "T stage1 atlas oracle + classical baselines",
               "data": cfg["data"], "g_img": cfg["g_img"],
               "frames": args.frames, "eval_sec": round(time.time() - t0, 1),
               "agg": agg, "rows": rows}
    path = os.path.join(cfg["out"], f"summary_{args.frames}.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print(k, "n", v["n"], "hole", v["hole_frac"],
              "ground_hole_of_hole", v["ground_hole_frac_of_hole"],
              "atlas_obs", v["atlas_obs_frac"], flush=True)
        for a, m in v["arms"].items():
            print(" ", a, m["ssim_gt"], "edge", m["edge_f1_gt"],
                  "d_harm", m.get("delta_vs_base_harmonic"),
                  "d_hybridG", m.get("delta_vs_base_hybridG"), flush=True)
    if args.frames in ("all", "disp50"):
        make_media(["atlas768_accum8_harmonic", "atlas768_oracle",
                    "atlas512_oracle"])
    print("DONE", path, flush=True)


if __name__ == "__main__":
    main()
