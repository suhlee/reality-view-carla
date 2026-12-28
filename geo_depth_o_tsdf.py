#!/usr/bin/env python3
"""서브2 O안 TSDF 과거 프레임 융합 부품 (2026-12-28, Lee 19:19 승인).

부품 단독 측정: O안 기준선(픽셀 trilinear 대표15 0.6746) 대비 메시
기하만 TSDF 융합으로 바꾼다. 픽셀 텍스처(trilinear, 현재 프레임 사진
투영)·하이브리드 G 채움·포아송 ±30·자차 합성은 동일.

TSDF: 자체 구현(Open3D 미설치, 라이선스 문제 없음). 복셀 0.1m,
절단 거리 0.3m, 깊이 관측마다 광선 방향 ±0.3m를 0.1m 간격 샘플해
부호 거리(표면 앞 +, 뒤 -)를 가중 누적한다. 표면 추출은 |SDF|<=0.06m
복셀을 시점 방향 쿼드(0.18m)로 스플랫하는 방식(marching cubes 아님을
명시). 단순 과거 면 붙이기(구멍 줄이기 15팔 기각)와 달리 표면 거리
평균으로 노이즈를 줄이고 구멍을 메우는지가 질문이다.

사전 등록 팔:
  base            : 픽셀 trilinear 재구축(O2 캐시, 기준선 재현)
  tsdf4           : 현재+과거4장(3틱 간격) 융합
  tsdf8           : 현재+과거8장 융합
  tsdf8_decay     : 과거 가중 0.6^나이 감쇠(만료/동적 잔상 완화)
  tsdf8_groundpast: 과거는 지면(z<0.3)만 융합(동적 제외)
  tsdf8_holeonly  : tsdf8 표면을 기준선 구멍에만 합성(관측 보존)

조건: 깊이센서 모드 어안4 RGB 1920x1080 + 깊이 960x540(깊이만,
의미 정답 없음), Model3 자차, 뒤8m·위5m, 평가 768x432,
대표15/맑음9/비6/표시50/검증29 총 94장. 게이트 ΔSSIM>=+0.01,
엣지 유지>=80%, 덮임>=0.85, 사진 확인(잔상·평활화 선명도 손실).
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw
import cv2

ROOT = "/mnt/hdd/suhlee/o-tsdf-20261228"
OUT = os.path.join(ROOT, "out")
IMG = os.path.join(OUT, "img")
PREV = "/mnt/hdd/suhlee/o-mesh-fill-20261228"
BOUND = "/mnt/hdd/suhlee/o-mesh-boundary-20261228"
HOLE = "/mnt/hdd/suhlee/o-hole-reduce-20261228"
PIX = "/mnt/hdd/suhlee/o-pixel-texture-20261228"
O2CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
os.environ["G_ROOT"] = PREV
for p in (PREV, BOUND, HOLE, PIX):
    sys.path.insert(0, os.path.join(p, "code"))
sys.path.insert(0, os.path.expanduser("~/carla-work"))
from geo_depth_o_boundary_color import (  # noqa: E402
    EVAL15, DISP, VAL29, REP, BANDS, load, apply_ego, metrics,
    boundary_gap)
from geo_depth_o_hole_reduce import hybrid_poisson  # noqa: E402
from geo_depth_o_pixel_texture import (  # noqa: E402
    FragRenderer, make_mips, sample_trilinear, frag_uv_cam, SPECS)
from sdxl_lora_train import ssim_gray, edge_f1  # noqa: E402
import geo_depth_o_mesh as mesh_mod  # noqa: E402
import geo_depth_ground_accum as GA  # noqa: E402
from da3_depth import CAMERAS, RIG, camera_axes  # noqa: E402

BASE = "base"
ARMS = [BASE, "tsdf4", "tsdf8", "tsdf8_decay", "tsdf8_groundpast",
        "tsdf8_holeonly"]
VOX = 0.1
TRUNC = 0.3
ORIGIN = np.array([-20.0, -30.0, -1.0])
DIMS = np.array([700, 600, 160])  # x[-20,50] y[-30,30] z[-1,15]
# 누적 카테고리: cur, past4, past8extra, past4_decay, extra_decay,
#                past4_ground, extra_ground  (각 sdf_sum, w_sum)
NCAT = 7


def integrate(run, idx, spec):
    """현재+과거8 깊이를 복셀 TSDF로 누적. (keys, agg[N,NCAT,2]) 반환."""
    frames = [(idx, 0, None)]
    R_cur, t_cur = GA.pose(run, idx)
    for age, pi in enumerate(GA.past_indices(run, idx, 8), start=1):
        R_p, t_p = GA.pose(run, pi)
        frames.append((pi, age, (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))))
    all_keys, all_cat, all_sdf, all_w = [], [], [], []
    offsets = np.arange(-TRUNC, TRUNC + 1e-6, VOX)
    for fidx, age, rel in frames:
        for cam in CAMERAS:
            verts, depth, valid, tex, ys, xs, (h, w) = mesh_mod.cam_grid(
                run, fidx, cam, 1, spec["min_depth"])
            pts = verts[valid]
            dep = depth[valid]
            if len(pts) == 0:
                continue
            cam_pos = np.array(RIG[cam]["pos"], dtype=np.float64)
            dirs = pts - cam_pos
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1,
                                               keepdims=True), 1e-9)
            if rel is not None:
                Rrel, trel = rel
                pts = pts @ Rrel.T + trel
                dirs = dirs @ Rrel.T
                cam_pos = cam_pos @ Rrel.T + trel
            keep = (np.linalg.norm(pts[:, :2], axis=1) <= 35.0) \
                & (pts[:, 2] < 12.0) & (pts[:, 2] > -0.5)
            pts, dirs, dep = pts[keep], dirs[keep], dep[keep]
            if len(pts) == 0:
                continue
            ground = pts[:, 2] < 0.3
            w_obs = 1.0 / (1.0 + dep / 20.0)
            for off in offsets:
                sp = pts + dirs * off
                ijk = np.floor((sp - ORIGIN) / VOX).astype(np.int64)
                ok = np.all((ijk >= 0) & (ijk < DIMS), axis=1)
                if not ok.any():
                    continue
                ijk = ijk[ok]
                key = (ijk[:, 0] * DIMS[1] + ijk[:, 1]) * DIMS[2] \
                    + ijk[:, 2]
                w = w_obs[ok] * (1.0 - abs(off) / (TRUNC + VOX))
                sdf = np.full(len(key), -off, dtype=np.float64)
                g = ground[ok]
                if age == 0:
                    cats = [(0, np.ones(len(key), bool), 1.0)]
                elif age <= 4:
                    cats = [(1, np.ones(len(key), bool), 1.0),
                            (3, np.ones(len(key), bool), 0.6 ** age),
                            (5, g, 1.0)]
                else:
                    cats = [(2, np.ones(len(key), bool), 1.0),
                            (4, np.ones(len(key), bool), 0.6 ** age),
                            (6, g, 1.0)]
                for cat, sel, scale in cats:
                    if sel.any():
                        all_keys.append(key[sel])
                        all_cat.append(np.full(sel.sum(), cat,
                                               dtype=np.int64))
                        all_sdf.append(sdf[sel] * w[sel] * scale)
                        all_w.append(w[sel] * scale)
    keys = np.concatenate(all_keys)
    cat = np.concatenate(all_cat)
    sdf = np.concatenate(all_sdf)
    w = np.concatenate(all_w)
    uk, inv = np.unique(keys, return_inverse=True)
    agg = np.zeros((len(uk), NCAT, 2), dtype=np.float64)
    flat = inv * NCAT + cat
    agg[:, :, 0] = np.bincount(flat, weights=sdf,
                               minlength=len(uk) * NCAT).reshape(-1, NCAT)
    agg[:, :, 1] = np.bincount(flat, weights=w,
                               minlength=len(uk) * NCAT).reshape(-1, NCAT)
    return uk, agg, len(frames) - 1


ARM_CATS = {
    "tsdf4": [0, 1],
    "tsdf8": [0, 1, 2],
    "tsdf8_decay": [0, 3, 4],
    "tsdf8_groundpast": [0, 5, 6],
    "tsdf8_holeonly": [0, 1, 2],
}


def project_uv(centers):
    best_theta = np.full(len(centers), 1e9)
    best_uv = np.zeros((len(centers), 2))
    best_cam = np.zeros(len(centers), dtype=np.int64)
    W, H = 1920, 1080
    f_px = (H / 2.0) / math.radians(95.0)
    for ci, cam in enumerate(CAMERAS):
        pos = np.array(RIG[cam]["pos"], dtype=np.float64)
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        d = centers - pos
        dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        lf, lr, lu = dn @ f, dn @ r, dn @ u
        theta = np.arccos(np.clip(lf, -1, 1))
        rho = theta * f_px
        s = np.sqrt(np.maximum(lr ** 2 + lu ** 2, 1e-12))
        uu = W / 2.0 + rho * lr / s
        vv = H / 2.0 - rho * lu / s
        ok = (theta <= math.radians(95.0)) & (uu >= 0) & (uu < W) \
            & (vv >= 0) & (vv < H) & (theta < best_theta)
        best_theta[ok] = theta[ok]
        best_uv[ok] = np.stack([uu[ok] + 0.5, vv[ok] + 0.5], 1)
        best_cam[ok] = ci
    return best_uv, best_cam, best_theta < 1e8


def extract_mesh(keys, agg, arm):
    """마칭 테트라헤드라로 SDF=0 표면 추출(보간 정점)."""
    cats = ARM_CATS[arm]
    sdf = agg[:, cats, 0].sum(1) / np.maximum(agg[:, cats, 1].sum(1), 1e-9)
    w = agg[:, cats, 1].sum(1)
    iz = keys % DIMS[2]
    iy = (keys // DIMS[2]) % DIMS[1]
    ix = keys // (DIMS[2] * DIMS[1])
    ijk = np.stack([ix, iy, iz], 1)
    # 8개 모서리 이웃 조회 (keys는 np.unique 정렬 상태)
    corner_idx = [np.arange(len(keys))]
    ok = (ijk[:, 0] < DIMS[0] - 1) & (ijk[:, 1] < DIMS[1] - 1) \
        & (ijk[:, 2] < DIMS[2] - 1) & (w >= 0.3)
    offsets = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1),
               (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    for dx, dy, dz in offsets:
        nk = keys + dx * DIMS[1] * DIMS[2] + dy * DIMS[2] + dz
        pos = np.searchsorted(keys, nk)
        pos_c = np.minimum(pos, len(keys) - 1)
        found = keys[pos_c] == nk
        ok &= found
        corner_idx.append(pos_c)
    ci = np.stack(corner_idx, 1)[ok]          # N,8
    csdf = sdf[ci]
    cw = w[ci]
    keep = (csdf.min(1) < 0) & (csdf.max(1) > 0) & (cw.min(1) >= 0.3)
    ci, csdf = ci[keep], csdf[keep]
    centers = ORIGIN + (ijk + 0.5) * VOX
    corner_pos = np.stack([
        centers[ci[:, 0]],
        centers[ci[:, 0]] + [VOX, 0, 0],
        centers[ci[:, 0]] + [0, VOX, 0],
        centers[ci[:, 0]] + [VOX, VOX, 0],
        centers[ci[:, 0]] + [0, 0, VOX],
        centers[ci[:, 0]] + [VOX, 0, VOX],
        centers[ci[:, 0]] + [0, VOX, VOX],
        centers[ci[:, 0]] + [VOX, VOX, VOX]], 1)  # N,8,3
    tets = [(0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7),
            (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)]
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    verts_list = []
    for tet in tets:
        tp = corner_pos[:, list(tet), :]       # N,4,3
        ts = csdf[:, list(tet)]                # N,4
        sign = ts > 0
        pattern = (sign[:, 0] * 1 + sign[:, 1] * 2 + sign[:, 2] * 4
                   + sign[:, 3] * 8)
        # 모서리 교차점
        cross = np.zeros((len(tp), 6, 3))
        for ei, (a, b) in enumerate(edges):
            sa, sb = ts[:, a], ts[:, b]
            t = sa / np.where(np.abs(sa - sb) < 1e-12, 1e-12, sa - sb)
            cross[:, ei] = tp[:, a] + (tp[:, b] - tp[:, a]) * \
                np.clip(t, 0, 1)[:, None]
        edge_id = {e: i for i, e in enumerate(edges)}
        def eid(a, b):
            return edge_id[(min(a, b), max(a, b))]
        for pat in range(1, 15):
            sel = pattern == pat
            if not sel.any():
                continue
            pos_v = [v for v in range(4) if pat >> v & 1]
            neg_v = [v for v in range(4) if not (pat >> v & 1)]
            cr = cross[sel]
            if len(pos_v) == 1 or len(neg_v) == 1:
                m = pos_v[0] if len(pos_v) == 1 else neg_v[0]
                others = [v for v in range(4) if v != m]
                tri = np.stack([cr[:, eid(m, others[0])],
                                cr[:, eid(m, others[1])],
                                cr[:, eid(m, others[2])]], 1)
                verts_list.append(tri)
            else:
                p0, p1 = pos_v; n0, n1 = neg_v
                quad = [cr[:, eid(p0, n0)], cr[:, eid(p0, n1)],
                        cr[:, eid(p1, n1)], cr[:, eid(p1, n0)]]
                verts_list.append(np.stack([quad[0], quad[1], quad[2]], 1))
                verts_list.append(np.stack([quad[0], quad[2], quad[3]], 1))
    tris_pts = np.concatenate(verts_list, 0)   # M,3,3
    verts = tris_pts.reshape(-1, 3).astype(np.float32)
    tris = np.arange(len(verts)).reshape(-1, 3)
    return verts, tris, tris_pts


def render_tsdf(renderer, keys, agg, arm, textures, levels, spec):
    verts, tris, tris_pts = extract_mesh(keys, agg, arm)
    cent = tris_pts.mean(1)
    _uv, cam_c, ok = project_uv(cent)
    # 카메라 선택 실패 삼각형 제거
    keep_tri = ok
    tris_pts, cam_c = tris_pts[keep_tri], cam_c[keep_tri]
    verts = tris_pts.reshape(-1, 3).astype(np.float32)
    tris = np.arange(len(verts)).reshape(-1, 3)
    uv_all = np.zeros((len(tris_pts), 3, 2))
    W, H = 1920, 1080
    f_px = (H / 2.0) / math.radians(95.0)
    for ci_, cam in enumerate(CAMERAS):
        sel = cam_c == ci_
        if not sel.any():
            continue
        pos = np.array(RIG[cam]["pos"], dtype=np.float64)
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        d = tris_pts[sel] - pos
        dn = d / np.maximum(np.linalg.norm(d, axis=2, keepdims=True),
                            1e-9)
        lf, lr, lu = dn @ f, dn @ r, dn @ u
        theta = np.arccos(np.clip(lf, -1, 1))
        rho = theta * f_px
        s = np.sqrt(np.maximum(lr ** 2 + lu ** 2, 1e-12))
        uv_all[sel, :, 0] = W / 2.0 + rho * lr / s + 0.5
        uv_all[sel, :, 1] = H / 2.0 - rho * lu / s + 0.5
    uvs = uv_all.reshape(-1, 2).astype(np.float32)
    frag = renderer.fragments(verts, tris, uvs)
    uv, cam = frag_uv_cam(frag, uvs, cam_c)
    col = sample_trilinear(levels, uv, cam, frag["lod"])
    import torch
    img = torch.zeros(432 * 768, 3)
    img[frag["pix"]] = col.clamp(0, 255)
    raw = img.reshape(432, 768, 3).numpy().astype(np.uint8)
    hole = np.ones(432 * 768, dtype=bool)
    hole[frag["pix"].numpy()] = False
    return raw, hole.reshape(432, 768), len(tris_pts)


def process_frame(job):
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    d = np.load(os.path.join(O2CACHE, f"{pid}.npz"))
    tri, hole0, gt, g, base_pre = (d["tri"], d["hole"], d["gt"], d["g"],
                                   d["base_pre"])
    rain_spec = mesh_mod.rain_detect(run, idx)
    spec = SPECS[1 if rain_spec else 0]
    textures = []
    for cam in CAMERAS:
        textures.append(np.asarray(Image.open(os.path.join(
            mesh_mod.DATA, run, f"frame_{idx:06d}", f"{cam}.png"))
            .convert("RGB")))
    levels = make_mips(textures)
    renderer = FragRenderer()
    t0 = time.perf_counter()
    keys, agg, n_past = integrate(run, idx, spec)
    ms_integrate = (time.perf_counter() - t0) * 1000
    raws, holes, cov, nvox, ms_arm = {}, {}, {}, {}, {}
    raws[BASE], holes[BASE] = tri, hole0
    cov[BASE] = round(float((~hole0).mean()), 4)
    for arm in ARMS[1:]:
        t0 = time.perf_counter()
        raw_t, hole_t, n_used = render_tsdf(renderer, keys, agg, arm,
                                            textures, levels, spec)
        if arm == "tsdf8_holeonly":
            raw = tri.copy()
            fill = hole0 & ~hole_t
            raw[fill] = raw_t[fill]
            hole = hole0 & hole_t
        else:
            raw, hole = raw_t, hole_t
        raws[arm], holes[arm] = raw, hole
        cov[arm] = round(float((~hole).mean()), 4)
        nvox[arm] = int(n_used)
        ms_arm[arm] = round((time.perf_counter() - t0) * 1000, 1)
    res, bands, gaps = {}, {}, {}
    for arm in ARMS:
        raw, hole = raws[arm], holes[arm]
        if arm == BASE:
            img = base_pre
        else:
            img = hybrid_poisson(raw, hole, g)
        final = apply_ego(img)
        res[arm] = metrics(final, gt, hole0)
        gaps[arm] = round(boundary_gap(final, raw, hole), 3) \
            if hole.any() else 0.0
        bands[arm] = {b: {"ssim": float(ssim_gray(
            final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
            "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
            for b, (y0, y1) in BANDS.items()}
        if pid in REP or run == "town10_disp":
            os.makedirs(IMG, exist_ok=True)
            Image.fromarray(final).save(
                os.path.join(IMG, f"{pid}_{arm}.png"))
            Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
    row = {"id": pid, "run": run, "index": idx,
           "rain_spec": bool(rain_spec), "n_past": n_past,
           "arms": res, "bands": bands, "boundary_gap": gaps,
           "coverage": cov, "nvox": nvox,
           "ms_integrate": round(ms_integrate, 1), "ms_arm": ms_arm}
    print(pid, {a: res[a]["ssim_gt"] for a in ARMS}, "cov", cov,
          flush=True)
    return row


def aggregate(rows):
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
        "val29": lambda r: (r["run"], r["index"]) in set(VAL29),
    }
    out = {}
    for key, pred in subsets.items():
        sub = [r for r in rows if pred(r)]
        if not sub:
            continue
        a_out = {}
        for a in ARMS:
            a_out[a] = {k: round(float(np.mean(
                [r["arms"][a][k] for r in sub])), 4)
                for k in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                          "hist_corr_gt", "hole_psnr", "hole_mae")}
            a_out[a]["boundary_gap"] = round(float(np.mean(
                [r["boundary_gap"][a] for r in sub])), 3)
            a_out[a]["coverage"] = round(float(np.mean(
                [r["coverage"][a] for r in sub])), 4)
            a_out[a]["bands"] = {b: {
                "ssim": round(float(np.mean(
                    [r["bands"][a][b]["ssim"] for r in sub])), 4),
                "edge_f1": round(float(np.mean(
                    [r["bands"][a][b]["edge_f1"] for r in sub])), 4)}
                for b in BANDS}
            a_out[a]["wins_vs_base"] = int(sum(
                1 for r in sub
                if r["arms"][a]["ssim_gt"] > r["arms"][BASE]["ssim_gt"]))
        base = a_out[BASE]["ssim_gt"]
        for a in ARMS:
            a_out[a]["delta_vs_base"] = round(a_out[a]["ssim_gt"] - base, 4)
            a_out[a]["edge_retention"] = round(
                a_out[a]["edge_f1_gt"] / a_out[BASE]["edge_f1_gt"], 4)
        out[key] = {"n": len(sub), "arms": a_out}
    return out


def label(im, text):
    pil = Image.fromarray(im.copy())
    dr = ImageDraw.Draw(pil)
    dr.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    dr.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def make_media(best):
    rows = []
    for pid in REP:
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png")))
        base = np.asarray(Image.open(os.path.join(IMG, f"{pid}_base.png")))
        cand = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{best}.png")))
        rows.append(np.hstack([label(gt, "GT"), label(base, "pixtex base"),
                               label(cand, best)]))
    sheet = os.path.join(OUT, f"tsdf_contact_gt_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    rows = []
    for pid in REP:
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png")))
        base = np.asarray(Image.open(os.path.join(IMG, f"{pid}_base.png")))
        cand = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{best}.png")))
        crop = lambda im: np.asarray(Image.fromarray(im[216:])
                                     .resize((768, 432), Image.NEAREST))
        rows.append(np.hstack([label(crop(gt), "GT zoom"),
                               label(crop(base), "base zoom"),
                               label(crop(cand), best + " zoom")]))
    zsheet = os.path.join(OUT, f"tsdf_contact_zoom_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(zsheet, quality=90)
    fdir = os.path.join(OUT, f"tsdf_frames_{best}")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png")))
        im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{best}.png")))
        pair = np.hstack([label(gt, "GT"), label(im, best)])
        pair = np.asarray(Image.fromarray(pair).resize(
            (1024, 288), Image.LANCZOS))
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(OUT, f"tsdf_gt_vs_{best}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", video],
        check=True, capture_output=True)
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,pix_fmt,"
         "avg_frame_rate,nb_frames", "-of", "json", video], text=True)
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", video,
                          "-f", "null", "-"], capture_output=True,
                         text=True)
    return {"contact": sheet, "zoom": zsheet, "video": video,
            "ffprobe": json.loads(probe),
            "decode_ok": dec.returncode == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seen, jobs = set(), []
    for run, idx in EVAL15 + DISP + VAL29:
        if (run, idx) not in seen:
            seen.add((run, idx)); jobs.append((run, idx))
    if args.smoke:
        jobs = jobs[:2]
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        rows = list(pool.imap(process_frame, jobs))
    agg = aggregate(rows) if not args.smoke else {}
    best = None
    if agg:
        best = max(ARMS[1:], key=lambda a: agg["eval15"]["arms"][a]
                   ["ssim_gt"])
    media = make_media(best) if best else {}
    summary = {
        "condition": ("depth-sensor mode, fisheye4 RGB1920x1080 + depth "
                      "960x540 depth-only no semantic GT, Model3 ego, "
                      "GT rear8m up5m, eval 768x432, sub2 recollected, "
                      "eval15/clear9/rain6/disp50/val29 = 94 frames"),
        "experiment": ("O TSDF past-frame fusion part: own voxel TSDF "
                       "(0.1m voxel, 0.3m truncation, surface voxel "
                       "splat extraction), pixel trilinear texture from "
                       "current photos, hybrid G fill + poisson30 + ego "
                       "identical to baseline"),
        "arms": ARMS, "voxel_m": VOX, "trunc_m": TRUNC,
        "baseline_reference": {"eval15": 0.6746, "disp50": 0.6632,
                               "val29": 0.7080, "edge15": 0.5233},
        "best_arm_by_eval15": best, "agg": agg, "media": media,
        "rows": rows}
    name = "summary_smoke.json" if args.smoke else "summary.json"
    json.dump(summary, open(os.path.join(OUT, name), "w"),
              ensure_ascii=False, indent=1)
    print("DONE best", best, flush=True)
    if agg:
        for k, v in agg.items():
            print(k, {a: (v["arms"][a]["ssim_gt"],
                          v["arms"][a]["delta_vs_base"],
                          v["arms"][a]["edge_f1_gt"],
                          v["arms"][a]["coverage"]) for a in ARMS},
                  flush=True)


if __name__ == "__main__":
    main()
