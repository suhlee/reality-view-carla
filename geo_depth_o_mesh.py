#!/usr/bin/env python3
"""서브1 O안 메시+텍스처 투영 상한 측정 (2026-12-28, Lee 지시).

깊이센서 조건: 어안 4대 RGB 1920x1080 + 깊이센서 960x540(깊이만,
시맨틱 GT 없음), ego Model3 합성, GT 뒤 8m·위 5m, 평가 768x432.
학습 없음. 깊이 격자를 삼각형 메시로 잇고(깊이 불연속에서 면 절단),
원본 RGB를 UV 텍스처로 투영해 Open3D(Filament, defaultUnlit)로 렌더.
후처리는 G안과 동일: 구멍 조화 채움 + 자차 불투명 합성.

팔(조건):
  mesh_s2_cur_c{cut}   : 격자 간격 2, 현재 프레임만, 절단 임계 cut
  mesh_s2_acc4_c{cut}  : + 과거 4장 지면(z<0.3) 메시 누적 (G안 누적과 같은 규칙)
  mesh_s1_cur_c{cut}   : 격자 간격 1(전 해상도), 현재만
절단 규칙: 삼각형 세 변 중 상대 깊이차 max|di-dj|/min(di,dj) > cut 이면 제거.
비교 기준: G안 조합 loss_alpha0+scale090 대표15 0.6605 (같은 평가 프레임).
게이트: G안 대비 ΔSSIM +0.01, 엣지 유지 >=80%(G안 엣지 0.2947 기준),
커버리지 >=0.85. 단 O안은 상한 측정이 목적이라 게이트 미달이어도
표현 방식의 천장으로 해석한다.

렌더러 검증(2026-12-28 실측): GT 카메라 투영이 기존 gsplat 규약과
일치(쿼드 bbox 대조), 텍스처 색은 선형으로 디코드돼 나오므로 렌더 후
sRGB 인코딩으로 되돌린다(단색 텍스처 200 -> 74 -> 인코딩 후 200).
UV는 u 좌우 반전, v=1이 이미지 상단(Open3D 규약, 실측).
배경은 자홍(255,0,255)으로 두고 구멍 마스크로 쓴다.
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_common as C
import geo_depth_ground_accum as GA
from geo_depth_common import DISP, EVAL15, REP, finish_eval, label
from da3_depth import CAMERAS, RIG, ground_range
from da3_multiview import decode_carla_depth
from geo_reproject import EGO_HALF
from sdxl_lora_train import ssim_gray, edge_f1

DATA = os.path.join(G_ROOT, "b-depth-data-1080")
OUT = os.path.join(G_ROOT, "out_o_mesh")
IMG = os.path.join(OUT, "img")
BANDS = {"far_top": (0, 144), "mid": (144, 288), "near_bottom": (288, 432)}
G_REF = {"eval15": 0.6605, "clear9": 0.6967, "rain6": 0.6063,
         "disp50": 0.6397, "val29": 0.6983, "edge15": 0.2947,
         "cov15": 0.9362, "far15": 0.5265}
for mod in (C, GA):
    mod.DATA = DATA


def val_frames():
    import geo_depth_g_fisheye1080 as F
    return F.val_from720()


def all_frames():
    return EVAL15 + DISP + val_frames()


def cam_grid(run, idx, cam, stride, min_depth=0.3):
    """한 카메라 깊이 격자 -> (verts HxWx3, depth HxW, valid HxW, tex RGB)."""
    fd = os.path.join(DATA, run, f"frame_{idx:06d}")
    depth = decode_carla_depth(np.asarray(Image.open(
        os.path.join(fd, f"{cam}_depth.png")).convert("RGB")))
    tex = np.asarray(Image.open(os.path.join(fd, f"{cam}.png"))
                     .convert("RGB"))
    h, w = depth.shape
    _t, theta, dirs = ground_range(cam, w, h)
    pts = (np.array(RIG[cam]["pos"])[None, None, :]
           + dirs * depth[..., None])
    valid = (np.isfinite(depth) & (depth > min_depth) & (depth < 80.0)
             & (theta <= math.radians(95.0)))
    valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
               & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
               & (pts[..., 2] < EGO_HALF[2]))
    sl = (slice(None, None, stride), slice(None, None, stride))
    return (pts[sl].astype(np.float64), depth[sl], valid[sl], tex,
            np.arange(0, h, stride), np.arange(0, w, stride), (h, w))


def grid_tris(verts, depth, valid, cut, ground_only=False, max_edge=None):
    """격자 -> 삼각형 인덱스(정점 평탄화 기준). 절단·유효·지면 규칙 적용."""
    H, W = depth.shape
    idx = np.arange(H * W).reshape(H, W)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    tris = np.stack([np.stack([a, b, d], -1),
                     np.stack([a, d, c], -1)]).reshape(-1, 3)
    dv = depth.reshape(-1)[tris]
    rel = (dv.max(1) - dv.min(1)) / np.maximum(dv.min(1), 1e-6)
    keep = rel <= cut
    keep &= valid.reshape(-1)[tris].all(1)
    if max_edge:
        ev = verts.reshape(-1, 3)[tris]
        elen = np.linalg.norm(ev[:, [0, 1, 2]] - ev[:, [1, 2, 0]], axis=2)
        keep &= elen.max(1) <= max_edge
    if ground_only:
        keep &= (verts.reshape(-1, 3)[tris][..., 2] < 0.3).all(1)
    return tris[keep]



def build_mesh(run, idx, stride, cut, accum_n, min_depth=0.3, max_edge=None):
    """병합 메시 (verts, tris, vertex_colors). 색은 원본 RGB에서 정점 위치 샘플."""
    frames = [(run, idx, None, False)]
    if accum_n:
        R_cur, t_cur = GA.pose(run, idx)
        for pi in GA.past_indices(run, idx, accum_n):
            R_p, t_p = GA.pose(run, pi)
            frames.append((run, pi, (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur)),
                           True))
    Vs, Ts, Cs, off = [], [], [], 0
    for frun, fidx, rel, ground_only in frames:
        for cam in CAMERAS:
            verts, depth, valid, tex, ys, xs, (h, w) = cam_grid(
                frun, fidx, cam, stride, min_depth)
            tris = grid_tris(verts, depth, valid, cut, ground_only, max_edge)
            if len(tris) == 0:
                continue
            flat = verts.reshape(-1, 3)
            if rel is not None:
                Rrel, trel = rel
                flat = flat @ Rrel.T + trel
                cent = flat[tris].mean(1)
                tris = tris[np.linalg.norm(cent[:, :2], axis=1) <= 30.0]
                if len(tris) == 0:
                    continue
            # RGB 1920x1080에서 깊이 격자 정점 위치 색 샘플 (텍스처 투영)
            th, tw = tex.shape[:2]
            ry = np.minimum((ys * th / h).astype(int), th - 1)
            rx = np.minimum((xs * tw / w).astype(int), tw - 1)
            col = tex[np.ix_(ry, rx)].reshape(-1, 3).astype(np.float32) / 255
            Vs.append(flat.astype(np.float32))
            Ts.append(tris + off)
            Cs.append(col)
            off += len(flat)
    verts = np.concatenate(Vs); tris = np.concatenate(Ts)
    cols = np.concatenate(Cs)
    u, inv = np.unique(tris, return_inverse=True)
    return verts[u], inv.reshape(-1, 3), cols[u]


class Renderer:
    """자체 GPU 삼각형 래스터라이저 (Open3D 렌더러가 ~50만 정점에서
    블랙으로 무너지고 깊이 이미지가 inf/nan이라 교체, 2026-12-28 실측).
    GT 카메라: 눈 (-8,0,5), pitch -25도, fx=fy=384, 768x432."""

    def __init__(self):
        import torch
        self.torch = torch
        p = math.radians(-25.0)
        self.f = np.array([math.cos(p), 0.0, math.sin(p)])
        self.rvec = np.array([0.0, 1.0, 0.0])
        self.u = np.cross(self.f, self.rvec)
        self.eye = np.array([-8.0, 0.0, 5.0])

    def render(self, verts, tris, cols):
        torch = self.torch
        dev = "cuda"
        v = torch.as_tensor(verts, device=dev, dtype=torch.float32)
        t = torch.as_tensor(tris, device=dev, dtype=torch.int64)
        c = torch.as_tensor(cols, device=dev, dtype=torch.float32)
        d = v - torch.as_tensor(self.eye, device=dev, dtype=torch.float32)
        f = torch.as_tensor(self.f, device=dev, dtype=torch.float32)
        rvec = torch.as_tensor(self.rvec, device=dev, dtype=torch.float32)
        uax = torch.as_tensor(self.u, device=dev, dtype=torch.float32)
        depth = d @ f
        pu = 384.0 + 384.0 * (d @ rvec) / depth.clamp(min=1e-6)
        pv = 216.0 - 384.0 * (d @ uax) / depth.clamp(min=1e-6)
        tri_depth = depth[t]
        keep = (tri_depth.min(1).values > 0.5)
        tu, tv = pu[t], pv[t]
        keep &= (tu.max(1).values >= 0) & (tu.min(1).values < 768)
        keep &= (tv.max(1).values >= 0) & (tv.min(1).values < 432)
        t, tu, tv, tri_depth = t[keep], tu[keep], tv[keep], tri_depth[keep]
        x0 = tu.min(1).values.floor().clamp(0, 767).long()
        x1 = tu.max(1).values.ceil().clamp(0, 767).long()
        y0 = tv.min(1).values.floor().clamp(0, 431).long()
        y1 = tv.max(1).values.ceil().clamp(0, 431).long()
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        area = bw * bh
        # 비정상 거대 삼각형(카메라 코앞) 제외: 화면 절반 초과 bbox
        ok = area <= 768 * 432 // 2
        t, tu, tv, tri_depth = t[ok], tu[ok], tv[ok], tri_depth[ok]
        x0, y0, bw, bh, area = x0[ok], y0[ok], bw[ok], bh[ok], area[ok]
        total = int(area.sum())
        tri_id = torch.repeat_interleave(
            torch.arange(len(t), device=dev), area)
        starts = torch.zeros(len(t), device=dev, dtype=torch.int64)
        starts[1:] = torch.cumsum(area, 0)[:-1]
        offs = torch.arange(total, device=dev) - starts[tri_id]
        px = x0[tri_id] + offs % bw[tri_id]
        py = y0[tri_id] + offs // bw[tri_id]
        # 무게중심 좌표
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
        # 원근 보정 보간
        inv_d = 1.0 / tri_depth[tri_id]
        pw = torch.stack([w0, w1, w2], 1) * inv_d
        pw = pw / pw.sum(1, keepdim=True)
        frag_depth = 1.0 / (pw * inv_d).sum(1)
        frag_col = (pw.unsqueeze(-1) * c[t[tri_id]]).sum(1)
        pix = py * 768 + px
        # 픽셀별 최근접: (pix, depth) 정렬 후 픽셀 첫 조각 선택
        order = torch.argsort(pix.double() * 1000.0
                              + frag_depth.double().clamp(max=999.0))
        pix_s = pix[order]
        first = torch.ones(len(pix_s), device=dev, dtype=torch.bool)
        first[1:] = pix_s[1:] != pix_s[:-1]
        sel = order[first]
        img = torch.zeros(432 * 768, 3, device=dev)
        img[pix[sel]] = frag_col[sel]
        hole = torch.ones(432 * 768, device=dev, dtype=torch.bool)
        hole[pix[sel]] = False
        raw = (img.reshape(432, 768, 3).clamp(0, 1) * 255) \
            .cpu().numpy().astype(np.uint8)
        return raw, hole.reshape(432, 768).cpu().numpy()


def load_gt(run, idx):
    return np.asarray(Image.open(os.path.join(
        DATA, run, f"frame_{idx:06d}", "gt.png")).convert("RGB")
        .resize((768, 432), Image.LANCZOS))


ARMS = {
    "mesh_s2_cur_c002": dict(stride=2, cut=0.02, accum=0),
    "mesh_s2_cur_c005": dict(stride=2, cut=0.05, accum=0),
    "mesh_s2_cur_c010": dict(stride=2, cut=0.10, accum=0),
    "mesh_s2_cur_c020": dict(stride=2, cut=0.20, accum=0),
    "mesh_s2_cur_c050": dict(stride=2, cut=0.50, accum=0),
    "mesh_s2_acc4_c005": dict(stride=2, cut=0.05, accum=4),
    "mesh_s2_acc4_c010": dict(stride=2, cut=0.10, accum=4),
    "mesh_s2_acc4_c020": dict(stride=2, cut=0.20, accum=4),
    "mesh_s2_acc4_c050": dict(stride=2, cut=0.50, accum=4),
    "mesh_s1_cur_c005": dict(stride=1, cut=0.05, accum=0),
    "mesh_s1_cur_c020": dict(stride=1, cut=0.20, accum=0),
    "mesh_s1_acc4_c005": dict(stride=1, cut=0.05, accum=4),
    "mesh_s1_acc4_c020": dict(stride=1, cut=0.20, accum=4),
    "mesh_s1_cur_c002": dict(stride=1, cut=0.02, accum=0),
    "mesh_s1_cur_c001": dict(stride=1, cut=0.01, accum=0),
    "mesh_s1_cur_c0005": dict(stride=1, cut=0.005, accum=0),
    "mesh_s2_cur_c001": dict(stride=2, cut=0.01, accum=0),
    "mesh_s1_cur_c005_edge02": dict(stride=1, cut=0.05, accum=0, max_edge=0.2),
    "mesh_s1_cur_c005_edge05": dict(stride=1, cut=0.05, accum=0, max_edge=0.5),
    "mesh_s1_cur_c005_edge10": dict(stride=1, cut=0.05, accum=0, max_edge=1.0),
    "mesh_s1_cur_c005_mind2": dict(stride=1, cut=0.05, accum=0, min_depth=2.0),
    "mesh_s1_cur_c005_mind5": dict(stride=1, cut=0.05, accum=0, min_depth=5.0),
    "mesh_s1_cur_c002_mind5": dict(stride=1, cut=0.02, accum=0, min_depth=5.0),
    "mesh_s1_cur_c001_mind5": dict(stride=1, cut=0.01, accum=0, min_depth=5.0),
    "mesh_s1_cur_c005_mind3": dict(stride=1, cut=0.05, accum=0, min_depth=3.0),
    "mesh_s1_cur_c005_mind4": dict(stride=1, cut=0.05, accum=0, min_depth=4.0),
    "mesh_s1_cur_c002_mind2": dict(stride=1, cut=0.02, accum=0, min_depth=2.0),
    "mesh_s1_cur_c010_mind5": dict(stride=1, cut=0.10, accum=0, min_depth=5.0),
    "mesh_s1_cur_c005_edge10_mind5": dict(stride=1, cut=0.05, accum=0, max_edge=1.0, min_depth=5.0),
    # 비 조건부: 맑음 mind2 / 비 c001+mind5 (기존 비 감지기 규칙)
    "mesh_cond": dict(cond=("mesh_s1_cur_c005_mind2",
                            "mesh_s1_cur_c001_mind5")),
}


def rain_detect(run, idx):
    """기존 G안 비 감지기: 채도 중앙값<=0.0440 & 밝기 중앙값>=0.3631."""
    sats, lums = [], []
    for cam in CAMERAS:
        im = Image.open(os.path.join(
            DATA, run, f"frame_{idx:06d}", f"{cam}.png")).convert("RGB") \
            .resize((320, 180), Image.BILINEAR)
        a = np.asarray(im).astype(np.float32) / 255.0
        lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        mx, mn = a.max(2), a.min(2)
        sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
        sats.append(np.percentile(sat, 50))
        lums.append(np.percentile(lum, 50))
    return bool(np.mean(sats) <= 0.04401169251650572
                and np.mean(lums) >= 0.3631)


def evaluate(frames, arm_names, renderer, save_arms=()):
    rows = []
    rep_ids = set(REP)
    for run, idx in frames:
        gt = load_gt(run, idx)
        res, cov, ms, tris_n, bands = {}, {}, {}, {}, {}
        for arm in arm_names:
            spec = ARMS[arm]
            if "cond" in spec:
                spec = ARMS[spec["cond"][1] if rain_detect(run, idx)
                            else spec["cond"][0]]
            t0 = time.perf_counter()
            verts, tris, cols = build_mesh(
                run, idx, spec["stride"], spec["cut"], spec["accum"],
                spec.get("min_depth", 0.3), spec.get("max_edge"))
            n_tri = len(tris)
            raw, hole = renderer.render(verts, tris, cols)
            final, m, c = finish_eval(raw, hole, gt)
            ms[arm] = round((time.perf_counter() - t0) * 1000, 1)
            res[arm], cov[arm], tris_n[arm] = m, c, n_tri
            bands[arm] = {b: {"ssim": float(ssim_gray(
                final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
                "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
                for b, (y0, y1) in BANDS.items()}
            pid = f"{run}_frame_{idx:06d}"
            if arm in save_arms and (pid in rep_ids or run == "town10_disp"):
                os.makedirs(IMG, exist_ok=True)
                Image.fromarray(final).save(os.path.join(
                    IMG, f"{pid}_{arm}.png"))
                Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": res, "coverage": cov,
                     "ms": ms, "tris": tris_n, "bands": bands})
        print(rows[-1]["id"],
              {a: round(res[a]["ssim_gt"], 4) for a in arm_names},
              flush=True)
    return rows


def aggregate_all(rows):
    val_keys = {(r, i) for r, i in val_frames()}
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
        "val29": lambda r: (r["run"], r["index"]) in val_keys,
    }
    out = {}
    for key, pred in subsets.items():
        sub = [r for r in rows if pred(r)]
        if not sub:
            continue
        arms = {}
        for a in sub[0]["arms"]:
            arms[a] = {
                k: round(float(np.mean([r["arms"][a][k] for r in sub])), 4)
                for k in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                          "hist_corr_gt")}
            arms[a]["coverage"] = round(float(np.mean(
                [r["coverage"][a] for r in sub])), 4)
            arms[a]["ms_median"] = round(float(np.median(
                [r["ms"][a] for r in sub])), 1)
            arms[a]["tris_mean"] = int(np.mean([r["tris"][a] for r in sub]))
            arms[a]["bands"] = {b: {
                "ssim": round(float(np.mean(
                    [r["bands"][a][b]["ssim"] for r in sub])), 4),
                "edge_f1": round(float(np.mean(
                    [r["bands"][a][b]["edge_f1"] for r in sub])), 4)}
                for b in BANDS}
            if key in G_REF:
                arms[a]["delta_vs_g"] = round(
                    arms[a]["ssim_gt"] - G_REF[key], 4)
        out[key] = {"n": len(sub), "arms": arms}
    return out


def make_media(arm):
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), (arm, arm)):
            im = np.asarray(Image.open(os.path.join(
                IMG, f"{pid}_{suffix}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_{arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    fdir = os.path.join(OUT, f"frames_{arm}")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{arm}.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{arm} {pid}")])
                        ).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
    subprocess.run([os.environ.get("FFMPEG", "/home/suhlee/carla-work/venv-sub/bin/ffmpeg"), "-y", "-framerate", "10", "-i",
                    os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return sheet, video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("smoke", "tune", "full"),
                    required=True)
    ap.add_argument("--arms", default="")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    renderer = Renderer()
    if args.stage == "smoke":
        frames, arms = EVAL15[:2], ["mesh_s2_cur_c005",
                                    "mesh_s2_acc4_c005"]
        save = tuple(arms)
    elif args.stage == "tune":
        frames = EVAL15
        arms = args.arms.split(",") if args.arms else [
            "mesh_s2_cur_c002", "mesh_s2_cur_c005", "mesh_s2_cur_c010",
            "mesh_s2_cur_c020", "mesh_s2_acc4_c005", "mesh_s2_acc4_c010"]
        save = ()
    else:
        frames = all_frames()
        arms = args.arms.split(",")
        save = tuple(arms)
    t0 = time.time()
    rows = evaluate(frames, arms, renderer, save_arms=save)
    agg = aggregate_all(rows)
    summary = {"condition": "fisheye4 RGB1920x1080+depth960x540 sensor, "
                            "no semantic GT, ego Model3, GT rear8m up5m, sub1",
               "experiment": "O mesh+texture projection upper bound, no training",
               "stage": args.stage, "arms": {a: ARMS[a] for a in arms},
               "g_ref_combo_alpha0_scale090": G_REF,
               "eval_sec": round(time.time() - t0, 1),
               "agg": agg, "rows": rows}
    path = os.path.join(OUT, f"summary_{args.stage}.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: {a: (v["arms"][a]["ssim_gt"],
                              v["arms"][a].get("delta_vs_g"),
                              v["arms"][a]["edge_f1_gt"],
                              v["arms"][a]["coverage"],
                              v["arms"][a]["ms_median"],
                              v["arms"][a]["tris_mean"])
                          for a in arms}
                      for k, v in agg.items()}, ensure_ascii=False),
          flush=True)
    if args.stage == "full":
        for arm in arms:
            print("media", make_media(arm), flush=True)
    print("DONE", args.stage, path, flush=True)


if __name__ == "__main__":
    main()
