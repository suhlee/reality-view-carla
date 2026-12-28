#!/usr/bin/env python3
"""서브2 O안 픽셀 텍스처 (2026-12-28, Lee 승인).

질문: 지금 O안 메시는 삼각형 꼭짓점에만 원본 사진 색을 입히고 면 안쪽은
색을 섞어(보간) 칠한다. 면 안쪽 출력 픽셀마다 원본 사진의 해당 위치
색을 직접 가져오면(픽셀 단위 UV 텍스처) 화면이 좋아지는가?

조건: 깊이센서 모드, 어안4 RGB 1920x1080 + 깊이센서 960x540(깊이만,
의미 정답 없음), Model3 자차 합성, 정답 뒤8m·위5m, 평가 768x432,
대표15/맑음9/비6/표시50/검증29 총 94장. 서브2 GPU는 다른 사용자
작업으로 VRAM 여유가 50% 미만이라 GPU를 쓰지 않고 CPU만 쓴다.

팔 (메시 기하·삼각형·구멍·채움은 전부 동일, 색 입히는 방식만 다름):
  base_poisson30   : 기존 캐시 꼭짓점 색 + 하이브리드 G + 포아송 ±30
                     (현재 최고 최종본 대표15 0.6637 재현 기준)
  vertex_rebuild   : 같은 메시를 다시 만들어 꼭짓점 색으로 렌더
                     (재구축이 캐시와 같은지 검증용)
  pixtex_nearest   : 출력 픽셀마다 원본 사진 최근접 픽셀 색
  pixtex_bilinear  : 원본 사진 쌍선형(주변 4픽셀 섞기) 샘플
  pixtex_trilinear : 밉맵(축소본 단계)까지 써서 먼 곳 앨리어싱(계단·
                     반짝임) 억제. 삼각형의 텍스처 면적/화면 면적으로
                     단계(LOD)를 정해 두 단계 섞기

전 팔 구멍은 하이브리드 G(구멍만 G 렌더)+포아송 ±30으로 마감하고
자차 합성은 마지막에 동일 적용한다. 관측 영역만의 PSNR/MAE(정답 대비,
채움·자차 전)도 기록해 텍스처 효과만 따로 본다.

판정: base_poisson30 대비 ΔSSIM, 윤곽, 구간별 SSIM, 관측 PSNR.
채택 게이트는 기존대로 조화 기준선(0.6591) 대비 Δ+0.01 등을 함께 표기.
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw
import cv2

ROOT = "/mnt/hdd/suhlee/o-pixel-texture-20261228"
PREV = "/mnt/hdd/suhlee/o-mesh-fill-20261228"
BOUND = "/mnt/hdd/suhlee/o-mesh-boundary-20261228"
HOLE = "/mnt/hdd/suhlee/o-hole-reduce-20261228"
OUT = os.path.join(ROOT, "out")
IMG = os.path.join(OUT, "img")
os.environ["G_ROOT"] = PREV
sys.path.insert(0, os.path.join(PREV, "code"))
sys.path.insert(0, os.path.join(BOUND, "code"))
sys.path.insert(0, os.path.join(HOLE, "code"))
sys.path.insert(0, os.path.expanduser("~/carla-work"))
from geo_depth_o_boundary_color import (  # noqa: E402
    EVAL15, DISP, VAL29, REP, BANDS, load, apply_ego, metrics,
    boundary_gap, PREV_HARMONIC)
from geo_depth_o_hole_reduce import hybrid_poisson  # noqa: E402
from sdxl_lora_train import ssim_gray, edge_f1  # noqa: E402

BASE = "base_poisson30"
ARMS = [BASE, "vertex_rebuild", "pixtex_nearest", "pixtex_bilinear",
        "pixtex_trilinear"]
# 메시 사양 (맑음, 비): 기존 mesh_cond와 동일
SPECS = (dict(stride=1, cut=0.05, accum=0, min_depth=2.0),
         dict(stride=1, cut=0.01, accum=0, min_depth=5.0))


def build_mesh_uv(mesh_mod, run, idx, spec):
    """build_mesh와 같은 기하 + 꼭짓점 UV(원본 사진 좌표)·삼각형 카메라·
    카메라별 원본 사진 반환. UV는 픽셀 중심 좌표계(u=열+0.5)."""
    Vs, Ts, Cs, UVs, TCs, off = [], [], [], [], [], 0
    textures = []
    for ci, cam in enumerate(mesh_mod.CAMERAS):
        verts, depth, valid, tex, ys, xs, (h, w) = mesh_mod.cam_grid(
            run, idx, cam, spec["stride"], spec["min_depth"])
        textures.append(tex)
        tris = mesh_mod.grid_tris(verts, depth, valid, spec["cut"],
                                  False, spec.get("max_edge"))
        if len(tris) == 0:
            continue
        flat = verts.reshape(-1, 3)
        th, tw = tex.shape[:2]
        ry = np.minimum((ys * th / h).astype(int), th - 1)
        rx = np.minimum((xs * tw / w).astype(int), tw - 1)
        col = tex[np.ix_(ry, rx)].reshape(-1, 3).astype(np.float32) / 255
        uu, vv = np.meshgrid(rx + 0.5, ry + 0.5)
        uv = np.stack([uu, vv], -1).reshape(-1, 2).astype(np.float32)
        Vs.append(flat.astype(np.float32))
        Ts.append(tris + off)
        Cs.append(col)
        UVs.append(uv)
        TCs.append(np.full(len(tris), ci, dtype=np.int64))
        off += len(flat)
    verts = np.concatenate(Vs); tris = np.concatenate(Ts)
    cols = np.concatenate(Cs); uvs = np.concatenate(UVs)
    tri_cam = np.concatenate(TCs)
    u, inv = np.unique(tris, return_inverse=True)
    return verts[u], inv.reshape(-1, 3), cols[u], uvs[u], tri_cam, textures


class FragRenderer:
    """기존 CPU 래스터라이저와 같은 수식. 색 대신 선택된 조각
    (픽셀, 원근 보정 가중치, 삼각형 번호, LOD)을 반환한다."""

    def __init__(self):
        import torch
        torch.set_num_threads(2)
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
        # LOD: 텍스처 면적/화면 면적의 제곱근 = 출력 픽셀당 텍셀 수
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


def shade_vertex(frag, tris, cols):
    import torch
    c = torch.as_tensor(cols, dtype=torch.float32)
    frag_col = (frag["pw"].unsqueeze(-1) * c[frag["t_kept"]]).sum(1)
    img = torch.zeros(432 * 768, 3)
    img[frag["pix"]] = frag_col
    hole = torch.ones(432 * 768, dtype=torch.bool)
    hole[frag["pix"]] = False
    raw = (img.reshape(432, 768, 3).clamp(0, 1) * 255).numpy().astype(np.uint8)
    return raw, hole.reshape(432, 768).numpy()


def frag_uv_cam(frag, uvs, tri_cam):
    import torch
    uv_t = torch.as_tensor(uvs, dtype=torch.float32)[frag["t_kept"]]
    uv = (frag["pw"].unsqueeze(-1) * uv_t).sum(1)  # (N,2) 원본 좌표
    cam = torch.as_tensor(tri_cam, dtype=torch.int64)[frag["tri"]]
    return uv, cam


def make_mips(textures):
    """카메라별 원본 + 축소본 3단계. 단계별 (4,H,W,3) uint8 배열."""
    levels = [np.stack(textures)]
    for _ in range(3):
        prev = levels[-1]
        levels.append(np.stack([
            cv2.resize(prev[i], (prev.shape[2] // 2, prev.shape[1] // 2),
                       interpolation=cv2.INTER_AREA)
            for i in range(prev.shape[0])]))
    return levels


def sample_nearest(level0, uv, cam):
    import torch
    tex = torch.as_tensor(level0)  # (4,H,W,3) uint8
    _, H, W, _ = level0.shape
    x = uv[:, 0].floor().long().clamp(0, W - 1)
    y = uv[:, 1].floor().long().clamp(0, H - 1)
    return tex[cam, y, x].float()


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


def sample_trilinear(levels, uv, cam, lod):
    import torch
    lod = lod.clamp(0, 3)
    l0 = lod.floor().long()
    frac = (lod - l0.float()).unsqueeze(-1)
    out = torch.zeros(len(uv), 3)
    for lv in range(4):
        m = l0 == lv
        if m.any():
            out[m] += sample_bilinear(levels[lv], uv[m], cam[m],
                                      scale=0.5 ** lv) * (1 - frac[m])
        m2 = (l0 + 1 == lv) & (frac.reshape(-1) > 0)
        if m2.any():
            out[m2] += sample_bilinear(levels[lv], uv[m2], cam[m2],
                                       scale=0.5 ** lv) * frac[m2]
    return out


def shade_pixtex(frag, hole, frag_col):
    import torch
    img = torch.zeros(432 * 768, 3)
    img[frag["pix"]] = frag_col.clamp(0, 255)
    raw = img.reshape(432, 768, 3).numpy().astype(np.uint8)
    return raw, hole


def obs_metrics(raw, gt, hole):
    sel = ~hole
    d = raw[sel].astype(np.float64) - gt[sel].astype(np.float64)
    mse = float((d ** 2).mean())
    return {"obs_psnr": round(10 * math.log10(255.0 ** 2 / max(mse, 1e-9)), 3),
            "obs_mae": round(float(np.abs(d).mean()), 3)}


def process_frame(job):
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    raw0, hole0, gt, g = load(pid, run, idx)
    rain = run == "town10_rain"
    import geo_depth_o_mesh as mesh_mod
    rain_spec = mesh_mod.rain_detect(run, idx)
    spec = SPECS[1 if rain_spec else 0]
    t0 = time.perf_counter()
    verts, tris, cols, uvs, tri_cam, textures = build_mesh_uv(
        mesh_mod, run, idx, spec)
    ms_build = (time.perf_counter() - t0) * 1000
    renderer = FragRenderer()
    t0 = time.perf_counter()
    frag = renderer.fragments(verts, tris, uvs)
    ms_frag = (time.perf_counter() - t0) * 1000
    raw_v, hole_v = shade_vertex(frag, tris, cols)
    hole_diff = float((hole_v != hole0).mean())
    uv, cam = frag_uv_cam(frag, uvs, tri_cam)
    levels = make_mips(textures)
    raws = {BASE: raw0, "vertex_rebuild": raw_v}
    ms_sample = {}
    for arm, fn in (
            ("pixtex_nearest",
             lambda: sample_nearest(levels[0], uv, cam)),
            ("pixtex_bilinear",
             lambda: sample_bilinear(levels[0], uv, cam)),
            ("pixtex_trilinear",
             lambda: sample_trilinear(levels, uv, cam, frag["lod"]))):
        t0 = time.perf_counter()
        raws[arm], _ = shade_pixtex(frag, hole_v, fn())
        ms_sample[arm] = round((time.perf_counter() - t0) * 1000, 1)
    res, bands, gaps, obs, ms = {}, {}, {}, {}, {}
    for arm in ARMS:
        t0 = time.perf_counter()
        raw = raws[arm]
        hole = hole0 if arm == BASE else hole_v
        img = hybrid_poisson(raw, hole, g)
        final = apply_ego(img)
        res[arm] = metrics(final, gt, hole0)
        gaps[arm] = round(boundary_gap(final, raw, hole), 3) \
            if hole.any() else 0.0
        obs[arm] = obs_metrics(raw, gt, hole)
        bands[arm] = {b: {"ssim": float(ssim_gray(
            final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
            "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
            for b, (y0, y1) in BANDS.items()}
        ms[arm] = round((time.perf_counter() - t0) * 1000, 1)
        if pid in REP or run == "town10_disp":
            os.makedirs(IMG, exist_ok=True)
            Image.fromarray(final).save(os.path.join(IMG, f"{pid}_{arm}.png"))
            Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
            Image.fromarray(raw).save(os.path.join(IMG, f"{pid}_{arm}_raw.png"))
    row = {"id": pid, "run": run, "index": idx, "rain": rain,
           "rain_spec": bool(rain_spec), "arms": res, "bands": bands,
           "boundary_gap": gaps, "obs": obs, "ms_fill_ego": ms,
           "ms_build": round(ms_build, 1), "ms_frag": round(ms_frag, 1),
           "ms_sample": ms_sample, "tris": int(len(tris)),
           "hole_frac": round(float(hole0.mean()), 4),
           "hole_diff_rebuild": round(hole_diff, 6),
           "lod_mean": round(float(frag["lod"].mean()), 3),
           "lod_p90": round(float(frag["lod"].quantile(0.9)), 3)}
    print(pid, "rain" if rain else "clear",
          {a: res[a]["ssim_gt"] for a in ARMS},
          "obs_psnr", {a: obs[a]["obs_psnr"] for a in ARMS},
          "hole_diff", row["hole_diff_rebuild"], flush=True)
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
            a_out[a]["obs_psnr"] = round(float(np.mean(
                [r["obs"][a]["obs_psnr"] for r in sub])), 3)
            a_out[a]["obs_mae"] = round(float(np.mean(
                [r["obs"][a]["obs_mae"] for r in sub])), 3)
            a_out[a]["boundary_gap"] = round(float(np.mean(
                [r["boundary_gap"][a] for r in sub])), 3)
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
            a_out[a]["delta_vs_prev_harmonic"] = round(
                a_out[a]["ssim_gt"] - PREV_HARMONIC[key], 4)
        out[key] = {"n": len(sub), "arms": a_out}
    return out


def label(im, text):
    pil = Image.fromarray(im.copy())
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, min(len(text) * 7 + 8, im.shape[1]), 16], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def make_contact(best):
    rows = []
    for pid in REP:
        cells = []
        for suffix in ["gt", BASE, best]:
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{suffix}.png"))
                            .convert("RGB").resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {suffix}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_gt_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    return sheet


def make_zoom_contact(best):
    """가까운 지면(아래 중앙) 확대: 텍스처 디테일 차이 확인용."""
    rows = []
    for pid in REP:
        cells = []
        for suffix in ["gt", BASE, best]:
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{suffix}.png"))
                            .convert("RGB"))[264:432, 192:576]
            im = np.asarray(Image.fromarray(im).resize(
                (512, 224), Image.NEAREST))
            cells.append(label(im, f"{pid} {suffix} zoom"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_zoom_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=90)
    return sheet


def make_video(arm):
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
    subprocess.run(["/usr/bin/ffmpeg", "-y", "-framerate", "10",
                    "-i", os.path.join(fdir, "%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("smoke", "full"), required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    frames = [EVAL15[0], EVAL15[6]] if args.stage == "smoke" \
        else EVAL15 + DISP + VAL29
    t_start = time.time()
    if args.workers > 1 and len(frames) > 2:
        import multiprocessing as mp
        with mp.Pool(args.workers) as pool:
            rows = pool.map(process_frame, frames)
    else:
        rows = [process_frame(f) for f in frames]
    agg = aggregate(rows)
    summary = {
        "condition": "fisheye4 RGB1920x1080+depth960x540 sensor, no semantic "
                     "GT, ego Model3, GT rear8m up5m, sub2 hires recollected "
                     "data; CPU only (sub2 GPU VRAM free <50% at start); "
                     "same mesh geometry/hole/fill all arms, only color "
                     "sampling differs (vertex vs per-pixel UV texture)",
        "experiment": "O mesh pixel-level UV texture on sub2",
        "stage": args.stage, "arms": ARMS,
        "prev_harmonic": PREV_HARMONIC,
        "eval_sec": round(time.time() - t_start, 1),
        "agg": agg, "rows": rows}
    path = os.path.join(OUT, f"summary_{args.stage}.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: {a: (v["arms"][a]["ssim_gt"],
                              v["arms"][a]["delta_vs_base"],
                              v["arms"][a]["edge_f1_gt"],
                              v["arms"][a]["obs_psnr"])
                          for a in ARMS} for k, v in agg.items()},
                     ensure_ascii=False), flush=True)
    if args.stage == "full":
        pix = [a for a in ARMS if a.startswith("pixtex")]
        best = max(pix, key=lambda a: agg["eval15"]["arms"][a]["ssim_gt"])
        print("best_pixtex", best, flush=True)
        print("media", make_contact(best), make_zoom_contact(best),
              make_video(best), make_video(BASE), flush=True)
    print("DONE", args.stage, path, flush=True)


if __name__ == "__main__":
    main()
