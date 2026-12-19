#!/usr/bin/env python3
"""추출 Model3 표면 질감 개선 (로컬 개인 연구용, 에셋 GitHub 업로드 금지).

이전 버전 얼룩 원인: cluster()의 np.unique(np.sort(faces))가 삼각형 winding을
파괴해 뒷면 제거가 무작위로 동작, 내부/어두운 면이 점처럼 비침.
개선:
 1) winding 보존 중복 제거
 2) 클러스터 키에 노멀 양자화 포함 (날카로운 모서리/얇은 패널 병합 방지)
 3) 정점별 베이스 색 = 재질 색 x 텍스처 샘플(TEXCOORD_0, wrap, bilinear)
    x 정점색(_UE_COLOR_0, 전부 흰색이라 무영향 확인)
    Normal/Roughness 맵이 baseColor로 잘못 연결된 경우는 샘플링 제외
같은 7쌍, 무시맨틱 geo_both + soft r2 배경, ego만 교체.
"""
import json, math, os, struct, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.expanduser("~/carla-work"))
os.chdir(os.path.expanduser("~/carla-work"))

from geo_da3 import image_metrics
from geo_ego import draw_ego_v2, ego_mask, SUN
from geo_nosem import Da3DepthMode, collect_variant
from geo_reproject import draw_ego, fill_holes_nearest, project_gt, GT_POS
from geo_splat import edge_f1, splat_soft

W, H = 768, 432
BASE = os.path.expanduser("~/carla-work/model3-extract")
PARTS = {
    "SM_Model3_Body": (0, 0, 0),
    "SM_Model3_DoorFL": (0.90, -0.74, 0.75),
    "SM_Model3_DoorFR": (0.90, 0.74, 0.75),
    "SM_Model3_DoorRL": (-0.15, -0.78, 0.78),
    "SM_Model3_DoorRR": (-0.15, 0.78, 0.78),
    "SM_Model3_Hood": (1.14, 0, 0.91),
    "SM_Model3_Trunk": (-1.60, 0, 1.03),
    "SM_Model3_WheelFL": (1.4375, -0.79, 0.33625),
    "SM_Model3_WheelFR": (1.4375, 0.79, 0.33625),
    "SM_Model3_WheelRL": (-1.4375, -0.79, 0.33625),
    "SM_Model3_WheelRR": (-1.4375, 0.79, 0.33625),
    "SM_Model3_CaliperFL": (1.4375, -0.79, 0.33625),
    "SM_Model3_CaliperFR": (1.4375, 0.79, 0.33625),
    "SM_Model3_CaliperRL": (-1.4375, -0.79, 0.33625),
    "SM_Model3_CaliperRR": (-1.4375, 0.79, 0.33625),
}

def srgb(c):
    c = np.clip(np.array(c, dtype=float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1/2.4) - 0.055) * 255

def mat_info(name):
    """(base RGB 0-255, alpha, spec_strength, spec_power, diffuse_texture_name|None)"""
    path = os.path.join(BASE, "materials", name + ".json")
    cols, scalars, alpha, tex = {}, {}, 1.0, None
    if os.path.exists(path):
        d = json.load(open(path))
        cols, scalars = d.get("Colors", {}), d.get("Scalars", {})
        if d.get("IsTranslucent"):
            alpha = float(scalars.get("Opacity", 0.4))
        for key, val in d.get("Textures", {}).items():
            tn = val.get("ObjectName", "").split("'")[1] if "'" in val.get("ObjectName", "") else key
            if "Normal" in tn or "Roughness" in tn:
                continue
            if key == "PM_Diffuse" or tex is None:
                tex = tn
    rough = float(scalars.get("Roughness", 0.4))
    ss = float(np.clip(0.55 - rough * 0.5, 0.05, 0.6))
    sp = float(np.clip(60.0 * (1.0 - rough) ** 2 + 6, 6, 60))
    if "glass" in name.lower():
        alpha = max(alpha, 0.82)  # GT 유리 틴트에 맞춤 (실내 비침 억제)
    for key in ("Base Color", "LightColor", "SurfaceTint"):
        if key in cols:
            c = cols[key]
            return srgb([c["R"], c["G"], c["B"]]), alpha, ss, sp, tex
    n = name.lower()
    rules = [
        (("glass",), (43, 51, 56), max(alpha, 0.55) if alpha < 1 else 0.6, 0.9, 60),
        (("breaklight", "tembus_red", "satin_red", "rear_light"), (150, 20, 25), 1, 0.5, 40),
        (("indicator",), (200, 120, 30), 1, 0.5, 40),
        (("foglight", "front_position", "front_light", "light_night", "reverse"), (210, 215, 220), 1, 0.5, 40),
        (("hitam", "just_black", "front_black", "black_lights", "belt", "seal", "undertray", "wheeliner", "wheelliner"), (22, 22, 24), 1, 0.1, 16),
        (("rubber", "sidewall", "velvet", "raisedrubber", "wheels"), (28, 28, 30), 1, 0.08, 12),
        (("hub", "rotor", "aluminium", "chrome", "hat"), (150, 155, 160), 1, 0.4, 32),
        (("caliper",), (120, 30, 30), 1, 0.3, 24),
        (("paint", "chassis", "putih", "platnomor"), (233, 236, 240), 1, 0.35, 28),
        (("seat", "carpet", "headliner", "interior"), (90, 90, 95), 1, 0.05, 8),
        (("plastic", "suspensi", "movsteer", "dvorright", "pantulans", "mirror", "lcd", "buttons", "cameralens", "darkthread", "reflector", "valve"), (45, 47, 50), 1, 0.15, 16),
    ]
    for keys, col, a, s2, p2 in rules:
        if any(k in n for k in keys):
            return np.array(col, dtype=float), a, s2, p2, tex
    return np.array([110., 112, 115]), alpha, 0.2, 20.0, tex

_tex_cache = {}
def sample_texture(tex_name, uv):
    """uv (N,2) wrap bilinear 샘플, RGB float 0-255. 없으면 None."""
    if not tex_name:
        return None
    if tex_name not in _tex_cache:
        p = os.path.join(BASE, "textures", tex_name + ".png")
        _tex_cache[tex_name] = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) \
            if os.path.exists(p) else None
    img = _tex_cache[tex_name]
    if img is None:
        return None
    h, w = img.shape[:2]
    u = np.mod(uv[:, 0], 1.0) * w - 0.5
    v = np.mod(uv[:, 1], 1.0) * h - 0.5
    x0 = np.floor(u).astype(np.int64); y0 = np.floor(v).astype(np.int64)
    fx = (u - x0)[:, None]; fy = (v - y0)[:, None]
    x0m, x1m = np.mod(x0, w), np.mod(x0 + 1, w)
    y0m, y1m = np.mod(y0, h), np.mod(y0 + 1, h)
    top = img[y0m, x0m] * (1 - fx) + img[y0m, x1m] * fx
    bot = img[y1m, x0m] * (1 - fx) + img[y1m, x1m] * fx
    return top * (1 - fy) + bot * fy

def load_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    clen, _ = struct.unpack_from("<II", data, 12)
    js = json.loads(data[20:20+clen])
    off = 20 + clen
    blen, _ = struct.unpack_from("<II", data, off)
    binbuf = data[off+8:off+8+blen]
    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride")
        if stride and stride != np.dtype(dt).itemsize * ncomp:
            raw = np.frombuffer(binbuf, dtype=dt, offset=start)
            arr = np.lib.stride_tricks.as_strided(
                raw, shape=(a["count"], ncomp),
                strides=(stride, np.dtype(dt).itemsize))
            return np.array(arr).reshape(a["count"], ncomp) if ncomp > 1 else np.array(arr).reshape(-1)
        arr = np.frombuffer(binbuf, dtype=dt, count=a["count"]*ncomp, offset=start)
        return arr.reshape(a["count"], ncomp) if ncomp > 1 else arr
    prims = []
    for mesh in js.get("meshes", []):
        for prim in mesh["primitives"]:
            at = prim["attributes"]
            pos = acc(at["POSITION"]).astype(np.float64)
            nrm = acc(at["NORMAL"]).astype(np.float64) if "NORMAL" in at else np.zeros_like(pos)
            uv = acc(at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else np.zeros((len(pos), 2))
            vc = acc(at["_UE_COLOR_0"]).astype(np.float64) / 255.0 if "_UE_COLOR_0" in at \
                else np.ones((len(pos), 4))
            idx = acc(prim["indices"]).astype(np.int64).reshape(-1, 3)
            mat = js["materials"][prim["material"]]["name"] if "material" in prim else "none"
            # GLB baseColorTexture (Normal/Roughness 오연결 제외)
            glb_tex = None
            if "material" in prim:
                bct = js["materials"][prim["material"]].get("pbrMetallicRoughness", {}).get("baseColorTexture")
                if bct is not None:
                    src = js["textures"][bct["index"]]["source"]
                    glb_tex = js["images"][src].get("name")
                    if glb_tex and ("Normal" in glb_tex or "Roughness" in glb_tex):
                        glb_tex = None
            prims.append((pos, idx, mat, nrm, uv, vc, glb_tex))
    return prims

def cluster(pos, faces, grid, nrm, vcol):
    """정점 클러스터링 단순화. winding 보존, 노멀 양자화를 키에 포함."""
    key_pos = np.round(pos / grid).astype(np.int64)
    key_nrm = np.round(np.clip(nrm, -1, 1) * 2).astype(np.int64)
    key = np.concatenate([key_pos, key_nrm], axis=1)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    new_pos = np.zeros((len(uk), 3)); np.add.at(new_pos, inv, pos); new_pos /= cnt[:, None]
    new_nrm = np.zeros((len(uk), 3)); np.add.at(new_nrm, inv, nrm)
    ln = np.linalg.norm(new_nrm, axis=1, keepdims=True)
    new_nrm = new_nrm / np.maximum(ln, 1e-12)
    new_col = np.zeros((len(uk), 3)); np.add.at(new_col, inv, vcol); new_col /= cnt[:, None]
    nf = inv[faces]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[ok]
    # 중복 제거하되 첫 등장 winding 유지 (이전 버전 버그 수정)
    _, first = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)
    nf = nf[np.sort(first)]
    return new_pos, nf, new_nrm, new_col

def build_parts(grid=0.004):
    parts = []
    total_raw = total_dec = tex_prims = 0
    for name, offset in PARTS.items():
        prims = load_glb(os.path.join(BASE, "meshes", name + ".glb"))
        for pos, faces, mat, nrm, uv, vc, glb_tex in prims:
            total_raw += len(faces)
            ego = np.stack([pos[:, 0], pos[:, 2], pos[:, 1]], axis=1) + np.array(offset)
            ego_nrm = np.stack([nrm[:, 0], nrm[:, 2], nrm[:, 1]], axis=1)
            faces = faces[:, ::-1]
            base, alpha, ss, sp, json_tex = mat_info(mat)
            tex_name = json_tex or glb_tex
            sampled = sample_texture(tex_name, uv)
            if sampled is not None:
                tex_prims += 1
                # 텍스처가 색을 들고 있으면 재질 색과 곱하지 않고 텍스처 우선,
                # 단 재질 색이 명시된 경우(흰색 타일 등)는 곱셈이 안전
                vcol = sampled * (base[None, :] / 255.0) if np.max(base) < 250 else sampled
            else:
                vcol = np.tile(base[None, :], (len(pos), 1))
            vcol = vcol * vc[:, :3]
            ego, faces, ego_nrm, vcol = cluster(ego, faces, grid, ego_nrm, vcol)
            if len(faces) == 0:
                continue
            total_dec += len(faces)
            parts.append((ego, faces, vcol, alpha, ss, sp, ego_nrm, mat))
        print(name, "prims", len(prims), flush=True)
    print("tris raw", total_raw, "decimated", total_dec, "parts", len(parts),
          "texture-sampled prims", tex_prims, flush=True)
    return parts

def shade(verts, normals, base_arr, ss, sp):
    view = GT_POS[None, :] - verts
    view = view / np.linalg.norm(view, axis=1, keepdims=True)
    diff = np.clip(normals @ SUN, 0.0, 1.0)
    half = SUN[None, :] + view
    half = half / np.linalg.norm(half, axis=1, keepdims=True)
    spec = np.clip(np.sum(normals * half, axis=1), 0.0, 1.0) ** sp
    sky = 0.10 * np.clip(normals[:, 2], 0.0, 1.0)
    light = 0.46 + 0.62 * diff + sky
    col = base_arr * light[:, None] + 255.0 * ss * spec[:, None]
    return np.clip(col, 0, 255)

def rasterize_torch(parts, width, height):
    import torch
    dev = "cuda"
    all_v, all_f, all_c, all_a, all_b = [], [], [], [], []
    voff = 0
    for verts, faces, vcol, alpha, ss, sp, normals, mat in parts:
        all_v.append(verts); all_c.append(shade(verts, normals, vcol, ss, sp))
        all_f.append(faces + voff)
        all_a.append(np.full(len(faces), alpha))
        ml = mat.lower()
        bias = -0.03 if "paint" in ml else -0.02 if "putih" in ml else -0.025 if "light" in ml or "tembus" in ml else 0.0
        all_b.append(np.full(len(faces), bias))
        voff += len(verts)
    V = np.concatenate(all_v); C = np.concatenate(all_c)
    F = np.concatenate(all_f); A = np.concatenate(all_a); B = np.concatenate(all_b)
    uv, depth, valid = project_gt(V, width, height)
    tri_uv = uv[F]; tri_d = depth[F]; tri_c = C[F]
    ok = valid[F].all(axis=1) & (tri_d > 0.5).all(axis=1)
    tri_uv, tri_d, tri_c, A, B = tri_uv[ok], tri_d[ok], tri_c[ok], A[ok], B[ok]
    tri_v = V[F][ok]
    fn = np.cross(tri_v[:, 1]-tri_v[:, 0], tri_v[:, 2]-tri_v[:, 0])
    cent = tri_v.mean(axis=1)
    facing = np.sum(fn * (GT_POS[None, :] - cent), axis=1) > 0
    keep = facing | (A < 0.99)
    tri_uv, tri_d, tri_c, A, B = tri_uv[keep], tri_d[keep], tri_c[keep], A[keep], B[keep]
    print("raster tris", len(tri_uv), flush=True)
    img = torch.zeros((height, width, 3), device=dev)
    zbuf = torch.full((height, width), float("inf"), device=dev)
    alpha_img = torch.zeros((height, width), device=dev)
    for transparent in (False, True):
        sel = (A < 0.99) if transparent else (A >= 0.99)
        if not sel.any():
            continue
        t_uv = torch.tensor(tri_uv[sel], dtype=torch.float32, device=dev)
        t_d = torch.tensor(tri_d[sel], dtype=torch.float32, device=dev)
        t_c = torch.tensor(tri_c[sel], dtype=torch.float32, device=dev)
        t_a = torch.tensor(A[sel], dtype=torch.float32, device=dev)
        t_b = torch.tensor(B[sel], dtype=torch.float32, device=dev)
        order = torch.argsort(t_d.mean(dim=1), descending=True)
        t_uv, t_d, t_c, t_a, t_b = t_uv[order], t_d[order], t_c[order], t_a[order], t_b[order]
        CH = 3000
        for s in range(0, len(t_uv), CH):
            uv_c, d_c, c_c, a_c, b_c = t_uv[s:s+CH], t_d[s:s+CH], t_c[s:s+CH], t_a[s:s+CH], t_b[s:s+CH]
            lo = torch.floor(uv_c.min(dim=1).values).long()
            hi = torch.ceil(uv_c.max(dim=1).values).long()
            lo[:, 0] = lo[:, 0].clamp(0, width-1); hi[:, 0] = hi[:, 0].clamp(0, width-1)
            lo[:, 1] = lo[:, 1].clamp(0, height-1); hi[:, 1] = hi[:, 1].clamp(0, height-1)
            bw = (hi[:, 0]-lo[:, 0]+1).clamp(min=0)
            bh = (hi[:, 1]-lo[:, 1]+1).clamp(min=0)
            cnt = bw*bh
            tot = int(cnt.sum())
            if tot == 0:
                continue
            tid = torch.repeat_interleave(torch.arange(len(uv_c), device=dev), cnt)
            starts = torch.zeros(len(uv_c), dtype=torch.long, device=dev)
            starts[1:] = torch.cumsum(cnt, 0)[:-1]
            local = torch.arange(tot, device=dev) - starts[tid]
            px = (lo[tid, 0] + local % bw[tid].clamp(min=1)).float()
            py = (lo[tid, 1] + local // bw[tid].clamp(min=1)).float()
            a_, b_, c_ = uv_c[tid, 0], uv_c[tid, 1], uv_c[tid, 2]
            den = (b_[:, 1]-c_[:, 1])*(a_[:, 0]-c_[:, 0]) + (c_[:, 0]-b_[:, 0])*(a_[:, 1]-c_[:, 1])
            good = den.abs() > 1e-9
            den_s = torch.where(good, den, torch.ones_like(den))
            w0 = ((b_[:, 1]-c_[:, 1])*(px-c_[:, 0]) + (c_[:, 0]-b_[:, 0])*(py-c_[:, 1])) / den_s
            w1 = ((c_[:, 1]-a_[:, 1])*(px-c_[:, 0]) + (a_[:, 0]-c_[:, 0])*(py-c_[:, 1])) / den_s
            w2 = 1 - w0 - w1
            inside = good & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue
            tid = tid[inside]
            px, py = px[inside].long(), py[inside].long()
            w0, w1, w2 = w0[inside], w1[inside], w2[inside]
            inv = 1.0 / d_c[tid]
            iw = w0*inv[:, 0] + w1*inv[:, 1] + w2*inv[:, 2]
            dep = 1.0 / iw.clamp(min=1e-9) + b_c[tid]
            pw = torch.stack([w0*inv[:, 0], w1*inv[:, 1], w2*inv[:, 2]], dim=1) / iw[:, None]
            col = (pw[:, :, None] * c_c[tid]).sum(dim=1)
            lin = py * width + px
            al = a_c[tid]
            srt = torch.argsort(dep, stable=True)
            lin, dep, col, al = lin[srt], dep[srt], col[srt], al[srt]
            srt = torch.argsort(lin, stable=True)
            lin, dep, col, al = lin[srt], dep[srt], col[srt], al[srt]
            first = torch.ones(len(lin), dtype=torch.bool, device=dev)
            first[1:] = lin[1:] != lin[:-1]
            lin, dep, col, al = lin[first], dep[first], col[first], al[first]
            if not transparent:
                front = dep < zbuf.view(-1)[lin]
                lin, dep, col = lin[front], dep[front], col[front]
                img.view(-1, 3)[lin] = col
                zbuf.view(-1)[lin] = dep
                alpha_img.view(-1)[lin] = 1.0
            else:
                front = dep < zbuf.view(-1)[lin]
                lin, dep, col, al = lin[front], dep[front], col[front], al[front]
                if len(lin):
                    cur = img.view(-1, 3)[lin]
                    img.view(-1, 3)[lin] = col * al[:, None] + cur * (1 - al[:, None])
                    alpha_img.view(-1)[lin] = torch.maximum(alpha_img.view(-1)[lin], al)
    return (img.cpu().numpy(), zbuf.cpu().numpy(), alpha_img.cpu().numpy())

def draw_extracted(parts, img, zbuf, supersample=2):
    height, width = img.shape[:2]
    ss = supersample
    color, depth, alpha = rasterize_torch(parts, width*ss, height*ss)
    bg_depth = np.repeat(np.repeat(zbuf, ss, axis=0), ss, axis=1)
    visible = (depth < bg_depth) & (alpha > 0)
    bg = np.repeat(np.repeat(img.astype(np.float64), ss, axis=0), ss, axis=1)
    a = np.where(visible, alpha, 0.0)[..., None]
    comp = color * a + bg * (1 - a)
    out = comp.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
    out = np.clip(out, 0, 255).astype(np.uint8)
    ego_depth = np.where(visible & (alpha > 0.5), depth, np.inf) \
        .reshape(height, ss, width, ss).min(axis=(1, 3))
    cov = (visible & (alpha > 0.5)).reshape(height, ss, width, ss).mean(axis=(1, 3))
    zb = zbuf.copy()
    upd = cov >= 0.5
    zb[upd] = np.minimum(zb[upd], ego_depth[upd].astype(zb.dtype))
    return out, zb

def main():
    out_dir = os.path.join(BASE, "ego-extracted-out2")
    os.makedirs(out_dir, exist_ok=True)
    parts = build_parts()
    mask = ego_mask(W, H)
    ys, xs = np.where(mask)
    pad = 36
    crop = (int(max(0, xs.min()-pad)), int(max(0, ys.min()-pad)),
            int(min(W, xs.max()+pad+1)), int(min(H, ys.max()+pad+1)))
    print("crop", crop, flush=True)
    import torch
    assert torch.cuda.is_available()
    da3 = Da3DepthMode(os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"), "geo")
    specs = [("town10_rain", 10), ("town10_rain", 320), ("town10_rain", 495),
             ("town12_clear", 55),
             ("town15_clear", 10), ("town15_clear", 260), ("town15_clear", 495)]
    backgrounds = []
    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        points, colors, gt_img, used, extra = collect_variant(
            os.path.expanduser("~/carla-work/geo-nosem-data"), run, index,
            {"geo": da3}, "geo_both")
        Image.fromarray(gt_img).save(os.path.join(out_dir, f"{pid}_target.png"))
        img, hole, zbuf = splat_soft(points, colors, 2.0)
        backgrounds.append((pid, gt_img, img, zbuf))
        print("bg", pid, flush=True)
    del da3
    torch.cuda.empty_cache()
    rows = []
    for pid, gt_img, img, zbuf in backgrounds:
        t0 = time.time()
        variants = {}
        im2, zb2 = draw_ego(img.copy(), zbuf.copy())
        variants["box"] = fill_holes_nearest(im2, ~np.isfinite(zb2))
        im2, zb2 = draw_ego_v2(img.copy(), zbuf.copy(), shadow=False)
        variants["mesh_noshadow"] = fill_holes_nearest(im2, ~np.isfinite(zb2))
        im2, zb2 = draw_extracted(parts, img.copy(), zbuf.copy())
        variants["extracted_v2"] = fill_holes_nearest(im2, ~np.isfinite(zb2))
        entry = {"id": pid, "variants": {}}
        for name, im in variants.items():
            Image.fromarray(im).save(os.path.join(out_dir, f"{pid}_{name}.png"))
            m = image_metrics(im, gt_img, im)
            m["edge_f1"] = round(edge_f1(im, gt_img), 4)
            x0, y0, x1, y1 = crop
            cm = image_metrics(im[y0:y1, x0:x1], gt_img[y0:y1, x0:x1], im[y0:y1, x0:x1])
            m["crop_ssim"] = cm["ssim_gt"]; m["crop_psnr"] = cm["psnr_gt"]
            entry["variants"][name] = m
        entry["elapsed_s"] = round(time.time()-t0, 1)
        rows.append(entry)
        print(pid, {k: (v["ssim_gt"], v["crop_ssim"], v["edge_f1"]) for k, v in entry["variants"].items()},
              entry["elapsed_s"], "s", flush=True)
        json.dump(rows, open(os.path.join(out_dir, "metrics.json"), "w"),
                  ensure_ascii=False, indent=2)
    for name in ("box", "mesh_noshadow", "extracted_v2"):
        for key in ("ssim_gt", "crop_ssim", "edge_f1"):
            vals = [r["variants"][name][key] for r in rows]
            print(name, key, round(float(np.mean(vals)), 4))

if __name__ == "__main__":
    main()
