#!/usr/bin/env python3
"""기하 재투영 + 확산 복구 (2026-12-18, Lee 결정).

4방향 RGBD(어안 RGB + 깊이 GT) 점구름을 융합해 GT 관전 시점
(뒤 8m, 높이 5m, pitch -25, fov 90)으로 기하 재투영한다.
관측된 픽셀은 확산 모델이 건드리지 않는다: 확산(SDXL img2img)은
구멍 마스크 안에서만 합성(composite)되므로, 관측된 교차로·차선을
지우거나 없는 차량을 만들 수 없는 구조다.

- 깊이는 CARLA depth_fisheye GT(광선 거리)를 쓴다. 실차 배포에서는
  DA3 등 추정 깊이로 교체해야 하며, 이 실험은 기하 상한에 가깝다.
- 시간 누적: 과거 프레임(기본 5프레임 간격 4장)의 정적 점만
  ego 자세로 현재 좌표계에 옮겨 가림 구멍을 메운다. 과거 동적
  물체(차량/보행자 시맨틱)는 제외해 잔상을 막는다.
- ego 차체는 점구름에서 제외하고 알려진 치수의 박스 모델로 그린다
  (Tesla Santa swap과 같은 방식).
- 확산 복구는 SDXL img2img(구멍을 최근접 색으로 채운 입력,
  strength 기본 0.35) 후보를 구멍 마스크(팽창+페더) 안에서만
  합성한다. 마스크 밖 픽셀은 재투영 원본과 바이트 단위로 같다.

사용법 (서버 venv-sdxl):
    python geo_reproject.py render --data-root ~/carla-work/geo-data \
        --pairs town15_clear:10,260,495 --out ~/carla-work/geo-out
    python geo_reproject.py repair --out ~/carla-work/geo-out \
        --model ~/carla-work/sdxl-base-1.0
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image

from da3_depth import CAMERAS, RIG, ground_range
from da3_multiview import decode_carla_depth
from sdxl_lora_train import INFER_RES, NEGATIVE, image_metrics

GT_POS = np.array([-8.0, 0.0, 5.0])
GT_PITCH, GT_YAW, GT_FOV = -25.0, 0.0, 90.0
DYNAMIC_TAGS = (12, 13, 14, 15, 16, 18, 19, 21)
EGO_HALF = (2.347, 0.925, 1.55)  # x, y, z 상한 (Model3 실측 기반)


# ---------- 순수 함수 (단위 테스트 대상) ----------

def ego_axes(pitch_deg, yaw_deg, roll_deg):
    """ego 로컬 축 (x전방, y오른쪽, z위) 단위벡터 3개 (월드 좌표계)."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    x = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y),
                  math.sin(p)])
    yv = np.array([-math.sin(y), math.cos(y), 0.0])
    z = np.cross(x, yv)
    if roll_deg:
        a = math.radians(roll_deg)
        yv, z = (math.cos(a) * yv + math.sin(a) * z,
                 -math.sin(a) * yv + math.cos(a) * z)
    return x, yv, z


def ego_matrix(meta):
    """meta -> (R (3,3) 로컬->월드, t (3,) 월드 위치)."""
    rot = meta["ego_rotation"]
    x, yv, z = ego_axes(rot["pitch"], rot["yaw"], rot["roll"])
    loc = meta["ego_location"]
    return np.stack([x, yv, z], axis=1), np.array(
        [loc["x"], loc["y"], loc["z"]], dtype=float)


def transform_points(points, meta_from, meta_to):
    """과거 ego 좌표계 점들을 현재 ego 좌표계로 옮긴다.

    float32 점은 결합 행렬 하나로 한 번만 곱한다. 기존 두 번의
    float64 곱과 차이는 최대 약 5e-6m로, 복셀·렌더 판정에
    영향이 없다 (2026-12-20 점구름 구성 최적화)."""
    r_from, t_from = ego_matrix(meta_from)
    r_to, t_to = ego_matrix(meta_to)
    if points.dtype == np.float32:
        matrix = (r_from.T @ r_to).astype(np.float32)
        offset = ((t_from - t_to) @ r_to).astype(np.float32)
        return points @ matrix + offset
    world = points @ r_from.T + t_from
    return (world - t_to) @ r_to


def project_gt(points, width=INFER_RES[0], height=INFER_RES[1]):
    """ego 좌표 점들 -> GT 관전 카메라 픽셀 uv, 깊이, 유효 마스크."""
    p, y = math.radians(GT_PITCH), math.radians(GT_YAW)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y),
                  math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    d = points - GT_POS
    depth = d @ f
    fx = (width / 2.0) / math.tan(math.radians(GT_FOV) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_px = width / 2.0 + fx * (d @ r) / depth
        v_px = height / 2.0 - fx * (d @ u) / depth
    valid = ((depth > 0.5) & (u_px >= -2) & (u_px <= width + 1)
             & (v_px >= -2) & (v_px <= height + 1))
    return np.stack([u_px, v_px], axis=1), depth, valid


def splat(points, colors, width=INFER_RES[0], height=INFER_RES[1]):
    """점구름을 GT 시점에 z-버퍼 스플랫한다.

    반환: RGB uint8 (구멍은 0), 구멍 마스크 bool, 깊이 버퍼.
    먼 점부터 그려 가까운 점이 덮는다. 스플랫 반경은 깊이에 따라
    0~2px (가까운 점이 성기게 찍히는 구멍 방지).
    """
    uv, depth, valid = project_gt(points, width, height)
    uv, depth, colors = uv[valid], depth[valid], colors[valid]
    order = np.argsort(-depth)  # 먼 것부터
    uv, depth, colors = uv[order], depth[order], colors[order]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    radius = np.clip(np.round(14.0 / np.maximum(depth, 1.0)), 0, 2).astype(int)
    base_u = np.round(uv[:, 0]).astype(int)
    base_v = np.round(uv[:, 1]).astype(int)
    for dv in range(-2, 3):
        for du in range(-2, 3):
            sel = radius >= max(abs(du), abs(dv))
            if not sel.any():
                continue
            uu, vv = base_u[sel] + du, base_v[sel] + dv
            ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            uu, vv = uu[ok], vv[ok]
            img[vv, uu] = colors[sel][ok]
            zbuf[vv, uu] = depth[sel][ok]
    hole = ~np.isfinite(zbuf)
    return img, hole, zbuf


def _box_triangles(center, size):
    """축 정렬 박스의 삼각형 12개 (정점 3개씩)."""
    cx, cy, cz = center
    hx, hy, hz = (s / 2.0 for s in size)
    v = [(cx + sx * hx, cy + sy * hy, cz + sz * hz)
         for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    # v index: sx*4 + sy*2 + sz (각 -1=0, +1=1)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in faces:
        tris.append((v[a], v[b], v[c]))
        tris.append((v[a], v[c], v[d]))
    return [np.array(t, dtype=float) for t in tris]


def draw_ego(img, zbuf, brightness=1.0):
    """알려진 치수의 ego 박스 모델(하부 차체+캐빈)을 z-버퍼에 그린다."""
    height, width = img.shape[:2]
    boxes = [
        # (중심, 크기, 기본색) 하부 차체 흰색, 캐빈 어두운 유리
        ((0.0, 0.0, 0.48), (4.694, 1.85, 0.96), (225, 228, 232)),
        ((-0.25, 0.0, 1.22), (2.7, 1.68, 0.56), (38, 48, 58)),
    ]
    light = np.array([-0.4, -0.3, 1.0])
    light = light / np.linalg.norm(light)
    for center, size, base in boxes:
        for tri in _box_triangles(center, size):
            uv, depth, valid = project_gt(tri, width, height)
            if not valid.all():
                continue
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n = np.linalg.norm(normal)
            if n < 1e-9:
                continue
            shade = 0.72 + 0.28 * abs(float(normal / n @ light))
            color = tuple(int(min(255, c * shade * brightness))
                      for c in base)
            u0 = max(0, int(math.floor(uv[:, 0].min())))
            u1 = min(width - 1, int(math.ceil(uv[:, 0].max())))
            v0 = max(0, int(math.floor(uv[:, 1].min())))
            v1 = min(height - 1, int(math.ceil(uv[:, 1].max())))
            if u1 < u0 or v1 < v0:
                continue
            us, vs = np.meshgrid(np.arange(u0, u1 + 1),
                                 np.arange(v0, v1 + 1))
            (ax, ay), (bx, by), (cx, cy) = uv
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-9:
                continue
            w0 = ((by - cy) * (us - cx) + (cx - bx) * (vs - cy)) / den
            w1 = ((cy - ay) * (us - cx) + (ax - cx) * (vs - cy)) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                continue
            dep = w0 * depth[0] + w1 * depth[1] + w2 * depth[2]
            sub_z = zbuf[v0:v1 + 1, u0:u1 + 1]
            closer = inside & (dep < sub_z)
            if not closer.any():
                continue
            sub_img = img[v0:v1 + 1, u0:u1 + 1]
            sub_img[closer] = color
            sub_z[closer] = dep[closer]
    return img, zbuf


def fill_holes_nearest(img, hole):
    """구멍을 가장 가까운 관측 색으로 채운다 (확산 입력용).

    BFS(너비 우선 탐색) 프론티어만 큐에 넣는다. 구멍에 닿지 않는
    관측 픽셀은 원래 구현에서도 아무것도 발견하지 못하므로,
    경계 관측 픽셀부터 시작해도 발견 순서와 결과가 정확히 같다.
    전체 픽셀 BFS 대비 구멍+경계만큼만 순회한다.
    """
    from collections import deque
    out = img.copy()
    if not hole.any() or hole.all():
        return out
    dist = np.where(hole, -1, 0).astype(np.int32)
    # 구멍과 맞닿은 관측 픽셀(행 우선 순서 유지)
    adj = np.zeros_like(hole)
    adj[1:, :] |= hole[:-1, :]
    adj[:-1, :] |= hole[1:, :]
    adj[:, 1:] |= hole[:, :-1]
    adj[:, :-1] |= hole[:, 1:]
    q = deque(zip(*np.where(adj & ~hole)))
    h, w = hole.shape
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] < 0:
                dist[ny, nx] = dist[y, x] + 1
                out[ny, nx] = out[y, x]
                q.append((ny, nx))
    return out


def dilate(mask, radius=2):
    out = mask.copy()
    for _ in range(radius):
        m = out.copy()
        m[1:, :] |= out[:-1, :]
        m[:-1, :] |= out[1:, :]
        m[:, 1:] |= out[:, :-1]
        m[:, :-1] |= out[:, 1:]
        out = m
    return out


def composite_holes(base, candidate, hole, dilate_radius=2):
    """후보 이미지를 구멍(팽창) 안에서만 합성한다. 밖은 base 그대로."""
    mask = dilate(hole, dilate_radius)
    out = base.copy()
    out[mask] = candidate[mask]
    return out, mask


# ---------- 프레임 점구름 ----------

def frame_points(frame_dir, static_only=False, max_depth=80.0):
    """한 프레임 4방향 RGBD -> ego 좌표 점구름 + 색.

    static_only면 동적 시맨틱(차량/보행자) 점을 제외한다 (과거 프레임용).
    ego 차체 박스 안 점은 제외한다 (박스 모델로 따로 그림).
    """
    all_pts, all_cols = [], []
    for name in CAMERAS:
        rgb = Image.open(os.path.join(frame_dir, f"{name}.png")).convert("RGB")
        depth = decode_carla_depth(np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_depth.png")).convert("RGB")))
        sem = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_semantic.png")))
        sem = sem[:, :, 0] if sem.ndim == 3 else sem
        h, w = depth.shape
        rgb_small = np.asarray(rgb.resize((w, h), Image.BILINEAR))
        _t, _theta, dirs = ground_range(name, w, h)
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < max_depth)
        if static_only:
            valid &= ~np.isin(sem, DYNAMIC_TAGS)
        pts = (np.array(RIG[name]["pos"])[None, None, :]
               + dirs * depth[..., None])
        valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
                   & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
                   & (pts[..., 2] < EGO_HALF[2]))
        all_pts.append(pts[valid])
        all_cols.append(rgb_small[valid])
    return np.concatenate(all_pts), np.concatenate(all_cols)


def load_meta(frame_dir):
    with open(os.path.join(frame_dir, "meta.json")) as f:
        return json.load(f)


def render_pair(data_root, run, index, temporal_offsets=(0, -5, -10, -15, -20)):
    """선택 프레임 1개 재투영. 반환 dict (이미지/마스크/통계)."""
    run_dir = os.path.join(data_root, run)
    cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
    cur_meta = load_meta(cur_dir)
    pts_list, col_list, used = [], [], []
    for off in temporal_offsets:
        idx = index + off
        if idx < 0:
            continue
        frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
        if not os.path.isdir(frame_dir):
            continue
        pts, cols = frame_points(frame_dir, static_only=(off != 0))
        if off != 0:
            pts = transform_points(pts, load_meta(frame_dir), cur_meta)
            # 현재 ego 차체 안으로 들어온 과거 점 제외
            keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                     & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
            pts, cols = pts[keep], cols[keep]
        pts_list.append(pts)
        col_list.append(cols)
        used.append(idx)
    points = np.concatenate(pts_list)
    colors = np.concatenate(col_list)
    img, hole, zbuf = splat(points, colors)
    coverage_before_ego = float((~hole).mean())
    img, zbuf = draw_ego(img, zbuf)
    hole = ~np.isfinite(zbuf)
    gt = np.asarray(Image.open(os.path.join(cur_dir, "gt.png"))
                    .convert("RGB").resize(INFER_RES, Image.LANCZOS))
    # 옛 LoRA 같은 쌍 평가용 BEV 조건/canny (기존 데이터셋과 같은 방식)
    from bev import load_rig
    from lora_dataset import BevSampler
    from sdxl_prep import canny_edges
    images = {name: np.asarray(Image.open(
        os.path.join(cur_dir, f"{name}.png")).convert("RGB"))
        for name in CAMERAS}
    bev = BevSampler(load_rig("rig.yaml")).make_bev(images)
    bev_img = Image.fromarray(bev.astype(np.uint8)).resize(
        INFER_RES, Image.LANCZOS)
    canny_img = Image.fromarray(canny_edges(np.asarray(bev_img)))
    return {"id": f"{run}_frame_{index:06d}", "run": run, "index": index,
            "img": img, "hole": hole, "gt": gt,
            "bev": np.asarray(bev_img), "canny": np.asarray(canny_img),
            "points": int(len(points)), "frames_used": used,
            "coverage": float((~hole).mean()),
            "coverage_before_ego": coverage_before_ego}


# ---------- CLI ----------

def cmd_render(args):
    os.makedirs(args.out, exist_ok=True)
    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        for i in idxs.split(","):
            specs.append((run, int(i)))
    rows = []
    metrics_path = os.path.join(args.out, "render_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            rows = json.load(f)
    done_ids = {r["id"] for r in rows}
    for run, index in specs:
        if f"{run}_frame_{index:06d}" in done_ids:
            print(f"skip done {run} {index}", flush=True)
            continue
        t0 = time.time()
        r = render_pair(args.data_root, run, index)
        Image.fromarray(r["img"]).save(
            os.path.join(args.out, f"{r['id']}_geo.png"))
        Image.fromarray((r["hole"] * 255).astype(np.uint8)).save(
            os.path.join(args.out, f"{r['id']}_hole.png"))
        Image.fromarray(r["gt"]).save(
            os.path.join(args.out, f"{r['id']}_gt.png"))
        Image.fromarray(r["bev"]).save(
            os.path.join(args.out, f"{r['id']}_bev.png"))
        Image.fromarray(r["canny"]).save(
            os.path.join(args.out, f"{r['id']}_canny.png"))
        filled = fill_holes_nearest(r["img"], r["hole"])
        Image.fromarray(filled).save(
            os.path.join(args.out, f"{r['id']}_filled.png"))
        # 원본 지표는 최근접 채움본 기준 (구멍 검정본은 지표가 왜곡됨)
        metrics = image_metrics(filled, r["gt"], filled)
        row = {"id": r["id"], "run": run, "index": index,
               "points": r["points"], "frames_used": r["frames_used"],
               "coverage": round(r["coverage"], 4),
               "coverage_before_ego": round(r["coverage_before_ego"], 4),
               "hole_frac": round(float(r["hole"].mean()), 4),
               "raw_filled_metrics": metrics,
               "elapsed_s": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(os.path.join(args.out, "render_metrics.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows


def cmd_repair(args):
    """SDXL img2img 후보를 구멍 안에서만 합성한다."""
    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(args.out, "render_metrics.json")) as f:
        rows = json.load(f)
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()
    prompts = {"town15_clear": "third person view of a car driving on a "
               "city street, seen from behind and above, photorealistic, "
               "clear sunny day",
               "town10_rain": "third person view of a car driving on a "
               "city street, seen from behind and above, photorealistic, "
               "rainy day, wet road",
               "town12_clear": "third person view of a car driving on a "
               "city street, seen from behind and above, photorealistic, "
               "clear sunny day"}
    for row in rows:
        pid = row["id"]
        base = np.asarray(Image.open(os.path.join(
            args.out, f"{pid}_geo.png")).convert("RGB"))
        filled = Image.open(os.path.join(
            args.out, f"{pid}_filled.png")).convert("RGB")
        hole = np.asarray(Image.open(os.path.join(
            args.out, f"{pid}_hole.png")).convert("L")) > 0
        gt = np.asarray(Image.open(os.path.join(
            args.out, f"{pid}_gt.png")).convert("RGB"))
        gen = torch.Generator("cuda").manual_seed(args.seed)
        t0 = time.time()
        cand = pipe(prompt=prompts.get(row["run"], prompts["town15_clear"]),
                    negative_prompt=NEGATIVE, image=filled,
                    strength=args.strength, num_inference_steps=args.steps,
                    guidance_scale=7.0, generator=gen).images[0]
        cand = np.asarray(cand.resize(INFER_RES, Image.LANCZOS))
        Image.fromarray(cand).save(os.path.join(args.out, f"{pid}_cand.png"))
        repaired, mask = composite_holes(base, cand, hole,
                                         dilate_radius=args.dilate)
        # 마스크 밖 픽셀이 원본과 같은지 검증 (구조 보장)
        assert np.array_equal(repaired[~mask], base[~mask])
        Image.fromarray(repaired).save(
            os.path.join(args.out, f"{pid}_repaired.png"))
        row["repair"] = {
            "strength": args.strength, "steps": args.steps,
            "mask_frac": round(float(mask.mean()), 4),
            "metrics": image_metrics(repaired, gt, repaired),
            "candidate_metrics": image_metrics(cand, gt, cand),
            "infer_s": round(time.time() - t0, 1)}
        print(pid, json.dumps(row["repair"], ensure_ascii=False), flush=True)
    summary = {"rows": rows, "elapsed_s": round(time.time() - t_start, 1),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "repair_metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in
                      ("elapsed_s", "peak_vram_mib")}))
    return summary


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--data-root", required=True)
    r.add_argument("--pairs", required=True,
                   help="run:idx,idx;run:idx 형식")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_render)
    rp = sub.add_parser("repair")
    rp.add_argument("--out", required=True)
    rp.add_argument("--model", required=True)
    rp.add_argument("--strength", type=float, default=0.35)
    rp.add_argument("--steps", type=int, default=20)
    rp.add_argument("--seed", type=int, default=0)
    rp.add_argument("--dilate", type=int, default=2)
    rp.set_defaults(fn=cmd_repair)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
