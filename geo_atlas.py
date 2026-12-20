#!/usr/bin/env python3
"""UV 아틀라스·영속 텍스처 실험 (2026-12-20, Lee 결정).

Lee가 가져온 그래픽스 해법(큰 텍스처 한 장에 구역을 나눠 GPU
메모리에 계속 유지하고, 새로 관측돼 바뀐 사각형 영역 Dirty Rect만
부분 업로드)을 우리 기하 재투영 파이프라인에 번역해 검증한다.

번역 방식:
- 영속 텍스처 = 월드 좌표에 고정된 지면 아틀라스(1280x1280
  텍셀, 80m x 80m, 텍셀당 6.25cm). 구간 시작 ego 자세를
  앵커로 삼고, 이동에 따라 토로이달(순환) 윈도우로 재사용한다.
- 매 키프레임 현재 프레임 지면 점(z<0.35m)만 아틀라스에
  지수이동평균(alpha=0.5)으로 갱신한다. 과거 관측은 아틀라스에
  남아 있어 시간 누적(과거 4장 점구름 재구성)을 대체한다.
- 갱신 전후 색이 임계값(8/255) 넘게 바뀐 텍셀이 속한
  32x32 타일만 더티로 보고 GPU 텍스처에 부분 업로드한다.
- 렌더: 지면은 출력 픽셀 광선과 z=0 평면 교차점을 아틀라스에서
  쌍선형 샘플링하고, 비지면 점(건물·차량 등)은 기존 soft r2
  스플랫으로 그려 깊이로 합성한 뒤 ego와 구멍 채움을 얹는다.

비교 기준선은 현행 기본 경로(짧은 0.4초 시간 누적 5장 +
soft r2 + harmonic_fast 구멍 채움 + ema05)다. DA3(Depth
Anything 3, 깊이 추정 모델) 수집은 정상상태에서 두 경로 모두
키프레임당 새 프레임 1장이라 공통 비용으로 분리해 잰다.

주의: 우리 렌더러에는 GL 텍스처 샘플러가 없어 지면 샘플링은
CPU 쌍선형으로 잰다(실제 그래픽스 파이프라인의 하드웨어
쌍선형보다 느린 상한). GPU 업로드는 torch CUDA 텐서 복사로
전체 업로드 vs 더티 타일 부분 업로드(타일별 복사/패킹 복사)를
마이크로벤치로 따로 잰다.
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image

from geo_da3 import image_metrics
from geo_ego import draw_ego_default
from geo_flicker import TemporalSmoother
from geo_inpaint import fill_holes
from geo_nosem import (Da3DepthMode, collect_variant,
                       frame_points_mode, render)
from geo_reproject import (GT_FOV, GT_PITCH, GT_POS, GT_YAW,
                           load_meta, transform_points)
from geo_splat import edge_f1, splat_soft

W, H = 768, 432
ATLAS_SIZE = 1280
ATLAS_EXTENT_M = 80.0
TILE = 32
DIRTY_THRESHOLD = 8
ATLAS_ALPHA = 0.5
GROUND_Z_MAX = 0.35
MAX_RANGE_M = 30.0


# ---------- 순수 함수 (단위 테스트 대상) ----------

def anchor_coords(points_ego, meta, anchor_meta):
    """ego 좌표 점들을 앵커(구간 시작 ego) 좌표계로 옮긴다."""
    return transform_points(points_ego, meta, anchor_meta)


def atlas_uv(points_anchor, size=ATLAS_SIZE, extent=ATLAS_EXTENT_M):
    """앵커 좌표 (x전방, y오른쪽) -> 무한 격자 텍셀 좌표 (u, v).

    u는 오른쪽(y+), v는 뒤쪽(x-)이 커지는 방향이다. 토로이달
    윈도우라 좌표는 범위 제한 없이 반환하고, 실제 텍스처
    인덱스는 size로 나눈 나머지로 구한다."""
    half = extent / 2.0
    u = (points_anchor[:, 1] + half) / extent * size
    v = (half - points_anchor[:, 0]) / extent * size
    return u, v


class GroundAtlas:
    """월드 고정 지면 텍스처. RGBA uint8 (A=유효 255/0).

    토로이달(순환) 윈도우: 텍스처 인덱스는 무한 격자 좌표를
    size로 나눈 나머지고, 타일마다 어느 월드 타일을 담고
    있는지(tile_world)를 기록한다. 차가 이동해 타일이 다른
    월드 위치로 재사용될 때는 타일을 비우고 다시 채우며,
    샘플링 때는 월드 타일이 일치할 때만 유효로 본다. 덕분에
    아틀라스가 ego를 따라다니며 영속성을 유지한다."""

    def __init__(self, anchor_meta, size=ATLAS_SIZE,
                 extent=ATLAS_EXTENT_M, alpha=ATLAS_ALPHA):
        self.anchor_meta = anchor_meta
        self.size = size
        self.extent = extent
        self.alpha = alpha
        self.tex = np.zeros((size, size, 4), dtype=np.uint8)
        nt = size // TILE
        self.tile_world = np.full((nt, nt, 2), 10 ** 9,
                                  dtype=np.int64)

    def _claim_tiles(self, tile_ids):
        """tile_ids: (N,2) 무한 격자 타일 좌표 (tv, tu).
        재사용되는 타일을 비우고, 비운 토로이달 타일 id를
        돌려준다."""
        nt = self.size // TILE
        uniq = np.unique(tile_ids, axis=0)
        cleared = []
        for tv, tu in uniq:
            slot_v, slot_u = int(tv % nt), int(tu % nt)
            if (self.tile_world[slot_v, slot_u, 0] != tv
                    or self.tile_world[slot_v, slot_u, 1] != tu):
                if self.tile_world[slot_v, slot_u, 0] != 10 ** 9:
                    cleared.append(slot_v * nt + slot_u)
                self.tex[slot_v * TILE:(slot_v + 1) * TILE,
                         slot_u * TILE:(slot_u + 1) * TILE] = 0
                self.tile_world[slot_v, slot_u] = (tv, tu)
        return cleared

    def update(self, points_ego, colors, meta,
               threshold=DIRTY_THRESHOLD):
        """현재 프레임 지면 점으로 아틀라스를 갱신하고 더티
        통계를 돌려준다. points_ego는 현재 ego 좌표계다."""
        ground = points_ego[:, 2] < GROUND_Z_MAX
        pts = points_ego[ground]
        cols = colors[ground]
        keep = np.hypot(pts[:, 0], pts[:, 1]) < MAX_RANGE_M
        pts, cols = pts[keep], cols[keep]
        anch = anchor_coords(pts, meta, self.anchor_meta)
        u, v = atlas_uv(anch, self.size, self.extent)
        iu = np.floor(u).astype(np.int64)
        iv = np.floor(v).astype(np.int64)
        cols = cols.astype(np.float64)
        # 무한 격자 텍셀 단위로 집계 (한 번의 갱신 범위는
        # 지름 60m < extent 80m라 토로이달 alias가 없다)
        key = (iv + 100000) * 200000 + (iu + 100000)
        order = np.argsort(key)
        key_sorted = key[order]
        uniq_key, starts = np.unique(key_sorted, return_index=True)
        sums = np.add.reduceat(cols[order], starts, axis=0)
        counts = np.diff(np.append(starts, len(key_sorted)))
        obs = sums / counts[:, None]
        iu_u = iu[order][starts]
        iv_u = iv[order][starts]
        tile_ids = np.stack([iv_u // TILE, iu_u // TILE], axis=1)
        cleared = self._claim_tiles(tile_ids)
        tu = iu_u % self.size
        tv = iv_u % self.size
        lin = tv * self.size + tu
        flat = self.tex.reshape(-1, 4)
        before = flat[lin].copy()
        was_valid = before[:, 3] > 0
        new_rgb = np.where(
            was_valid[:, None],
            (1.0 - self.alpha) * before[:, :3].astype(np.float64)
            + self.alpha * obs,
            obs)
        after_rgb = np.clip(np.round(new_rgb), 0, 255).astype(np.uint8)
        flat[lin, :3] = after_rgb
        flat[lin, 3] = 255
        diff = np.abs(after_rgb.astype(int)
                      - before[:, :3].astype(int)).max(axis=1)
        changed = (~was_valid) | (diff > threshold)
        stats = {"touched_texels": int(len(lin)),
                 "changed_texels": int(changed.sum()),
                 "valid_frac": float((self.tex[:, :, 3] > 0).mean()),
                 "cleared_tiles": int(len(cleared))}
        nt = self.size // TILE
        for th in (4, 8, 16, 32):
            sel = (~was_valid) | (diff > th)
            for tile in (16, 32, 64):
                ntt = self.size // tile
                ids = (tv[sel] // tile) * ntt + (tu[sel] // tile)
                stats[f"dirty_frac_th{th}_tile{tile}"] = float(
                    len(np.unique(ids)) / (ntt * ntt))
        ids = (tv[changed] // TILE) * nt + (tu[changed] // TILE)
        dirty_tiles = np.unique(np.concatenate(
            [ids, np.array(cleared, dtype=np.int64)]))
        stats["dirty_tiles"] = dirty_tiles
        stats["dirty_frac"] = float(len(dirty_tiles) / (nt * nt))
        stats["dirty_bytes"] = int(len(dirty_tiles) * TILE * TILE * 4)
        stats["full_bytes"] = int(self.size * self.size * 4)
        return stats

    def sample(self, points_anchor):
        """앵커 좌표 지면 점들의 색을 쌍선형 샘플링한다.

        반환: RGB uint8 (N,3), 유효 마스크 (N,). 월드 타일이
        현재 윈도우와 일치하지 않는 텍셀은 무효로 본다."""
        u, v = atlas_uv(points_anchor, self.size, self.extent)
        rgb = np.zeros((len(points_anchor), 3), dtype=np.uint8)
        valid = np.zeros(len(points_anchor), dtype=bool)
        uu = u - 0.5
        vv = v - 0.5
        u0 = np.floor(uu).astype(np.int64)
        v0 = np.floor(vv).astype(np.int64)
        fu = (uu - u0)[:, None]
        fv = (vv - v0)[:, None]
        tex = self.tex.astype(np.float64)
        nt = self.size // TILE

        def fetch(iv, iu):
            slot_v = (iv // TILE) % nt
            slot_u = (iu // TILE) % nt
            match = ((self.tile_world[slot_v, slot_u, 0]
                      == iv // TILE)
                     & (self.tile_world[slot_v, slot_u, 1]
                        == iu // TILE))
            c = tex[iv % self.size, iu % self.size].copy()
            c[~match] = 0
            return c

        c00 = fetch(v0, u0)
        c01 = fetch(v0, u0 + 1)
        c10 = fetch(v0 + 1, u0)
        c11 = fetch(v0 + 1, u0 + 1)
        val = ((c00 * (1 - fu) + c01 * fu) * (1 - fv)
               + (c10 * (1 - fu) + c11 * fu) * fv)
        # 알파(유효도) 가중 정규화: 빈 이웃 텍셀이 색을
        # 희석하지 않게 유효 가중치로 나눈다.
        ok = val[:, 3] > 32
        rgb[ok] = np.clip(
            np.round(val[ok, :3] * 255.0 / val[ok, 3:4]), 0,
            255).astype(np.uint8)
        valid[ok] = True
        return rgb, valid


def ground_ray_points(width=W, height=H):
    """출력 픽셀별 광선과 z=0 평면 교차점(ego 좌표)과 깊이.

    project_gt의 역방향이다. 깊이는 GT 카메라 전방축 성분으로,
    스플랫 z버퍼와 같은 단위다."""
    p, y = math.radians(GT_PITCH), math.radians(GT_YAW)
    f = np.array([math.cos(p) * math.cos(y),
                  math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    fx = (width / 2.0) / math.tan(math.radians(GT_FOV) / 2.0)
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    a = (us - width / 2.0) / fx
    b = -(vs - height / 2.0) / fx
    dirs = (f[None, None, :] + a[:, :, None] * r[None, None, :]
            + b[:, :, None] * u[None, None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -GT_POS[2] / dirs[:, :, 2]
    valid = (dirs[:, :, 2] < -1e-6) & (t > 0.5) & (t < 80.0)
    pts = GT_POS[None, None, :] + dirs * np.where(
        valid, t, 0.0)[:, :, None]
    depth = np.where(valid, t, np.inf).astype(np.float32)
    return pts, depth, valid


_GROUND_RAYS = None


def render_atlas(atlas, points_ego, colors, meta):
    """아틀라스 지면 + 비지면 스플랫 합성 렌더.

    반환: RGB uint8, 커버리지, 단계별 시간 dict."""
    global _GROUND_RAYS
    if _GROUND_RAYS is None:
        _GROUND_RAYS = ground_ray_points()
    ray_pts, ground_depth, ray_valid = _GROUND_RAYS
    t0 = time.perf_counter()
    anch = anchor_coords(ray_pts.reshape(-1, 3), meta,
                         atlas.anchor_meta)
    ground_rgb, ground_ok = atlas.sample(anch)
    ground_img = ground_rgb.reshape(H, W, 3)
    ground_ok = (ground_ok.reshape(H, W) & ray_valid)
    t_sample = time.perf_counter() - t0
    t0 = time.perf_counter()
    high = points_ego[:, 2] >= GROUND_Z_MAX
    splat_img, _hole, splat_z = splat_soft(
        points_ego[high], colors[high], 2.0)
    t_splat = time.perf_counter() - t0
    t0 = time.perf_counter()
    use_splat = np.isfinite(splat_z) & (
        ~ground_ok | (splat_z < ground_depth - 0.3))
    img = np.where(use_splat[:, :, None], splat_img, ground_img)
    zbuf = np.where(use_splat, splat_z,
                    np.where(ground_ok, ground_depth, np.inf)
                    ).astype(np.float32)
    img, zbuf = draw_ego_default(img, zbuf)
    hole = ~np.isfinite(zbuf)
    filled = fill_holes(img, hole)
    t_compose = time.perf_counter() - t0
    return filled, float((~hole).mean()), {
        "sample_s": t_sample, "splat_s": t_splat,
        "compose_s": t_compose}


# ---------- GPU 업로드 마이크로벤치 ----------

def upload_bench(cpu_tex, dirty_tiles, repeats=30):
    """전체 업로드 vs 더티 타일 부분 업로드 시간(중앙값 ms).

    naive: 타일마다 슬라이스 복사(glTexSubImage2D에 대응).
    packed: 더티 타일을 한 버퍼로 모아 한 번 복사한 뒤
    index_copy_로 흩뿌린다."""
    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    size = cpu_tex.shape[0]
    nt = size // TILE
    gpu = torch.zeros((size, size, 4), dtype=torch.uint8,
                      device="cuda")
    tiles_np = (cpu_tex.reshape(nt, TILE, nt, TILE, 4)
                .transpose(0, 2, 1, 3, 4)
                .reshape(nt * nt, TILE, TILE, 4))
    packed_np = np.ascontiguousarray(tiles_np[dirty_tiles])
    # 패킹 흩뿌리기용 텍셀 인덱스
    base = np.arange(TILE * TILE)
    tile_origin = ((dirty_tiles // nt) * TILE * size
                   + (dirty_tiles % nt) * TILE)
    rows = (base // TILE)[None, :]
    cols = (base % TILE)[None, :]
    texel_idx = (tile_origin[:, None] + rows * size + cols).ravel()
    idx_gpu = torch.tensor(texel_idx, dtype=torch.int64,
                           device="cuda")
    flat_gpu = gpu.reshape(-1, 4)

    def bench(fn):
        fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        return float(np.median(times))

    full_ms = bench(lambda: gpu.copy_(
        torch.from_numpy(cpu_tex), non_blocking=False))

    def naive():
        for tid in dirty_tiles:
            ty, tx = divmod(int(tid), nt)
            gpu[ty * TILE:(ty + 1) * TILE,
                tx * TILE:(tx + 1) * TILE].copy_(
                    torch.from_numpy(cpu_tex[
                        ty * TILE:(ty + 1) * TILE,
                        tx * TILE:(tx + 1) * TILE]),
                    non_blocking=False)
    naive_ms = bench(naive) if len(dirty_tiles) else 0.0

    def packed():
        buf = torch.from_numpy(packed_np).cuda()
        flat_gpu.index_copy_(0, idx_gpu,
                             buf.reshape(-1, 4))
    packed_ms = bench(packed) if len(dirty_tiles) else 0.0
    return {"full_ms": full_ms, "dirty_naive_ms": naive_ms,
            "dirty_packed_ms": packed_ms,
            "dirty_tiles": int(len(dirty_tiles)),
            "dirty_frac": float(len(dirty_tiles) / (nt * nt)),
            "full_bytes": int(size * size * 4),
            "dirty_bytes": int(len(dirty_tiles) * TILE * TILE * 4)}


# ---------- 메인 실험 ----------

def run_segment(data_root, run, start, end, da3, out_dir):
    """키프레임 간격 4프레임(0.2초)으로 기준선과 아틀라스를
    같은 구간에서 비교한다."""
    indices = list(range(start, end, 4))
    anchor_meta = load_meta(os.path.join(
        data_root, run, f"frame_{indices[0]:06d}"))
    atlas = GroundAtlas(anchor_meta)
    # 아틀라스 예열: 평가 시작 2초 전부터 현재 프레임만 갱신
    for idx in range(max(0, start - 40), start, 4):
        frame_dir = os.path.join(data_root, run,
                                 f"frame_{idx:06d}")
        if not os.path.isdir(frame_dir):
            continue
        pts, cols, _ = frame_points_mode(
            da3, frame_dir, "geo", is_past=False)
        atlas.update(pts, cols, load_meta(frame_dir))
    rows = []
    smooth_base = TemporalSmoother("ema05")
    smooth_atlas = TemporalSmoother("ema05")
    prev = {}
    frames_dir = os.path.join(out_dir, run)
    os.makedirs(frames_dir, exist_ok=True)
    for n, index in enumerate(indices):
        frame_dir = os.path.join(data_root, run,
                                 f"frame_{index:06d}")
        meta = load_meta(frame_dir)
        # 공통 비용: 새 프레임 DA3 수집 + 현재 점구름
        t0 = time.perf_counter()
        cur_pts, cur_cols, _ = frame_points_mode(
            da3, frame_dir, "geo", is_past=False)
        collect_s = time.perf_counter() - t0
        # 기준선: 시간 누적 재구성 + 전체 스플랫 렌더
        t0 = time.perf_counter()
        pts, cols, gt_img, _used, _extra = collect_variant(
            data_root, run, index, {"geo": da3, "sem": da3},
            "geo_both")
        base_build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        base_img, base_cov = render(pts, cols,
                                    modes=("soft_r2",))["soft_r2"]
        base_render_s = time.perf_counter() - t0
        # 아틀라스: 갱신 + 지면 샘플 합성 렌더
        t0 = time.perf_counter()
        stats = atlas.update(cur_pts, cur_cols, meta)
        atlas_update_s = time.perf_counter() - t0
        atlas_img, atlas_cov, stage = render_atlas(
            atlas, cur_pts, cur_cols, meta)
        base_ema = smooth_base(base_img)
        atlas_ema = smooth_atlas(atlas_img)
        row = {"index": index, "collect_s": collect_s,
               "base_build_s": base_build_s,
               "base_render_s": base_render_s,
               "atlas_update_s": atlas_update_s,
               **{f"atlas_{k}": v for k, v in stage.items()},
               "base_ssim": image_metrics(base_img, gt_img,
                                          base_img)["ssim_gt"],
               "atlas_ssim": image_metrics(atlas_img, gt_img,
                                           atlas_img)["ssim_gt"],
               "base_ema_ssim": image_metrics(
                   base_ema, gt_img, base_ema)["ssim_gt"],
               "atlas_ema_ssim": image_metrics(
                   atlas_ema, gt_img, atlas_ema)["ssim_gt"],
               "base_cov": base_cov, "atlas_cov": atlas_cov,
               "base_edge_f1": edge_f1(base_img, gt_img),
               "atlas_edge_f1": edge_f1(atlas_img, gt_img),
               **{k: v for k, v in stats.items()
                  if k != "dirty_tiles"}}
        for name, img in (("base", base_ema),
                          ("atlas", atlas_ema)):
            if name in prev:
                d_r = (img.astype(np.float64)
                       - prev[name][0].astype(np.float64))
                d_g = (gt_img.astype(np.float64)
                       - prev[name][1].astype(np.float64))
                row[f"{name}_excess_flicker"] = float(
                    np.abs(d_r - d_g).mean())
            prev[name] = (img, gt_img)
        rows.append(row)
        # GT|아틀라스 2분할 영상 프레임 + 비교용 기준선 프레임
        pair = np.concatenate([gt_img, atlas_ema], axis=1)
        Image.fromarray(pair).save(os.path.join(
            frames_dir, f"frame_{n:04d}.png"))
        Image.fromarray(np.concatenate(
            [gt_img, base_ema, atlas_ema], axis=1)).save(
                os.path.join(frames_dir, f"cmp_{n:04d}.jpg"),
                quality=88)
        print(run, index, "ssim base/atlas",
              round(row["base_ema_ssim"], 4),
              round(row["atlas_ema_ssim"], 4),
              "dirty", round(row["dirty_frac"], 3),
              flush=True)
    # 대표 프레임 + 아틀라스/더티 시각화
    mid = len(indices) // 2
    Image.open(os.path.join(frames_dir, f"cmp_{mid:04d}.jpg")).save(
        os.path.join(out_dir, f"{run}_representative.jpg"),
        quality=90)
    Image.fromarray(atlas.tex[:, :, :3]).save(os.path.join(
        out_dir, f"{run}_atlas.png"))
    bench = upload_bench(atlas.tex, stats["dirty_tiles"])
    return rows, bench


def summarize(rows, bench):
    def mean(key):
        vals = [r[key] for r in rows if key in r]
        return float(np.mean(vals)) if vals else None
    out = {"frames": len(rows), "upload_bench": bench}
    for key in ("collect_s", "base_build_s", "base_render_s",
                "atlas_update_s", "atlas_sample_s",
                "atlas_splat_s", "atlas_compose_s",
                "base_ssim", "atlas_ssim", "base_ema_ssim",
                "atlas_ema_ssim", "base_cov", "atlas_cov",
                "base_edge_f1", "atlas_edge_f1",
                "base_excess_flicker", "atlas_excess_flicker",
                "dirty_frac", "valid_frac", "touched_texels",
                "changed_texels"):
        out[key] = mean(key)
    for th in (4, 8, 16, 32):
        for tile in (16, 32, 64):
            out[f"dirty_frac_th{th}_tile{tile}"] = mean(
                f"dirty_frac_th{th}_tile{tile}")
    out["base_total_s"] = (out["collect_s"] + out["base_build_s"]
                           + out["base_render_s"])
    out["atlas_total_s"] = (
        out["collect_s"] + out["atlas_update_s"]
        + out["atlas_sample_s"] + out["atlas_splat_s"]
        + out["atlas_compose_s"]
        + bench["dirty_packed_ms"] / 1000.0)
    out["dirty_bytes_mean"] = mean("dirty_bytes")
    out["full_bytes"] = ATLAS_SIZE * ATLAS_SIZE * 4
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--segments", default="town15_clear:250:348;"
                    "town10_rain:380:438")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    da3 = Da3DepthMode(args.model, "geo")
    print("DA3 loaded", round(time.time() - t_start, 1), "s",
          flush=True)
    summary = {"segments": {}}
    for part in args.segments.split(";"):
        run, start, end = part.split(":")
        rows, bench = run_segment(
            args.data_root, run, int(start), int(end), da3,
            args.out)
        summary["segments"][run] = summarize(rows, bench)
        with open(os.path.join(args.out, f"{run}_rows.json"),
                  "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(run, json.dumps(summary["segments"][run],
                              ensure_ascii=False), flush=True)
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024 ** 2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
