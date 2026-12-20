#!/usr/bin/env python3
"""비지면 영속화로 아틀라스 커버리지 회복 실험 (2026-12-20, Lee 결정).

UV 아틀라스 실험(로그 74)에서 지면만 영속화하면 키프레임 시간은
약 절반으로 줄었지만 SSIM·커버리지가 떨어졌다. 원인은 비지면
(건물·차량 등 땅이 아닌 것)을 현재 프레임만으로 그려 과거 관측이
빠지는 것이었다.

이번 실험은 비지면을 높이 층 아틀라스로 영속화한다.
- 높이 층 아틀라스: 지면 아틀라스와 같은 월드 고정 격자
  (1280x1280 텍셀, 80m, 6.25cm/텍셀, 토로이달 윈도우)에
  높이 구간 5층(0.35-1/1-2/2-3.5/3.5-6/6m 이상)을 두고,
  텍셀·층마다 대표 색·높이·마지막 관측 키프레임을 남긴다.
  건물 벽처럼 한 (x,y) 기둥에 여러 높이가 있는 구조를
  층으로 나눠 담는 2.5D 높이맵이다.
- 매 키프레임 현재 프레임 비지면 점으로 층을 갱신한다
  (색·높이 지수이동평균 alpha=0.5). 오래 안 본 텍셀은
  만료(expiry)로 버려 움직인 차량 잔상을 막는다.
- 렌더는 지면 아틀라스 샘플링 위에 비지면 점을 soft r2
  스플랫으로 합성하는 기존 방식 그대로다. 비지면 점 출처만
  변형별로 바꾼다.

변형:
- base: 현행 기본(짧은 0.4초 시간 누적). 기준선.
- atlas: 지면 아틀라스 + 현재 프레임 비지면(로그 74 재현).
- height_pure: 지면+높이 층 아틀라스만(만료 없음).
- hybrid_short: 현재 비지면 원본 + 과거 높이 층(1~3키프레임 전).
- hybrid_long: 현재 비지면 원본 + 과거 높이 층(만료 없음).
- dyn_short/dyn_long: hybrid에 기준선과 같은 동적 제외
  (현재 점구름 복셀 이웃에 있는 과거 점만 유지)+ego 상자
  제외를 적용. 1차 측정에서 만료 없는 과거 점이 커버리지를
  1.0으로 채웠지만 낡은 표면이 화면을 덮어 SSIM·엣지가
  무너졌기 때문이다.
- hole_short: 과거 높이 층 점은 그려진 화면을 덮지 않고
  구멍 픽셀만 메운다.

같은 구간(맑음 town15 키프레임 25장, 비 town10 15장)에서
SSIM·커버리지·엣지 F1·초과 깜빡임·키프레임 시간을 비교한다.
DA3(Depth Anything 3, 깊이 추정 모델) 수집은 공통 비용으로
분리한다.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from geo_atlas import (ATLAS_EXTENT_M, ATLAS_SIZE, GROUND_Z_MAX,
                       MAX_RANGE_M, TILE, GroundAtlas, anchor_coords,
                       atlas_uv, ground_ray_points)
from geo_da3 import image_metrics
from geo_ego import draw_ego_default
from geo_flicker import TemporalSmoother
from geo_inpaint import fill_holes
from geo_nosem import (Da3DepthMode, collect_variant,
                       frame_points_mode, geometric_dynamic_keep,
                       prepare_dynamic_reference, render)
from geo_reproject import EGO_HALF, load_meta, transform_points
from geo_splat import edge_f1, splat_soft

W, H = 768, 432
HEIGHT_EDGES = np.array([0.35, 1.0, 2.0, 3.5, 6.0])
N_LAYERS = len(HEIGHT_EDGES)
ATLAS_ALPHA = 0.5
SHORT_MAX_AGE = 3  # 키프레임(0.2초 간격) 기준 0.6초


def height_layer(z):
    """높이 z(m) -> 층 인덱스. 지면(z<0.35)은 -1."""
    return np.searchsorted(HEIGHT_EDGES, z, side="right") - 1


class HeightAtlas:
    """월드 고정 높이 층 아틀라스 (2.5D 높이맵).

    층마다 RGB uint8, 높이 float32, 마지막 관측 키프레임
    int32를 둔다. 토로이달 윈도우·타일 재사용 규칙은
    GroundAtlas와 같다."""

    def __init__(self, anchor_meta, size=ATLAS_SIZE,
                 extent=ATLAS_EXTENT_M, alpha=ATLAS_ALPHA,
                 n_layers=N_LAYERS):
        self.anchor_meta = anchor_meta
        self.size = size
        self.extent = extent
        self.alpha = alpha
        self.n_layers = n_layers
        self.rgb = np.zeros((n_layers, size, size, 3),
                            dtype=np.uint8)
        self.height = np.zeros((n_layers, size, size),
                               dtype=np.float32)
        self.last_seen = np.full((n_layers, size, size), -10 ** 9,
                                 dtype=np.int64)
        nt = size // TILE
        self.tile_world = np.full((nt, nt, 2), 10 ** 9,
                                  dtype=np.int64)
        # 추출용 슬롯 좌표 캐시
        self._slot_u, self._slot_v = np.meshgrid(
            np.arange(size), np.arange(size))

    def _claim_tiles(self, tile_ids):
        nt = self.size // TILE
        for tv, tu in np.unique(tile_ids, axis=0):
            slot_v, slot_u = int(tv % nt), int(tu % nt)
            if (self.tile_world[slot_v, slot_u, 0] != tv
                    or self.tile_world[slot_v, slot_u, 1] != tu):
                vs = slice(slot_v * TILE, (slot_v + 1) * TILE)
                us = slice(slot_u * TILE, (slot_u + 1) * TILE)
                self.rgb[:, vs, us] = 0
                self.height[:, vs, us] = 0
                self.last_seen[:, vs, us] = -10 ** 9
                self.tile_world[slot_v, slot_u] = (tv, tu)

    def update(self, points_ego, colors, meta, frame_no):
        """현재 프레임 비지면 점으로 층을 갱신한다."""
        high = points_ego[:, 2] >= GROUND_Z_MAX
        pts, cols = points_ego[high], colors[high]
        keep = np.hypot(pts[:, 0], pts[:, 1]) < MAX_RANGE_M
        pts, cols = pts[keep], cols[keep]
        if len(pts) == 0:
            return {"height_touched": 0}
        anch = anchor_coords(pts, meta, self.anchor_meta)
        u, v = atlas_uv(anch, self.size, self.extent)
        iu = np.floor(u).astype(np.int64)
        iv = np.floor(v).astype(np.int64)
        layer = height_layer(anch[:, 2])
        ok = layer >= 0
        iu, iv, layer = iu[ok], iv[ok], layer[ok]
        cols = cols[ok].astype(np.float64)
        z = anch[ok, 2].astype(np.float64)
        # (층, 텍셀) 단위 집계
        key = (layer * 400000 + (iv + 100000)) * 200000 \
            + (iu + 100000)
        order = np.argsort(key)
        key_sorted = key[order]
        _uniq, starts = np.unique(key_sorted, return_index=True)
        counts = np.diff(np.append(starts, len(key_sorted)))
        obs_rgb = np.add.reduceat(cols[order], starts, axis=0) \
            / counts[:, None]
        obs_z = np.add.reduceat(z[order], starts) / counts
        iu_u = iu[order][starts]
        iv_u = iv[order][starts]
        layer_u = layer[order][starts]
        tile_ids = np.stack([iv_u // TILE, iu_u // TILE], axis=1)
        self._claim_tiles(tile_ids)
        tu = iu_u % self.size
        tv = iv_u % self.size
        seen = self.last_seen[layer_u, tv, tu]
        was_valid = seen > -10 ** 8
        # 오래 안 본 텍셀은 낡은 색과 섞지 않고 새로 쓴다
        fresh = (~was_valid) | (frame_no - seen > SHORT_MAX_AGE)
        blend = was_valid & ~fresh
        new_rgb = obs_rgb.copy()
        new_z = obs_z.copy()
        if blend.any():
            old_rgb = self.rgb[layer_u[blend], tv[blend],
                               tu[blend]].astype(np.float64)
            new_rgb[blend] = (1 - self.alpha) * old_rgb \
                + self.alpha * obs_rgb[blend]
            old_z = self.height[layer_u[blend], tv[blend],
                                tu[blend]].astype(np.float64)
            new_z[blend] = (1 - self.alpha) * old_z \
                + self.alpha * obs_z[blend]
        self.rgb[layer_u, tv, tu] = np.clip(
            np.round(new_rgb), 0, 255).astype(np.uint8)
        self.height[layer_u, tv, tu] = new_z.astype(np.float32)
        self.last_seen[layer_u, tv, tu] = frame_no
        return {"height_touched": int(len(layer_u))}

    def extract(self, meta, frame_no, min_age=0, max_age=None,
                range_m=35.0):
        """유효한 층 텍셀을 현재 ego 좌표 점·색으로 꺼낸다."""
        nt = self.size // TILE
        # 슬롯 -> 월드 텍셀 좌표
        tile_v = np.repeat(np.repeat(
            self.tile_world[:, :, 0], TILE, axis=0), TILE, axis=1)
        tile_u = np.repeat(np.repeat(
            self.tile_world[:, :, 1], TILE, axis=0), TILE, axis=1)
        world_iv = tile_v * TILE + (self._slot_v % TILE)
        world_iu = tile_u * TILE + (self._slot_u % TILE)
        half = self.extent / 2.0
        texel = self.extent / self.size
        anch_x = half - (world_iv + 0.5) * texel
        anch_y = (world_iu + 0.5) * texel - half
        # 현재 ego의 앵커 좌표
        ego_anch = anchor_coords(
            np.zeros((1, 3)), meta, self.anchor_meta)[0]
        near = ((anch_x - ego_anch[0]) ** 2
                + (anch_y - ego_anch[1]) ** 2) < range_m ** 2
        age = frame_no - self.last_seen
        valid = (self.last_seen > -10 ** 8) & (age >= min_age)
        if max_age is not None:
            valid &= age <= max_age
        valid &= near[None, :, :]
        layers, vs, us = np.nonzero(valid)
        if len(layers) == 0:
            return (np.zeros((0, 3), dtype=np.float32),
                    np.zeros((0, 3), dtype=np.uint8))
        anch_pts = np.stack([
            anch_x[vs, us], anch_y[vs, us],
            self.height[layers, vs, us].astype(np.float64)],
            axis=1)
        ego_pts = transform_points(
            anch_pts.astype(np.float32), self.anchor_meta, meta)
        return ego_pts, self.rgb[layers, vs, us].copy()


_GROUND_RAYS = None


def ground_layer(atlas, meta):
    """지면 아틀라스 샘플링 결과(색·유효·깊이)를 한 번만 만든다."""
    global _GROUND_RAYS
    if _GROUND_RAYS is None:
        _GROUND_RAYS = ground_ray_points()
    ray_pts, ground_depth, ray_valid = _GROUND_RAYS
    anch = anchor_coords(ray_pts.reshape(-1, 3), meta,
                         atlas.anchor_meta)
    ground_rgb, ground_ok = atlas.sample(anch)
    return (ground_rgb.reshape(H, W, 3),
            ground_ok.reshape(H, W) & ray_valid, ground_depth)


def compose_parts(ground, splat_points, splat_colors):
    """지면+비지면 스플랫+ego 합성. 구멍 채움 전 상태를 돌려준다."""
    ground_img, ground_ok, ground_depth = ground
    splat_img, _hole, splat_z = splat_soft(
        splat_points, splat_colors, 2.0)
    use_splat = np.isfinite(splat_z) & (
        ~ground_ok | (splat_z < ground_depth - 0.3))
    img = np.where(use_splat[:, :, None], splat_img, ground_img)
    zbuf = np.where(use_splat, splat_z,
                    np.where(ground_ok, ground_depth, np.inf)
                    ).astype(np.float32)
    img, zbuf = draw_ego_default(img, zbuf)
    return img, zbuf


def compose(ground, splat_points, splat_colors):
    """지면 위에 비지면 스플랫을 깊이 합성하고 ego·구멍 채움."""
    img, zbuf = compose_parts(ground, splat_points, splat_colors)
    hole = ~np.isfinite(zbuf)
    return fill_holes(img, hole), float((~hole).mean())


def filter_past(past_pts, past_cols, dyn_ref):
    """과거 높이 층 점에 ego 상자 제외+동적 제외를 적용한다.

    동적 제외는 기준선 시간 누적과 같은 규칙이다: 높은 점은
    현재 점구름 복셀 이웃에 있을 때만 유지해 움직인 차량
    잔상과 낡은 표면을 버린다."""
    if len(past_pts) == 0:
        return past_pts, past_cols
    keep = ~((np.abs(past_pts[:, 0]) < EGO_HALF[0] + 0.25)
             & (np.abs(past_pts[:, 1]) < EGO_HALF[1] + 0.25)
             & (past_pts[:, 2] < EGO_HALF[2]))
    sub = np.flatnonzero(keep)
    dyn = geometric_dynamic_keep(past_pts, reference=dyn_ref,
                                 indices=sub)
    final = sub[dyn]
    return past_pts[final], past_cols[final]


VARIANTS = ("atlas", "height_pure", "hybrid_short", "hybrid_long",
            "dyn_short", "dyn_long", "hole_short")


def run_segment(data_root, run, start, end, da3, out_dir):
    indices = list(range(start, end, 4))
    anchor_meta = load_meta(os.path.join(
        data_root, run, f"frame_{indices[0]:06d}"))
    ground_atlas = GroundAtlas(anchor_meta)
    height_atlas = HeightAtlas(anchor_meta)
    frame_no = 0
    for idx in range(max(0, start - 40), start, 4):
        frame_dir = os.path.join(data_root, run,
                                 f"frame_{idx:06d}")
        if not os.path.isdir(frame_dir):
            continue
        pts, cols, _ = frame_points_mode(
            da3, frame_dir, "geo", is_past=False)
        meta = load_meta(frame_dir)
        ground_atlas.update(pts, cols, meta)
        height_atlas.update(pts, cols, meta, frame_no)
        frame_no += 1
    smoothers = {name: TemporalSmoother("ema05")
                 for name in ("base",) + VARIANTS}
    prev = {}
    rows = []
    frames_dir = os.path.join(out_dir, run)
    os.makedirs(frames_dir, exist_ok=True)
    for n, index in enumerate(indices):
        frame_dir = os.path.join(data_root, run,
                                 f"frame_{index:06d}")
        meta = load_meta(frame_dir)
        t0 = time.perf_counter()
        cur_pts, cur_cols, _ = frame_points_mode(
            da3, frame_dir, "geo", is_past=False)
        collect_s = time.perf_counter() - t0
        # 기준선
        t0 = time.perf_counter()
        pts, cols, gt_img, _used, _extra = collect_variant(
            data_root, run, index, {"geo": da3, "sem": da3},
            "geo_both")
        base_build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        base_img, base_cov = render(pts, cols,
                                    modes=("soft_r2",))["soft_r2"]
        base_render_s = time.perf_counter() - t0
        # 아틀라스 갱신 (지면+높이)
        t0 = time.perf_counter()
        ground_atlas.update(cur_pts, cur_cols, meta)
        ground_update_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        height_atlas.update(cur_pts, cur_cols, meta, frame_no)
        height_update_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ground = ground_layer(ground_atlas, meta)
        ground_sample_s = time.perf_counter() - t0
        high = cur_pts[:, 2] >= GROUND_Z_MAX
        cur_high_pts, cur_high_cols = cur_pts[high], cur_cols[high]
        # 변형별 비지면 점 준비
        t0 = time.perf_counter()
        pure_pts, pure_cols = height_atlas.extract(
            meta, frame_no, min_age=0, max_age=None)
        extract_pure_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        short_pts, short_cols = height_atlas.extract(
            meta, frame_no, min_age=1, max_age=SHORT_MAX_AGE)
        extract_short_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        long_pts, long_cols = height_atlas.extract(
            meta, frame_no, min_age=1, max_age=None)
        extract_long_s = time.perf_counter() - t0
        # 과거 점 동적 제외 (기준선 시간 누적과 같은 규칙)
        t0 = time.perf_counter()
        dyn_ref = prepare_dynamic_reference(cur_pts)
        dyn_short_pts, dyn_short_cols = filter_past(
            short_pts, short_cols, dyn_ref)
        dyn_long_pts, dyn_long_cols = filter_past(
            long_pts, long_cols, dyn_ref)
        dyn_filter_s = time.perf_counter() - t0
        variant_points = {
            "atlas": (cur_high_pts, cur_high_cols),
            "height_pure": (pure_pts, pure_cols),
            "hybrid_short": (
                np.concatenate([cur_high_pts, short_pts]),
                np.concatenate([cur_high_cols, short_cols])),
            "hybrid_long": (
                np.concatenate([cur_high_pts, long_pts]),
                np.concatenate([cur_high_cols, long_cols])),
            "dyn_short": (
                np.concatenate([cur_high_pts, dyn_short_pts]),
                np.concatenate([cur_high_cols, dyn_short_cols])),
            "dyn_long": (
                np.concatenate([cur_high_pts, dyn_long_pts]),
                np.concatenate([cur_high_cols, dyn_long_cols])),
        }
        images = {"base": base_img}
        covs = {"base": base_cov}
        render_s = {}
        for name in VARIANTS:
            t0 = time.perf_counter()
            if name == "hole_short":
                # 과거 점은 이미 그려진 화면을 덮지 않고
                # 구멍 픽셀만 메운다
                img, zbuf = compose_parts(
                    ground, cur_high_pts, cur_high_cols)
                hole = ~np.isfinite(zbuf)
                past_img, _h, past_z = splat_soft(
                    short_pts, short_cols, 2.0)
                fill = hole & np.isfinite(past_z)
                img = np.where(fill[:, :, None], past_img, img)
                hole = hole & ~fill
                images[name] = fill_holes(img, hole)
                covs[name] = float((~hole).mean())
            else:
                images[name], covs[name] = compose(
                    ground, *variant_points[name])
            render_s[name] = time.perf_counter() - t0
        ema = {name: smoothers[name](images[name])
               for name in images}
        row = {"index": index, "collect_s": collect_s,
               "base_build_s": base_build_s,
               "base_render_s": base_render_s,
               "ground_update_s": ground_update_s,
               "height_update_s": height_update_s,
               "ground_sample_s": ground_sample_s,
               "extract_pure_s": extract_pure_s,
               "extract_short_s": extract_short_s,
               "extract_long_s": extract_long_s,
               "dyn_filter_s": dyn_filter_s,
               "pure_points": int(len(pure_pts)),
               "short_points": int(len(short_pts)),
               "long_points": int(len(long_pts)),
               "dyn_short_points": int(len(dyn_short_pts)),
               "dyn_long_points": int(len(dyn_long_pts)),
               "cur_high_points": int(len(cur_high_pts))}
        for name in ("base",) + VARIANTS:
            row[f"{name}_ssim"] = image_metrics(
                images[name], gt_img, images[name])["ssim_gt"]
            row[f"{name}_ema_ssim"] = image_metrics(
                ema[name], gt_img, ema[name])["ssim_gt"]
            row[f"{name}_cov"] = covs[name]
            row[f"{name}_edge_f1"] = edge_f1(images[name], gt_img)
            if name != "base":
                row[f"{name}_render_s"] = render_s[name]
            if name in prev:
                d_r = (ema[name].astype(np.float64)
                       - prev[name][0].astype(np.float64))
                d_g = (gt_img.astype(np.float64)
                       - prev[name][1].astype(np.float64))
                row[f"{name}_excess_flicker"] = float(
                    np.abs(d_r - d_g).mean())
            prev[name] = (ema[name], gt_img)
        rows.append(row)
        # GT|결과 2분할 영상 프레임 (하이브리드 2종)
        for name in ("hybrid_short", "dyn_short", "hole_short"):
            Image.fromarray(np.concatenate(
                [gt_img, ema[name]], axis=1)).save(os.path.join(
                    frames_dir, f"{name}_{n:04d}.png"))
        Image.fromarray(np.concatenate(
            [gt_img, ema["base"], ema["atlas"],
             ema["hybrid_short"], ema["dyn_short"],
             ema["hole_short"]],
            axis=1)).save(os.path.join(
                frames_dir, f"cmp_{n:04d}.jpg"), quality=88)
        print(run, index,
              "ema base/atlas/pure/hs/hl",
              [round(row[f"{k}_ema_ssim"], 4)
               for k in ("base",) + VARIANTS],
              "cov", [round(row[f"{k}_cov"], 3)
                      for k in ("base",) + VARIANTS],
              flush=True)
        frame_no += 1
    mid = len(indices) // 2
    Image.open(os.path.join(frames_dir, f"cmp_{mid:04d}.jpg")).save(
        os.path.join(out_dir, f"{run}_representative.jpg"),
        quality=90)
    return rows


def summarize(rows):
    def mean(key):
        vals = [r[key] for r in rows if key in r]
        return float(np.mean(vals)) if vals else None
    out = {"frames": len(rows)}
    keys = ["collect_s", "base_build_s", "base_render_s",
            "ground_update_s", "height_update_s",
            "ground_sample_s", "extract_pure_s",
            "extract_short_s", "extract_long_s",
            "dyn_filter_s", "pure_points", "short_points",
            "long_points", "dyn_short_points", "dyn_long_points",
            "cur_high_points"]
    for name in ("base",) + VARIANTS:
        keys += [f"{name}_ssim", f"{name}_ema_ssim",
                 f"{name}_cov", f"{name}_edge_f1",
                 f"{name}_excess_flicker"]
        if name != "base":
            keys.append(f"{name}_render_s")
    for key in keys:
        out[key] = mean(key)
    out["base_total_s"] = (out["collect_s"] + out["base_build_s"]
                           + out["base_render_s"])
    common = (out["collect_s"] + out["ground_update_s"]
              + out["ground_sample_s"])
    out["atlas_total_s"] = common + out["atlas_render_s"]
    out["height_pure_total_s"] = (
        common + out["height_update_s"] + out["extract_pure_s"]
        + out["height_pure_render_s"])
    out["hybrid_short_total_s"] = (
        common + out["height_update_s"] + out["extract_short_s"]
        + out["hybrid_short_render_s"])
    out["hybrid_long_total_s"] = (
        common + out["height_update_s"] + out["extract_long_s"]
        + out["hybrid_long_render_s"])
    out["dyn_short_total_s"] = (
        common + out["height_update_s"] + out["extract_short_s"]
        + out["dyn_filter_s"] + out["dyn_short_render_s"])
    out["dyn_long_total_s"] = (
        common + out["height_update_s"] + out["extract_long_s"]
        + out["dyn_filter_s"] + out["dyn_long_render_s"])
    out["hole_short_total_s"] = (
        common + out["height_update_s"] + out["extract_short_s"]
        + out["hole_short_render_s"])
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
        rows = run_segment(args.data_root, run, int(start),
                           int(end), da3, args.out)
        summary["segments"][run] = summarize(rows)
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
