#!/usr/bin/env python3
"""(깊이센서) 메인 C안 전면 보강 prep (2026-12-28, Lee 승인).

cam1920 팔 prep 기반. 못 본 영역(과거 누적)은 건드리지 않고
사라지거나 약해지는 정보를 보강한다:
- DINO 특징 PCA64 -> PCA128 (raw_patch_feat 384에서 재계산·재투영)
- bev_reinforce.f16 (n,120,120,12):
  최고점 색 RGB 3 + 지면 색 RGB 3 + 관측 마스크 1 +
  지면 밝기 기울기 1 + 높이 범위 1 + 비지면 점 비율 1 +
  지면 점 비율 1 + 점 밀도 log 1
조건 채널: 128 + 높이/거리/관측 3 + 보강 12 + 윤곽 1 = 144.
색은 어안 원본 사진(1920)을 깊이 격자(640x360)로 축소해
깊이센서 깊이(1920 factor3 중심 서브샘플)로 BEV 투영.
자차 footprint 제외, 깊이 0.3~60m — 기존 depth_bev 동일 규칙.
시맨틱 GT 없음.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

BEV_N = 120
EXTENT, RES = 15.0, 0.25
FEAT128 = 128
REINF_CH = 12


def fill_nearest(bev, seen, iters=80):
    """bev (N,N,C) 빈 셀을 가까운 값 전파로 채운다 (색 경로와 동일)."""
    filled = seen.copy()
    for _ in range(iters):
        if filled.all():
            break
        src = filled.copy()
        cand = np.zeros_like(filled)
        cand[1:, :] |= src[:-1, :]
        cand[:-1, :] |= src[1:, :]
        cand[:, 1:] |= src[:, :-1]
        cand[:, :-1] |= src[:, 1:]
        new = cand & ~filled
        if not new.any():
            break
        tmp = bev.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_src = np.zeros_like(src)
            shifted_bev = np.zeros_like(bev)
            ys = slice(max(dy, 0), BEV_N + min(dy, 0))
            yt = slice(max(-dy, 0), BEV_N + min(-dy, 0))
            xs = slice(max(dx, 0), BEV_N + min(dx, 0))
            xt = slice(max(-dx, 0), BEV_N + min(-dx, 0))
            shifted_src[yt, xt] = src[ys, xs]
            shifted_bev[yt, xt] = bev[ys, xs]
            take = new & shifted_src
            tmp[take] = shifted_bev[take]
            new = new & ~take
        bev = tmp
        filled = filled | (cand & ~filled)
    return bev


def reinforce_bev(images, depths, dirs_by_cam, rig_pos):
    """반환 (120,120,12) float32 정규화 완료, 관측 커버리지."""
    ncells = BEV_N * BEV_N
    cnt = np.zeros(ncells, np.float64)
    gcnt = np.zeros(ncells, np.float64)
    zmax = np.full(ncells, -np.inf, np.float32)
    zmin = np.full(ncells, np.inf, np.float32)
    gcol = np.zeros((ncells, 3), np.float64)
    top_cells, top_z, top_col = [], [], []
    for name, depth in depths.items():
        dirs = dirs_by_cam[name]
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
        pts = rig_pos[name][None, None, :] + dirs * depth[..., None]
        valid &= ~((np.abs(pts[..., 0]) < 2.6)
                   & (np.abs(pts[..., 1]) < 1.2) & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + EXTENT) / RES).astype(np.int64)
        iy = ((EXTENT - pts[..., 0]) / RES).astype(np.int64)
        ok = valid & (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
        cell = (iy[ok] * BEV_N + ix[ok]).ravel()
        z = pts[..., 2][ok].ravel().astype(np.float32)
        cols = images[name][ok].astype(np.float64)
        cnt += np.bincount(cell, minlength=ncells)
        np.maximum.at(zmax, cell, z)
        np.minimum.at(zmin, cell, z)
        ground = z < 0.3
        gcnt += np.bincount(cell[ground], minlength=ncells)
        for c in range(3):
            gcol[:, c] += np.bincount(cell[ground],
                                       weights=cols[ground, c],
                                       minlength=ncells)
        top_cells.append(cell)
        top_z.append(z)
        top_col.append(cols)
    seen = cnt > 0
    # 최고점 색: z 오름차순으로 찍으면 최고점이 남는다
    cell_all = np.concatenate(top_cells)
    z_all = np.concatenate(top_z)
    col_all = np.concatenate(top_col)
    order = np.argsort(z_all)
    top = np.zeros((ncells, 3), np.float32)
    top[cell_all[order]] = col_all[order].astype(np.float32)
    top = top.reshape(BEV_N, BEV_N, 3)
    # 지면 색: 지면점 평균, 지면점 없는 셀은 최고점 색으로 대체 후 전파
    gseen = (gcnt > 0).reshape(BEV_N, BEV_N)
    gbev = np.zeros((BEV_N, BEV_N, 3), np.float32)
    gmean = (gcol / np.maximum(gcnt, 1.0)[:, None]).reshape(BEV_N, BEV_N, 3)
    gbev[gseen] = gmean[gseen].astype(np.float32)
    gbev[~gseen & seen.reshape(BEV_N, BEV_N)] = \
        top[~gseen & seen.reshape(BEV_N, BEV_N)]
    seen2 = seen.reshape(BEV_N, BEV_N)
    top_f = fill_nearest(top.copy(), seen2)
    gbev_f = fill_nearest(gbev.copy(), seen2)
    # 지면 밝기 기울기 (그림자·질감 경계)
    lum = gbev_f @ np.array([0.299, 0.587, 0.114], np.float32)
    gy, gx = np.gradient(lum)
    grad = np.clip(np.hypot(gx, gy) / 64.0, 0.0, 1.0)
    span = np.where(seen, np.clip(zmax - zmin, 0.0, 6.0), 0.0)
    span = ((span - 1.0) / 2.0).reshape(BEV_N, BEV_N).astype(np.float32)
    gratio = np.where(seen, gcnt / np.maximum(cnt, 1.0), 0.0)
    ngratio = np.where(seen, 1.0 - gratio, 0.0)
    dens = np.clip(np.log1p(cnt) / np.log(200.0), 0.0, 1.0)
    out = np.zeros((BEV_N, BEV_N, REINF_CH), np.float32)
    out[:, :, 0:3] = top_f / 127.5 - 1.0
    out[:, :, 3:6] = gbev_f / 127.5 - 1.0
    out[:, :, 6] = seen2.astype(np.float32)
    out[:, :, 7] = grad * 2.0 - 1.0
    out[:, :, 8] = span
    out[:, :, 9] = ngratio.reshape(BEV_N, BEV_N) * 2.0 - 1.0
    out[:, :, 10] = gratio.reshape(BEV_N, BEV_N) * 2.0 - 1.0
    out[:, :, 11] = dens.reshape(BEV_N, BEV_N) * 2.0 - 1.0
    return out, float(seen2.mean()), float(gseen.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--base-prep", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    t0 = time.time()
    from da3_depth import CAMERAS, RIG, ground_range
    from da3_multiview import decode_carla_depth
    from dinov2_lss import fill_empty, sample_grid

    pairs = json.load(open(os.path.join(args.dataset,
                                        "manifest.json")))["pairs"]
    base_meta = json.load(open(os.path.join(args.base_prep,
                                            "prep_meta.json")))
    assert [q["id"] for q in pairs] == [q["id"]
                                        for q in base_meta["pairs"]], \
        "pair order mismatch vs base prep"
    n = len(pairs)
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "prep_meta.json")):
        print("prep already done", args.out, flush=True)
        return
    for fn in ("bev_weight.f16", "bev_extra.f16", "canny.u8",
               "grid_depth.f16", "raw_patch_feat.f16"):
        dst = os.path.join(args.out, fn)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(os.path.join(args.base_prep, fn), dst)
        except OSError:
            shutil.copyfile(os.path.join(args.base_prep, fn), dst)

    # ---- PCA128: raw 패치 특징에서 재계산 (cam1920 prep과 동일 절차) ----
    n_patch = base_meta["patches_per_cam"]
    raw = np.memmap(os.path.join(args.out, "raw_patch_feat.f16"),
                    dtype=np.float16, mode="r",
                    shape=(n, 4, n_patch, 384))
    grid_depth = np.memmap(os.path.join(args.out, "grid_depth.f16"),
                           dtype=np.float16, mode="r",
                           shape=(n, 4, n_patch))
    train_idx = [i for i, q in enumerate(pairs) if q["split"] == "train"]
    stride = max(1, round(n_patch / 972 * 2))
    samples = np.concatenate(
        [np.asarray(raw[i], dtype=np.float32).reshape(-1, 384)[::stride]
         for i in train_idx], axis=0)
    mean = samples.mean(axis=0)
    cov = np.cov((samples - mean).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, comps = vals[order], vecs[:, order].T[:FEAT128]
    var64 = float(vals[:64].sum() / vals.sum())
    var128 = float(vals[:FEAT128].sum() / vals.sum())
    print(f"pca var ratio 64 {var64:.4f} 128 {var128:.4f} "
          f"samples {len(samples)} stride {stride}", flush=True)
    del samples

    rig_pos = {name: np.array(RIG[name]["pos"], dtype=np.float32)
               for name in CAMERAS}
    gw = base_meta["dino_input"][0] // 14
    gh = base_meta["dino_input"][1] // 14
    grid_dirs = {}
    for name in CAMERAS:
        _t, _th, dirs_full = ground_range(name, 640, 360)
        grid_dirs[name] = sample_grid(dirs_full, gh, gw).reshape(-1, 3) \
            .astype(np.float32)

    feats = np.memmap(os.path.join(args.out, "bev_feat128.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, FEAT128))
    weights = np.memmap(os.path.join(args.out, "bev_weight.f16"),
                        dtype=np.float16, mode="r",
                        shape=(n, BEV_N, BEV_N))
    cov_pre = []
    for i in range(n):
        acc = np.zeros((BEV_N * BEV_N, FEAT128), dtype=np.float32)
        cnt = np.zeros(BEV_N * BEV_N, dtype=np.float32)
        for ci, name in enumerate(CAMERAS):
            feat128 = (np.asarray(raw[i, ci], dtype=np.float32)
                       - mean) @ comps.T
            depth = np.asarray(grid_depth[i, ci], dtype=np.float32)
            pts = rig_pos[name][None, :] + grid_dirs[name] * depth[:, None]
            ix = ((pts[:, 1] + EXTENT) / RES).astype(int)
            iy = ((EXTENT - pts[:, 0]) / RES).astype(int)
            ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N) \
                & np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
            cell = iy[ok] * BEV_N + ix[ok]
            np.add.at(acc, cell, feat128[ok])
            np.add.at(cnt, cell, 1.0)
        feat = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
            BEV_N, BEV_N, FEAT128)
        weight = (cnt > 0).astype(np.float32).reshape(BEV_N, BEV_N)
        cov_pre.append(float((weight > 0.01).mean()))
        feat, _w = fill_empty(feat, weight)
        feats[i] = feat.astype(np.float16)
        if (i + 1) % 100 == 0:
            print(f"feat128 {i+1}/{n} {time.time()-t0:.0f}s", flush=True)
    feats.flush()

    rng = np.random.default_rng(0)
    cells_all = []
    for i in train_idx:
        w = np.asarray(weights[i], dtype=np.float32)
        cells = np.asarray(feats[i], dtype=np.float32)[w > 0.01]
        idx = rng.choice(len(cells), size=min(2000, len(cells)),
                         replace=False)
        cells_all.append(cells[idx])
    cells_all = np.concatenate(cells_all, axis=0)

    # ---- 보강 채널 12 ----
    dirs640 = {}
    for name in CAMERAS:
        _t, _th, dirs_full = ground_range(name, 640, 360)
        dirs640[name] = dirs_full.astype(np.float32)
    reinf = np.memmap(os.path.join(args.out, "bev_reinforce.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, REINF_CH))
    covs, gcovs = [], []
    for i, q in enumerate(pairs):
        frame = "frame_%06d" % q["source_frame_index"]
        images, depths = {}, {}
        for name in CAMERAS:
            img = Image.open(os.path.join(
                args.data_root, q["run"], frame,
                name + ".png")).convert("RGB")
            if img.size != (1920, 1080):
                img = img.resize((1920, 1080), Image.LANCZOS)
            images[name] = np.asarray(
                img.resize((640, 360), Image.BILINEAR))
            d = decode_carla_depth(np.asarray(Image.open(os.path.join(
                args.data_root, q["run"], frame,
                name + "_depth.png")).convert("RGB")))
            assert d.shape == (1080, 1920), (q["id"], name, d.shape)
            depths[name] = d[1::3, 1::3]
        bev, cov, gcov = reinforce_bev(images, depths, dirs640, rig_pos)
        reinf[i] = bev.astype(np.float16)
        covs.append(cov)
        gcovs.append(gcov)
        if (i + 1) % 50 == 0:
            print(f"reinforce prep {i+1}/{n} {time.time()-t0:.0f}s "
                  f"cov {np.mean(covs):.4f} ground {np.mean(gcovs):.4f}",
                  flush=True)
    reinf.flush()

    meta = dict(base_meta)
    meta["cond_channels"] = FEAT128 + 3 + REINF_CH + 1
    meta["feat_dim"] = FEAT128
    meta["feat_mean"] = cells_all.mean(axis=0).tolist()
    meta["feat_std"] = cells_all.std(axis=0).tolist()
    meta["method"] = (base_meta.get("method", "") +
                      " + full reinforce: DINO PCA64->128, BEV top color "
                      "RGB 3 + ground color RGB 3 + observed mask 1 + "
                      "ground luminance gradient 1 + height span 1 + "
                      "non-ground ratio 1 + ground ratio 1 + log density 1 "
                      "(144ch); unseen region untouched")
    meta["pca64_var_ratio_recomputed"] = round(var64, 4)
    meta["pca128_var_ratio"] = round(var128, 4)
    meta["feat128_coverage_pre_fill"] = round(float(np.mean(cov_pre)), 4)
    meta["reinforce_coverage_observed"] = round(float(np.mean(covs)), 4)
    meta["reinforce_ground_coverage"] = round(float(np.mean(gcovs)), 4)
    meta["reinforce_prep_elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "prep_meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"cond_channels": meta["cond_channels"], "pairs": n,
                      "pca128_var_ratio": meta["pca128_var_ratio"],
                      "coverage": meta["reinforce_coverage_observed"],
                      "ground_coverage":
                          meta["reinforce_ground_coverage"],
                      "elapsed_s": meta["reinforce_prep_elapsed_s"]}),
          flush=True)


if __name__ == "__main__":
    main()
