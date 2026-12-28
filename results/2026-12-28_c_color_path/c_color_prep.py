#!/usr/bin/env python3
"""(깊이센서) 메인 C안 원본 색 경로 prep (2026-12-28, Lee 승인).

cam1920 팔 prep을 하드링크하고 bev_color.f16 (n,120,120,4 =
RGB -1..1 + 관측 마스크 0/1)만 추가한다. 색 지도는 어안 원본
사진(1920)을 깊이 격자(640x360)로 축소해 깊이센서 깊이(1920에서
factor3 중심 서브샘플, cam1920 팔과 동일)로 BEV에 투영한다.
셀별 최고점 색, 자차 footprint 제외, 빈 셀은 가까운 색 전파로
채움 — b_depth_dataset.depth_bev와 동일 규칙. 시맨틱 GT 없음.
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


def color_bev(images, depths, dirs_by_cam, rig_pos, fill_iters=80):
    """images/depths: {cam: (360,640,3) uint8 / (360,640) m}.
    반환: (bev float32 (N,N,3) 0..255 채움 완료, seen float32 (N,N))"""
    best_z = np.full((BEV_N, BEV_N), -np.inf, dtype=np.float32)
    bev = np.zeros((BEV_N, BEV_N, 3), dtype=np.float32)
    for name, depth in depths.items():
        dirs = dirs_by_cam[name]
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
        pts = rig_pos[name][None, None, :] + dirs * depth[..., None]
        valid &= ~((np.abs(pts[..., 0]) < 2.6)
                   & (np.abs(pts[..., 1]) < 1.2) & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + EXTENT) / RES).astype(np.int64)
        iy = ((EXTENT - pts[..., 0]) / RES).astype(np.int64)
        ok = valid & (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
        iy, ix = iy[ok], ix[ok]
        z = pts[..., 2][ok]
        cols = images[name][ok].astype(np.float32)
        order = np.argsort(z)  # 오름차순으로 찍으면 최고점이 남는다
        bev[iy[order], ix[order]] = cols[order]
        best_z[iy[order], ix[order]] = z[order]
    seen = np.isfinite(best_z)
    filled = seen.copy()
    for _ in range(fill_iters):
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
    return bev, seen.astype(np.float32)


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
    for fn in ("bev_feat.f16", "bev_weight.f16", "bev_extra.f16",
               "canny.u8", "grid_depth.f16", "raw_patch_feat.f16"):
        dst = os.path.join(args.out, fn)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(os.path.join(args.base_prep, fn), dst)
        except OSError:
            shutil.copyfile(os.path.join(args.base_prep, fn), dst)

    dirs640 = {}
    for name in CAMERAS:
        _t, _th, dirs_full = ground_range(name, 640, 360)
        dirs640[name] = dirs_full.astype(np.float32)
    rig_pos = {name: np.array(RIG[name]["pos"], dtype=np.float32)
               for name in CAMERAS}

    color = np.memmap(os.path.join(args.out, "bev_color.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, 4))
    covs = []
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
        bev, seen = color_bev(images, depths, dirs640, rig_pos)
        color[i, :, :, :3] = (bev / 127.5 - 1.0).astype(np.float16)
        color[i, :, :, 3] = seen.astype(np.float16)
        covs.append(float(seen.mean()))
        if (i + 1) % 50 == 0:
            print(f"color prep {i+1}/{n} {time.time()-t0:.0f}s "
                  f"cov {np.mean(covs):.4f}", flush=True)
    color.flush()

    meta = dict(base_meta)
    meta["cond_channels"] = 72
    meta["method"] = (base_meta.get("method", "") +
                      " + BEV color path: RGB BEV (highest-point splat, "
                      "nearest fill) 3ch normalized -1..1 + observed "
                      "mask 1ch appended to 68ch condition (72ch)")
    meta["color_coverage_observed"] = round(float(np.mean(covs)), 4)
    meta["color_prep_elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "prep_meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"cond_channels": 72, "pairs": n,
                      "color_coverage_observed":
                          meta["color_coverage_observed"],
                      "elapsed_s": meta["color_prep_elapsed_s"]}),
          flush=True)


if __name__ == "__main__":
    main()
