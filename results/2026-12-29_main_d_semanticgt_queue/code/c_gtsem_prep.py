#!/usr/bin/env python3
"""메인 큐 16번 시맨틱 GT 진단 실험 prep (2026-12-29 Lee 결정).

13번 예측 시맨틱과 같은 68+8=76채널 구조에서 예측 확률만 CARLA
시맨틱 GT one-hot으로 교체한다. 실차에서는 얻을 수 없는 입력이므로
진단 전용이며 본선 후보로 승격하지 않는다. 삭제는 하지 않는다.
"""
import argparse
import collections
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

BEV_N = 120
EXTENT, RES = 15.0, 0.25
GROUP_NAMES = ["road", "sidewalk_terrain", "vehicle", "person_dynamic",
               "vegetation", "building_structure", "pole_sign", "other"]
# CARLA semantic tag -> 13번과 같은 8그룹. roadline은 road에 넣는다.
TAG_TO_GROUP = {}
for group, tags in enumerate((
        (1, 24),                 # road, roadline
        (2, 10, 25),             # sidewalk, terrain, ground
        (14, 15, 16, 18, 19),    # vehicle classes
        (12, 13, 17, 21),        # pedestrian/rider/dynamic
        (9,),                    # vegetation
        (3, 4, 5),               # building, wall, fence
        (6, 7, 8, 28),           # pole, traffic light/sign, traffic sign
        (0, 20, 22, 23, 26, 27, 29),  # sky and other static
)):
    for tag in tags:
        TAG_TO_GROUP[tag] = group


def sem_bev(probs, depths, dirs_by_cam, rig_pos, fill_iters=80):
    """13번 c_predsem_prep.py와 같은 최고점 스플랫·최근접 전파."""
    best_z = np.full((BEV_N, BEV_N), -np.inf, dtype=np.float32)
    bev = np.zeros((BEV_N, BEV_N, 8), dtype=np.float32)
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
        cols = probs[name][ok].astype(np.float32)
        order = np.argsort(z)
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
            ss = np.zeros_like(src)
            sb = np.zeros_like(bev)
            ys = slice(max(dy, 0), BEV_N + min(dy, 0))
            yt = slice(max(-dy, 0), BEV_N + min(-dy, 0))
            xs = slice(max(dx, 0), BEV_N + min(dx, 0))
            xt = slice(max(-dx, 0), BEV_N + min(-dx, 0))
            ss[yt, xt] = src[ys, xs]
            sb[yt, xt] = bev[ys, xs]
            take = new & ss
            tmp[take] = sb[take]
            new = new & ~take
        bev = tmp
        filled = filled | (cand & ~filled)
    return bev, seen.astype(np.float32)


def semantic_onehot(path, unknown_counts):
    img = Image.open(path)
    if img.size != (640, 360):
        img = img.resize((640, 360), Image.NEAREST)
    arr = np.asarray(img)
    tags = arr[:, :, 0] if arr.ndim == 3 else arr
    groups = np.full(tags.shape, 7, dtype=np.int64)
    for tag, group in TAG_TO_GROUP.items():
        groups[tags == tag] = group
    unknown = sorted(set(np.unique(tags).tolist()) - set(TAG_TO_GROUP))
    for tag in unknown:
        unknown_counts[int(tag)] += int((tags == tag).sum())
    return np.eye(8, dtype=np.float32)[groups]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", required=True,
                   help="현재 RGB1920+깊이1920 데이터 루트")
    p.add_argument("--semantic-root", required=True,
                   help="현재 쌍과 정렬된 시맨틱 GT 데이터 루트")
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
    assert [q["id"] for q in pairs] == [q["id"] for q in base_meta["pairs"]]
    n = len(pairs)
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "prep_meta.json")):
        print("prep already done", args.out, flush=True)
        return
    extra_path = os.path.join(args.out, "bev_predsem.f16")
    if os.path.exists(extra_path):
        raise RuntimeError(
            "partial bev_predsem.f16 exists without prep_meta.json; "
            "refusing to delete or overwrite it")
    for fn in ("bev_feat.f16", "bev_weight.f16", "bev_extra.f16",
               "canny.u8", "grid_depth.f16", "raw_patch_feat.f16"):
        src = os.path.join(args.base_prep, fn)
        dst = os.path.join(args.out, fn)
        if os.path.exists(dst):
            if os.path.getsize(dst) != os.path.getsize(src):
                raise RuntimeError(f"existing {dst} size mismatch; "
                                   "refusing to delete or overwrite")
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    dirs640 = {}
    for name in CAMERAS:
        _t, _th, d = ground_range(name, 640, 360)
        dirs640[name] = d.astype(np.float32)
    rig_pos = {name: np.array(RIG[name]["pos"], dtype=np.float32)
               for name in CAMERAS}
    out = np.memmap(extra_path, dtype=np.float16, mode="w+",
                    shape=(n, BEV_N, BEV_N, 8))
    covs = []
    unknown_counts = collections.Counter()
    for i, q in enumerate(pairs):
        frame = "frame_%06d" % q["source_frame_index"]
        probs, depths = {}, {}
        for name in CAMERAS:
            probs[name] = semantic_onehot(
                os.path.join(args.semantic_root, q["run"], frame,
                             name + "_semantic.png"), unknown_counts)
            d = decode_carla_depth(np.asarray(Image.open(os.path.join(
                args.data_root, q["run"], frame,
                name + "_depth.png")).convert("RGB")))
            assert d.shape == (1080, 1920), (q["id"], name, d.shape)
            depths[name] = d[1::3, 1::3]
        bev, seen = sem_bev(probs, depths, dirs640, rig_pos)
        out[i] = bev.astype(np.float16)
        covs.append(float(seen.mean()))
        if (i + 1) % 50 == 0:
            print(f"gtsem prep {i+1}/{n} {time.time()-t0:.0f}s "
                  f"cov {np.mean(covs):.4f}", flush=True)
    out.flush()
    meta = dict(base_meta)
    meta["cond_channels"] = 76
    meta["method"] = (
        base_meta.get("method", "") +
        " + GT semantic BEV DIAGNOSTIC ONLY: CARLA semantic tags grouped "
        "to the same 8 channels as queue13 predicted semantic, one-hot, "
        "highest-point splat, nearest fill, appended to 68ch (76ch). "
        "Semantic GT is unavailable in a real vehicle; do not promote.")
    meta["gtsem_groups"] = GROUP_NAMES
    meta["gtsem_coverage_observed"] = round(float(np.mean(covs)), 4)
    meta["gtsem_unknown_tag_pixels"] = dict(sorted(unknown_counts.items()))
    meta["gtsem_prep_elapsed_s"] = round(time.time() - t0, 1)
    meta["diagnostic_only"] = True
    with open(os.path.join(args.out, "prep_meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"cond_channels": 76, "pairs": n,
                      "gtsem_coverage_observed":
                          meta["gtsem_coverage_observed"],
                      "elapsed_s": meta["gtsem_prep_elapsed_s"],
                      "diagnostic_only": True}), flush=True)


if __name__ == "__main__":
    main()
