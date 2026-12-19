#!/usr/bin/env python3
"""점구름 구성 프로파일링 (2026-12-20).

DA3 깊이 수집을 캐시로 데운 뒤, 점구름 구성 단계
(frame_points_mode 내부 + 자세 변환 + ego 제외 + 동적 제외 복셀 검사)
시간을 단계별로 잰다.
"""
import os, time, json
import numpy as np
from PIL import Image
import geo_nosem as gn
from da3_depth import CAMERAS, RIG, ground_range
from geo_reproject import EGO_HALF, load_meta, transform_points

def t():
    return time.perf_counter()

def profile_pair(da3, data_root, run, index, reps=5):
    run_dir = os.path.join(data_root, run)
    cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
    cur_meta = load_meta(cur_dir)
    # warm DA3 cache for all frames
    frames = [index + o for o in gn.DEFAULT_TEMPORAL_OFFSETS]
    for idx in frames:
        fd = os.path.join(run_dir, f"frame_{idx:06d}")
        for name in CAMERAS:
            da3.fused_depth(fd, name)
    acc = {}
    def add(k, dt): acc[k] = acc.get(k, 0.0) + dt
    npts = 0
    for _ in range(reps):
        # current frame points, instrumented replica of frame_points_mode
        cur_pts_list = []
        for fi, idx in enumerate(frames):
            fd = os.path.join(run_dir, f"frame_{idx:06d}")
            all_pts, all_cols = [], []
            for name in CAMERAS:
                t0 = t(); depth, _ = da3.fused_depth(fd, name); add("depth_cache_hit", t()-t0)
                h, w = depth.shape
                rgb_small = da3._rgb_small_cache[(fd, name)]
                t0 = t(); _tt, _th, dirs = ground_range(name, w, h); add("ground_range", t()-t0)
                t0 = t(); valid = np.isfinite(depth) & (depth > 0.3) & (depth < 80.0); add("valid_mask", t()-t0)
                t0 = t()
                pts = (np.array(RIG[name]["pos"], dtype=np.float32)[None, None, :]
                       + dirs.astype(np.float32) * depth[..., None].astype(np.float32))
                add("pts_full_image", t()-t0)
                t0 = t()
                valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
                           & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
                           & (pts[..., 2] < EGO_HALF[2]))
                add("ego_mask_full", t()-t0)
                t0 = t(); p = pts[valid]; c = rgb_small[valid]; add("boolean_index", t()-t0)
                all_pts.append(p); all_cols.append(c)
            t0 = t(); pts = np.concatenate(all_pts); cols = np.concatenate(all_cols); add("concat_frame", t()-t0)
            if fi == 0:
                cur_pts = pts; pts_list=[pts]
            else:
                t0 = t(); pts = transform_points(pts, load_meta(fd), cur_meta); add("transform", t()-t0)
                t0 = t()
                keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                         & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                         & (pts[:, 2] < EGO_HALF[2]))
                pts, cols = pts[keep], cols[keep]; add("ego_filter_past", t()-t0)
                t0 = t(); keep = gn.geometric_dynamic_keep(pts, cur_pts); add("dynamic_voxel", t()-t0)
                t0 = t(); pts, cols = pts[keep], cols[keep]; add("dynamic_index", t()-t0)
                pts_list.append(pts)
        t0 = t(); allp = np.concatenate(pts_list); add("concat_all", t()-t0)
        npts = len(allp)
    return {k: round(v/reps, 4) for k, v in sorted(acc.items(), key=lambda x: -x[1])}, npts

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", default=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    da3 = gn.Da3DepthMode(args.model, "geo", eval_gt=False)
    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]
    for run, index in specs:
        prof, npts = profile_pair(da3, args.data_root, run, index)
        print(run, index, "points", npts, "total_s", round(sum(prof.values()),4))
        print(json.dumps(prof, ensure_ascii=False))

if __name__ == "__main__":
    main()
