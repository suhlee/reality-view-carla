#!/usr/bin/env python3
"""(핀홀) B안 데이터셋: pin8 depth 투영 BEV -> canny 조건.
b_depth_dataset.depth_bev와 같은 규칙(셀 최고점 색, nearest 채움,
ego 렌더링), 입력만 pin8 RGB+depth. manifest 형식 동일."""
import argparse, json, os, time
import numpy as np
from PIL import Image
from bev import FOOTPRINT, draw_ego_body
from da3_multiview import decode_carla_depth
from lora_dataset import prompt_for_weather
from pin_geom import depth_to_range, detect_depth_mode, pin_dirs
from pin_rigs import PIN_RIGS
from sdxl_prep import INFER_RES, canny_edges

EXTENT, RES = 15.0, 0.05
N = int(round(2 * EXTENT / RES))

def pin_depth_bev(frame_dir, mode):
    best_z = np.full((N, N), -np.inf, dtype=np.float32)
    bev = np.zeros((N, N, 3), dtype=np.uint8)
    for prefix, *_ in PIN_RIGS["pin8"]:
        depth = decode_carla_depth(np.asarray(Image.open(
            os.path.join(frame_dir, f"{prefix}_depth.png")).convert("RGB")))
        h, w = depth.shape
        rgb = np.asarray(Image.open(os.path.join(
            frame_dir, f"{prefix}.png")).convert("RGB").resize((w, h),
                                                               Image.BILINEAR))
        dirs, cos_axis, pos, _ = pin_dirs(prefix, w, h)
        rng = depth_to_range(depth, cos_axis, mode)
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
        pts = pos[None, None, :] + dirs * rng[..., None].astype(np.float32)
        valid &= ~((np.abs(pts[..., 0]) < 2.6) & (np.abs(pts[..., 1]) < 1.2)
                   & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + EXTENT) / RES).astype(int)
        iy = ((EXTENT - pts[..., 0]) / RES).astype(int)
        ok = valid & (ix >= 0) & (ix < N) & (iy >= 0) & (iy < N)
        iy, ix, z, cols = iy[ok], ix[ok], pts[..., 2][ok], rgb[ok]
        order = np.argsort(z)
        bev[iy[order], ix[order]] = cols[order]
        best_z[iy[order], ix[order]] = z[order]
    seen = np.isfinite(best_z); coverage = float(seen.mean())
    filled = seen.copy()
    for _ in range(80):
        if filled.all(): break
        src = filled.copy(); cand = np.zeros_like(filled)
        cand[1:, :] |= src[:-1, :]; cand[:-1, :] |= src[1:, :]
        cand[:, 1:] |= src[:, :-1]; cand[:, :-1] |= src[:, 1:]
        new = cand & ~filled
        if not new.any(): break
        tmp = bev.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ss = np.zeros_like(src); sb = np.zeros_like(bev)
            ys, yt = slice(max(dy, 0), N+min(dy, 0)), slice(max(-dy, 0), N+min(-dy, 0))
            xs, xt = slice(max(dx, 0), N+min(dx, 0)), slice(max(-dx, 0), N+min(-dx, 0))
            ss[yt, xt] = src[ys, xs]; sb[yt, xt] = bev[ys, xs]
            take = new & ss; tmp[take] = sb[take]; new &= ~take
        bev = tmp; filled |= cand
    bev[~filled] = (30, 30, 30)
    cols_ = (np.arange(N) + 0.5) * RES - EXTENT
    rows_ = EXTENT - (np.arange(N) + 0.5) * RES
    yy, xx = np.meshgrid(cols_, rows_)
    fp = ((xx >= FOOTPRINT["x_min"]) & (xx <= FOOTPRINT["x_max"])
          & (yy >= FOOTPRINT["y_min"]) & (yy <= FOOTPRINT["y_max"]))
    bev[fp] = (60, 60, 70)
    return draw_ego_body(bev, EXTENT, RES), coverage

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True); p.add_argument("--out", required=True)
    args = p.parse_args(); t0 = time.time()
    runs = json.load(open(args.runs))
    first = sorted(d for d in os.listdir(runs[0]["data_dir"])
                   if d.startswith("frame_"))[:6]
    mode, scores = detect_depth_mode(
        [os.path.join(runs[0]["data_dir"], d) for d in first])
    print(f"depth mode={mode} ground_scores={scores}", flush=True)
    manifest, summary_runs, coverages = [], {}, []
    for run in runs:
        frame_dirs = sorted(d for d in os.listdir(run["data_dir"])
                            if d.startswith("frame_"))
        summary_runs[run["name"]] = {"split": run["split"],
            "map": run.get("map"), "weather": run.get("weather"),
            "pairs": len(frame_dirs)}
        print(f"{run['name']}: pairs={len(frame_dirs)}", flush=True)
        for kind in ("bev", "canny", "gt"):
            os.makedirs(os.path.join(args.out, run["split"], kind),
                        exist_ok=True)
        for d in frame_dirs:
            idx = int(d.split("_")[1]); tag = f"{run['name']}_frame_{idx:06d}"
            rel = {k: os.path.join(run["split"], k, f"{tag}.png")
                   for k in ("bev", "canny", "gt")}
            bev_arr, cov = pin_depth_bev(os.path.join(run["data_dir"], d), mode)
            coverages.append(cov)
            bev_img = Image.fromarray(bev_arr.astype(np.uint8)).resize(
                INFER_RES, Image.LANCZOS)
            bev_img.save(os.path.join(args.out, rel["bev"]))
            Image.fromarray(canny_edges(np.asarray(bev_img))).save(
                os.path.join(args.out, rel["canny"]))
            Image.open(os.path.join(run["data_dir"], d, "gt.png")) \
                .convert("RGB").resize(INFER_RES, Image.LANCZOS) \
                .save(os.path.join(args.out, rel["gt"]))
            manifest.append({"id": tag, "split": run["split"],
                "run": run["name"], "map": run.get("map"),
                "weather": run.get("weather"),
                "spawn_index": run.get("spawn_index"),
                "traffic": run.get("traffic"),
                "source_frame_index": idx,
                "prompt": prompt_for_weather(run.get("weather")),
                "depth_bev_coverage": round(float(cov), 4), **rel})
    json.dump({"pairs": manifest, "size": list(INFER_RES),
               "condition": "pinhole_pin8_sensor_depth_projection",
               "depth_mode": mode, "depth_mode_scores": scores,
               "note": "pinhole B redo; semantic GT not used as input"},
              open(os.path.join(args.out, "manifest.json"), "w"),
              ensure_ascii=False, indent=2)
    summary = {"runs": summary_runs, "pairs": len(manifest),
               "depth_mode": mode, "depth_mode_scores": scores,
               "depth_coverage_mean": round(float(np.mean(coverages)), 4),
               "elapsed_s": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
