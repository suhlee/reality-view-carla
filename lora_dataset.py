#!/usr/bin/env python3
"""B안 SDXL 시점 변환 LoRA 학습용 (BEV 조건, canny, GT 목표) 쌍 생성.

2026-12-16 대규모 수집 단계용. sdxl_prep.py dataset(9쌍 검증용)을
확장한 것으로, 여러 run(맵/날씨/spawn 조합)을 train/eval로 나눠
일괄 변환하고 manifest를 남긴다.

설계 요점:
- 분리(split)는 마을·날씨 단위다. run 하나가 통째로 train 또는 eval에
  들어가며, 무작위 프레임 분리는 하지 않는다 (인접 프레임 누수 방지).
- 연속 프레임 상관 제거: stride(기본 5프레임=0.25초 시뮬레이션)로
  후보를 뽑고, 직전 선택 프레임에서 ego가 min_dist(기본 1.0m) 이상
  움직였거나 yaw가 min_yaw_deg(기본 10도) 이상 변한 경우만 선택한다.
  정체로 ego가 멈춘 구간은 자동으로 탈락한다 (busy13 교훈).
- 조건은 현재 IPM BEV(±15m, 0.05m/셀, 차체 렌더링 포함)를
  768x432로 리사이즈한 이미지와 그 canny 엣지, 목표는 GT 관전
  시점(뒤 8m/높이 5m) 768x432다. 학습 해상도 512x288로의 축소는
  학습 단계에서 한다.
- BEV 기하(투영 uv/가중치)는 rig가 고정이라 한 번만 계산해 재사용한다
  (bev.make_bev와 같은 수식, 단위 테스트로 동등성 검증).
- 프롬프트는 날씨별로 다르게 기록한다 (맑은 낮/흐린 낮/노을/비).

사용법:
    python lora_dataset.py --runs runs.json --out ~/carla-work/lora-dataset \
        --rig rig.yaml --workers 8
runs.json 형식: [{"name": "town10_clear", "data_dir": ".../town10_clear",
  "map": "Town10HD_Opt", "weather": "ClearNoon", "split": "train",
  "spawn_index": 0, "traffic": 12}, ...]
출력: <out>/{train,eval}/{bev,canny,gt}/<run>_frame_XXXXXX.png,
      <out>/manifest.json (쌍별 맵/날씨/원본 프레임/stride/split/프롬프트),
      <out>/summary.json (run별 선택 수/이동 거리/정체 통계)
"""

import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

from bev import CAMERA_NAMES, FOOTPRINT, camera_axes, draw_ego_body, load_rig, project, sample_bilinear
from sdxl_prep import INFER_RES, NEGATIVE, canny_edges

EXTENT = 15.0
RES = 0.05

# 날씨 프리셋 -> 프롬프트 꼬리. 기본 프롬프트(sdxl_prep.PROMPT)는 맑은 낮 기준.
WEATHER_PROMPT = {
    "ClearNoon": "clear sunny day",
    "CloudyNoon": "overcast cloudy day",
    "WetNoon": "wet road after rain, daytime",
    "WetCloudyNoon": "wet road, overcast day",
    "MidRainyNoon": "rainy day, wet road",
    "HardRainNoon": "heavy rain, wet road",
    "SoftRainNoon": "light rain, wet road",
    "ClearSunset": "golden hour sunset",
    "CloudySunset": "cloudy sunset",
    "WetSunset": "wet road at sunset",
    "WetCloudySunset": "wet road, cloudy sunset",
    "MidRainSunset": "rain at sunset, wet road",
    "HardRainSunset": "heavy rain at sunset, wet road",
    "SoftRainSunset": "light rain at sunset, wet road",
}


def prompt_for_weather(weather):
    tail = WEATHER_PROMPT.get(weather, "daytime")
    return ("third person view of a car driving on a city street, "
            f"seen from behind and above, photorealistic, {tail}")


class BevSampler:
    """bev.make_bev와 같은 BEV 합성을 기하 캐시로 반복 수행한다."""

    def __init__(self, cams, extent=EXTENT, res=RES):
        self.extent, self.res = extent, res
        n = int(round(2 * extent / res))
        self.n = n
        cols = (np.arange(n) + 0.5) * res - extent
        rows = extent - (np.arange(n) + 0.5) * res
        yy, xx = np.meshgrid(cols, rows)
        points = np.stack([xx.ravel(), yy.ravel(), np.zeros(n * n)], axis=1)
        self.footprint = (
            (xx >= FOOTPRINT["x_min"]) & (xx <= FOOTPRINT["x_max"])
            & (yy >= FOOTPRINT["y_min"]) & (yy <= FOOTPRINT["y_max"]))
        self.per_cam = {}
        for name in CAMERA_NAMES:
            cam = cams[name]
            uv, _depth, valid = project(points, cam)
            f, _r, _u = camera_axes(cam["pitch"], cam["yaw"], cam["roll"])
            d = points[valid] - cam["pos"]
            dist = np.linalg.norm(d, axis=1)
            cosang = (d @ f) / dist
            w = ((cosang + 1.0) / 2.0) ** 2 / (1.0 + (dist / 10.0) ** 2)
            self.per_cam[name] = (uv[valid], valid, w)

    def make_bev(self, images):
        n = self.n
        acc = np.zeros((n * n, 3))
        wsum = np.zeros(n * n)
        for name in CAMERA_NAMES:
            uv, valid, w = self.per_cam[name]
            acc[valid] += sample_bilinear(images[name], uv) * w[:, None]
            wsum[valid] += w
        bev = np.zeros((n * n, 3), dtype=np.uint8)
        seen = wsum > 0
        bev[seen] = np.clip(acc[seen] / wsum[seen, None], 0, 255).astype(np.uint8)
        bev[~seen] = (30, 30, 30)
        bev_img = bev.reshape(n, n, 3)
        bev_img[self.footprint] = (60, 60, 70)
        return draw_ego_body(bev_img, self.extent, self.res)


def yaw_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def select_frames(metas, stride=5, min_dist=1.0, min_yaw_deg=10.0, skip_first=10):
    """stride 후보 중 이동/회전이 충분한 프레임만 선택한다.

    metas: frame index 순서의 meta dict 목록 (ego_location/ego_rotation 포함).
    반환: 선택된 index 목록.
    """
    selected = []
    last = None
    for i in range(skip_first, len(metas), stride):
        loc = metas[i]["ego_location"]
        yaw = metas[i]["ego_rotation"]["yaw"]
        if last is None:
            selected.append(i)
            last = (loc, yaw)
            continue
        dist = math.hypot(loc["x"] - last[0]["x"], loc["y"] - last[0]["y"])
        if dist >= min_dist or yaw_diff(yaw, last[1]) >= min_yaw_deg:
            selected.append(i)
            last = (loc, yaw)
    return selected


def run_stats(metas):
    """이동 거리/속도/정체 통계. 시뮬레이션 20Hz(0.05초) 기준."""
    locs = [m["ego_location"] for m in metas]
    path = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"])
               for a, b in zip(locs, locs[1:]))
    speeds = [math.hypot(m["ego_velocity"]["x"], m["ego_velocity"]["y"])
              for m in metas]
    stopped = [s < 0.5 for s in speeds]
    longest = cur = 0
    for s in stopped:
        cur = cur + 1 if s else 0
        longest = max(longest, cur)
    return {
        "frames": len(metas),
        "path_m": round(path, 1),
        "speed_median_mps": round(float(np.median(speeds)), 2) if speeds else None,
        "speed_max_mps": round(max(speeds), 2) if speeds else None,
        "stopped_frac": round(sum(stopped) / len(stopped), 3) if stopped else None,
        "longest_stopped_frames": longest,
        "longest_stopped_s_sim": round(longest * 0.05, 1),
    }


_SAMPLER = None


def _init_worker(rig_path):
    global _SAMPLER
    _SAMPLER = BevSampler(load_rig(rig_path))


def _build_one(job):
    frame_dir, out_paths = job
    images = {}
    for name in CAMERA_NAMES:
        images[name] = np.asarray(
            Image.open(os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
    bev = _SAMPLER.make_bev(images)
    bev_img = Image.fromarray(bev.astype(np.uint8)).resize(INFER_RES, Image.LANCZOS)
    canny_img = Image.fromarray(canny_edges(np.asarray(bev_img)))
    gt_img = Image.open(os.path.join(frame_dir, "gt.png")).convert("RGB")
    gt_img = gt_img.resize(INFER_RES, Image.LANCZOS)
    bev_img.save(out_paths["bev"])
    canny_img.save(out_paths["canny"])
    gt_img.save(out_paths["gt"])
    return out_paths["bev"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="run 목록 JSON")
    p.add_argument("--out", required=True)
    p.add_argument("--rig", default="rig.yaml")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--min-dist", type=float, default=1.0)
    p.add_argument("--min-yaw-deg", type=float, default=10.0)
    p.add_argument("--skip-first", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    with open(args.runs) as f:
        runs = json.load(f)

    manifest = []
    summary = {"stride": args.stride, "min_dist_m": args.min_dist,
               "min_yaw_deg": args.min_yaw_deg, "skip_first": args.skip_first,
               "size": list(INFER_RES), "runs": {}}
    jobs = []
    for run in runs:
        data_dir = run["data_dir"]
        if not os.path.isdir(data_dir):
            summary["runs"][run["name"]] = {"skipped": "data_dir 없음",
                                            "split": run["split"]}
            print(f"{run['name']}: SKIP (data_dir 없음)", flush=True)
            continue
        frame_dirs = sorted(d for d in os.listdir(data_dir)
                            if d.startswith("frame_"))
        if not frame_dirs:
            summary["runs"][run["name"]] = {"skipped": "프레임 없음",
                                            "split": run["split"]}
            print(f"{run['name']}: SKIP (프레임 없음)", flush=True)
            continue
        metas = []
        for d in frame_dirs:
            with open(os.path.join(data_dir, d, "meta.json")) as f:
                metas.append(json.load(f))
        selected = select_frames(metas, args.stride, args.min_dist,
                                 args.min_yaw_deg, args.skip_first)
        stats = run_stats(metas)
        meta_map = metas[0].get("map") if metas else None
        stats.update({"map": run.get("map"), "meta_map": meta_map,
                      "map_mismatch": bool(run.get("map") and meta_map
                                           and run["map"] not in meta_map),
                      "weather": run.get("weather"),
                      "split": run["split"],
                      "spawn_index": run.get("spawn_index"),
                      "traffic": run.get("traffic"),
                      "candidates_stride": len(range(args.skip_first,
                                                     len(metas), args.stride)),
                      "selected_pairs": len(selected)})
        summary["runs"][run["name"]] = stats
        print(f"{run['name']}: frames={len(metas)} path={stats['path_m']}m "
              f"stopped_frac={stats['stopped_frac']} "
              f"selected={len(selected)} split={run['split']}", flush=True)
        for kind in ("bev", "canny", "gt"):
            os.makedirs(os.path.join(args.out, run["split"], kind), exist_ok=True)
        for i in selected:
            tag = f"{run['name']}_frame_{i:06d}"
            paths = {kind: os.path.join(args.out, run["split"], kind,
                                        f"{tag}.png")
                     for kind in ("bev", "canny", "gt")}
            jobs.append((os.path.join(data_dir, frame_dirs[i]), paths))
            manifest.append({
                "id": tag, "split": run["split"], "run": run["name"],
                "map": run.get("map"), "weather": run.get("weather"),
                "spawn_index": run.get("spawn_index"),
                "traffic": run.get("traffic"),
                "source_frame_index": i,
                "source_sim_frame": metas[i].get("frame"),
                "stride": args.stride, "min_dist_m": args.min_dist,
                "ego_location": metas[i]["ego_location"],
                "ego_yaw": metas[i]["ego_rotation"]["yaw"],
                "prompt": prompt_for_weather(run.get("weather")),
                "negative_prompt": NEGATIVE,
                "bev": os.path.relpath(paths["bev"], args.out),
                "canny": os.path.relpath(paths["canny"], args.out),
                "gt": os.path.relpath(paths["gt"], args.out),
            })

    t0 = time.time()
    if args.workers > 1:
        with Pool(args.workers, initializer=_init_worker,
                  initargs=(args.rig,)) as pool:
            for done, _ in enumerate(pool.imap_unordered(_build_one, jobs), 1):
                if done % 100 == 0 or done == len(jobs):
                    print(f"pairs {done}/{len(jobs)} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    else:
        _init_worker(args.rig)
        for job in jobs:
            _build_one(job)

    os.makedirs(args.out, exist_ok=True)
    summary["pairs_total"] = len(manifest)
    summary["pairs_train"] = sum(1 for m in manifest if m["split"] == "train")
    summary["pairs_eval"] = sum(1 for m in manifest if m["split"] == "eval")
    summary["build_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"pairs": manifest, "size": list(INFER_RES),
                   "stride": args.stride, "min_dist_m": args.min_dist},
                  f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in
                      ("pairs_total", "pairs_train", "pairs_eval", "build_s")}))


if __name__ == "__main__":
    main()
