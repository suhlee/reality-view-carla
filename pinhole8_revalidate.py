#!/usr/bin/env python3
"""핀홀8 본선 후보 재검증: 다른 맵·날씨에서 어안4 vs 핀홀8 (2026-12-17).

Lee 선택 "핀홀8을 본선 후보로 재검증해줘". 오늘 같은 장면(Town10)
비교에서 핀홀8 IoU 0.451 > 어안4 0.419였으나 한 장면이라, 새 조건
2개 이상에서 같은 파이프라인(DINOv2 ViT-S 동결 + DA3-BASE + LSS BEV
sigma=0.10 + 빈 셀 1칸 채움(특징+SAM 게이트 점수) + SAM2.1 게이팅
@0.05 Lee 고정)으로 재검증한다. pinhole_bev.evaluate를 재사용한다.

프레임 선택: ego_log.json 기준 frame>=20에서 시작해 누적 이동
>=4m 또는 yaw 변화 >=15도가 될 때마다 다음 프레임을 고른다
(정체 near-duplicate 회피). 조건당 9프레임 목표, 부족하면 있는 만큼.

사용:
    python pinhole8_revalidate.py --out <dir> \
        --cond town12_clear:~/carla-work/reval-town12-fish:~/carla-work/reval-town12-pin8 \
        --cond town15_rain:~/carla-work/reval-town15-fish:~/carla-work/reval-town15-pin8

CARLA와 동시 실행 금지. venv-da3 + PYTHONPATH=venv-sam2.
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image

from bev_depth_empty import process_frame as process_fisheye_frame
from dinov2_lss import (CLASS_NAMES, bev_label_map, build_dinov2,
                        pca_project, pca_rgb)
from pinhole_bev import GATE_THRESHOLD, evaluate, load_sem_depth, \
    process_pinhole_frame


def select_frames(ego_log, n=9, start=20, min_dist=4.0, min_yaw=15.0):
    """이동량 기준 프레임 선택. ego_log: [{frame,x,y,yaw}]."""
    picked = []
    last = None
    for e in ego_log:
        if e["frame"] < start:
            continue
        if last is None:
            picked.append(e["frame"])
            last = e
            continue
        dist = math.hypot(e["x"] - last["x"], e["y"] - last["y"])
        dyaw = abs((e["yaw"] - last["yaw"] + 180) % 360 - 180)
        if dist >= min_dist or dyaw >= min_yaw:
            picked.append(e["frame"])
            last = e
        if len(picked) >= n:
            break
    return picked


def ego_movement(ego_log):
    total = 0.0
    for a, b in zip(ego_log, ego_log[1:]):
        total += math.hypot(b["x"] - a["x"], b["y"] - a["y"])
    return total


def load_meta(data_dir):
    p = os.path.join(data_dir, "meta.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def run_rig(rig, data_dir, frames, dino, da3, sam):
    results = []
    target_images = None
    mid = len(frames) // 2
    for k, i in enumerate(frames):
        fd = os.path.join(data_dir, f"frame_{i:06d}")
        if rig == "fisheye4":
            fish = process_fisheye_frame(fd, dino, da3, sam)
            results.append({"label": fish["label"],
                            "records": fish["view_records"]})
            if k == mid:
                target_images = fish["images"]
        else:
            _sems, gt_depths = load_sem_depth(fd)
            sems = _sems
            label, _p, _v = bev_label_map(sems, gt_depths)
            records = process_pinhole_frame(fd, "pin8", dino, da3, sam)
            results.append({"label": label, "records": records})
    all_feat = np.concatenate(
        [r["feat"] for res in results for r in res["records"]], axis=0)
    proj, _m, _c, _e = pca_project(all_feat)
    offset = 0
    for res in results:
        for r in res["records"]:
            n = len(r["feat"])
            r["feat64"] = proj[offset:offset + n]
            offset += n
    veh_idx = CLASS_NAMES.index("vehicle")
    return results, {
        "label_vehicle_cells_per_frame": [
            int((res["label"] == veh_idx).sum()) for res in results],
        "label_vehicle_cells_total": int(sum(
            (res["label"] == veh_idx).sum() for res in results)),
        "variants": evaluate(results),
    }, target_images


def aggregate(cond_metrics):
    """조건별 counts를 합산해 전체 지표. cond_metrics: {cond:{rig:{...}}}"""
    from sam2_busy13 import metric
    agg = {}
    for rig in ("fisheye4", "pin8"):
        agg[rig] = {}
        for variant in ("sigma010", "sigma010_fill"):
            counts = {}
            covs, nears, labels = [], [], 0
            for cond in cond_metrics.values():
                entry = cond[rig]["variants"][variant]
                for key, m in entry["counts"].items():
                    c = counts.setdefault(key, [0, 0, 0])
                    c[0] += m["tp"]; c[1] += m["fp"]; c[2] += m["fn"]
                covs.append(entry["coverage_mean"]["bev_coverage_pct"])
                nears.append(entry["near_mean"]["near_0_3m_coverage_pct"])
                labels += cond[rig]["label_vehicle_cells_total"]
            agg[rig][variant] = {
                "counts": {k: metric(*v) for k, v in sorted(counts.items())},
                "bev_coverage_pct_mean": float(np.mean(covs)),
                "near_0_3m_coverage_pct_mean": float(np.mean(nears)),
                "label_vehicle_cells_total": labels,
            }
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="append", required=True,
                    help="name:fisheye_dir:pin8_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint",
                    default="~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt")
    ap.add_argument("--da3-model", default="~/carla-work/da3-weights/DA3-BASE")
    ap.add_argument("--dino-weights",
                    default="~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    from depth_anything_3.api import DepthAnything3
    from sam2_busy13 import load_sam2
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    dino, load_info = build_dinov2(os.path.expanduser(args.dino_weights),
                                   "vits14")
    assert not load_info["missing"], load_info
    sam, sam_info = load_sam2(os.path.expanduser(args.checkpoint))
    da3 = DepthAnything3.from_pretrained(
        os.path.expanduser(args.da3_model)).to("cuda").eval()
    print("모델 로드 완료", flush=True)

    metrics = {"gate_threshold": GATE_THRESHOLD, "sam": sam_info,
               "frame_selection": "frame>=20, 누적 이동>=4m 또는 yaw>=15도, "
                                  "조건당 최대 9프레임",
               "conditions": {}}
    for spec in args.cond:
        name, fish_dir, pin_dir = spec.split(":")
        fish_dir = os.path.expanduser(fish_dir)
        pin_dir = os.path.expanduser(pin_dir)
        with open(os.path.join(fish_dir, "ego_log.json")) as f:
            fish_log = json.load(f)
        with open(os.path.join(pin_dir, "ego_log.json")) as f:
            pin_log = json.load(f)
        frames = select_frames(fish_log)
        # ego 궤적 동일성: 선택 프레임 위치 차이
        fish_by = {e["frame"]: e for e in fish_log}
        pin_by = {e["frame"]: e for e in pin_log}
        traj_diff = [math.hypot(fish_by[i]["x"] - pin_by[i]["x"],
                                fish_by[i]["y"] - pin_by[i]["y"])
                     for i in frames if i in pin_by]
        print(f"== {name} frames={frames} traj_diff_max="
              f"{max(traj_diff) if traj_diff else None}", flush=True)
        cond = {
            "frames": frames,
            "ego_movement_m_fisheye": round(ego_movement(fish_log), 1),
            "ego_movement_m_pin8": round(ego_movement(pin_log), 1),
            "trajectory_diff_m_max": round(max(traj_diff), 3)
            if traj_diff else None,
            "meta_fisheye": load_meta(fish_dir),
            "meta_pin8": load_meta(pin_dir),
        }
        save = {}
        for rig, data_dir in (("fisheye4", fish_dir), ("pin8", pin_dir)):
            t0 = time.time()
            results, entry, target_images = run_rig(
                rig, data_dir, frames, dino, da3, sam)
            entry["process_s"] = round(time.time() - t0, 1)
            entry["cameras"] = 4 if rig == "fisheye4" else 8
            entry["views_per_frame"] = 12 if rig == "fisheye4" else 8
            cond[rig] = entry
            mid = results[len(results) // 2]
            save[f"gt_vehicle_{rig}"] = \
                mid["label"] == CLASS_NAMES.index("vehicle")
            save[f"label_{rig}"] = mid["label"]
            for variant in ("sigma010", "sigma010_fill"):
                feat, weight = mid["bev"][variant]
                pred = mid["pred"][variant]
                gated = pred & (mid["sam_score"][variant] > GATE_THRESHOLD)
                save[f"pred_{rig}_{variant}"] = pred
                save[f"gated_{rig}_{variant}"] = gated
                save[f"weight_{rig}_{variant}"] = weight
                Image.fromarray(pca_rgb(feat, weight)).save(os.path.join(
                    args.out, f"{name}_pca_{rig}_{variant}.png"))
            if rig == "fisheye4" and target_images is not None:
                import bev as bev_mod
                cams = bev_mod.load_rig(os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
                bev_img, _c, _x, _y, _f = bev_mod.make_bev(
                    target_images, cams, extent=15.0, res=0.05,
                    body_render=True)
                Image.fromarray(bev_img).save(
                    os.path.join(args.out, f"{name}_bev_body.png"))
        # 대표 프레임 카메라 뷰
        mid_frame = frames[len(frames) // 2]
        for src_dir, src, dst in (
                (fish_dir, "front.png", f"{name}_view_fisheye_front.png"),
                (fish_dir, "gt.png", f"{name}_view_gt.png"),
                (pin_dir, "pin_0.png", f"{name}_view_pin8_front.png"),
                (pin_dir, "pin_1.png", f"{name}_view_pin8_diag.png")):
            p = os.path.join(src_dir, f"frame_{mid_frame:06d}", src)
            if os.path.exists(p):
                Image.open(p).save(os.path.join(args.out, dst))
        cond["representative_frame"] = mid_frame
        np.savez_compressed(os.path.join(args.out, f"{name}_masks.npz"),
                            **save)
        metrics["conditions"][name] = cond
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

    metrics["aggregate"] = aggregate(metrics["conditions"])
    metrics["vram_peak_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
    metrics["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
