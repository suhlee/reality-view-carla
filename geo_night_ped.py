#!/usr/bin/env python3
"""야간·보행자 장면 일반화 검증 (2026-12-20, Lee 결정).

현재 파이프라인(무시맨틱 기하 재투영: 어안 4대 -> DA3 깊이 추정
-> 점구름 -> soft r2 스플랫 -> 추출 Model3 ego -> harmonic_fast
구멍 채움, short 0.4초 시간 누적)은 주간·비 장면만 검증됐다.
이 실험은 같은 Town10HD_Opt·같은 스폰·같은 교통 시드에서 조건만
바꾼 4장면을 비교한다.

- town10_day: ClearNoon, 교통 15대, 보행자 없음 (대조군)
- town10_night: ClearNight, 교통 15대, 보행자 없음
- town10_ped: ClearNoon, 교통 15대, AI 보행자 40명
- town10_night_ped: ClearNight, 교통 15대, AI 보행자 40명

장면마다 대표 3프레임을 렌더한다. 보행자 장면은 시맨틱
어안 4장에서 보행자 태그(12) 픽셀이 많은 프레임을 간격
50프레임 이상으로 골라, 보행자가 실제로 화면에 있는 경우를
평가한다. 시맨틱은 프레임 선택·보행자 픽셀 계수에만 쓰고
렌더 파이프라인 자체는 무시맨틱(geo_both)이다.

지표: SSIM/PSNR/엣지 F1(높을수록 좋음), 커버리지(관측 픽셀
비율), 구멍 비율·최대 덩어리, 구멍 MAE(harmonic_fast 기본
채움 vs nearest 기존 방식), GT 밝기, 보행자 픽셀 수.
"""
import argparse
import json
import logging
import os
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

SCENES = [
    ("town10_day", "day control"),
    ("town10_night", "night"),
    ("town10_ped", "day+pedestrians"),
    ("town10_night_ped", "night+pedestrians"),
]
PED_TAG = 12
CAMERAS = ("front", "rear", "left", "right")


def select_indices(scores, count=3, min_gap=50, lo=40, hi=240):
    """scores: {index: score}. 간격 min_gap 이상으로 상위 count개.

    보행자 장면에서 같은 보행자 무리의 연속 프레임을 중복
    선택하지 않기 위한 순수 함수 (단위 테스트 대상).
    """
    ranked = sorted(
        ((i, s) for i, s in scores.items() if lo <= i <= hi),
        key=lambda kv: -kv[1])
    picked = []
    for idx, _score in ranked:
        if all(abs(idx - p) >= min_gap for p in picked):
            picked.append(idx)
        if len(picked) >= count:
            break
    return sorted(picked)


def ped_pixels(frame_dir):
    """시맨틱 어안 4장의 보행자 태그 픽셀 합계. 없으면 0."""
    total = 0
    for name in CAMERAS:
        path = os.path.join(frame_dir, f"{name}_semantic.png")
        if not os.path.exists(path):
            continue
        sem = np.asarray(Image.open(path))
        sem = sem[:, :, 0] if sem.ndim == 3 else sem
        total += int((sem == PED_TAG).sum())
    return total


def scene_summary(rows):
    """장면별 평균 집계 (순수 함수, 단위 테스트 대상)."""
    keys = ("ssim", "psnr", "edge_f1", "coverage", "hole_frac",
            "hole_mae_harmonic", "hole_mae_nearest", "gt_brightness",
            "ped_px", "anchor_frac_mean", "past_kept_frac",
            "ego_speed_kmh")
    return {k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in keys if rows and k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--pairs", default=None,
                    help="run:idx,idx;run:idx 형식. 생략하면 자동 선택")
    ap.add_argument("--scenes", default=None,
                    help="run=label;run=label 형식. 생략하면 기본 4장면")
    args = ap.parse_args()
    scenes = SCENES
    if args.scenes:
        scenes = []
        for part in args.scenes.split(";"):
            run, label = part.split("=", 1)
            scenes.append((run, label))
    os.makedirs(args.out, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    from geo_da3 import image_metrics
    from geo_ego import draw_ego_default, ego_renderer_status
    from geo_inpaint import fill_holes, hole_stats
    from geo_nosem import Da3DepthMode, collect_variant, load_meta
    from geo_splat import edge_f1, splat_soft

    # 프레임 선택
    if args.pairs:
        specs = []
        for part in args.pairs.split(";"):
            run, idxs = part.split(":")
            specs += [(run, int(i)) for i in idxs.split(",")]
    else:
        specs = []
        for run, _label in scenes:
            run_dir = os.path.join(args.data_root, run)
            frames = sorted(d for d in os.listdir(run_dir)
                            if d.startswith("frame_"))
            if "ped" in run:
                scores = {}
                for d in frames:
                    idx = int(d.split("_")[1])
                    if idx % 5 == 0:
                        scores[idx] = ped_pixels(
                            os.path.join(run_dir, d))
                picked = select_indices(scores)
                print(run, "ped scores top",
                      sorted(scores.items(), key=lambda kv: -kv[1])[:5],
                      "picked", picked, flush=True)
            else:
                picked = [60, 130, 200]
            specs += [(run, i) for i in picked]

    da3 = Da3DepthMode(args.model, "geo", eval_gt=False)
    by_anchor = {"geo": da3, "sem": da3}

    rows, sheets = [], {}
    for run, idx in specs:
        pid = f"{run}_{idx}"
        frame_dir = os.path.join(args.data_root, run,
                                 f"frame_{idx:06d}")
        points, colors, gt, used, extra = collect_variant(
            args.data_root, run, idx, by_anchor, "geo_both")
        img, _hole, zbuf = splat_soft(points, colors, 2.0)
        img, zbuf = draw_ego_default(img, zbuf)
        hole = ~np.isfinite(zbuf)
        filled = fill_holes(img, hole, "harmonic_fast")
        nearest = fill_holes(img, hole, "nearest")
        m = image_metrics(filled, gt, filled)

        def hole_mae(im):
            return (float(np.abs(im[hole].astype(np.float64)
                                 - gt[hole].astype(np.float64)).mean())
                    if hole.any() else 0.0)

        meta = load_meta(frame_dir)
        vel = meta.get("ego_velocity", {})
        speed = float(np.sqrt(vel.get("x", 0) ** 2
                              + vel.get("y", 0) ** 2
                              + vel.get("z", 0) ** 2)) * 3.6
        row = {
            "id": pid, "run": run, "index": idx,
            "ssim": round(m["ssim_gt"], 4),
            "psnr": m["psnr_gt"],
            "edge_f1": round(edge_f1(filled, gt), 4),
            "coverage": round(float((~hole).mean()), 4),
            "hole": hole_stats(hole),
            "hole_frac": round(float(hole.mean()), 4),
            "hole_mae_harmonic": round(hole_mae(filled), 2),
            "hole_mae_nearest": round(hole_mae(nearest), 2),
            "gt_brightness": round(float(gt.mean()), 2),
            "ped_px": ped_pixels(frame_dir),
            "points": int(len(points)),
            "frames_used": used,
            "anchor_frac_mean": round(extra["anchor_frac_mean"], 4),
            "past_kept_frac": round(extra["past_kept_frac"], 4),
            "ego_speed_kmh": round(speed, 1),
        }
        rows.append(row)
        sheets[pid] = (gt, filled)
        Image.fromarray(gt).save(os.path.join(args.out, f"{pid}_gt.jpg"),
                                 quality=88)
        Image.fromarray(filled).save(
            os.path.join(args.out, f"{pid}_result.jpg"), quality=88)
        print(pid, "ssim", row["ssim"], "cov", row["coverage"],
              "hole_mae", row["hole_mae_harmonic"],
              "ped_px", row["ped_px"],
              "bright", row["gt_brightness"], flush=True)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    summary = {
        "scenes": {run: scene_summary(
            [r for r in rows if r["run"] == run])
            for run, _ in scenes},
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2),
        "ego_renderer": ego_renderer_status(),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))

    # 콘택트 시트: 장면별 대표 1쌍, GT | 결과 2분할.
    W, H = 640, 360
    reps = []
    for run, label in scenes:
        cand = [r for r in rows if r["run"] == run]
        if cand:
            reps.append((label, max(cand, key=lambda r: r["ped_px"])
                         if "ped" in run else cand[1]
                         if len(cand) > 1 else cand[0]))
    sheet = Image.new("RGB", (W * 2, (H + 24) * len(reps)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, (label, row) in enumerate(reps):
        gt, filled = sheets[row["id"]]
        y = r * (H + 24)
        sheet.paste(Image.fromarray(gt).resize((W, H)), (0, y + 24))
        sheet.paste(Image.fromarray(filled).resize((W, H)),
                    (W, y + 24))
        draw.text((6, y + 6),
                  f"{label} {row['id']} GT (ground truth)",
                  fill=(255, 255, 255))
        draw.text((W + 6, y + 6),
                  f"result SSIM {row['ssim']} cov {row['coverage']} "
                  f"ped_px {row['ped_px']}",
                  fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)

    # 전체 12쌍 GT | 결과 시트.
    W2, H2 = 512, 288
    sheet2 = Image.new("RGB", (W2 * 2, (H2 + 22) * len(rows)),
                       (15, 15, 15))
    draw2 = ImageDraw.Draw(sheet2)
    for r, row in enumerate(rows):
        gt, filled = sheets[row["id"]]
        y = r * (H2 + 22)
        sheet2.paste(Image.fromarray(gt).resize((W2, H2)), (0, y + 22))
        sheet2.paste(Image.fromarray(filled).resize((W2, H2)),
                     (W2, y + 22))
        draw2.text((6, y + 5), f"{row['id']} GT",
                   fill=(255, 255, 255))
        draw2.text((W2 + 6, y + 5),
                   f"result SSIM {row['ssim']} cov {row['coverage']}",
                   fill=(255, 255, 255))
    sheet2.save(os.path.join(args.out, "contact_sheet_all.jpg"),
                quality=88)


if __name__ == "__main__":
    main()
