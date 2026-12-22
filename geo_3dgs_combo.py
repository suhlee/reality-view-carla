#!/usr/bin/env python3
"""3DGS 렌더 x 깊이 5종 조합 실험 (2026-12-22, 조합표 2단계).

질문: 마지막 그리기 단계만 기존 점구름 소프트 스플랫에서
3DGS(3D Gaussian Splatting, 점 대신 타원형 덩어리로 그리고
앞쪽부터 알파 합성해 가림을 처리하는 방식)로 바꾸면, 같은
깊이·같은 누적에서 뭉개짐이 줄고 SSIM(화면 유사도)·엣지
F1(윤곽 일치도)이 좋아지는가?

조건 통일 (기존 원본 재현과 같은 잣대):
- town10_day 표시 50프레임(indices 20:118:2), 키프레임 26장.
- 누적 오프셋 (0,-4,-8)=0.4초, 표시 평활 slerp2_ema05 동일.
- 깊이 소스 생성은 geo_sdxl_combo.make_depth_src 재사용
  (DA3/VGGT/MapAnything/pi3/Camera3R 원본 설정 그대로).
- 모델마다 점구름을 한 번만 모아 base(기존 scale30_tol15)와
  3DGS 변형들을 같은 점구름으로 렌더한다(공정 A/B).
- base 재현값이 기록값과 0.01 넘게 어긋나면 경고 출력.
  그 경우 조건이 달라진 것이므로 비교를 중단하고 원인을 찾을 것.

변형 (geo_3dgs_memo.md 격자):
- base_scale30: 기존 렌더 대조군.
- gs_screen30_op085: 번짐 동등 조건, 알파 합성 효과만 분리.
- gs_const007_op085 / gs_dist_op085 / gs_dist_op060:
  크기·불투명도.
- gs_dist_vox005_op085: 5cm 복셀 축소(중복점 병합).
- gs_dist_op085_alpha03: 구멍 판정 알파 임계값 0.3(기본 0.5).
법선 정렬 납작 가우시안(gs_flat_*)은 법선이 아직 없어 제외.

판정 게이트 (회색 씻김 함정 방지, combo_sharp와 동일):
엣지 F1이 max(0.12, 자기 base 엣지의 80%) 이상인 변형 중
SSIM 최고를 gated_best로 고른다. SSIM만 오르고 엣지가
무너진 변형은 채택 후보가 아니다.

실행 (메인 서버, CARLA 미실행, GPU 경합 없을 때, 모델별
별도 프로세스 권장 - VRAM 잔류 방지):
  python geo_3dgs_combo.py plan
  python geo_3dgs_combo.py run --model da3 --out <dir>/da3
  ... vggt / mapanything / pi3 / camera3r 동일
gsplat(Apache-2.0) 미설치면 run이 설치 안내와 함께 중단한다.
자동 설치는 하지 않는다(디스크 여유 확인 후 수동 결정).
가중치·토큰은 서버에만 둔다.
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np
from PIL import Image

from geo_3dgs_render import VARIANTS, gsplat_status, render_3dgs
from geo_sdxl_combo import MODELS, make_depth_src

# (이름, render_3dgs kwargs 또는 None=기존 렌더)
RUN_VARIANTS = [
    ("base_scale30", None),
    ("gs_screen30_op085", dict(VARIANTS["gs_screen30_op085"])),
    ("gs_const007_op085", dict(VARIANTS["gs_const007_op085"])),
    ("gs_dist_op085", dict(VARIANTS["gs_dist_op085"])),
    ("gs_dist_op060", dict(VARIANTS["gs_dist_op060"])),
    ("gs_dist_vox005_op085", dict(VARIANTS["gs_dist_vox005_op085"])),
    ("gs_dist_op085_alpha03",
     {**VARIANTS["gs_dist_op085"], "alpha_threshold": 0.3}),
]
DA3_BASE = {"ssim": 0.5745, "coverage": 0.9109, "edge_f1": 0.1776}


def plan():
    print("모델 5종 x 변형", len(RUN_VARIANTS),
          "종(base 포함) x 키프레임 26장, 표시 50프레임")
    for name, kw in RUN_VARIANTS:
        print(" ", name, kw or "기존 scale30_tol15")
    print("gsplat 상태:", gsplat_status())
    print("깊이 추론은 모델당 1회(점구름 재사용), 렌더만 변형 수만큼 반복.")


def render_variant_3dgs(key_points, indices, gts, metas, kwargs,
                        max_gaussians):
    """render_sequence와 같은 모양: 표시 이미지/커버리지/시간/키 엣지."""
    from geo_night_gap import slerp2_ema05_sequence
    from geo_splat import edge_f1
    from geo_video import is_keyframe
    total = len(indices)
    renders, zbufs = [None] * total, [None] * total
    coverages = [None] * total
    render_ms, edge_f1s, infos = [], [], []
    ki = 0
    for n in range(total):
        if not is_keyframe(n, total):
            continue
        points, colors = key_points[ki]
        ki += 1
        t0 = time.perf_counter()
        img, cov, zbuf, info = render_3dgs(
            points, colors, backend="gsplat", ego=True,
            ego_brightness=1.0, max_gaussians=max_gaussians, **kwargs)
        render_ms.append((time.perf_counter() - t0) * 1000)
        renders[n], zbufs[n], coverages[n] = img, zbuf, cov
        edge_f1s.append(edge_f1(img, gts[n]))
        infos.append(info)
    imgs, holes = slerp2_ema05_sequence(renders, zbufs, metas)
    hole_iter = iter(holes)
    for n in range(total):
        if not is_keyframe(n, total):
            coverages[n] = 1.0 - next(hole_iter)
    agg = {
        "points_in_median": int(statistics.median(
            i["points_in"] for i in infos)),
        "gaussians_median": int(statistics.median(
            i["gaussians"] for i in infos)),
        "build_ms_median": round(statistics.median(
            i["build_ms"] for i in infos), 1),
        "gs_render_ms_median": round(statistics.median(
            i["render_ms"] for i in infos), 1),
        "hole_frac_before_ego_mean": round(float(np.mean(
            [i["hole_frac_before_ego"] for i in infos])), 4),
    }
    return imgs, coverages, render_ms, edge_f1s, agg


def run(args):
    status = gsplat_status()
    print("gsplat", status, flush=True)
    if not status["installed"]:
        raise SystemExit(
            "gsplat 미설치로 중단. 디스크 여유 확인 후 서버 venv에 "
            "설치할 것(Apache-2.0). 자동 설치는 하지 않음.")
    from geo_flicker import label_frame
    from geo_night_gap import render_sequence, sequence_metrics
    from geo_nosem import (DEFAULT_TEMPORAL_OFFSETS, PointCacheGpu,
                           warmup_splat_kernel)
    from geo_splat import edge_f1
    from geo_video import _load_gt, _load_meta, is_keyframe

    os.makedirs(args.out, exist_ok=True)
    indices = list(range(20, 119, 2))
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i) for i in indices]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    src = make_depth_src(args.model, args)
    cache = PointCacheGpu(src)
    key_points, collect_ms = [], []
    for n, index in enumerate(indices):
        if not is_keyframe(n, len(indices)):
            continue
        t0 = time.perf_counter()
        key_points.append(cache.collect_gpu(
            args.data_root, args.run, index,
            offsets=DEFAULT_TEMPORAL_OFFSETS))
        collect_ms.append((time.perf_counter() - t0) * 1000)
        print("collect", index, flush=True)
    cache.clear()
    del src
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    results, images = {}, {}
    for name, kwargs in RUN_VARIANTS:
        try:
            if kwargs is None:
                imgs, covs, render_ms, f1s = render_sequence(
                    key_points, indices, gts, metas, ego=1.0,
                    splat_mode="scale30_tol15")
                agg = {}
            else:
                imgs, covs, render_ms, f1s, agg = render_variant_3dgs(
                    key_points, indices, gts, metas, kwargs,
                    args.max_gaussians)
            m = sequence_metrics(
                imgs, gts, covs,
                [c + r for c, r in zip(collect_ms, render_ms)])
            m.pop("rows", None)
            disp_f1 = float(np.mean(
                [edge_f1(im, gt) for im, gt in zip(imgs, gts)]))
            results[name] = {
                **m, "edge_f1": round(disp_f1, 4),
                "edge_f1_key": round(float(np.mean(f1s)), 4),
                "render_median_ms": round(
                    statistics.median(render_ms), 1), **agg}
            images[name] = imgs
            print(args.model, name, json.dumps(results[name]),
                  flush=True)
        except Exception as e:  # 변형 하나 실패해도 나머지는 계속
            print(args.model, name, "FAILED", repr(e), flush=True)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    base = results["base_scale30"]
    recorded = MODELS[args.model]["recorded"]
    repro_warn = abs(base["ssim_mean"] - recorded["ssim"]) > 0.01
    if repro_warn:
        print("WARNING base 재현 어긋남:", base["ssim_mean"],
              "vs 기록", recorded["ssim"], flush=True)
    gate = max(0.12, 0.8 * base["edge_f1"])
    gated = [n for n in results if n != "base_scale30"
             and results[n]["edge_f1"] >= gate]
    gated_best = (max(gated, key=lambda n: results[n]["ssim_mean"])
                  if gated else None)
    summary = {
        "model": args.model, "label": MODELS[args.model]["label"],
        "license": MODELS[args.model]["license"],
        "variants": results, "recorded": recorded,
        "repro_warn": repro_warn, "edge_gate": round(gate, 4),
        "gated_best": gated_best, "da3_base": DA3_BASE,
        "collect_median_ms": round(statistics.median(collect_ms), 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("GATED_BEST", args.model, gated_best,
          results[gated_best]["ssim_mean"] if gated_best else None,
          results[gated_best]["edge_f1"] if gated_best else None,
          "base", base["ssim_mean"], base["edge_f1"], flush=True)

    mid = len(indices) // 2
    rows = []
    for tag in ("base_scale30", gated_best):
        if not tag:
            continue
        rows.append(label_frame(
            gts[mid], images[tag][mid],
            f"{args.model} {tag} SSIM {results[tag]['ssim_mean']} "
            f"edge {results[tag]['edge_f1']} "
            f"cov {results[tag]['coverage_mean']}",
            smoothing="slerp2_ema05"))
    if rows:
        Image.fromarray(np.vstack(rows)).save(
            os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    if gated_best:
        seg = os.path.join(args.out, "frames")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[gated_best], gts)):
            Image.fromarray(label_frame(
                gt, img,
                f"{args.model} {gated_best} frame {indices[n]}",
                smoothing="slerp2_ema05")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out,
                          f"gt_vs_{args.model}_3dgs_gated.mp4")],
            check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True,
                   choices=list(MODELS))
    r.add_argument("--out", required=True)
    r.add_argument("--data-root",
                   default=os.path.expanduser("~/carla-work"))
    r.add_argument("--run", default="geo-night-ped-data/town10_day")
    r.add_argument("--da3-model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    r.add_argument("--lora-file", default=os.path.expanduser(
        "~/carla-work/camera3r-lora-out/camera3r_lora_vggt.pth"))
    r.add_argument("--max-gaussians", type=int, default=1500000)
    args = ap.parse_args()
    if args.cmd == "plan":
        plan()
    else:
        run(args)


if __name__ == "__main__":
    main()
