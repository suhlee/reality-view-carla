#!/usr/bin/env python3
"""기하 재투영 빈곳 제한 복구 실험 (2026-12-21, Lee 지시).

2026-12-18 확산 복구는 가이드 없이 SDXL img2img를 구멍
마스크 안에서만 합성해도 SSIM이 떨어져 기각됐다(내용을
지어냄). 이번에는 빈곳만, 의미 지도·깊이 가이드로 강하게
묶어 제한적으로 복구한다.

- 베이스: 현재 기본 기하 재투영(DA3 views4_down + cross_mean
  + 누적 간격4 + scale30_tol15 + harmonic_fast 구멍 채움).
- 가이드: 의미 지도(CARLA 시맨틱 정답을 같은 점구름으로
  투영한 라벨 화면이라 상한 진단이다. 실차에서는 분할
  모델 출력으로 교체해야 한다)와 깊이(zbuf) 경계를 합친
  canny 구조 이미지. ControlNet(구조 가이드 모델) 강도를
  강하게 건다.
- 복구: SDXL ControlNet 인페인팅(빈곳 마스크 안만 생성),
  합성은 원래 빈곳 픽셀에만 하고 밖은 바이트 동일을 assert.
- 비교: 베이스 vs 강한 가이드(cond1.2·strength0.35) vs
  약한 변형(cond0.8·strength0.25). 같은 주간 구간 표시
  50프레임·키프레임 26장, SSIM·커버리지·엣지 F1·빈곳 MAE.

단계: collect(venv-da3) -> repair(venv-sdxl) -> report(venv-da3)
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np
from PIL import Image

# CARLA 시맨틱 태그 -> 가이드 색 (주요 클래스만)
SEM_PALETTE = {
    0: (0, 0, 0), 1: (70, 70, 70), 2: (160, 160, 160),
    3: (120, 80, 60), 4: (200, 200, 200), 5: (90, 90, 90),
    6: (180, 180, 180), 7: (50, 120, 50), 8: (100, 160, 80),
    9: (60, 60, 120), 10: (220, 40, 40), 11: (255, 200, 0),
    12: (255, 120, 0), 13: (0, 200, 200), 14: (255, 0, 255),
    15: (128, 128, 0), 16: (0, 128, 128), 17: (200, 100, 100),
    18: (100, 100, 200), 19: (150, 150, 150), 20: (80, 80, 80),
    21: (240, 240, 240), 22: (30, 30, 30),
}


def sem_color_image(frame_dir, name, w=640, h=360):
    sem = np.asarray(Image.open(os.path.join(
        frame_dir, f"{name}_semantic.png")))
    sem = sem[:, :, 0] if sem.ndim == 3 else sem
    small = np.asarray(Image.fromarray(sem).resize(
        (w, h), Image.NEAREST))
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for tag, color in SEM_PALETTE.items():
        out[small == tag] = color
    return out


def stage_collect(args):
    from da3_depth import CAMERAS
    from geo_night_gap import collect_key_points
    from geo_nosem import (DEFAULT_TEMPORAL_OFFSETS,
                           Da3DepthMode, PointCacheGpu, render,
                           warmup_splat_kernel)
    from geo_video import _load_gt, _load_meta, is_keyframe
    os.makedirs(args.out, exist_ok=True)
    start, end, stride = (int(v) for v in args.segment.split(":"))
    indices = list(range(start, end + 1, stride))
    print("splat warmup", warmup_splat_kernel(), flush=True)
    da3 = Da3DepthMode(args.model, "geo", night=False)
    print("da3 warmup", da3.warmup_compile(), flush=True)
    key_points, collect_ms = collect_key_points(
        da3, args.data_root, args.run, indices,
        DEFAULT_TEMPORAL_OFFSETS)
    # 의미 지도 점구름: 같은 깊이 캐시를 쓰되 색상 캐시를
    # 시맨틱 팔레트로 바꿔 두 번째로 수집한다.
    run_dir = os.path.join(args.data_root, args.run)
    for index in indices:
        frame_dir = os.path.join(run_dir, f"frame_{index:06d}")
        for off in DEFAULT_TEMPORAL_OFFSETS:
            fd = os.path.join(run_dir, f"frame_{index + off:06d}")
            if os.path.isdir(fd):
                da3.preload_frame(fd)
                for name in CAMERAS:
                    da3._rgb_small_cache[(fd, name)] = \
                        sem_color_image(fd, name)
    sem_cache = PointCacheGpu(da3)
    sem_points = []
    for n, index in enumerate(indices):
        if not is_keyframe(n, len(indices)):
            continue
        sem_points.append(sem_cache.collect_gpu(
            args.data_root, args.run, index,
            offsets=DEFAULT_TEMPORAL_OFFSETS))
    sem_cache.clear()

    rows = []
    ki = 0
    for n, index in enumerate(indices):
        if not is_keyframe(n, len(indices)):
            continue
        points, colors = key_points[ki]
        img, cov, zbuf = render(
            points, colors, modes=("soft_r2",),
            return_zbuf=True, ego_brightness=1.0)["soft_r2"]
        sem_img, _, _ = render(
            sem_points[ki][0], sem_points[ki][1],
            modes=("soft_r2",), return_zbuf=True,
            ego_brightness=1.0)["soft_r2"]
        hole = ~np.isfinite(zbuf)
        tag = f"key_{ki:02d}_frame_{index:06d}"
        Image.fromarray(img).save(
            os.path.join(args.out, f"{tag}_base.png"))
        Image.fromarray(sem_img).save(
            os.path.join(args.out, f"{tag}_sem.png"))
        np.save(os.path.join(args.out, f"{tag}_zbuf.npy"), zbuf)
        np.save(os.path.join(args.out, f"{tag}_hole.npy"), hole)
        gt = _load_gt(args.data_root, args.run, index)
        Image.fromarray(gt).save(
            os.path.join(args.out, f"{tag}_gt.png"))
        rows.append({"ki": ki, "index": index, "tag": tag,
                     "coverage": round(float(cov), 4),
                     "hole_frac": round(float(hole.mean()), 4),
                     "collect_ms": round(collect_ms[ki], 1)})
        print(tag, rows[-1], flush=True)
        ki += 1
    # 표시 구간 전체 GT/메타는 report 단계에서 다시 읽는다.
    with open(os.path.join(args.out, "collect.json"), "w") as f:
        json.dump({"run": args.run, "segment": args.segment,
                   "indices": indices, "rows": rows},
                  f, ensure_ascii=False, indent=2)


def guide_image(sem_img, zbuf):
    """의미 지도 경계 + 깊이 경계 canny 구조 가이드."""
    import cv2
    depth = np.where(np.isfinite(zbuf), zbuf, 0).astype(np.float32)
    finite = depth[depth > 0]
    lo, hi = np.percentile(finite, [2, 98]) if len(finite) else (0, 1)
    depth_u8 = np.clip((depth - lo) / max(hi - lo, 1e-6) * 255,
                       0, 255).astype(np.uint8)
    depth_u8[~np.isfinite(zbuf)] = 0
    edges = cv2.Canny(sem_img, 30, 90)
    edges = np.maximum(edges, cv2.Canny(depth_u8, 30, 90))
    return np.repeat(edges[:, :, None], 3, axis=2)


VARIANTS = {
    "strong": {"cond": 1.2, "strength": 0.35},
    "mild": {"cond": 0.8, "strength": 0.25},
}


def stage_repair(args):
    import cv2
    import torch
    from diffusers import (ControlNetModel,
                           StableDiffusionXLControlNetInpaintPipeline)
    with open(os.path.join(args.out, "collect.json")) as f:
        collect = json.load(f)
    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16,
        variant="fp16")
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        args.sdxl, controlnet=controlnet,
        torch_dtype=torch.float16, variant="fp16")
    # 메인 8GiB에서는 model offload가 로딩 중 OOM이라
    # 기존 SDXL 실험과 같은 sequential CPU offload를 쓴다.
    pipe.enable_sequential_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    prompt = ("photorealistic driving scene from behind and above "
              "a car, asphalt road with lane markings, sidewalk, "
              "buildings, trees, parked cars, daylight, sharp")
    negative = ("cartoon, painting, blurry, distorted, extra cars, "
                "text, watermark")
    results = {}
    for vname, cfg in VARIANTS.items():
        times = []
        for row in collect["rows"]:
            tag = row["tag"]
            base = np.asarray(Image.open(os.path.join(
                args.out, f"{tag}_base.png")).convert("RGB"))
            sem = np.asarray(Image.open(os.path.join(
                args.out, f"{tag}_sem.png")).convert("RGB"))
            zbuf = np.load(os.path.join(args.out, f"{tag}_zbuf.npy"))
            hole = np.load(os.path.join(args.out, f"{tag}_hole.npy"))
            guide = guide_image(sem, zbuf)
            if row["ki"] == 0:
                Image.fromarray(guide).save(os.path.join(
                    args.out, f"{tag}_guide.png"))
            mask = cv2.dilate(hole.astype(np.uint8),
                              np.ones((5, 5), np.uint8)) * 255
            gen = torch.Generator("cpu").manual_seed(0)
            t0 = time.perf_counter()
            out = pipe(
                prompt=prompt, negative_prompt=negative,
                image=Image.fromarray(base),
                mask_image=Image.fromarray(mask),
                control_image=Image.fromarray(guide),
                controlnet_conditioning_scale=cfg["cond"],
                strength=cfg["strength"],
                num_inference_steps=20, guidance_scale=5.0,
                generator=gen).images[0]
            times.append((time.perf_counter() - t0) * 1000)
            cand = np.asarray(out.convert("RGB").resize(
                (base.shape[1], base.shape[0]), Image.BILINEAR))
            repaired = base.copy()
            repaired[hole] = cand[hole]
            assert np.array_equal(repaired[~hole], base[~hole]), \
                "빈곳 밖이 바뀌었다"
            Image.fromarray(repaired).save(os.path.join(
                args.out, f"{tag}_{vname}.png"))
            print(vname, tag, round(times[-1]), "ms", flush=True)
        results[vname] = {
            **cfg, "repair_ms_median": round(
                statistics.median(times), 1),
            "repair_ms_mean": round(statistics.mean(times), 1)}
    with open(os.path.join(args.out, "repair.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


def stage_report(args):
    from geo_da3 import image_metrics
    from geo_flicker import label_frame
    from geo_night_gap import sequence_metrics
    from geo_slerp import slerp2_ema05_sequence
    from geo_splat import edge_f1
    from geo_video import _load_gt, _load_meta, is_keyframe
    with open(os.path.join(args.out, "collect.json")) as f:
        collect = json.load(f)
    with open(os.path.join(args.out, "repair.json")) as f:
        repair = json.load(f)
    indices = collect["indices"]
    gts = [_load_gt(args.data_root, collect["run"], i)
           for i in indices]
    metas = [_load_meta(args.data_root, collect["run"], i)
             for i in indices]
    summary = {"run": collect["run"],
               "segment": collect["segment"],
               "display_frames": len(indices),
               "keyframes": len(collect["rows"]),
               "hole_frac_key_mean": round(float(np.mean(
                   [r["hole_frac"] for r in collect["rows"]])), 4),
               "variants": {}}
    imgs_by_variant = {}
    for vname in ["base", *VARIANTS]:
        key_imgs, key_gts, f1s, hole_maes = [], [], [], []
        renders = [None] * len(indices)
        zbufs = [None] * len(indices)
        coverages = [None] * len(indices)
        for row in collect["rows"]:
            tag = row["tag"]
            img = np.asarray(Image.open(os.path.join(
                args.out, f"{tag}_{vname}.png")).convert("RGB"))
            gt = np.asarray(Image.open(os.path.join(
                args.out, f"{tag}_gt.png")).convert("RGB"))
            hole = np.load(os.path.join(args.out, f"{tag}_hole.npy"))
            zbuf = np.load(os.path.join(args.out, f"{tag}_zbuf.npy"))
            key_imgs.append(img)
            key_gts.append(gt)
            f1s.append(edge_f1(img, gt))
            if hole.any():
                hole_maes.append(float(np.abs(
                    img[hole].astype(np.float32)
                    - gt[hole].astype(np.float32)).mean()))
            n = indices.index(row["index"])
            renders[n] = img
            zbufs[n] = zbuf
            coverages[n] = row["coverage"]
        key_ssim = [image_metrics(i, g, i)["ssim_gt"]
                    for i, g in zip(key_imgs, key_gts)]
        imgs, holes = slerp2_ema05_sequence(renders, zbufs, metas)
        hole_iter = iter(holes)
        for n in range(len(indices)):
            if not is_keyframe(n, len(indices)):
                coverages[n] = 1.0 - next(hole_iter)
        metrics = sequence_metrics(imgs, gts, coverages, [])
        metrics.pop("rows", None)
        metrics.pop("keyframe_median_ms", None)
        entry = {
            "key_ssim_mean": round(float(np.mean(key_ssim)), 4),
            "key_edge_f1_mean": round(float(np.mean(f1s)), 4),
            "hole_mae_mean": round(float(np.mean(hole_maes)), 2),
            "display_metrics": metrics,
        }
        if vname in repair:
            entry.update(repair[vname])
        summary["variants"][vname] = entry
        imgs_by_variant[vname] = imgs
        print(vname, json.dumps(entry, ensure_ascii=False),
              flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.media:
        for vname in ["base", "strong"]:
            seg_dir = os.path.join(args.out, f"frames_{vname}")
            os.makedirs(seg_dir, exist_ok=True)
            for n, (img, gt) in enumerate(
                    zip(imgs_by_variant[vname], gts)):
                Image.fromarray(label_frame(
                    gt, img, f"hole-repair {vname} frame {indices[n]}",
                    smoothing="slerp2_ema05")).save(os.path.join(
                        seg_dir, f"frame_{n:04d}.png"))
            mid = len(indices) // 2
            Image.fromarray(label_frame(
                gts[mid], imgs_by_variant[vname][mid],
                f"hole-repair {vname} SSIM "
                f"{summary['variants'][vname]['display_metrics']['ssim_mean']}",
                smoothing="slerp2_ema05")).save(os.path.join(
                    args.out, f"contact_sheet_{vname}.jpg"),
                quality=88)
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", "10",
                 "-i", os.path.join(seg_dir, "frame_%04d.png"),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "18",
                 os.path.join(args.out, f"gt_vs_{vname}.mp4")],
                check=True, capture_output=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "repair", "report"])
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--run", default="geo-night-ped-data/town10_day")
    ap.add_argument("--segment", default="20:118:2")
    ap.add_argument("--sdxl", default=os.path.expanduser(
        "~/carla-work/sdxl-base-1.0"))
    ap.add_argument("--controlnet", default=os.path.expanduser(
        "~/carla-work/controlnet-canny-sdxl-1.0"))
    ap.add_argument("--media", type=int, default=1)
    args = ap.parse_args()
    {"collect": stage_collect, "repair": stage_repair,
     "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
