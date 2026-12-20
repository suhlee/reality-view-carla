#!/usr/bin/env python3
"""고속 시간 누적 간격 조정 실험 (2026-12-19, Lee 결정).

시간 누적(temporal accumulation)은 현재 프레임 점구름에 과거
프레임 점구름을 자세 변환해 합치는 것이다. 차체에 가려 안 보이는
지면과 관측 구멍을 과거 관측으로 메운다. 실험 당시 기본값은
현재 + 과거 4장, 간격 5프레임(0.25초), 총 1.0초 구간이었다.
이 실험 결과로 2026-12-20 Lee가 short(0.4초)를 새 기본값으로
확정했다(geo_nosem.DEFAULT_TEMPORAL_OFFSETS).

고속(평균 84.1km/h)에서는 base(평활 없음) SSIM(이미지 유사도,
높을수록 좋음)이 0.4445로 저속 0.51보다 낮았다. 원인 후보는
과거 프레임이 1초에 약 23m 뒤처져 낡은 점이 되는 것이다.
여기서는 같은 고속·급회전 구간에서 누적 구간 길이와 현재 프레임
가중을 바꿔 비교한다.

변형 (오프셋 단위 프레임, 1프레임=0.05초):
- cur_only: 현재만 (누적 없음 대조)
- short: 0,-2,-4,-6,-8 (0.4초 구간, 2026-12-20부터 기본값)
- mid: 0,-3,-6,-9,-12 (0.6초 구간)
- accum1s: 0,-5,-10,-15,-20 (실험 당시 기본값 1.0초)
- curx2: accum1s와 같되 현재 점 복제로 현재 가중 2배
- adaptive: 속도 60km/h 이상이면 short, 아니면 accum1s
  (프레임별 선택, 렌더 재사용)

각 변형에 ema05(현재 50% + 이전 출력 50% 평활, 기본값)를 적용한
수치와 평활 없는 수치를 함께 잰다. 영상은 GT|결과 2분할.
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_flicker import VARIANTS
from geo_highspeed import (load_meta, speed_kmh, variant_metrics,
                           yaw_rate_deg_s)
from geo_flicker import label_frame

VARIANT_OFFSETS = {
    "cur_only": (0,),
    "short": (0, -2, -4, -6, -8),
    "mid": (0, -3, -6, -9, -12),
    "accum1s": (0, -5, -10, -15, -20),
    "curx2": (0, -5, -10, -15, -20),
}
ADAPTIVE_SPEED_KMH = 60.0


def adaptive_pick(speeds, short_renders, base_renders,
                  threshold=ADAPTIVE_SPEED_KMH):
    """속도가 임계값 이상인 프레임은 short, 아니면 기본 누적."""
    return [s if v >= threshold else b
            for v, s, b in zip(speeds, short_renders, base_renders)]


def collect_offsets(data_root, run, index, da3, offsets, cur_repeat=1):
    """collect_variant(geo_nosem)와 같은 무시맨틱 누적, 오프셋만
    바꾼다. cur_repeat>1이면 현재 점을 복제해 가중을 높인다."""
    from geo_nosem import (frame_points_mode, geometric_dynamic_keep,
                         prepare_dynamic_reference)
    from geo_reproject import EGO_HALF, load_meta as load_meta_dir
    from geo_reproject import transform_points

    run_dir = os.path.join(data_root, run)
    cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
    cur_meta = load_meta_dir(cur_dir)
    cur_pts, cur_cols, _ = frame_points_mode(
        da3, cur_dir, "geo", is_past=False)
    dyn_ref = prepare_dynamic_reference(cur_pts)
    pts_list = [cur_pts] * cur_repeat
    col_list = [cur_cols] * cur_repeat
    past_kept = past_total = 0
    for off in offsets[1:]:
        idx = index + off
        frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
        if idx < 0 or not os.path.isdir(frame_dir):
            continue
        pts, cols, _ = frame_points_mode(
            da3, frame_dir, "geo", is_past=True)
        pts = transform_points(pts, load_meta_dir(frame_dir), cur_meta)
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        pts, cols = pts[keep], cols[keep]
        past_total += len(pts)
        keep = geometric_dynamic_keep(pts, reference=dyn_ref)
        pts, cols = pts[keep], cols[keep]
        past_kept += len(pts)
        pts_list.append(pts)
        col_list.append(cols)
    gt_img = np.asarray(Image.open(os.path.join(cur_dir, "gt.png"))
                        .convert("RGB").resize((768, 432),
                                               Image.LANCZOS))
    return (np.concatenate(pts_list), np.concatenate(col_list),
            gt_img, past_kept / max(past_total, 1))


def contact_sheet(segments_out, path):
    cols = ("gt", "cur_only", "short", "accum1s", "adaptive")
    tw, th, label_h = 320, 180, 22
    rows = []
    for seg in segments_out:
        for n, gt, imgs, text in seg["picks"]:
            rows.append((seg["run"], n, gt, imgs, text))
    canvas = Image.new("RGB", (tw * len(cols),
                               (th + label_h) * len(rows)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for r, (run, n, gt, imgs, text) in enumerate(rows):
        y = r * (th + label_h)
        draw.text((6, y + 5), f"{run} out#{n} {text} (ema05)",
                  fill=(255, 255, 0))
        panels = {"gt": gt, **imgs}
        for c, name in enumerate(cols):
            img = Image.fromarray(panels[name]).resize((tw, th))
            canvas.paste(img, (c * tw, y + label_h))
            draw.text((c * tw + 6, y + label_h + 4), name,
                      fill=(255, 255, 0))
    canvas.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--segments", required=True,
                    help="run:start:end:stride ; 구분")
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from geo_ego import ego_renderer_status
    from geo_nosem import Da3DepthMode, render
    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    da3 = Da3DepthMode(args.model, "geo")
    print("DA3 loaded", round(time.time() - t_start, 1), "s",
          flush=True)

    summary = {"segments": {}, "fps": args.fps,
               "variant_offsets": {k: list(v) for k, v in
                                   VARIANT_OFFSETS.items()},
               "adaptive_speed_kmh": ADAPTIVE_SPEED_KMH}
    sheet_segments = []
    for part in args.segments.split(";"):
        run, start, end, stride = part.split(":")
        start, end, stride = int(start), int(end), int(stride)
        indices = list(range(start, end + 1, stride))
        gts, speeds, yaw_rates = [], [], []
        renders = {name: [] for name in VARIANT_OFFSETS}
        coverages = {name: [] for name in VARIANT_OFFSETS}
        kept = {name: [] for name in VARIANT_OFFSETS}
        t_seg = time.time()
        for n, index in enumerate(indices):
            for name, offsets in VARIANT_OFFSETS.items():
                points, colors, gt_img, kept_frac = collect_offsets(
                    args.data_root, run, index, da3, offsets,
                    cur_repeat=2 if name == "curx2" else 1)
                img, cov = render(points, colors,
                                  modes=("soft_r2",))["soft_r2"]
                renders[name].append(img)
                coverages[name].append(cov)
                kept[name].append(kept_frac)
                if name == "accum1s":
                    gts.append(gt_img)
            meta = load_meta(args.data_root, run, index)
            prev_meta = load_meta(args.data_root, run,
                                  max(index - stride, 0))
            speeds.append(speed_kmh(meta))
            yaw_rates.append(yaw_rate_deg_s(prev_meta, meta,
                                            dt=0.05 * stride))
            print(run, index, f"{speeds[-1]:.0f}km/h",
                  f"{n + 1}/{len(indices)}",
                  round(time.time() - t_seg), "s", flush=True)

        renders["adaptive"] = adaptive_pick(
            speeds, renders["short"], renders["accum1s"])
        seg = {
            "frames": len(indices),
            "indices": [indices[0], indices[-1]],
            "stride": stride,
            "speed_kmh_mean": round(float(np.mean(speeds)), 1),
            "yaw_rate_deg_s_mean": round(float(np.mean(yaw_rates)), 1),
            "variants": {},
            "elapsed_s": round(time.time() - t_seg, 1),
        }
        smoothed = {}
        for name, seq in renders.items():
            ema = VARIANTS["ema05"](seq)
            smoothed[name] = ema
            seg["variants"][name] = {
                "ema05": variant_metrics(ema, gts),
                "base_ssim": variant_metrics(seq, gts)["ssim_mean"],
            }
            if name in coverages:
                seg["variants"][name]["coverage_mean"] = round(
                    float(np.mean(coverages[name])), 4)
                seg["variants"][name]["past_kept_frac"] = round(
                    float(np.mean(kept[name])), 4)
        summary["segments"][run] = seg
        print(run, json.dumps(
            {k: (v["ema05"]["ssim_mean"], v["base_ssim"])
             for k, v in seg["variants"].items()}), flush=True)

        # GT|결과 2분할 영상: 기본 누적 vs 적응형 (ema05)
        for name in ("accum1s", "adaptive"):
            vdir = os.path.join(args.out, f"{run}_{name}")
            os.makedirs(vdir, exist_ok=True)
            for n in range(len(indices)):
                frame = label_frame(
                    gts[n], smoothed[name][n],
                    f"{run} frame {indices[n]} {speeds[n]:.0f}km/h "
                    f"yaw{yaw_rates[n]:.0f}d/s",
                    smoothing=f"{name}+ema05")
                Image.fromarray(frame).save(
                    os.path.join(vdir, f"frame_{n:04d}.png"))
            video = os.path.join(args.out, f"{run}_gt_{name}.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", str(args.fps),
                 "-i", os.path.join(vdir, "frame_%04d.png"),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "18", video],
                check=True, capture_output=True)
            print(run, name, "video", video, flush=True)

        pick_ns = sorted({len(indices) // 4, len(indices) // 2,
                          3 * len(indices) // 4})
        sheet_segments.append({
            "run": run,
            "picks": [(n, gts[n],
                       {name: smoothed[name][n] for name in
                        ("cur_only", "short", "accum1s", "adaptive")},
                       f"frame{indices[n]} {speeds[n]:.0f}km/h "
                       f"yaw{yaw_rates[n]:.0f}d/s")
                      for n in pick_ns],
        })

    contact_sheet(sheet_segments,
                  os.path.join(args.out, "contact_sheet.jpg"))
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["peak_vram_mib"] = round(
        torch.cuda.max_memory_allocated() / 2 ** 20)
    summary["ego_renderer"] = ego_renderer_status()
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
