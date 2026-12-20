#!/usr/bin/env python3
"""ego 야간 밝기 조정 실험 (2026-12-20, Lee 결정).

배경: 야간 톤 매핑 기본값(감마0.45+0.60배, 입력 영상의 어두운
부분을 들어올리고 전체 밝기를 0.60배로 낮추는 전처리)을 확정
했지만, ego(자기 차량) 렌더링은 주간 텍스처·주간 조명 그대로라
야간 화면에서 혼자 밝다. 이 실험은 ego 밝기 배율(brightness,
1.0=주간 기본)을 같은 야간 프레임에서 쓸어(sweep) 최적값을 찾는다.

- 장면: 야간 톤 매핑 튜닝과 같은 6프레임
  (town10_night_nopost 60/130/200,
   town10_night_ped_nopost 40/90/210). 후처리 끈 야간이다.
- 파이프라인은 현행 기본값 그대로: DA3(Depth Anything 3, 깊이
  추정 모델) process_res 336, 짧은 0.4초 시간 누적, soft r2
  스플랫, 추출 Model3 ego, harmonic_fast 구멍 채움, 무시맨틱,
  야간 톤 매핑 감마0.45+0.60배.
- 프레임당 점구름은 한 번만 만들고 ego 밝기만 바꿔 다시 그린다.
  배경은 변형 간 동일하므로 차이는 ego 밝기뿐이다.
- 지표: 전체 SSIM/PSNR/엣지 F1/커버리지/구멍 MAE에 더해 ego
  영역만 따로 본다. ego 마스크는 절차적 실루엣(ego_mask) 근사이며,
  GT(정답 화면) ego 평균 밝기, 결과 ego 평균 밝기, ego 영역
  MAE(평균 절대 색 차이, 낮을수록 좋음), ego 크롭 SSIM을 잰다.
  전체 SSIM만 보면 ego가 화면의 일부라 효과가 희석되고, 반대로
  ego만 보면 배경과의 조화를 놓치므로 둘 다 본다.
- 영상: 최적 배율로 보행자 야간 20~90 stride 2, ema05 평활,
  GT|결과 2분할 (야간 톤 매핑 영상과 같은 구간·방식이라
  SSIM 0.4092와 직접 비교 가능).
"""
import argparse
import json
import logging
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

SPECS = [("town10_night_nopost", 60),
         ("town10_night_nopost", 130),
         ("town10_night_nopost", 200),
         ("town10_night_ped_nopost", 40),
         ("town10_night_ped_nopost", 90),
         ("town10_night_ped_nopost", 210)]

DEFAULT_SWEEP = (1.0, 0.75, 0.65, 0.6, 0.55, 0.5, 0.46, 0.42,
                 0.35, 0.28)


def variant_summary(rows):
    """밝기 배율별 평균 집계 (순수 함수, 단위 테스트 대상)."""
    keys = ("ssim", "psnr", "edge_f1", "coverage", "hole_mae",
            "ego_mae", "ego_crop_ssim", "ego_brightness",
            "gt_ego_brightness")
    out = {}
    for b in dict.fromkeys(r["brightness"] for r in rows):
        sub = [r for r in rows if r["brightness"] == b]
        out[str(b)] = {k: round(float(np.mean([r[k] for r in sub])), 4)
                       for k in keys if k in sub[0]}
    return out


def ego_crop_box(mask, pad=12):
    """ego 마스크 경계 상자 (x0, y0, x1, y1), 여백 포함."""
    ys, xs = np.where(mask)
    h, w = mask.shape
    return (max(0, xs.min() - pad), max(0, ys.min() - pad),
            min(w, xs.max() + pad + 1), min(h, ys.max() + pad + 1))


def render_brightness(points, colors, brightness):
    """점구름 배경 + 지정 밝기의 ego + 구멍 채움."""
    from geo_ego import draw_ego_default
    from geo_inpaint import fill_holes
    from geo_splat import splat_soft

    img, _hole, zbuf = splat_soft(points, colors, 2.0)
    img, zbuf = draw_ego_default(img, zbuf, brightness=brightness)
    hole = ~np.isfinite(zbuf)
    filled = fill_holes(img, hole, "harmonic_fast")
    return filled, hole


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--sweep", default=None,
                    help="쉼표 구분 밝기 배율. 생략하면 기본 스윕")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sweep = ([float(x) for x in args.sweep.split(",")]
             if args.sweep else list(DEFAULT_SWEEP))

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    from geo_da3 import image_metrics
    from geo_ego import ego_mask, ego_renderer_status
    from geo_inpaint import hole_stats
    from geo_night_tone import DEFAULT_NIGHT_TONE
    from geo_nosem import Da3DepthMode, collect_variant
    from geo_splat import edge_f1

    da3 = Da3DepthMode(args.model, "geo", night=True)
    print("DA3 loaded, night_tone", da3.night_tone,
          round(time.time() - t_start, 1), "s", flush=True)
    mask = ego_mask()
    box = ego_crop_box(mask)

    rows, sheets = [], {}
    for run, idx in SPECS:
        points, colors, gt, used, extra = collect_variant(
            args.data_root, run, idx, {"geo": da3, "sem": da3},
            "geo_both")
        for b in sweep:
            filled, hole = render_brightness(points, colors, b)
            m = image_metrics(filled, gt, filled)
            crop = image_metrics(filled[box[1]:box[3], box[0]:box[2]],
                                 gt[box[1]:box[3], box[0]:box[2]],
                                 filled[box[1]:box[3], box[0]:box[2]])
            row = {
                "brightness": b, "run": run, "index": idx,
                "ssim": round(m["ssim_gt"], 4),
                "psnr": m["psnr_gt"],
                "edge_f1": round(edge_f1(filled, gt), 4),
                "coverage": round(float((~hole).mean()), 4),
                "hole": hole_stats(hole),
                "hole_mae": round(float(np.abs(
                    filled[hole].astype(np.float64)
                    - gt[hole].astype(np.float64)).mean()), 2)
                if hole.any() else 0.0,
                "ego_mae": round(float(np.abs(
                    filled[mask].astype(np.float64)
                    - gt[mask].astype(np.float64)).mean()), 2),
                "ego_crop_ssim": round(crop["ssim_gt"], 4),
                "ego_brightness": round(float(filled[mask].mean()), 2),
                "gt_ego_brightness": round(float(gt[mask].mean()), 2),
                "gt_brightness": round(float(gt.mean()), 2),
                "points": int(len(points)),
                "frames_used": used,
            }
            rows.append(row)
            if idx in (130, 40):
                sheets[(b, run)] = (gt, filled)
            Image.fromarray(filled).save(os.path.join(
                args.out, f"b{b}_{run}_{idx}_result.jpg"), quality=88)
            print(run, idx, "b", b, "ssim", row["ssim"],
                  "ego_mae", row["ego_mae"],
                  "ego_bright", row["ego_brightness"],
                  "gt_ego_bright", row["gt_ego_brightness"],
                  flush=True)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    summary = variant_summary(rows)
    best_ssim = max(summary, key=lambda k: summary[k]["ssim"])
    best_ego = min(summary, key=lambda k: summary[k]["ego_mae"])
    out_summary = {
        "night_tone": DEFAULT_NIGHT_TONE,
        "sweep": sweep,
        "variants": summary,
        "best_by_ssim": float(best_ssim),
        "best_by_ego_mae": float(best_ego),
        "ego_mask_px": int(mask.sum()),
        "ego_crop_box": [int(v) for v in box],
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2),
        "ego_renderer": ego_renderer_status(),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(out_summary, f, ensure_ascii=False, indent=2)
    for k, v in summary.items():
        print("b", k, "ssim", v["ssim"], "psnr", v["psnr"],
              "f1", v["edge_f1"], "ego_mae", v["ego_mae"],
              "ego_crop_ssim", v["ego_crop_ssim"],
              "ego_bright", v["ego_brightness"],
              "gt_ego_bright", v["gt_ego_brightness"], flush=True)
    print("best_by_ssim", best_ssim, "best_by_ego_mae", best_ego,
          flush=True)

    # 콘택트 시트: 배율별 행, GT|결과 (야간 130, 보행자 야간 40).
    W, H = 384, 216
    sheet = Image.new("RGB", (W * 4, (H + 22) * len(sweep)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, b in enumerate(sweep):
        y = r * (H + 22)
        v = summary[str(b)]
        draw.text((6, y + 5),
                  f"ego brightness {b} SSIM {v['ssim']} "
                  f"F1 {v['edge_f1']} egoMAE {v['ego_mae']} "
                  f"egoBright {v['ego_brightness']}/"
                  f"GT {v['gt_ego_brightness']}",
                  fill=(255, 255, 255))
        for c, run in enumerate(("town10_night_nopost",
                                 "town10_night_ped_nopost")):
            gt, filled = sheets[(b, run)]
            sheet.paste(Image.fromarray(gt).resize((W, H)),
                        (c * W * 2, y + 22))
            sheet.paste(Image.fromarray(filled).resize((W, H)),
                        (c * W * 2 + W, y + 22))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)

    # 대표 이미지: GT | 기준선(b=1.0) | 최적 배율, 야간 130.
    # (보고용 2분할은 GT|최적만 따로 만든다.)
    best = float(best_ssim)
    gt, filled = sheets[(best, "town10_night_nopost")]
    rep = Image.new("RGB", (768 * 2, 432 + 24), (15, 15, 15))
    d = ImageDraw.Draw(rep)
    d.text((6, 6), "GT (ground truth) town10_night_nopost frame 130",
           fill=(255, 255, 255))
    d.text((768 + 6, 6),
           f"result ego brightness {best} "
           f"(SSIM {summary[str(best)]['ssim']} night mean)",
           fill=(255, 255, 255))
    rep.paste(Image.fromarray(gt), (0, 24))
    rep.paste(Image.fromarray(filled), (768, 24))
    rep.save(os.path.join(args.out, "representative_gt_vs_result.jpg"),
             quality=90)

    if args.skip_video:
        return
    # 최적 배율 영상: 보행자 야간 20~90 stride 2, ema05 평활,
    # GT|결과 2분할 (야간 톤 매핑 영상과 같은 구간).
    from geo_flicker import TemporalSmoother
    from geo_nosem import render
    from geo_video import label_frame, temporal_metrics

    run = "town10_night_ped_nopost"
    seg_dir = os.path.join(args.out, "video_frames")
    os.makedirs(seg_dir, exist_ok=True)
    smoother = TemporalSmoother("ema05")
    vrows, prev = [], None
    indices = list(range(20, 91, 2))
    for n, idx in enumerate(indices):
        points, colors, gt, _used, _extra = collect_variant(
            args.data_root, run, idx, {"geo": da3, "sem": da3},
            "geo_both")
        raw, cov = render(points, colors, modes=("soft_r2",),
                          ego_brightness=best)["soft_r2"]
        img = smoother(raw)
        m = image_metrics(img, gt, img)
        vrow = {"index": idx, "ssim": m["ssim_gt"],
                "coverage": round(cov, 4),
                "ego_mae": round(float(np.abs(
                    img[mask].astype(np.float64)
                    - gt[mask].astype(np.float64)).mean()), 2)}
        if prev is not None:
            vrow.update({k: round(v, 3) for k, v in
                         temporal_metrics(prev[0], img, prev[1],
                                          gt).items()})
        prev = (img, gt)
        vrows.append(vrow)
        frame = label_frame(gt, img,
                            f"{run} ego_b{best} frame {idx}",
                            smoothing="ema05")
        Image.fromarray(frame).save(os.path.join(
            seg_dir, f"frame_{n:04d}.png"))
        print("video", idx, vrow["ssim"], f"{n + 1}/{len(indices)}",
              flush=True)
    video = os.path.join(
        args.out, f"town10_night_ped_nopost_ego_b{best}_gt_vs_geo.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10",
         "-i", os.path.join(seg_dir, "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         video], check=True, capture_output=True)
    temp = [r for r in vrows if "excess_flicker" in r]
    video_summary = {
        "brightness": best, "run": run, "frames": len(vrows),
        "indices": [indices[0], indices[-1]], "stride": 2,
        "smoothing": "ema05",
        "ssim_mean": round(float(np.mean(
            [r["ssim"] for r in vrows])), 4),
        "ssim_min": round(float(np.min(
            [r["ssim"] for r in vrows])), 4),
        "coverage_mean": round(float(np.mean(
            [r["coverage"] for r in vrows])), 4),
        "ego_mae_mean": round(float(np.mean(
            [r["ego_mae"] for r in vrows])), 2),
        "excess_flicker_mean": round(float(np.mean(
            [r["excess_flicker"] for r in temp])), 3),
        "video": os.path.basename(video),
        "rows": vrows,
    }
    with open(os.path.join(args.out, "video_metrics.json"), "w") as f:
        json.dump(video_summary, f, ensure_ascii=False, indent=2)
    print("video done", video_summary["ssim_mean"],
          video_summary["coverage_mean"],
          video_summary["ego_mae_mean"], flush=True)


if __name__ == "__main__":
    main()
