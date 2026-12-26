#!/usr/bin/env python3
"""(깊이센서·서브1) rt_lens 수집분 점구름 렌더 쌍비교 (2026-12-26).

같은 초기 자세·제어로 수집한 등거리 어안 패스와 rt_lens 패스를
프레임 인덱스로 쌍지어, 깊이센서 점구름(두 패스 각자 깊이)에
각 패스 RGB 색을 입혀 규칙 3DGS로 렌더한다. 색 샘플링은 깊이
픽셀과 같은 등거리 매핑(깊이 640x360 -> RGB 1280x720 비율)으로
한다. rt가 kannala_brandt면 매핑 불일치가 그대로 드러난다(그 자체가
결과). 추가로 rt 이미지를 등거리 가정으로 샘플링한 색과 등거리
이미지 색의 픽셀 차이를 진단한다. 시맨틱 입력 없음.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
os.environ.setdefault("EGO_RENDERER", "extracted")

from da3_depth import CAMERAS, RIG, ground_range
from da3_multiview import decode_carla_depth
from geo_depth_common import aggregate, finish_eval, label, save_summary
from geo_3dgs_render import build_gaussians, render_gsplat
from geo_reproject import EGO_HALF
from sdxl_lora_train import image_metrics


def frame_points_mode(base, idx, rgb_f_px=None):
    """깊이센서 점구름 + 해당 패스 RGB 색 (geo_depth_common과 동일 규약,
    데이터 경로만 수집 폴더)."""
    fd = os.path.join(base, f"frame_{idx:06d}")
    all_pts, all_cols = [], []
    for name in CAMERAS:
        rgb = Image.open(os.path.join(fd, f"{name}.png")).convert("RGB")
        depth = decode_carla_depth(np.asarray(Image.open(
            os.path.join(fd, f"{name}_depth.png")).convert("RGB")))
        h, w = depth.shape
        if rgb_f_px:
            # rt fov 모드: 수평 fov 170도 클램프, f_px=(W/2)/rad(85)
            # 깊이 픽셀 방향(theta, 방위각)은 그대로, 반경만 rt f로 재투영
            full = np.asarray(rgb).astype(np.float32)
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
            dx, dy = xs + 0.5 - w / 2, ys + 0.5 - h / 2
            rho_d = np.hypot(dx, dy)
            f_d = (h / 2) / math.radians(95)
            theta = rho_d / f_d
            rho_r = rgb_f_px * theta
            scale = np.where(rho_d > 1e-9, rho_r / np.where(rho_d > 1e-9, rho_d, 1), 0)
            mx, my = 640 + scale * dx - 0.5, 360 + scale * dy - 0.5
            inb = (mx >= 0) & (mx <= 1279) & (my >= 0) & (my <= 719)
            x0 = np.clip(np.floor(mx).astype(int), 0, 1278)
            y0 = np.clip(np.floor(my).astype(int), 0, 718)
            wx = np.clip(mx - x0, 0, 1)[..., None]
            wy = np.clip(my - y0, 0, 1)[..., None]
            rgb_small = (full[y0, x0] * (1 - wx) * (1 - wy)
                         + full[y0, x0 + 1] * wx * (1 - wy)
                         + full[y0 + 1, x0] * (1 - wx) * wy
                         + full[y0 + 1, x0 + 1] * wx * wy).astype(np.uint8)
        else:
            inb = np.ones((h, w), dtype=bool)
            rgb_small = np.asarray(rgb.resize((w, h), Image.BILINEAR))
        _t, _theta, dirs = ground_range(name, w, h)
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 80.0) & inb
        pts = (np.array(RIG[name]["pos"])[None, None, :]
               + dirs * depth[..., None])
        valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
                   & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
                   & (pts[..., 2] < EGO_HALF[2]))
        all_pts.append(pts[valid].astype(np.float32))
        all_cols.append(rgb_small[valid])
    return np.concatenate(all_pts), np.concatenate(all_cols)


def load_gt_mode(base, idx):
    return np.asarray(Image.open(os.path.join(
        base, f"frame_{idx:06d}", "gt.png")).convert("RGB")
        .resize((768, 432), Image.LANCZOS))


def img_stats(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    gray = a.mean(axis=-1)
    gx = np.abs(np.diff(gray, axis=1))
    return {"brightness": round(float(gray.mean()), 2),
            "black_frac": round(float((gray < 8).mean()), 4),
            "edge_mean": round(float(gx.mean()), 3),
            "std": round(float(gray.std()), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect-dir", required=True)
    ap.add_argument("--rt-mode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rt-f-px", type=float, default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    img_dir = os.path.join(args.out, "img")
    os.makedirs(img_dir, exist_ok=True)
    equi_base = os.path.join(args.collect_dir, "equi")
    rt_base = os.path.join(args.collect_dir, args.rt_mode)
    # 대표 15프레임(10..52 간격3) + 표시 50(10..59)
    eval_idx = list(range(10, 55, 3))[:15]
    disp_idx = list(range(10, 60))
    summary = {"rt_mode": args.rt_mode, "rt_f_px": args.rt_f_px, "eval_idx": eval_idx}
    for tag, indices in (("eval15", eval_idx), ("disp50", disp_idx)):
        rows = []
        for idx in indices:
            gt = load_gt_mode(equi_base, idx)  # GT는 등거리 패스 기준
            arms, cov, ms = {}, {}, {}
            for arm, base in (("rule", equi_base), ("rt_lens", rt_base)):
                t0 = time.perf_counter()
                pts, cols = frame_points_mode(
                    base, idx,
                    rgb_f_px=args.rt_f_px if arm == "rt_lens" else None)
                g = build_gaussians(pts, cols, scale_mode="iso_dist",
                                    opacity=0.15, dist_coef=0.009,
                                    max_gaussians=1500000)
                raw, _h, _z, alpha = render_gsplat(
                    g, alpha_threshold=0.05, normalize=True)
                final, m, c = finish_eval(raw, alpha < 0.05, gt)
                arms[arm], cov[arm] = m, c
                ms[arm] = round((time.perf_counter() - t0) * 1000, 1)
                Image.fromarray(final).save(os.path.join(
                    img_dir, f"frame_{idx:06d}_{arm}.png"))
            Image.fromarray(gt).save(os.path.join(
                img_dir, f"frame_{idx:06d}_gt.png"))
            # GT 패스 정합 진단: rt 패스 GT vs 등거리 패스 GT
            gt_rt = load_gt_mode(rt_base, idx)
            align = image_metrics(gt_rt, gt, gt)
            rows.append({"id": f"frame_{idx:06d}", "run": "rt_collect",
                         "index": idx, "arms": arms, "coverage": cov,
                         "render_ms": ms, "gt_align_ssim": align["ssim_gt"]})
            print(tag, idx, {a: arms[a]["ssim_gt"] for a in arms},
                  "gt_align", align["ssim_gt"], flush=True)
        summary[tag] = aggregate(rows)
        summary[tag + "_rows"] = rows
        summary[tag + "_gt_align_ssim_mean"] = round(float(np.mean(
            [r["gt_align_ssim"] for r in rows])), 4)
        print(tag, summary[tag]["arms"], "delta",
              summary[tag].get("delta_vs_rule"), "gate",
              summary[tag].get("gate"), flush=True)
        save_summary(args.out, {**summary, "partial": tag})
    # 이미지 통계: 프로브 단계 이미지 + 수집 front
    stats = {}
    for f in sorted(os.listdir(args.collect_dir)):
        if f.endswith(".png"):
            stats[f] = img_stats(os.path.join(args.collect_dir, f))
    for mode in ("equi", args.rt_mode):
        for cam in CAMERAS:
            p = os.path.join(args.collect_dir, mode, "frame_000030",
                             f"{cam}.png")
            if os.path.exists(p):
                stats[f"{mode}_f30_{cam}"] = img_stats(p)
    summary["image_stats"] = stats
    # contact sheet GT|equi|rt 대표 6장
    rows_img = []
    for idx in eval_idx[::3][:6]:
        cells = []
        for suffix, tag in (("gt", "GT"), ("rule", "equidistant"),
                            ("rt_lens", args.rt_mode)):
            im = np.asarray(Image.open(os.path.join(
                img_dir, f"frame_{idx:06d}_{suffix}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"frame{idx} {tag}"))
        rows_img.append(np.hstack(cells))
    Image.fromarray(np.vstack(rows_img)).save(
        os.path.join(args.out, "contact_sheet_rt_lens.jpg"), quality=88)
    # 카메라 원본 비교 시트 (front, frame30)
    cells = []
    for mode in ("equi", args.rt_mode):
        p = os.path.join(args.collect_dir, mode, "frame_000030", "front.png")
        im = np.asarray(Image.open(p).convert("RGB")
                        .resize((640, 360), Image.LANCZOS))
        cells.append(label(im, f"{mode} front f30"))
    Image.fromarray(np.hstack(cells)).save(
        os.path.join(args.out, "front_compare.jpg"), quality=88)
    # GT|rt 영상 (표시 50)
    frames = os.path.join(args.out, "frames_rt")
    os.makedirs(frames, exist_ok=True)
    for n, idx in enumerate(disp_idx):
        gt = np.asarray(Image.open(os.path.join(
            img_dir, f"frame_{idx:06d}_gt.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            img_dir, f"frame_{idx:06d}_rt_lens.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([
            label(gt, f"GT frame{idx}"),
            label(im, f"{args.rt_mode} frame{idx}")])).save(
            os.path.join(frames, f"{n:03d}.png"))
    if shutil.which("ffmpeg") is None:
        print("ffmpeg missing, video skipped", flush=True)
        save_summary(args.out, summary)
        print("DONE rt_lens render eval (no video)", flush=True)
        return
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(frames, "%03d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
         os.path.join(args.out, "gt_vs_rt_lens.mp4")],
        check=True, capture_output=True)
    save_summary(args.out, summary)
    print("DONE rt_lens render eval", flush=True)


if __name__ == "__main__":
    main()
