#!/usr/bin/env python3
"""워핑 평활 (2026-12-19, Lee 결정).

용어:
- 평활(smoothing): 이전 출력과 현재 프레임을 섞어 프레임마다 다시
  찍히는 질감 반점의 깜빡임을 줄이는 것. ema05는 현재 50% +
  이전 출력 50%를 그냥 같은 픽셀끼리 섞는다.
- 워핑(warping): 이전 출력을 섞기 전에, 차가 움직인 만큼 이전
  화면을 현재 시점에 맞춰 옮기는 것. 급회전에서는 같은 픽셀끼리
  섞으면 횡단보도 줄무늬처럼 크게 움직인 무늬가 두 겹으로
  번진다(잔상). 워핑은 그 무늬를 먼저 제자리로 옮긴 뒤 섞어
  번짐을 줄이는 정석 방법이다.
- 자세(pose): 차의 위치·방향. 여기서는 수집 meta의 ego 위치·
  회전을 쓴다(실차에서는 odometry 추정으로 대체될 자리).

방법 (warp05):
1. 현재 렌더의 깊이 버퍼(zbuf, 픽셀마다 카메라에서 표면까지
   거리)로 각 픽셀의 3D 점(현재 ego 좌표)을 복원한다.
   구멍(깊이 없음)은 지면 평면(z=0) 교차점으로 대신한다.
2. 그 점을 이전 ego 좌표로 옮겨 이전 화면 픽셀 위치를 구하고,
   이전 출력(평활 결과)을 쌍선형 보간으로 샘플링한다.
3. 가림 검사: 옮긴 점의 이전 카메라 깊이가 이전 깊이 버퍼와
   크게 다르면(이전 화면에서는 다른 표면에 가려졌던 점) 섞지
   않고 현재 프레임을 그대로 쓴다.
4. ego 차체 픽셀은 카메라와 함께 움직이므로 옮기지 않고 같은
   픽셀끼리 섞는다(항등 워핑).
5. out = 0.5*현재 + 0.5*워핑된 이전 출력 (유효 픽셀만).

비교 변형: base(평활 없음) / ema05(기본값) / gated96(변화 큰
픽셀은 현재를 믿는 모션 게이트) / warp05(깊이 워핑) /
warp_ground05(깊이 없이 전부 지면 평면으로 가정하는 워핑,
깊이 버퍼가 없을 때의 대조군) / warp_tol2(가림 검사 허용
오차 0.75m->2.0m) / warp_mix(이전 출력 몫의 절반은 워핑 없이
섞기) / warp03(현재 가중 0.3으로 강하게 평활).

구간은 고속·급회전 잔상 검증(geo_highspeed.py)과 같은
town12_fast(평균 84.1km/h) / town15_fast(요레이트 24.7도/s) /
town10_fast(요레이트 18.1도/s), 각 50장 간격 2, 같은 렌더에
후처리만 교체한다. 영상은 GT|결과 2분할.
"""

import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_flicker import VARIANTS
from geo_highspeed import (load_meta, speed_kmh, variant_metrics,
                           yaw_rate_deg_s)
from geo_reproject import GT_FOV, GT_PITCH, GT_POS, GT_YAW, \
    fill_holes_nearest, project_gt, transform_points
from geo_flicker import label_frame

W, H = 768, 432
VARIANT_NAMES = ("base", "ema05", "gated96", "warp05",
                 "warp_ground05", "warp_tol2", "warp_mix", "warp03")
WARP_ALPHA = 0.5          # 현재 프레임 가중 (ema05와 동일)
OCCLUSION_TOL_M = 0.75    # 가림 검사 깊이 허용 오차(m)
EGO_BOX = (2.6, 1.15, 1.7)  # ego 차체 판정 상자 (x, y, z 상한)


def _gt_axes():
    p, y = math.radians(GT_PITCH), math.radians(GT_YAW)
    f = np.array([math.cos(p) * math.cos(y),
                  math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    return f, r, u


def unproject_gt(zbuf, width=W, height=H):
    """깊이 버퍼 -> ego 좌표 3D 점 (H, W, 3)과 유효 마스크.

    zbuf 값은 GT 카메라 전방 축(f) 방향 깊이(project_gt의 depth와
    같은 정의)다. 구멍(inf)은 지면 평면 z=0 교차점으로 채우고,
    광선이 지면을 향하지 않으면 무효로 둔다.
    """
    f, r, u = _gt_axes()
    fx = (width / 2.0) / math.tan(math.radians(GT_FOV) / 2.0)
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    # 깊이 1인 광선 방향 (카메라 원점 기준)
    ray = (f[None, None, :]
           + ((us - width / 2.0) / fx)[..., None] * r[None, None, :]
           + (-(vs - height / 2.0) / fx)[..., None] * u[None, None, :])
    finite = np.isfinite(zbuf) & (zbuf > 0.5)
    points = GT_POS[None, None, :] + ray * np.where(
        finite, zbuf, 0.0)[..., None].astype(np.float64)
    # 구멍: 지면 평면 교차 (GT_POS z=5, 광선 z 성분 음수일 때)
    ground_valid = (~finite) & (ray[..., 2] < -1e-6)
    t = np.where(ground_valid,
                 -GT_POS[2] / np.where(ground_valid, ray[..., 2], -1.0),
                 0.0)
    ground_pts = GT_POS[None, None, :] + ray * t[..., None]
    points = np.where(finite[..., None], points, ground_pts)
    return points, finite | ground_valid, finite


def _bilinear(img, u, v):
    """img (H, W, 3) float를 실수 좌표 (u, v)에서 샘플링."""
    h, w = img.shape[:2]
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    du = (u - u0)[..., None]
    dv = (v - v0)[..., None]
    u0c, u1c = np.clip(u0, 0, w - 1), np.clip(u0 + 1, 0, w - 1)
    v0c, v1c = np.clip(v0, 0, h - 1), np.clip(v0 + 1, 0, h - 1)
    top = img[v0c, u0c] * (1 - du) + img[v0c, u1c] * du
    bot = img[v1c, u0c] * (1 - du) + img[v1c, u1c] * du
    return top * (1 - dv) + bot * dv


def warp_previous(prev_out, prev_zbuf, cur_zbuf, meta_prev, meta_cur,
                  ground_only=False, occlusion_tol=OCCLUSION_TOL_M):
    """이전 출력을 현재 시점으로 워핑한다.

    반환: (워핑된 이전 출력 float64, 유효 마스크 bool).
    ground_only면 깊이를 무시하고 전부 지면 평면으로 가정한다.
    """
    h, w = cur_zbuf.shape
    if ground_only:
        zbuf = np.full_like(cur_zbuf, np.inf)
    else:
        zbuf = cur_zbuf
    points, valid, _finite = unproject_gt(zbuf, w, h)
    flat = points.reshape(-1, 3)
    # ego 차체: 카메라와 함께 움직이므로 항등(같은 픽셀) 샘플링
    ego = ((np.abs(flat[:, 0]) < EGO_BOX[0])
           & (np.abs(flat[:, 1]) < EGO_BOX[1])
           & (flat[:, 2] > -0.2) & (flat[:, 2] < EGO_BOX[2])
           & np.isfinite(cur_zbuf).reshape(-1))
    prev_pts = transform_points(flat, meta_cur, meta_prev)
    uv, depth, proj_valid = project_gt(prev_pts, w, h)
    u = np.nan_to_num(uv[:, 0].reshape(h, w), nan=-10.0)
    v = np.nan_to_num(uv[:, 1].reshape(h, w), nan=-10.0)
    depth = depth.reshape(h, w)
    inside = (proj_valid.reshape(h, w) & (u >= 0) & (u <= w - 1)
              & (v >= 0) & (v <= h - 1))
    # 가림 검사: 이전 깊이 버퍼와 어긋나면 섞지 않는다.
    # 이전 구멍(inf)은 검사 불가라 통과시킨다(채움 색이 섞임).
    prev_depth = _bilinear(
        np.where(np.isfinite(prev_zbuf), prev_zbuf, 0.0)[..., None],
        np.clip(u, 0, w - 1), np.clip(v, 0, h - 1))[..., 0]
    prev_finite = _bilinear(
        np.isfinite(prev_zbuf).astype(np.float64)[..., None],
        np.clip(u, 0, w - 1), np.clip(v, 0, h - 1))[..., 0] > 0.5
    occluded = prev_finite & (np.abs(depth - prev_depth)
                              > occlusion_tol)
    # 이전 화면의 ego 차체 픽셀을 지면 점이 샘플링하면 차 뒤에
    # 체커 무늬 잔상이 생긴다. 이전 ego 상자 안 샘플은 거부한다
    # (현재 ego 픽셀의 항등 샘플은 아래에서 다시 허용).
    prev_ego = ((np.abs(prev_pts[:, 0]) < EGO_BOX[0])
                & (np.abs(prev_pts[:, 1]) < EGO_BOX[1])
                & (prev_pts[:, 2] > -0.2)
                & (prev_pts[:, 2] < EGO_BOX[2])).reshape(h, w)
    warp_valid = valid & inside & ~occluded & ~prev_ego
    warped = _bilinear(prev_out.astype(np.float64),
                       np.clip(u, 0, w - 1), np.clip(v, 0, h - 1))
    if ego.any():
        ego_img = ego.reshape(h, w)
        warped[ego_img] = prev_out[ego_img].astype(np.float64)
        warp_valid = warp_valid | ego_img
    return warped, warp_valid


class WarpSmoother:
    """인과 워핑 평활기. 프레임마다 (렌더, 깊이 버퍼, 자세)를 받는다.

    첫 프레임은 그대로 나가고, 이후에는 이전 출력을 현재 시점으로
    워핑한 뒤 alpha(현재 가중)로 섞는다. 구간이 바뀌면 reset().
    """

    def __init__(self, alpha=WARP_ALPHA, ground_only=False,
                 occlusion_tol=OCCLUSION_TOL_M, mix_unwarped=0.0):
        self.alpha = alpha
        self.ground_only = ground_only
        self.occlusion_tol = occlusion_tol
        # mix_unwarped: 이전 출력 몫 중 워핑하지 않은 원본 비율.
        # ema05의 정지 평균 이득과 워핑의 잔상 제거를 반씩 노린다.
        self.mix_unwarped = mix_unwarped
        self.reset()

    def reset(self):
        self._prev_out = None
        self._prev_zbuf = None
        self._prev_meta = None
        self.valid_fracs = []

    def __call__(self, frame, zbuf, meta):
        cur = frame.astype(np.float64)
        if self._prev_out is None:
            out = cur
        else:
            warped, valid = warp_previous(
                self._prev_out, self._prev_zbuf, zbuf,
                self._prev_meta, meta,
                ground_only=self.ground_only,
                occlusion_tol=self.occlusion_tol)
            if self.mix_unwarped:
                warped = ((1 - self.mix_unwarped) * warped
                          + self.mix_unwarped * self._prev_out)
            self.valid_fracs.append(float(valid.mean()))
            mixed = self.alpha * cur + (1 - self.alpha) * warped
            out = np.where(valid[..., None], mixed, cur)
        self._prev_out = out
        self._prev_zbuf = zbuf
        self._prev_meta = meta
        return np.clip(np.round(out), 0, 255).astype(np.uint8)


def warp_sequence(frames, zbufs, metas, alpha=WARP_ALPHA,
                  ground_only=False, occlusion_tol=OCCLUSION_TOL_M,
                  mix_unwarped=0.0):
    smoother = WarpSmoother(alpha=alpha, ground_only=ground_only,
                            occlusion_tol=occlusion_tol,
                            mix_unwarped=mix_unwarped)
    outs = [smoother(f, z, m) for f, z, m in zip(frames, zbufs, metas)]
    return outs, smoother.valid_fracs


def render_with_depth(points, colors):
    """geo_nosem.render soft_r2와 동일하되 깊이 버퍼도 반환한다."""
    from geo_ego import draw_ego_default
    from geo_splat import splat_soft
    img, _hole, zbuf = splat_soft(points, colors, 2.0)
    img, zbuf = draw_ego_default(img, zbuf)
    hole = ~np.isfinite(zbuf)
    return fill_holes_nearest(img, hole), zbuf, float((~hole).mean())


def contact_sheet(segments_out, path):
    """구간별 대표 프레임: GT | base | ema05 | warp05 + 라벨."""
    cols = ("gt", "base", "ema05", "warp_tol2")
    tw, th, label_h = 384, 216, 22
    rows = []
    for seg in segments_out:
        for n, gt, imgs, text in seg["picks"]:
            rows.append((seg["run"], n, gt, imgs, text))
    canvas = Image.new("RGB", (tw * len(cols),
                               (th + label_h) * len(rows)),
                       (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for r, (run, n, gt, imgs, text) in enumerate(rows):
        y = r * (th + label_h)
        draw.text((6, y + 5), f"{run} out#{n} {text}",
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
    ap.add_argument("--cache-dir", default=None,
                    help="이전 실행 캐시(npz+metas)가 있으면 재렌더 "
                         "없이 후처리 변형만 재평가")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from geo_ego import ego_renderer_status
    t_start = time.time()
    if args.cache_dir:
        da3_by_anchor = None
        print("cache mode", args.cache_dir, flush=True)
    else:
        from geo_nosem import Da3DepthMode
        import torch
        assert torch.cuda.is_available(), "CUDA 필요"
        torch.cuda.reset_peak_memory_stats()
        da3 = Da3DepthMode(args.model, "geo")
        da3_by_anchor = {"geo": da3, "sem": da3}
        print("DA3 loaded", round(time.time() - t_start, 1), "s",
              flush=True)

    summary = {"segments": {}, "fps": args.fps,
               "variants": list(VARIANT_NAMES),
               "warp_alpha": WARP_ALPHA,
               "occlusion_tol_m": OCCLUSION_TOL_M}
    sheet_segments = []
    for part in args.segments.split(";"):
        run, start, end, stride = part.split(":")
        start, end, stride = int(start), int(end), int(stride)
        indices = list(range(start, end + 1, stride))
        gts, base_renders, zbufs, metas = [], [], [], []
        speeds, yaw_rates, coverages = [], [], []
        t_seg = time.time()
        if args.cache_dir:
            cache = np.load(os.path.join(
                args.cache_dir, f"{run}_cache.npz"))
            with open(os.path.join(args.cache_dir,
                                   f"{run}_metas.json")) as f:
                metas = json.load(f)
            base_renders = list(cache["renders"])
            zbufs = [z.astype(np.float32) for z in cache["zbufs"]]
            gts = list(cache["gts"])
            for n, index in enumerate(indices):
                meta = metas[n]
                prev_meta = load_meta(args.data_root, run,
                                      max(index - stride, 0))
                speeds.append(speed_kmh(meta))
                yaw_rates.append(yaw_rate_deg_s(
                    prev_meta, meta, dt=0.05 * stride))
                coverages.append(float(np.isfinite(zbufs[n]).mean()))
            indices = indices[:len(base_renders)]
        for n, index in enumerate(indices if not args.cache_dir
                                   else []):
            points, colors, gt_img, used, extra = collect_variant(
                args.data_root, run, index, da3_by_anchor, "geo_both")
            img, zbuf, cov = render_with_depth(points, colors)
            meta = load_meta(args.data_root, run, index)
            prev_meta = load_meta(args.data_root, run,
                                  max(index - stride, 0))
            gts.append(gt_img)
            base_renders.append(img)
            zbufs.append(zbuf)
            metas.append(meta)
            speeds.append(speed_kmh(meta))
            yaw_rates.append(yaw_rate_deg_s(
                prev_meta, meta, dt=0.05 * stride))
            coverages.append(cov)
            print(run, index, f"{speeds[-1]:.0f}km/h",
                  f"yaw{yaw_rates[-1]:.0f}d/s",
                  f"{n + 1}/{len(indices)}", flush=True)

        outputs = {name: VARIANTS[name](base_renders)
                   for name in ("base", "ema05", "gated96")}
        warp_out, warp_valid = warp_sequence(
            base_renders, zbufs, metas)
        ground_out, ground_valid = warp_sequence(
            base_renders, zbufs, metas, ground_only=True)
        outputs["warp05"] = warp_out
        outputs["warp_ground05"] = ground_out
        tol2_out, tol2_valid = warp_sequence(
            base_renders, zbufs, metas, occlusion_tol=2.0)
        outputs["warp_tol2"] = tol2_out
        mix_out, _mix_valid = warp_sequence(
            base_renders, zbufs, metas, mix_unwarped=0.5)
        outputs["warp_mix"] = mix_out
        warp03_out, _w03_valid = warp_sequence(
            base_renders, zbufs, metas, alpha=0.3)
        outputs["warp03"] = warp03_out
        # 후처리 변형 재실험용 캐시 (서버 로컬 전용, GitHub 금지)
        if not args.cache_dir:
            np.savez_compressed(
                os.path.join(args.out, f"{run}_cache.npz"),
                renders=np.stack(base_renders),
                zbufs=np.stack(zbufs).astype(np.float16),
                gts=np.stack(gts))
            with open(os.path.join(args.out, f"{run}_metas.json"),
                      "w") as f:
                json.dump(metas, f)
        seg = {
            "frames": len(indices),
            "indices": [indices[0], indices[-1]],
            "stride": stride,
            "sim_seconds": round((indices[-1] - indices[0]) * 0.05, 2),
            "speed_kmh_mean": round(float(np.mean(speeds)), 1),
            "yaw_rate_deg_s_mean": round(float(np.mean(yaw_rates)), 1),
            "coverage_mean": round(float(np.mean(coverages)), 4),
            "warp_valid_frac_mean": round(
                float(np.mean(warp_valid)), 4),
            "warp_ground_valid_frac_mean": round(
                float(np.mean(ground_valid)), 4),
            "warp_tol2_valid_frac_mean": round(
                float(np.mean(tol2_valid)), 4),
            "variants": {name: variant_metrics(outputs[name], gts)
                         for name in VARIANT_NAMES},
            "elapsed_s": round(time.time() - t_seg, 1),
        }
        summary["segments"][run] = seg
        print(run, json.dumps(seg["variants"], ensure_ascii=False),
              flush=True)

        # GT|결과 2분할 영상 (기본값 ema05와 워핑만; 디스크 절약)
        for name in ("ema05", "warp_tol2"):
            vdir = os.path.join(args.out, f"{run}_{name}")
            os.makedirs(vdir, exist_ok=True)
            for n in range(len(indices)):
                frame = label_frame(
                    gts[n], outputs[name][n],
                    f"{run} frame {indices[n]} "
                    f"{speeds[n]:.0f}km/h yaw{yaw_rates[n]:.0f}d/s",
                    smoothing=name)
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
                       {name: outputs[name][n]
                        for name in ("base", "ema05", "warp_tol2")},
                       f"frame{indices[n]} {speeds[n]:.0f}km/h "
                       f"yaw{yaw_rates[n]:.0f}d/s")
                      for n in pick_ns],
        })

    contact_sheet(sheet_segments,
                  os.path.join(args.out, "contact_sheet.jpg"))
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    if args.cache_dir:
        summary["peak_vram_mib"] = None
    else:
        import torch
        summary["peak_vram_mib"] = round(
            torch.cuda.max_memory_allocated() / 2 ** 20)
    summary["ego_renderer"] = ego_renderer_status()
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
