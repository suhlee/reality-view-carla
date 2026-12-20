#!/usr/bin/env python3
"""SLERP 자세 보간 + 프레임 페이싱 (2026-12-20, Lee 결정).

용어:
- SLERP(Spherical Linear Interpolation, 구면 선형 보간): 3D 회전을
  쿼터니언 구면(SO(3)) 위에서 일정한 각속도로 부드럽게 잇는
  방식. 오일러 각(yaw/pitch/roll)을 따로 직선 보간하면 회전축이
  흔들릴 수 있는데, SLERP는 그걸 피한다.
- 프레임 페이싱(frame pacing): 프레임이 화면에 뜨는 간격을
  일정하게 고르는 것. 평균 FPS가 같아도 한 프레임만 오래 멈췄다
  확 뛰면(히치) 눈에는 훨씬 끊겨 보인다.
- ema05(현재 기본값): 매 프레임 렌더한 뒤 현재 50% + 이전 출력
  50%를 같은 픽셀끼리 섞는 시간 평활. 렌더를 매 프레임 해야 한다.

여기서 묻는 것: 렌더/자세 갱신이 표시보다 느릴 때(여기서는
10fps 표시 중 5Hz만 새 렌더 = 키프레임 2장 간격), 중간 표시
프레임을 어떻게 채우는 게 나은가.
- hold2: 중간 프레임을 직전 키프레임 그대로 반복(히치의 원형).
- slerp2: 키프레임 렌더를 깊이 버퍼로 3D 점으로 되돌리고,
  자세를 다음 키프레임 쪽으로 SLERP 보간한 중간 자세 시점으로
  다시 투영(전방 워핑)해 중간 프레임을 만든다. 다음 키프레임
  자세를 알아야 하므로 키프레임 1개(0.2초)만큼 표시가 늦어지는
  지연 보간이다. 렌더는 절반만 한다.
- slerp2_causal: 지연 없이 직전 두 키프레임 자세에서 SLERP로
  외삽(같은 각속도 가정)해 중간 자세를 예측한다.
- euler2: slerp2와 같되 회전만 오일러 각 직선 보간. SLERP
  자체의 기여를 분리하는 대조군.
- slerp2_ema05: slerp2 표시 열에 ema05 평활을 얹은 조합.
- base/ema05: 매 프레임 렌더하는 현재 방식(비교 기준).

구간은 고속·급회전 검증과 같은 town12_fast(평균 84.1km/h) /
town15_fast(요레이트 24.7도/s) / town10_fast(18.1도/s) 각
50장 간격 2(0.1초), 워핑 실험 캐시(렌더·깊이·GT·자세)를
재사용해 재렌더 없이 후처리만 비교한다. 중간 프레임(홀수
인덱스)만 따로 채점하고, 히치는 프레임 간 변화(MAD)의
최대/중앙값 비율과 화면 경계 띠(16px) 변화로 본다.
영상은 GT|결과 2분할.
"""

import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from geo_flicker import VARIANTS, label_frame, ssim
from geo_highspeed import load_meta, speed_kmh, variant_metrics, \
    yaw_rate_deg_s
from geo_inpaint import fill_holes
from geo_reproject import ego_matrix, project_gt
from geo_warp import EGO_BOX, unproject_gt

W, H = 768, 432
VARIANT_NAMES = ("base", "ema05", "hold2", "slerp2", "euler2",
                 "slerp2_causal", "slerp2_ema05")
KEYFRAME_STEP = 2  # 표시 10fps 중 5Hz 렌더
# 영상 표시 기본 경로 (2026-12-20 Lee 결정: slerp2+ema05 확정).
# 렌더는 표시 프레임의 절반(키프레임)만 하고, 중간 프레임은
# 다음 키프레임 자세로 SLERP 보간해 전방 워핑으로 만들며,
# 표시 열 전체에 ema05(현재 50% + 이전 출력 50%)를 얹는다.
# 다음 키프레임 자세가 필요해 표시가 키프레임 간격만큼
# 늦어진다: 표시 10fps 기준 0.2초 지연이 전제다.
DEFAULT_DISPLAY_MODE = "slerp2_ema05"
DISPLAY_MODE_CHOICES = ("slerp2_ema05", "every_frame")
DISPLAY_DELAY_S = 0.2  # 표시 10fps, 키프레임 간격 2프레임 기준
RENDER_FRACTION = 0.5


def display_mode_choice(choice=None):
    """표시 모드 확정: 인자 > VIDEO_DISPLAY_MODE 환경변수 > 기본값."""
    mode = (choice or os.environ.get("VIDEO_DISPLAY_MODE")
            or DEFAULT_DISPLAY_MODE).lower()
    if mode not in DISPLAY_MODE_CHOICES:
        raise ValueError(
            f"알 수 없는 표시 모드 {mode!r}: "
            f"{DISPLAY_MODE_CHOICES} 중 하나여야 한다")
    return mode


# ---------- 쿼터니언 / SLERP (순수 함수) ----------

def quat_from_matrix(r):
    """회전행렬 (3,3) -> 쿼터니언 (w, x, y, z)."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = np.array([s / 4, (r[2, 1] - r[1, 2]) / s,
                      (r[0, 2] - r[2, 0]) / s,
                      (r[1, 0] - r[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = np.empty(4)
        q[0] = (r[k, j] - r[j, k]) / s
        q[i + 1] = s / 4
        q[j + 1] = (r[j, i] + r[i, j]) / s
        q[k + 1] = (r[k, i] + r[i, k]) / s
    return q / np.linalg.norm(q)


def matrix_from_quat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
         2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
         2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w),
         1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, t):
    """쿼터니언 구면 선형 보간. t는 0~1 밖 외삽도 허용한다."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:  # 짧은 쪽 경로
        q1, dot = -q1, -dot
    dot = min(max(dot, -1.0), 1.0)
    if dot > 0.9995:  # 거의 같은 자세: 직선 보간으로 충분
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) / s) * q0 \
        + (math.sin(t * theta) / s) * q1


def pose_rt(meta):
    return ego_matrix(meta)


def interpolate_pose(meta_a, meta_b, t, mode="slerp"):
    """두 자세 사이 t 지점의 (R, 위치). mode=slerp|euler."""
    ra, ta = pose_rt(meta_a)
    rb, tb = pose_rt(meta_b)
    pos = (1 - t) * ta + t * tb
    if mode == "slerp":
        q = slerp(quat_from_matrix(ra), quat_from_matrix(rb), t)
        return matrix_from_quat(q), pos
    if mode == "euler":
        ea, eb = meta_a["ego_rotation"], meta_b["ego_rotation"]
        rot = {}
        for k in ("pitch", "yaw", "roll"):
            d = (eb[k] - ea[k] + 180.0) % 360.0 - 180.0
            rot[k] = ea[k] + t * d
        meta = {"ego_location": {"x": pos[0], "y": pos[1],
                                 "z": pos[2]},
                "ego_rotation": rot}
        return pose_rt(meta)
    raise ValueError(mode)


def extrapolate_pose(meta_prev, meta_cur, t, mode="slerp"):
    """직전 구간 각속도/속도로 t(>1) 지점 자세 예측."""
    return interpolate_pose(meta_prev, meta_cur, t, mode=mode)


# ---------- 전방 워핑 ----------

def forward_warp(frame, zbuf, meta_from, pose_to):
    """키프레임 렌더를 다른 자세 시점으로 전방 투영한다.

    깊이 버퍼로 픽셀을 ego 좌표 3D 점으로 되돌리고, 월드 거쳐
    목표 자세 좌표로 옮긴 뒤 GT 관전 카메라에 다시 찍는다.
    ego 차체 픽셀은 카메라와 함께 움직이므로 같은 자리에 둔다.
    구멍은 harmonic_fast 기본 채움으로 메운다.
    반환: (이미지 uint8, 구멍 비율)
    """
    points, valid, _finite = unproject_gt(zbuf)
    flat = points.reshape(-1, 3)
    colors = frame.reshape(-1, 3).astype(np.float64)
    r_from, t_from = pose_rt(meta_from)
    r_to, t_to = pose_to
    world = flat @ r_from.T + t_from
    local = (world - t_to) @ r_to
    uv, depth, proj_valid = project_gt(local, W, H)
    ego = ((np.abs(flat[:, 0]) < EGO_BOX[0])
           & (np.abs(flat[:, 1]) < EGO_BOX[1])
           & (flat[:, 2] > -0.2) & (flat[:, 2] < EGO_BOX[2])
           & np.isfinite(zbuf).reshape(-1))
    ok = valid.reshape(-1) & proj_valid & ~ego
    u = np.round(uv[ok, 0]).astype(int)
    v = np.round(uv[ok, 1]).astype(int)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v = u[inside], v[inside]
    d = depth[ok][inside]
    c = colors[ok][inside]
    order = np.argsort(-d)  # 먼 점부터, 가까운 점이 덮는다
    img = np.zeros((H, W, 3), dtype=np.float64)
    filled = np.zeros((H, W), dtype=bool)
    img[v[order], u[order]] = c[order]
    filled[v[order], u[order]] = True
    # ego 차체는 같은 픽셀 자리 유지
    ego_img = ego.reshape(H, W)
    img[ego_img] = frame[ego_img].astype(np.float64)
    filled |= ego_img
    hole = ~filled
    out = fill_holes(np.clip(np.round(img), 0, 255).astype(np.uint8),
                     hole)
    return out, float(hole.mean())


# ---------- 표시 열 구성 ----------

def display_sequence(renders, zbufs, metas, mode):
    """키프레임 간격 2로 표시 열을 만든다. (열, 구멍 비율 목록)"""
    n = len(renders)
    out = [None] * n
    holes = []
    for i in range(n):
        if i % KEYFRAME_STEP == 0 or i == n - 1:
            out[i] = renders[i]
            continue
        k = i - 1  # 직전 키프레임
        if mode == "hold2":
            out[i] = renders[k]
        elif mode in ("slerp2", "euler2"):
            pose = interpolate_pose(
                metas[k], metas[k + KEYFRAME_STEP], 0.5,
                mode="slerp" if mode == "slerp2" else "euler")
            out[i], hole = forward_warp(renders[k], zbufs[k],
                                        metas[k], pose)
            holes.append(hole)
        elif mode == "slerp2_causal":
            if k == 0:
                out[i] = renders[k]
                continue
            pose = extrapolate_pose(metas[k - KEYFRAME_STEP],
                                    metas[k], 1.5)
            out[i], hole = forward_warp(renders[k], zbufs[k],
                                        metas[k], pose)
            holes.append(hole)
        else:
            raise ValueError(mode)
    return out, holes


def slerp2_ema05_sequence(renders, zbufs, metas):
    """기본 표시 열: 키프레임 렌더 절반 + SLERP 중간 프레임 + ema05.

    renders/zbufs는 키프레임(짝수 인덱스와 마지막)만 채워져
    있으면 된다. 중간 프레임 자리는 읽지 않는다. 반환은
    (ema05 적용 표시 열, 중간 프레임 구멍 비율 목록)이다.
    다음 키프레임 자세를 쓰므로 표시 10fps 기준 0.2초 지연이
    전제다(DISPLAY_DELAY_S).
    """
    seq, holes = display_sequence(renders, zbufs, metas, "slerp2")
    return VARIANTS["ema05"](seq), holes


def hitch_metrics(renders, gts, band=16):
    """히치 지표: 프레임 간 변화 최대/중앙값, 경계 띠 변화."""
    mads, band_mads, gt_mads = [], [], []
    mask = np.zeros((H, W), dtype=bool)
    mask[:band, :] = mask[-band:, :] = True
    mask[:, :band] = mask[:, -band:] = True
    for i in range(1, len(renders)):
        d = np.abs(renders[i].astype(np.float64)
                   - renders[i - 1].astype(np.float64)).mean(axis=-1)
        dg = np.abs(gts[i].astype(np.float64)
                    - gts[i - 1].astype(np.float64)).mean(axis=-1)
        mads.append(d.mean())
        band_mads.append(d[mask].mean())
        gt_mads.append(dg.mean())
    mads = np.array(mads)
    return {
        "mad_mean": round(float(mads.mean()), 3),
        "mad_max": round(float(mads.max()), 3),
        "mad_max_over_median": round(
            float(mads.max() / max(np.median(mads), 1e-9)), 3),
        "band_mad_mean": round(float(np.mean(band_mads)), 3),
        "band_mad_max": round(float(np.max(band_mads)), 3),
        "gt_mad_mean": round(float(np.mean(gt_mads)), 3),
    }


def mid_metrics(renders, gts):
    """중간(홀수) 프레임만 SSIM."""
    vals = [ssim(renders[i], gts[i])
            for i in range(1, len(gts) - 1, KEYFRAME_STEP)]
    return round(float(np.mean(vals)), 4)


def contact_sheet(segments_out, path):
    cols = ("gt", "ema05", "hold2", "slerp2")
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
        draw.text((6, y + 5), f"{run} mid#{n} {text}",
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
    ap.add_argument("--cache-dir", required=True,
                    help="워핑 실험 캐시(npz+metas) 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", required=True,
                    help="run:start:end:stride ; 구분")
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    summary = {"segments": {}, "fps": args.fps,
               "variants": list(VARIANT_NAMES),
               "keyframe_step": KEYFRAME_STEP,
               "render_fraction_keyframe_variants": 0.5}
    sheet_segments = []
    for part in args.segments.split(";"):
        run, start, end, stride = part.split(":")
        start, end, stride = int(start), int(end), int(stride)
        indices = list(range(start, end + 1, stride))
        cache = np.load(os.path.join(args.cache_dir,
                                     f"{run}_cache.npz"))
        with open(os.path.join(args.cache_dir,
                               f"{run}_metas.json")) as f:
            metas = json.load(f)
        renders = list(cache["renders"])
        zbufs = [z.astype(np.float32) for z in cache["zbufs"]]
        gts = list(cache["gts"])
        indices = indices[:len(renders)]
        speeds, yaw_rates = [], []
        for n, index in enumerate(indices):
            prev_meta = load_meta(args.data_root, run,
                                  max(index - stride, 0))
            speeds.append(speed_kmh(metas[n]))
            yaw_rates.append(yaw_rate_deg_s(
                prev_meta, metas[n], dt=0.05 * stride))

        outputs = {name: VARIANTS[name](renders)
                   for name in ("base", "ema05")}
        hole_frac = {}
        for mode in ("hold2", "slerp2", "euler2", "slerp2_causal"):
            outputs[mode], holes = display_sequence(
                renders, zbufs, metas, mode)
            hole_frac[mode] = round(float(np.mean(holes)), 4) \
                if holes else None
        outputs["slerp2_ema05"] = VARIANTS["ema05"](outputs["slerp2"])

        seg = {
            "frames": len(indices),
            "indices": [indices[0], indices[-1]],
            "stride": stride,
            "speed_kmh_mean": round(float(np.mean(speeds)), 1),
            "yaw_rate_deg_s_mean": round(
                float(np.mean(yaw_rates)), 1),
            "warp_hole_frac_mean": hole_frac,
            "variants": {},
        }
        for name in VARIANT_NAMES:
            m = variant_metrics(outputs[name], gts)
            m["ssim_mid_frames"] = mid_metrics(outputs[name], gts)
            m.update(hitch_metrics(outputs[name], gts))
            seg["variants"][name] = m
            print(run, name, m["ssim_mean"], m["ssim_mid_frames"],
                  m["mad_max_over_median"], flush=True)
        summary["segments"][run] = seg

        for name in ("ema05", "slerp2"):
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

        pick_ns = [n for n in (len(indices) // 4,
                               len(indices) // 2,
                               3 * len(indices) // 4)
                   if n % KEYFRAME_STEP == 1] or [1]
        sheet_segments.append({
            "run": run,
            "picks": [(n, gts[n],
                       {name: outputs[name][n]
                        for name in ("ema05", "hold2", "slerp2")},
                       f"frame{indices[n]} {speeds[n]:.0f}km/h "
                       f"yaw{yaw_rates[n]:.0f}d/s")
                      for n in pick_ns],
        })

    contact_sheet(sheet_segments,
                  os.path.join(args.out, "contact_sheet.jpg"))
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
