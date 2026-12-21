#!/usr/bin/env python3
"""A안 1단계: DA3(Depth Anything 3) 깊이 교체 실험.

CARLA 수집 프레임(어안 4대 surface rig + 시맨틱)에 DA3-SMALL/BASE
(둘 다 Apache-2.0)를 적용해 다음을 측정한다.

- 직접 어안 입력 vs 가상 핀홀 전개(90°) 입력의 깊이 품질
- 품질 지표: 시맨틱 Roads/RoadLines 픽셀의 광선-지면 교차 거리
  (카메라 자세를 아는 CARLA라 지면 픽셀은 기하로 거리를 안다)를
  기준값으로 삼아, DA3 상대 깊이를 scale+shift로 정렬한 뒤
  AbsRel/RMSE/delta<1.25를 잰다. GT 깊이 센서는 아직 수집하지
  않았으므로 지면 픽셀이 유일한 기하 기준이다.
- 속도(장당 ms)와 VRAM 피크
- 정렬된 깊이로 4대 점구름을 BEV에 올려 높이 색상 지도 생성
  (IPM이 바닥 아닌 물체를 늘어뜨리는 한계를 깊이가 메우는지 확인)

CARLA와 동시 실행 금지 (수집만으로 VRAM 5.9~6.2GiB). 수집 후
CARLA를 종료한 상태에서 순차 실행한다.

사용법 (서버 venv-da3):
    python da3_depth.py --frame-dir ~/carla-work/ghost-data/frame_000100 \
        --out results/2026-12-15_da3_depth
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

CAMERAS = ["front", "rear", "left", "right"]
# surface rig (rig.yaml cameras_surface) — ego 좌표계 x전방 y오른쪽 z위
RIG = {
    "front": {"pos": (2.40, 0.0, 0.75), "pitch": -10.0, "yaw": 0.0},
    "rear": {"pos": (-2.40, 0.0, 0.85), "pitch": -10.0, "yaw": 180.0},
    "left": {"pos": (0.0, -1.0, 1.5), "pitch": -15.0, "yaw": -90.0},
    "right": {"pos": (0.0, 1.0, 1.5), "pitch": -15.0, "yaw": 90.0},
}
FOV_DEG = 190.0


def make_rig(height_delta=0.0, pitch_delta=0.0):
    """기본 surface rig에서 높이/기울기만 바꾼 rig를 만든다.

    height_delta는 카메라 4대 z에 같은 m를 더하고,
    pitch_delta는 pitch에 같은 도를 더한다(음수=더 아래쪽).
    어안 세팅 조정 실험(2026-12-21 Lee 지시)용이며 기본값
    0/0이면 기존 RIG와 같다.
    """
    return {
        name: {
            "pos": (cam["pos"][0], cam["pos"][1],
                    cam["pos"][2] + height_delta),
            "pitch": cam["pitch"] + pitch_delta,
            "yaw": cam["yaw"],
        }
        for name, cam in RIG.items()
    }


def rig_key(rig):
    """캐시 키용 rig 튜플."""
    return tuple(
        (name, tuple(rig[name]["pos"]), rig[name]["pitch"],
         rig[name]["yaw"]) for name in CAMERAS)
# Roads, RoadLines, Ground (CARLA 1.0 태그). Town15는 도로 표면이
# 1(Roads)이 아니라 25(Ground)로 찍혀 25를 빼면 정렬 마스크가 빈다
# (2026-12-17 재검증에서 재현). Town10/12에서 25는 무시할 수준이다.
GROUND_TAGS = (1, 24, 25)


def camera_axes(pitch_deg, yaw_deg):
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y),
                  math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    return f, r, u


def fisheye_rays(width, height, fov_deg=FOV_DEG):
    """픽셀별 광선 방향(카메라 로컬: f/r/u 성분)과 theta."""
    f_px = (height / 2.0) / math.radians(fov_deg / 2.0)
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    du, dv = us - width / 2.0, height / 2.0 - vs
    rho = np.hypot(du, dv)
    theta = rho / f_px
    sin_t = np.sin(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(rho > 1e-9, sin_t * du / np.where(rho > 1e-9, rho, 1), 0)
        b = np.where(rho > 1e-9, sin_t * dv / np.where(rho > 1e-9, rho, 1), 0)
    local = np.stack([np.cos(theta), a, b], axis=-1)  # f, r, u 성분
    return local, theta


_ground_range_cache = {}


def ground_range(cam_name, width, height, rig=None,
                 fov_deg=FOV_DEG):
    """지면(z=0)까지의 광선 거리와 theta. 지면과 안 만나면 inf.

    리그 고정 기하라 (카메라, 해상도, rig, 화각)로 캐시한다.
    반환 배열은 읽기 전용으로 취급해야 한다.
    """
    rig = RIG if rig is None else rig
    key = (cam_name, width, height, rig_key(rig), float(fov_deg))
    if key in _ground_range_cache:
        return _ground_range_cache[key]
    result = _ground_range_uncached(cam_name, width, height, rig,
                                    fov_deg)
    _ground_range_cache[key] = result
    return result


def _ground_range_uncached(cam_name, width, height, rig=None,
                           fov_deg=FOV_DEG):
    cam = (RIG if rig is None else rig)[cam_name]
    f, r, u = camera_axes(cam["pitch"], cam["yaw"])
    local, theta = fisheye_rays(width, height, fov_deg)
    dirs = (local[..., 0:1] * f + local[..., 1:2] * r
            + local[..., 2:3] * u)
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, -cam["pos"][2] / np.where(dz < -1e-6, dz, -1),
                     np.inf)
    return t, theta, dirs


def unfold_pinhole(img, sem, cam_name, out_w=640, out_h=480, fov_deg=90.0):
    """어안 이미지를 같은 광축의 가상 핀홀 뷰로 전개한다.

    반환: 전개 이미지, 전개 시맨틱, 핀홀 픽셀별 지면 거리, theta.
    """
    h, w = img.shape[:2]
    cam = RIG[cam_name]
    f, r, u = camera_axes(cam["pitch"], cam["yaw"])
    fx = (out_w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    us, vs = np.meshgrid(np.arange(out_w), np.arange(out_h))
    du, dv = (us - out_w / 2.0) / fx, (out_h / 2.0 - vs) / fx
    norm = np.sqrt(1 + du ** 2 + dv ** 2)
    local = np.stack([np.ones_like(du), du, dv], axis=-1) / norm[..., None]
    theta = np.arccos(np.clip(local[..., 0], -1, 1))
    # 핀홀 광선 -> 어안 픽셀 (등거리: rho = f*theta)
    f_px = (h / 2.0) / math.radians(FOV_DEG / 2.0)
    rho = f_px * theta
    sin_t = np.sin(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        su = w / 2.0 + np.where(sin_t > 1e-9,
                                rho * local[..., 1] / np.where(sin_t > 1e-9, sin_t, 1), 0)
        sv = h / 2.0 - np.where(sin_t > 1e-9,
                                rho * local[..., 2] / np.where(sin_t > 1e-9, sin_t, 1), 0)
    iu = np.clip(np.round(su).astype(int), 0, w - 1)
    iv = np.clip(np.round(sv).astype(int), 0, h - 1)
    dirs = (local[..., 0:1] * f + local[..., 1:2] * r
            + local[..., 2:3] * u)
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, -cam["pos"][2] / np.where(dz < -1e-6, dz, -1),
                     np.inf)
    return img[iv, iu], sem[iv, iu], t, theta


def align_metrics(pred, gt, mask):
    """scale+shift 정렬 후 지표. pred/gt/mask는 같은 shape 배열."""
    p, g = pred[mask], gt[mask]
    ok = np.isfinite(p) & np.isfinite(g) & (p > 0)
    p, g = p[ok], g[ok]
    if len(p) < 100:
        return None
    # 강건 정렬: 중앙값 비율로 1차 스케일, 잔차 큰 점 제외 후 최소제곱
    a0 = np.median(g) / max(np.median(p), 1e-9)
    resid = np.abs(a0 * p - g)
    keep = resid < max(3.0 * np.median(resid), 0.5)
    A = np.stack([p[keep], np.ones(keep.sum())], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, g[keep], rcond=None)
    aligned = a * p + b
    valid = aligned > 0.1
    aligned, g2 = aligned[valid], g[valid]
    ratio = np.maximum(aligned / g2, g2 / aligned)
    return {
        "n": int(len(g2)),
        "scale": float(a), "shift": float(b),
        "abs_rel": float(np.mean(np.abs(aligned - g2) / g2)),
        "rmse_m": float(np.sqrt(np.mean((aligned - g2) ** 2))),
        "delta_1_25": float(np.mean(ratio < 1.25)),
        "median_aligned_m": float(np.median(aligned)),
        "median_gt_m": float(np.median(g2)),
    }


def colorize(depth, max_m=30.0):
    """깊이 -> 색상 (가까움=빨강, 멈=파랑, 무효=검정)."""
    d = np.clip(np.where(np.isfinite(depth), depth, max_m) / max_m, 0, 1)
    # 파랑(멈) -> 청록 -> 초록 -> 노랑 -> 빨강(가까움) LUT 보간
    stops = np.array([[0, 0, 255], [0, 255, 255], [0, 255, 0],
                      [255, 255, 0], [255, 0, 0]], dtype=float)
    x = (1 - d) * (len(stops) - 1)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, len(stops) - 1)
    frac = (x - lo)[..., None]
    rgb = stops[lo] * (1 - frac) + stops[hi] * frac
    rgb[~np.isfinite(depth) | (depth <= 0)] = 0
    return rgb.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="depth-anything/DA3-SMALL,depth-anything/DA3-BASE")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    from depth_anything_3.api import DepthAnything3

    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0),
          "torch", torch.__version__, flush=True)

    images, sems = {}, {}
    for name in CAMERAS:
        images[name] = np.asarray(Image.open(
            os.path.join(args.frame_dir, f"{name}.png")).convert("RGB"))
        sem = np.asarray(Image.open(
            os.path.join(args.frame_dir, f"{name}_semantic.png")))
        sem_tag = sem[:, :, 0] if sem.ndim == 3 else sem
        sems[name] = np.asarray(Image.fromarray(sem_tag).resize(
            (images[name].shape[1], images[name].shape[0]),
            Image.NEAREST))

    unfolded = {name: unfold_pinhole(images[name], sems[name], name)
                for name in CAMERAS}

    report = {"frame_dir": args.frame_dir, "models": {}}
    bev_points = {}  # model -> (points ego, heights)

    for model_id in [os.path.expanduser(m) for m in args.models.split(",")]:
        print(f"\n=== {model_id} ===", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model = DepthAnything3.from_pretrained(model_id).to("cuda").eval()
        load_s = time.time() - t0
        entry = {"load_s": load_s, "direct": {}, "unfolded": {}}

        def run(paths_or_arrays):
            """이미지 리스트 -> 깊이 리스트 (입력 크기로 리사이즈)."""
            import tempfile
            paths = []
            for arr in paths_or_arrays:
                fd, path = tempfile.mkstemp(suffix=".png")
                os.close(fd)
                Image.fromarray(arr).save(path)
                paths.append(path)
            torch.cuda.synchronize()
            t_start = time.time()
            with torch.no_grad():
                pred = model.inference(paths)
            torch.cuda.synchronize()
            elapsed = time.time() - t_start
            depths = []
            for arr, d in zip(paths_or_arrays, pred.depth):
                d = np.asarray(d, dtype=np.float32)
                if d.shape != arr.shape[:2]:
                    d = np.asarray(Image.fromarray(d).resize(
                        (arr.shape[1], arr.shape[0]), Image.BILINEAR))
                depths.append(d)
            for path in paths:
                os.unlink(path)
            return depths, elapsed, pred

        # 워밍업 (첫 호출 오버헤드 제외)
        run([images["front"]])

        # 1) 직접 어안: 4대 개별 + 4대 동시(다중 뷰)
        depths_single, times = {}, []
        for name in CAMERAS:
            d, elapsed, _ = run([images[name]])
            depths_single[name] = d[0]
            times.append(elapsed)
        entry["direct_single_ms_median"] = float(np.median(times) * 1000)

        depths_multi, elapsed_multi, pred_multi = run(
            [images[n] for n in CAMERAS])
        entry["direct_4view_ms"] = float(elapsed_multi * 1000)
        entry["pred_fields"] = [k for k in vars(pred_multi)
                                if not k.startswith("_")]
        for attr in ("extrinsics", "intrinsics"):
            val = getattr(pred_multi, attr, None)
            if val is not None:
                entry[f"pred_{attr}"] = np.asarray(val).tolist()

        for label, depths in (("single", depths_single),
                              ("4view", dict(zip(CAMERAS, depths_multi)))):
            per_cam = {}
            for name in CAMERAS:
                h, w = images[name].shape[:2]
                gt, theta, _ = ground_range(name, w, h)
                mask = (np.isin(sems[name], GROUND_TAGS)
                        & np.isfinite(gt) & (gt > 2) & (gt < 25))
                m = align_metrics(depths[name], gt, mask)
                bins = {}
                for lo, hi in ((0, 45), (45, 75), (75, 95), (95, 180)):
                    bm = mask & (np.degrees(theta) >= lo) & (np.degrees(theta) < hi)
                    bm_res = align_metrics(depths[name], gt, bm)
                    if bm_res:
                        bins[f"theta_{lo}_{hi}"] = {
                            k: bm_res[k] for k in
                            ("n", "abs_rel", "delta_1_25")}
                per_cam[name] = {"all": m, "bins": bins}
            entry["direct"][label] = per_cam

        # 2) 가상 핀홀 전개
        depths_unf, times_unf = {}, []
        for name in CAMERAS:
            d, elapsed, _ = run([unfolded[name][0]])
            depths_unf[name] = d[0]
            times_unf.append(elapsed)
        entry["unfolded_single_ms_median"] = float(np.median(times_unf) * 1000)
        per_cam = {}
        for name in CAMERAS:
            _, sem_u, gt_u, _ = unfolded[name]
            mask = (np.isin(sem_u, GROUND_TAGS)
                    & np.isfinite(gt_u) & (gt_u > 2) & (gt_u < 25))
            per_cam[name] = align_metrics(depths_unf[name], gt_u, mask)
        entry["unfolded"]["single"] = per_cam

        entry["peak_vram_mib"] = float(
            torch.cuda.max_memory_allocated() / 1024 ** 2)
        report["models"][model_id] = entry

        # 시각화: front 직접/전개 깊이 + 4대 직접 깊이
        tag = model_id.split("/")[-1].lower()
        front = images["front"]
        m_front = entry["direct"]["single"]["front"]["all"]
        aligned_front = m_front["scale"] * depths_single["front"] + m_front["shift"]
        m_unf = entry["unfolded"]["single"]["front"]
        aligned_unf = m_unf["scale"] * depths_unf["front"] + m_unf["shift"]
        panels = [
            ("front RGB (fisheye 190)", front),
            ("DA3 depth direct", colorize(aligned_front)),
            ("front unfolded pinhole 90", unfolded["front"][0]),
            ("DA3 depth unfolded", colorize(aligned_unf)),
        ]
        pw, ph = 640, 360
        sheet = Image.new("RGB", (pw * 2, (ph + 24) * 2), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for i, (label, arr) in enumerate(panels):
            x, y = (i % 2) * pw, (i // 2) * (ph + 24)
            sheet.paste(Image.fromarray(arr).resize((pw, ph)), (x, y + 24))
            draw.text((x + 8, y + 6), f"{tag} {label}", fill=(255, 255, 255))
        sheet.save(os.path.join(args.out, f"depth_compare_{tag}.jpg"),
                   quality=88)

        # BEV 높이 지도용 점구름 (직접 어안, 카메라별 지면 정렬)
        pts_all, h_all = [], []
        for name in CAMERAS:
            h, w = images[name].shape[:2]
            _, _, dirs = ground_range(name, w, h)
            m = entry["direct"]["single"][name]["all"]
            depth_aligned = m["scale"] * depths_single[name] + m["shift"]
            step = 4
            d_sub = depth_aligned[::step, ::step]
            dirs_sub = dirs[::step, ::step]
            pos = np.array(RIG[name]["pos"])
            pts = pos + dirs_sub * d_sub[..., None]
            valid = ((d_sub > 0.5) & (d_sub < 25)
                     & (np.abs(pts[..., 0]) < 20) & (np.abs(pts[..., 1]) < 20)
                     & (pts[..., 2] > -0.5) & (pts[..., 2] < 8))
            pts_all.append(pts[valid])
            h_all.append(pts[valid][:, 2])
        bev_points[tag] = (np.concatenate(pts_all), np.concatenate(h_all))

        del model
        torch.cuda.empty_cache()

    # BEV 높이 지도 (모델별 나란히)
    size, extent = 720, 20.0
    sheet = Image.new("RGB", (size * len(bev_points), size + 24), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for i, (tag, (pts, heights)) in enumerate(bev_points.items()):
        ox = i * size
        draw.text((ox + 8, 6), f"{tag} BEV height (blue=ground red=high)",
                  fill=(255, 255, 255))
        px = ox + ((pts[:, 1] + extent) / (2 * extent) * size).astype(int)
        py = 24 + ((extent - pts[:, 0]) / (2 * extent) * size).astype(int)
        # 낮은 점 먼저, 높은 점 나중에 (물체가 지면 위에 보이게)
        order = np.argsort(heights)
        colors = colorize(np.clip(3.0 - heights, 0.05, 3.0), max_m=3.0)
        arr = np.asarray(sheet).copy()
        ok = (px >= ox) & (px < ox + size) & (py >= 24) & (py < size + 24)
        arr[py[order][ok[order]], px[order][ok[order]]] = colors[order][ok[order]]
        sheet = Image.fromarray(arr)
        draw = ImageDraw.Draw(sheet)
        # ego footprint
        ex0 = ox + int((-0.925 + extent) / (2 * extent) * size)
        ex1 = ox + int((0.925 + extent) / (2 * extent) * size)
        ey0 = 24 + int((extent - 2.347) / (2 * extent) * size)
        ey1 = 24 + int((extent + 2.347) / (2 * extent) * size)
        draw.rectangle([ex0, ey0, ex1, ey1], outline=(255, 255, 255), width=2)
    sheet.save(os.path.join(args.out, "bev_height.jpg"), quality=88)

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
