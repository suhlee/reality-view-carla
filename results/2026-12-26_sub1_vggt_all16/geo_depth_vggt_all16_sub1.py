#!/usr/bin/env python3
"""(깊이센서·서브1) VGGT 펼친 뷰 all16 상한 확인 (2026-12-26).

메인 8GiB에서 메모리 부족으로 미실행이던 all16(어안4 x 가상 핀홀
4뷰 = 16뷰 동시 입력)을 서브1 97.9GB에서 실행한다. 평가는 깊이
모드 대표15쌍+표시50, 후방 GT(뒤8m 위5m), 규칙 3DGS와 같은
렌더(build_gaussians iso_dist/opacity0.15/dist0.009 + gsplat +
구멍 채움 + 추출 Model3 에고 합성). 시맨틱 GT 입력 없음.

팔:
  rule_sensor        센서 깊이 점구름 (쌍 대조, 기존 0.6026 재현 확인)
  vggt_depth_ground  VGGT depth_head+신뢰도, 지면 앵커 배율(센서 미사용,
                     오리지널 로그166과 같은 방식), 알려진 어안 광선에 얹음
  vggt_depth_sensor  같은 깊이, 배율만 센서 깊이 중앙값 비율로 맞춤
                     (깊이센서 조건 팔)
  vggt_pointmap      VGGT point_head 점지도+점신뢰도, 예측 카메라
                     중심(16뷰) -> 알려진 리그 위치 Umeyama 정렬
  union_sensor_vggt  센서 점 + vggt_depth_sensor 점 합집합
신뢰도 상위 비율 0.65 고정(1차), 0.5/0.8/1.0은 대표15 스윕(선택 편향 표시).

VGGT 네이티브 입출력: 래퍼는 알려진 자세·광선·내부 파라미터 입력을
노출하지 않아 입력은 이미지 전용(PINHOLE 표시로 어안 토큰 끔).
알려진 자세는 사후 정렬(pointmap)과 점 배치(광선)에만 쓴다.
예측 카메라 중심 잔차와 예측 초점거리를 진단으로 남긴다.
가중치는 비상업 라이선스라 연구 격리 전용.
"""
import argparse, json, math, os, statistics, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, os.path.join(ROOT, "vggt-fisheye3r-exp/fisheye3r"))
sys.path.insert(0, ROOT)
os.environ.setdefault("EGO_RENDERER", "extracted")

from da3_depth import CAMERAS, RIG, ground_range
from da3_multiview import VIEWS, unfold_view, decode_carla_depth
from geo_depth_common import (DATA, DISP, EVAL15, aggregate, finish_eval,
                              frame_dir, frame_points as sensor_points,
                              load_gt, make_media, save_summary)
from geo_3dgs_render import build_gaussians, render_gsplat
from geo_reproject import EGO_HALF

VIEW_NAMES = ["center", "left", "right", "down"]
VW, VH = 392, 294
DIRS = {c: ground_range(c, 640, 360)[2].astype(np.float32) for c in CAMERAS}
HEAD_REF = 0.6240
RULE_REF = 0.6026


def ground_scale(preds, ground_ts):
    """geo_mapanything_fisheye3r.ground_scale과 동일(지면 앵커 배율)."""
    logs, total = [], 0
    for pred, gt in zip(preds, ground_ts):
        valid = (np.isfinite(pred) & np.isfinite(gt) & (pred > 0)
                 & (gt > 2) & (gt < 25))
        total += valid.size
        logs.append(np.log(gt[valid] / pred[valid]))
    logs = np.concatenate(logs) if logs else np.zeros(0)
    if len(logs) < 100:
        return 1.0, 0.0
    hist, edges = np.histogram(logs, bins=120, range=(-3.0, 3.0))
    threshold = max(0.3 * hist.max(), 5)
    first = int(np.argmax(hist >= threshold))
    lo = edges[first]
    in_peak = logs[(logs >= lo) & (logs < lo + 0.2)]
    center = float(np.median(in_peak))
    anchor_frac = float(np.mean(np.abs(logs - center) < 0.35)
                        * len(logs) / max(total, 1))
    return math.exp(center), anchor_frac


def umeyama(src, dst):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.sign(np.linalg.det(u @ vt)) or 1.0
    rot = u @ np.diag([1, 1, sign]) @ vt
    var = (xs ** 2).sum() / len(src)
    scale = (d[0] + d[1] + sign * d[2]) / max(var, 1e-12)
    trans = md - scale * (rot @ ms)
    resid = np.linalg.norm(scale * (src @ rot.T) + trans - dst, axis=1)
    return scale, rot, trans, float(np.sqrt((resid ** 2).mean()))


class VggtAll16:
    def __init__(self):
        import torch
        self.torch = torch
        from inference import load_model
        t0 = time.perf_counter()
        self.model, self.cfg = load_model(
            "vggt", os.path.join(ROOT, "vggt-fisheye3r-exp/model/vggt"),
            torch.device("cuda"))
        if hasattr(self.model.model, "track_head"):
            del self.model.model.track_head
            torch.cuda.empty_cache()
        try:
            self.model.dtype = torch.float32
        except AttributeError:
            pass
        self.load_s = round(time.perf_counter() - t0, 1)
        self.infer_ms = []
        self.peak_mib = 0

    def infer16(self, views):
        """views: [(image HxWx3 uint8, cam, view_name)] 16개 동시 입력.
        반환 뷰별 {along, conf, pts, pts_conf, cam_trans, fx_pred}."""
        torch = self.torch
        from models.external.vggt.utils.geometry import (
            closed_form_inverse_se3)
        from models.external.vggt.utils.pose_enc import (
            pose_encoding_to_extri_intri)
        imgs = []
        for img, _, _ in views:
            arr = img.astype(np.float32) / 255.0
            imgs.append(torch.from_numpy(
                np.ascontiguousarray(arr.transpose(2, 0, 1))))
        images = torch.stack(imgs)[None].cuda()
        self.model.calib_tokens.is_fisheye = torch.zeros(
            (1, len(views)), dtype=torch.bool)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            tokens, ps_idx = self.model.model.aggregator(images)
            pose_enc = self.model.model.camera_head(tokens)[-1]
            depth, depth_conf = self.model.model.depth_head(
                tokens, images, ps_idx)
            pts, pts_conf = self.model.model.point_head(
                tokens, images, ps_idx)
        torch.cuda.synchronize()
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        self.peak_mib = max(self.peak_mib,
                            torch.cuda.max_memory_allocated() // 1048576)
        extri, intri = pose_encoding_to_extri_intri(pose_enc, (VH, VW))
        cam2world = closed_form_inverse_se3(
            extri.reshape(-1, 3, 4))[:, :3, :].reshape(1, -1, 3, 4)
        fx = (VW / 2.0) / math.tan(math.radians(90.0) / 2.0)
        us, vs = np.meshgrid(np.arange(VW), np.arange(VH))
        ray_len = np.sqrt(1 + ((us - VW / 2.0) / fx) ** 2
                          + ((vs - VH / 2.0) / fx) ** 2)
        out = []
        for i in range(len(views)):
            z = depth[0, i, :, :, 0].float().cpu().numpy()
            out.append({
                "along": (z * ray_len).astype(np.float32),
                "conf": depth_conf[0, i].float().cpu().numpy(),
                "pts": pts[0, i].float().cpu().numpy(),
                "pts_conf": pts_conf[0, i].float().cpu().numpy(),
                "cam_trans": cam2world[0, i, :3, 3].cpu().numpy()
                             .astype(np.float64),
                "fx_pred": float(intri[0, i, 0, 0].cpu()),
                "fy_pred": float(intri[0, i, 1, 1].cpu()),
            })
        return out


def load_fisheye(run, idx, cam):
    return np.asarray(Image.open(os.path.join(
        frame_dir(run, idx), f"{cam}.png")).convert("RGB"))


def sensor_depth_small(run, idx, cam):
    d = decode_carla_depth(np.asarray(Image.open(os.path.join(
        frame_dir(run, idx), f"{cam}_depth.png")).convert("RGB")))
    return np.asarray(Image.fromarray(d.astype(np.float32))
                      .resize((640, 360), Image.NEAREST))


def frame_vggt(net, run, idx):
    """한 프레임 all16 추론 + 배율 2종 + 융합 깊이(무배율) + pointmap 정렬."""
    views_meta = []
    for cam in CAMERAS:
        img = load_fisheye(run, idx, cam)
        for vn in VIEW_NAMES:
            yaw, pitch = VIEWS[vn]
            views_meta.append((cam, vn, unfold_view(
                img, None, cam, yaw, pitch, out_w=VW, out_h=VH)))
    res = net.infer16([(v[2]["image"], v[0], v[1]) for v in views_meta])
    g_scale, anchor = ground_scale(
        [r["along"] for r in res], [v[2]["ground_t"] for v in views_meta])
    fused = {cam: [np.zeros(640 * 360), np.zeros(640 * 360),
                   np.zeros(640 * 360), np.zeros(640 * 360)]
             for cam in CAMERAS}
    for (cam, vn, view), r in zip(views_meta, res):
        depth = r["along"]
        valid = (np.isfinite(depth) & (depth > 0.1) & (depth < 60)).ravel()
        w = np.where(valid, view["fuse_weight"].ravel(), 0.0)
        lin = view["fuse_lin"].ravel()
        acc = fused[cam]
        np.add.at(acc[0], lin, w * np.log(np.clip(depth, 1e-9, None)).ravel())
        np.add.at(acc[1], lin, w)
        conf = np.nan_to_num(r["conf"].ravel(), nan=-1e9)
        np.add.at(acc[2], lin, w * conf)
        np.add.at(acc[3], lin, w)
    out = {}
    ratios = []
    for cam in CAMERAS:
        acc = fused[cam]
        depth = np.full(640 * 360, np.nan, np.float32)
        ok = acc[1] > 0
        depth[ok] = np.exp(acc[0][ok] / acc[1][ok])
        conf = np.full(640 * 360, -1e9, np.float32)
        conf[ok] = acc[2][ok] / acc[3][ok]
        rgb = np.asarray(Image.fromarray(load_fisheye(run, idx, cam))
                         .resize((640, 360), Image.BILINEAR))
        out[cam] = {"depth_raw": depth.reshape(360, 640),
                    "conf": conf.reshape(360, 640), "rgb": rgb}
        sd = sensor_depth_small(run, idx, cam)
        d = out[cam]["depth_raw"]
        valid = (np.isfinite(d) & (d > 0.1) & np.isfinite(sd)
                 & (sd > 0.5) & (sd < 25))
        ratios.append((sd[valid] / d[valid]).ravel())
    ratios = np.concatenate(ratios)
    s_scale = float(np.median(ratios)) if len(ratios) else 1.0
    # pointmap 정렬: 예측 카메라 중심 16개 -> 알려진 리그 위치
    src = np.stack([r["cam_trans"] for r in res])
    dst = np.stack([np.array(RIG[v[0]]["pos"], dtype=np.float64)
                    for v in views_meta])
    p_scale, p_rot, p_trans, p_resid = umeyama(src, dst)
    return {"fused": out, "ground_scale": float(g_scale),
            "anchor_frac": float(anchor), "sensor_scale": s_scale,
            "views_meta": views_meta, "res": res,
            "point_align": (p_scale, p_rot, p_trans),
            "cam_resid_m": p_resid,
            "fx_pred_median": float(np.median([r["fx_pred"] for r in res])),
            "fy_pred_median": float(np.median([r["fy_pred"] for r in res]))}



def rank_keep_mask(conf_flat, conf_keep):
    """신뢰도가 하한에 몰려 있어 임계값 방식이 무력하다. 순위 상위 비율."""
    n = len(conf_flat)
    if conf_keep >= 1.0:
        return np.ones(n, dtype=bool)
    k = max(1, int(round(n * conf_keep)))
    idx = np.argpartition(-conf_flat, k - 1)[:k]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask

def depth_points(entry, scale, conf_keep):
    fused = entry["fused"]
    confs = np.concatenate([fused[c]["conf"].ravel() for c in CAMERAS])
    keep_all = rank_keep_mask(np.nan_to_num(confs, nan=-1e9), conf_keep)
    keep_by_cam = {}
    off = 0
    for c in CAMERAS:
        n = fused[c]["conf"].size
        keep_by_cam[c] = keep_all[off:off + n].reshape(fused[c]["conf"].shape)
        off += n
    pts_list, col_list = [], []
    for cam in CAMERAS:
        d = fused[cam]["depth_raw"] * scale
        conf, rgb = fused[cam]["conf"], fused[cam]["rgb"]
        valid = (np.isfinite(d) & (d > 0.3) & (d < 80.0) & keep_by_cam[cam])
        pts = (np.array(RIG[cam]["pos"], np.float32)[None, :]
               + DIRS[cam][valid] * d[valid, None])
        cols = rgb[valid]
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        pts_list.append(pts[keep])
        col_list.append(cols[keep])
    return np.concatenate(pts_list), np.concatenate(col_list)


def pointmap_points(entry, conf_keep):
    scale, rot, trans = entry["point_align"]
    confs = np.concatenate([r["pts_conf"].ravel() for r in entry["res"]])
    keep_all = rank_keep_mask(np.nan_to_num(confs, nan=-1e9), conf_keep)
    keep_by_view = []
    off = 0
    for r in entry["res"]:
        n = r["pts_conf"].size
        keep_by_view.append(keep_all[off:off + n])
        off += n
    pts_list, col_list = [], []
    for (cam, vn, view), r, keep_v in zip(entry["views_meta"],
                                          entry["res"], keep_by_view):
        raw = r["pts"].reshape(-1, 3).astype(np.float64)
        pts = (scale * (raw @ rot.T) + trans).astype(np.float32)
        norm = np.linalg.norm(pts, axis=1)
        valid = (np.isfinite(norm) & (norm > 0.3) & (norm < 80.0)
                 & keep_v)
        pts, cols = pts[valid], view["image"].reshape(-1, 3)[valid]
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        pts_list.append(pts[keep])
        col_list.append(cols[keep])
    return np.concatenate(pts_list), np.concatenate(col_list)


def render_arm(pts, cols, gt):
    g = build_gaussians(pts, cols, scale_mode="iso_dist", opacity=0.15,
                        dist_coef=0.009, max_gaussians=1500000)
    raw, _h, _z, alpha = render_gsplat(g, alpha_threshold=0.05,
                                       normalize=True)
    return finish_eval(raw, alpha < 0.05, gt)


def evaluate(frames, entries, arms_fn, img_dir=None):
    rows = []
    for (run, idx), entry in zip(frames, entries):
        gt = load_gt(run, idx)
        arms, cov, ms, npts = {}, {}, {}, {}
        for arm, fn in arms_fn.items():
            t0 = time.perf_counter()
            pts, cols = fn(run, idx, entry)
            final, m, c = render_arm(pts, cols, gt)
            arms[arm], cov[arm] = m, c
            ms[arm] = round((time.perf_counter() - t0) * 1000, 1)
            npts[arm] = int(len(pts))
            if img_dir:
                Image.fromarray(final).save(os.path.join(
                    img_dir, f"{run}_frame_{idx:06d}_{arm}.png"))
        if img_dir:
            Image.fromarray(gt).save(os.path.join(
                img_dir, f"{run}_frame_{idx:06d}_gt.png"))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": arms, "coverage": cov,
                     "render_ms": ms, "n_points": npts})
        print(rows[-1]["id"],
              {a: arms[a]["ssim_gt"] for a in arms}, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    img = os.path.join(args.out, "img")
    os.makedirs(img, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    net = VggtAll16()
    print("model load s", net.load_s, flush=True)
    if args.smoke:
        e = frame_vggt(net, *EVAL15[0])
        print("smoke ground_scale", e["ground_scale"],
              "sensor_scale", e["sensor_scale"],
              "cam_resid_m", e["cam_resid_m"],
              "fx_pred", e["fx_pred_median"],
              "infer_ms", net.infer_ms[-1], "peak_mib", net.peak_mib,
              flush=True)
        for name, fn in (("depth_ground", lambda: depth_points(
                e, e["ground_scale"], 0.65)),
                ("pointmap", lambda: pointmap_points(e, 0.65))):
            pts, cols = fn()
            final, m, c = render_arm(pts, cols, load_gt(*EVAL15[0]))
            print("smoke", name, "pts", len(pts), m, "cov", c, flush=True)
            Image.fromarray(final).save(
                os.path.join(args.out, f"smoke_{name}.png"))
        print("SMOKE_DONE", flush=True)
        return

    summary = {"model": "vggt_all16_unfold", "license": "non-commercial, "
               "research-isolated", "head_ref_ssim": HEAD_REF,
               "rule_ref_ssim": RULE_REF, "conf_keep_primary": 0.65,
               "known_pose_input": False,
               "known_pose_use": "post-hoc pointmap alignment + ray "
               "placement + sensor scale only"}
    cache = {}
    for tag, frames in (("eval15", EVAL15), ("disp50", DISP)):
        entries = []
        for run, idx in frames:
            e = frame_vggt(net, run, idx)
            entries.append(e)
            cache[(run, idx)] = e
            print(tag, run, idx, "g_scale", round(e["ground_scale"], 3),
                  "s_scale", round(e["sensor_scale"], 3),
                  "cam_resid", round(e["cam_resid_m"], 3), flush=True)
        arms_fn = {
            "rule": lambda r, i, e: sensor_points(r, i),
            "vggt_depth_ground": lambda r, i, e: depth_points(
                e, e["ground_scale"], 0.65),
            "vggt_depth_sensor": lambda r, i, e: depth_points(
                e, e["sensor_scale"], 0.65),
            "vggt_pointmap": lambda r, i, e: pointmap_points(e, 0.65),
            "union_sensor_vggt": lambda r, i, e: (
                lambda a, b: (np.concatenate([a[0], b[0]]),
                              np.concatenate([a[1], b[1]])))(
                    sensor_points(r, i),
                    depth_points(e, e["sensor_scale"], 0.65)),
        }
        rows = evaluate(frames, entries, arms_fn, img_dir=img)
        summary[tag] = aggregate(rows)
        summary[tag + "_rows"] = rows
        summary[tag + "_diag"] = {
            "ground_scale_median": round(float(np.median(
                [e["ground_scale"] for e in entries])), 4),
            "sensor_scale_median": round(float(np.median(
                [e["sensor_scale"] for e in entries])), 4),
            "scale_ratio_sensor_over_ground_median": round(float(
                np.median([e["sensor_scale"] / e["ground_scale"]
                           for e in entries])), 4),
            "cam_resid_m_median": round(float(np.median(
                [e["cam_resid_m"] for e in entries])), 4),
            "fx_pred_median": round(float(np.median(
                [e["fx_pred_median"] for e in entries])), 2),
            "fx_known": round((VW / 2.0) / math.tan(
                math.radians(90.0) / 2.0), 2),
        }
        print(tag, summary[tag]["arms"], "delta",
              summary[tag].get("delta_vs_rule"), "gate",
              summary[tag].get("gate"), flush=True)
        save_summary(args.out, {**summary, "partial": tag})

    # 신뢰도 스윕 (대표15, 선택 편향 있음으로 표시)
    sweep = {}
    for ck in (0.5, 0.8, 1.0):
        arms_fn = {
            "rule": lambda r, i, e: sensor_points(r, i),
            "vggt_depth_sensor": lambda r, i, e, ck=ck: depth_points(
                e, e["sensor_scale"], ck),
            "vggt_pointmap": lambda r, i, e, ck=ck: pointmap_points(e, ck),
        }
        rows = evaluate(EVAL15, [cache[f] for f in EVAL15], arms_fn)
        sweep[str(ck)] = aggregate(rows)["arms"]
        print("sweep conf", ck, sweep[str(ck)], flush=True)
    summary["conf_sweep_eval15_selection_biased"] = sweep
    summary["infer_ms_median"] = round(statistics.median(net.infer_ms), 1)
    summary["infer_calls"] = len(net.infer_ms)
    summary["peak_vram_mib"] = int(net.peak_mib)
    summary["model_load_s"] = net.load_s
    for arm in ("vggt_depth_ground", "vggt_depth_sensor", "vggt_pointmap",
                "union_sensor_vggt"):
        try:
            print("media", arm, make_media(args.out, arm, img), flush=True)
        except Exception as e:
            print("media fail", arm, type(e).__name__, e, flush=True)
    save_summary(args.out, summary)
    print("DONE vggt_all16", flush=True)


if __name__ == "__main__":
    main()
