#!/usr/bin/env python3
"""메인 트랙 후속: 기하 규칙 + SAM 가상 핀홀 입력 (2026-12-23).

앞선 SAM 검토는 어안 이미지에 격자 프롬프트를 직접 줬다.
SAM2.1은 일반 핀홀 이미지로 학습된 모델이라 어안 왜곡은
입력 분포 불일치다. 이 후속은 기존 SAM 사용 방식과 같은
가상 핀홀 yaw3 뷰(center/left/right, 90도)로 펼친 뒤 격자
프롬프트를 주고, 마스크를 점에 투영해 후보를 만든다.
선택 규칙과 렌더 격자는 앞선 검토와 동일하게 맞춘다.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from da3_depth import CAMERAS, RIG
from da3_multiview import VIEWS, unfold_view, view_axes
from geo_3dgs_render import build_gaussians
from geo_ego_separated import filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_nosem import warmup_splat_kernel
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import (EVAL_RUN, RENDER_GRID,
                                    VEHICLE_TAGS, DYNAMIC_TAGS,
                                    agg_quality, geom_candidates,
                                    label_points, mask_quality)


def project_view(pts, cam_name, yaw, pitch, width=640, height=480,
                 fov_deg=90.0):
    """ego 점 -> 가상 핀홀 뷰 픽셀. unfold_view와 같은 축 규약."""
    f, r, u, _axis = view_axes(cam_name, yaw, pitch)
    pos = np.array(RIG[cam_name]["pos"], np.float64)
    d = pts.astype(np.float64) - pos
    depth = d @ f
    fx = (width / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    u_px = width / 2.0 + fx * (d @ r) / np.maximum(depth, 1e-9)
    v_px = height / 2.0 - fx * (d @ u) / np.maximum(depth, 1e-9)
    valid = (depth > 0.5) & (u_px >= 0) & (u_px < width) \
        & (v_px >= 0) & (v_px < height)
    angle = np.arccos(np.clip(
        (d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9))
        @ f, -1, 1))
    return np.stack([u_px, v_px], axis=1), valid, angle


def sam_pinhole_scores(items):
    sys.path.insert(0, os.path.expanduser(
        "~/carla-work/venv-sam2/lib/python3.12/site-packages"))
    from sam2_busy13 import load_sam2, sam_masks, select_grid_masks
    import torch
    sam, info = load_sam2(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    print("sam loaded", info, flush=True)
    scores = []
    for item in items:
        pts = item["g"]["means"]
        best_angle = np.full(len(pts), 1e9)
        score = np.zeros(len(pts), np.float32)
        for cam in CAMERAS:
            path = os.path.join(ROOT, EVAL_RUN,
                                f"frame_{item['index']:06d}",
                                f"{cam}.png")
            img_full = np.asarray(Image.open(path).convert("RGB"))
            for view_name in ("center", "left", "right"):
                yaw, pitch = VIEWS[view_name]
                view = unfold_view(img_full, None, cam, yaw, pitch)
                img = view["image"]
                gx, gy = np.meshgrid(np.linspace(20, 620, 24),
                                     np.linspace(20, 460, 18))
                prompts = np.stack([gx.ravel(), gy.ravel()], axis=1)
                masks, mscores = sam_masks(sam, img, prompts)
                uv, valid, angle = project_view(pts, cam, yaw, pitch)
                rng = np.random.default_rng(0)
                sample = rng.choice(len(pts), min(20000, len(pts)),
                                    replace=False)
                su = np.clip(uv[sample, 0].astype(int), 0, 639)
                sv = np.clip(uv[sample, 1].astype(int), 0, 479)
                inside = masks[:, sv, su]
                heights = []
                for mi in range(len(masks)):
                    sel = inside[mi] & valid[sample]
                    if sel.sum() >= 5:
                        z = pts[sample[sel], 2]
                        heights.append((float(np.median(z)),
                                        float(np.percentile(z, 90))))
                    else:
                        heights.append((0.0, 0.0))
                union, kept = select_grid_masks(masks, mscores, heights)
                pu = np.clip(uv[:, 0].astype(int), 0, 639)
                pv = np.clip(uv[:, 1].astype(int), 0, 479)
                take = valid & (angle < best_angle)
                score[take] = union[pv[take], pu[take]] \
                    .astype(np.float32)
                best_angle[take] = angle[take]
                print("sam-pin", item["index"], cam, view_name,
                      "kept", len(kept), "union",
                      round(float(union.mean()), 4), flush=True)
                del masks
                torch.cuda.empty_cache()
        scores.append(score)
    del sam
    torch.cuda.empty_cache()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-weights", default=os.path.expanduser(
        "~/carla-work/sidecar-rescue-out/"
        "head_exp2400_amp025_reg003.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    items = []
    for index in KEYS:
        pts_t, cols_t = filter_ego_points(
            *cache.collect_gpu(ROOT, EVAL_RUN, index, offsets=(0,)))
        pts = pts_t.detach().cpu().numpy().astype(np.float32)
        cols = np.clip(cols_t.detach().cpu().numpy(), 0, 255) \
            .astype(np.uint8)
        g = build_gaussians(pts, cols, scale_mode="iso_dist",
                            opacity=0.15, dist_coef=0.009,
                            max_gaussians=1500000)
        raw = dino.point_features_raw(EVAL_RUN, index, pts)
        veh, _mov, _comps = geom_candidates(pts)
        items.append({
            "index": index, "g": g,
            "base": base_features(g["means"], g["colors"] * 255,
                                  g["scales"]),
            "geom": head2.geom_features(g["means"]),
            "dino_raw": dino.transform(raw),
            "label": label_points(EVAL_RUN, index, pts),
            "geom_vehicle": veh,
        })
        print("collected", index, flush=True)
    cache.clear()
    torch.cuda.empty_cache()
    for item, score in zip(items, sam_pinhole_scores(items)):
        item["sam_pin"] = score
    summary = {"variants": {}, "quality": {}}
    summary["quality"]["sam_pinhole_object"] = agg_quality([
        mask_quality(it["sam_pin"] > 0.5, it["label"], DYNAMIC_TAGS)
        for it in items])
    summary["quality"]["geom_and_sam_pinhole"] = agg_quality([
        mask_quality(it["geom_vehicle"] & (it["sam_pin"] > 0.5),
                     it["label"], VEHICLE_TAGS) for it in items])
    summary["quality"]["sam_pinhole_nonground"] = agg_quality([
        mask_quality((it["sam_pin"] > 0.5)
                     & (it["g"]["means"][:, 2] >= 0.25)
                     & (it["g"]["means"][:, 2] <= 2.3),
                     it["label"], VEHICLE_TAGS) for it in items])
    print("quality", json.dumps(summary["quality"]), flush=True)
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                       offset_amp=0.25)
    head.net.load_state_dict(torch.load(args.head_weights))
    images = {}

    def render_variant(name, cand_fn=None, scale=1.0, op=0.0, off=1.0):
        renders, ms = [], []
        for item in items:
            t0 = time.perf_counter()
            gs, feat = head2.make_gs(item, "offset", dino, torch)
            with torch.no_grad():
                head.apply(gs, feat)
            if cand_fn is not None:
                cand = cand_fn(item)
                if cand.any():
                    c = torch.tensor(cand, device="cuda")
                    with torch.no_grad():
                        if scale != 1.0:
                            gs.log_scales[c] += math.log(scale)
                        if op != 0.0:
                            gs.op_logit[c] += op
                        if off != 1.0:
                            gs.means[c] = gs.means0[c] + \
                                (gs.means[c] - gs.means0[c]) * off
            renders.append(render_gt_view(gs, torch))
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas,
                                    [121 + x for x in ms])
        m["sidecar_diag"] = sidecar_diag(imgs, gts)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        summary["variants"][name] = m
        images[name] = imgs
        print("record", name, m["ssim_mean"], m["edge_f1_key"],
              m["coverage_mean"], m["sidecar_diag"], flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return m

    render_variant("head_best")
    for prefix, fn in [
            ("sam_pin_only", lambda it: it["sam_pin"] > 0.5),
            ("geom_and_sam_pin",
             lambda it: it["geom_vehicle"] & (it["sam_pin"] > 0.5)),
            ("sam_pin_nonground",
             lambda it: (it["sam_pin"] > 0.5)
             & (it["g"]["means"][:, 2] >= 0.25)
             & (it["g"]["means"][:, 2] <= 2.3))]:
        for gname, scale, op, off in RENDER_GRID:
            render_variant(f"{prefix}_{gname}", cand_fn=fn,
                           scale=scale, op=op, off=off)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main sam-pinhole {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    best = max(images, key=lambda k: summary["variants"][k]["ssim_mean"])
    for name in {"head_best", best}:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main sam-pinhole {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE best", best, flush=True)


if __name__ == "__main__":
    main()
