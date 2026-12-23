#!/usr/bin/env python3
"""후속 검증: 어안 투영 좌우 거울상 문제 (2026-12-23).

본 실험에서 이미지 단위 마스크 품질은 좋았는데(IoU 0.64) 점 단위
정밀도는 0.12로 나빴고, 어안 직접 후보만 점 정밀도 0.40이었다.
원인 가설: geo_gaussian_head2.project_fisheye의 right 벡터
(cross(axis, up))가 펼치기 규약(camera_axes의 r)과 반대라 좌우가
거울상이다. 점 라벨(label_points)과 어안 후보 배정이 같은 함수를
써서 서로만 잘 맞고, 올바른 핀홀 투영 후보와는 어긋난다.

이 후속은:
1) 합성 점으로 두 투영의 좌우를 직접 검증한다.
2) 수정 투영으로 점 라벨을 다시 만들고 거울상 라벨과 비교한다.
3) pin_comp/oracle 후보 점 품질을 수정 라벨로 다시 잰다.
4) 어안 후보를 수정 투영으로 배정해(fish_fixed) 렌더까지 본다.

주의: 가우시안 헤드의 DINO 점 특징도 같은 거울상 투영으로
샘플링돼 왔다(학습/평가 일관). 그 수정·재학습은 별도 실험이다.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from da3_depth import CAMERAS, RIG, camera_axes
from da3_multiview import VIEWS, unfold_view
from dinov2_lss import dino_features
from geo_dynamic_components import (EVAL_RUN, RENDER_GRID, VEHICLE_TAGS,
                                    agg_quality, label_points,
                                    mask_quality, subset_item)
from geo_ego_separated import filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
import geo_gaussian_head2 as head2
from geo_nosem import warmup_splat_kernel
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dino_prompt_sam import (SamRunner, assign_points, collect_eval,
                                 ego_invalid_mask, load_cam,
                                 prompts_comp, prompts_oracle,
                                 select_masks, train_patch_probe,
                                 VIEW_NAMES)


def project_fisheye_fixed(pts, cam_name, width=1280, height=720,
                          fov_deg=190.0):
    """펼치기 규약(camera_axes r/u)과 같은 어안 투영."""
    cam = RIG[cam_name]
    pos = np.array(cam["pos"], np.float64)
    f, r, u = camera_axes(cam["pitch"], cam["yaw"])
    d = pts.astype(np.float64) - pos
    dist = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    dn = d / dist[:, None]
    theta = np.arccos(np.clip(dn @ f, -1, 1))
    f_px = (height / 2.0) / math.radians(fov_deg / 2.0)
    rho = f_px * theta
    denom = np.maximum(np.sin(theta), 1e-9)
    uu = width / 2.0 + rho * (dn @ r) / denom
    vv = height / 2.0 - rho * (dn @ u) / denom
    valid = (theta <= math.radians(fov_deg / 2.0)) & (uu >= 0) \
        & (uu < width) & (vv >= 0) & (vv < height)
    return np.stack([uu, vv], axis=1), valid, theta


def label_points_fixed(run, index, pts):
    best_theta = np.full(len(pts), 1e9)
    best = np.full(len(pts), -1, np.int32)
    for cam in CAMERAS:
        path = os.path.join(ROOT, run, f"frame_{index:06d}",
                            f"{cam}_semantic.png")
        if not os.path.exists(path):
            continue
        sem = np.asarray(Image.open(path))
        sem = sem[:, :, 0] if sem.ndim == 3 else sem
        uv, valid, theta = project_fisheye_fixed(
            pts, cam, width=sem.shape[1], height=sem.shape[0])
        gx = np.clip(uv[:, 0].astype(int), 0, sem.shape[1] - 1)
        gy = np.clip(uv[:, 1].astype(int), 0, sem.shape[0] - 1)
        take = valid & (theta < best_theta)
        best[take] = sem[gy[take], gx[take]].astype(np.int32)
        best_theta[take] = theta[take]
    return best


def synthetic_test():
    """카메라 오른쪽·위 방향 합성 점의 투영 좌우 검증."""
    out = {}
    for cam in CAMERAS:
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        pos = np.array(RIG[cam]["pos"], np.float64)
        pts = np.stack([pos + (f + 0.5 * r) * 10,
                        pos + (f - 0.5 * r) * 10,
                        pos + (f + 0.5 * u) * 10])
        uv_old, _, _ = head2.project_fisheye(pts, cam)
        uv_new, _, _ = project_fisheye_fixed(pts, cam)
        out[cam] = {
            "right_point_u_old": round(float(uv_old[0, 0]), 1),
            "right_point_u_fixed": round(float(uv_new[0, 0]), 1),
            "left_point_u_old": round(float(uv_old[1, 0]), 1),
            "left_point_u_fixed": round(float(uv_new[1, 0]), 1),
            "up_point_v_old": round(float(uv_old[2, 1]), 1),
            "up_point_v_fixed": round(float(uv_new[2, 1]), 1),
            "center_u": 640.0, "center_v": 360.0,
        }
    return out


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
    summary = {"synthetic": synthetic_test(), "variants": {},
               "quality_point_fixed_label": {},
               "quality_point_mirrored_label": {}}
    print("synthetic", json.dumps(summary["synthetic"]), flush=True)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    items = collect_eval(cache, dino)
    cache.clear()
    torch.cuda.empty_cache()
    for item in items:
        item["label_fixed"] = label_points_fixed(
            EVAL_RUN, item["index"], item["g"]["means"])
        item["cand"]["fish_fixed"] = np.zeros(
            len(item["g"]["means"]), bool)
    agree = [float((it["label"] == it["label_fixed"]).mean())
             for it in items]
    summary["label_agreement"] = round(statistics.mean(agree), 4)
    summary["vehicle_frac_mirrored"] = round(statistics.mean([
        float(np.isin(it["label"], VEHICLE_TAGS).mean())
        for it in items]), 4)
    summary["vehicle_frac_fixed"] = round(statistics.mean([
        float(np.isin(it["label_fixed"], VEHICLE_TAGS).mean())
        for it in items]), 4)
    print("label agreement", summary["label_agreement"],
          summary["vehicle_frac_mirrored"],
          summary["vehicle_frac_fixed"], flush=True)

    probe_pin, _ = train_patch_probe(dino.model, "pin")
    probe_fish, _ = train_patch_probe(dino.model, "fish")
    sam = SamRunner(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    for item in items:
        index = item["index"]
        unions_by_view = {}
        fish_unions = {}
        for cam in CAMERAS:
            img, sem = load_cam(EVAL_RUN, index, cam)
            fish_img = np.asarray(Image.fromarray(img).resize(
                (640, 360), Image.BILINEAR))
            fish_score = probe_fish(dino_features(dino.model,
                                                  [img])[0])
            fp, _ = prompts_comp(fish_score, 0.5, w=640, h=360)
            emb, shape = sam.embed(fish_img)
            fmasks, fiou = sam.decode(emb, shape, fp)
            funion, _ = select_masks(fmasks, fiou, fp)
            fish_unions[cam] = funion
            del emb, fmasks
            for vn in VIEW_NAMES:
                yaw, pitch = VIEWS[vn]
                view = unfold_view(img, sem, cam, yaw, pitch)
                score = probe_pin(dino_features(
                    dino.model, [view["image"]])[0])
                from dinov2_lss import sample_grid
                score_prompt = np.where(
                    sample_grid(ego_invalid_mask(cam, vn)), -1e9,
                    score)
                emb, shape = sam.embed(view["image"])
                unions = {}
                for name, ps in (
                        ("pin_comp", prompts_comp(score_prompt,
                                                  0.5)[0]),
                        ("oracle_sam", prompts_oracle(view["sem"])
                         if view["sem"] is not None else [])):
                    masks, piou = sam.decode(emb, shape, ps)
                    unions[name], _ = select_masks(masks, piou, ps)
                    del masks
                del emb
                torch.cuda.empty_cache()
                unions_by_view[(cam, vn)] = unions
        assign_points(item, unions_by_view)
        # 어안 후보 수정 투영 배정
        pts = item["g"]["means"]
        best_theta = np.full(len(pts), 1e9)
        for cam, mask in fish_unions.items():
            uv, valid, theta = project_fisheye_fixed(
                pts, cam, width=640, height=360)
            pu = np.clip(uv[:, 0].astype(int), 0, 639)
            pv = np.clip(uv[:, 1].astype(int), 0, 359)
            take = valid & (theta < best_theta)
            item["cand"]["fish_fixed"][take] = mask[pv[take],
                                                    pu[take]]
            best_theta[take] = theta[take]
        print("follow cand", index,
              {k: round(float(item["cand"][k].mean()), 4)
               for k in ("pin_comp", "oracle_sam", "fish_fixed")},
              flush=True)
    del sam
    torch.cuda.empty_cache()
    for name in ("pin_comp", "oracle_sam", "fish_fixed"):
        summary["quality_point_fixed_label"][name] = agg_quality([
            mask_quality(it["cand"][name], it["label_fixed"],
                         VEHICLE_TAGS) for it in items])
        summary["quality_point_mirrored_label"][name] = agg_quality([
            mask_quality(it["cand"][name], it["label"],
                         VEHICLE_TAGS) for it in items])
    print("quality fixed",
          json.dumps(summary["quality_point_fixed_label"]),
          flush=True)
    print("quality mirrored",
          json.dumps(summary["quality_point_mirrored_label"]),
          flush=True)

    def save_summary():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    save_summary()

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                       offset_amp=0.25)
    head.net.load_state_dict(torch.load(args.head_weights))
    images = {}

    def render_variant(name, cand_name=None, scale=1.0, op=0.0,
                       off=1.0, remove=False):
        renders, ms = [], []
        for item in items:
            t0 = time.perf_counter()
            it, cand = item, None
            if cand_name is not None:
                cand = item["cand"][cand_name]
                if remove:
                    it = subset_item(item, ~cand)
                    cand = None
            gs, feat = head2.make_gs(it, "offset", dino, torch)
            with torch.no_grad():
                head.apply(gs, feat)
            if cand is not None and cand.any():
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
        save_summary()
        return m

    render_variant("head_best")
    render_variant("pin_comp_s12_o05", cand_name="pin_comp",
                   scale=1.2, op=0.5)
    for gname, scale, op, off in RENDER_GRID:
        render_variant(f"fish_fixed_{gname}", cand_name="fish_fixed",
                       scale=scale, op=op, off=off)
    render_variant("fish_fixed_remove", cand_name="fish_fixed",
                   remove=True)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main dino-prompt-sam-follow {name} "
            f"SSIM {m['ssim_mean']} edge {m['edge_f1']} "
            f"cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
