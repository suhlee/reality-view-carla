#!/usr/bin/env python3
"""SAM2.1 객체 분리 + DINO BEV 오탐 감소 검증 (2026-12-16).

busy13 다양한 구간(frame 30..110, 9프레임)의 가상 핀홀 yaw3 뷰에서
SAM2.1 small 마스크를 세 가지 프롬프트 방식으로 만들고, 시맨틱 GT 및
DINOv2+LSS 차량 BEV 예측과 비교한다.

- oracle: GT 차량 연결요소 중심점 프롬프트 (분할 상한, 실차 불가)
- grid: 24x18 격자 자동 프롬프트 + 예측 IoU/면적/DA3 높이 기반 객체 선택
  (GT를 프롬프트나 선택에 쓰지 않음)
- dino_prompt: DINO 뷰 패치 차량 예측 연결요소 중심점 프롬프트

BEV에서는 SAM 마스크 비율을 DINO와 같은 DA3 가우시안 깊이 분포로
splat해, DINO 차량 예측을 게이팅했을 때 precision/IoU/재현율이
어떻게 바뀌는지 잰다. CARLA와 동시 실행 금지.

실행 환경: 서버 venv-sam2 (transformers) + venv-da3 패키지 경로.
공식 SAM2 저장소 코드는 실행하지 않고, Meta 공식 체크포인트
(sam2.1_hiera_small.pt)를 transformers Sam2Model 키로 변환해 로드한다.
"""

import argparse
import json
import math
import os
import re
import time

import numpy as np
from PIL import Image, ImageDraw

from da3_depth import CAMERAS, RIG
from da3_multiview import VIEWS, unfold_view
from dinov2_lss import (BEV_EXTENT, BEV_N, BEV_RES, CLASS_NAMES,
                        DEFAULT_SAM_GATE_THRESHOLD, GRID_H, GRID_W,
                        LSS_VIEWS, build_bev_modes, build_dinov2_vits14,
                        depth_distribution, fill_empty, label_rgb,
                        load_frame, pca_project, process_frame,
                        sample_grid, splat_bev, merge_bev)

VEHICLE_TAGS = (14, 15, 16, 18, 19)
DYNAMIC_TAGS = (12, 13, 14, 15, 16, 18, 19)
GROUND_TAGS = (1, 2, 10, 24, 25)
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5)
# Lee 결정 2026-12-16: SAM 게이팅 임계값은 균형형 0.05로 고정한다
# (오탐 3,240->1,066 -67%, 재현율 0.902, IoU 0.416).
# 0.3은 오탐 최소(-77%, IoU 0.457)지만 재현율 0.824로 내려간다.
# 실차 화면을 보고 나중에 재조정할 수 있다.
DEFAULT_GATE_THRESHOLD = DEFAULT_SAM_GATE_THRESHOLD


# ---------------------------------------------------------------- SAM2 로드
def convert_checkpoint(sd):
    """공식 SAM2 체크포인트 state dict -> transformers Sam2Model 키."""
    def mapk(k):
        if k == "no_mem_embed":
            return "no_memory_embedding"
        if k == "sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix":
            return "shared_image_embedding.positional_embedding"
        k = k.replace("image_encoder.trunk.", "vision_encoder.backbone.")
        k = k.replace("image_encoder.neck.", "vision_encoder.neck.")
        k = k.replace("sam_prompt_encoder.", "prompt_encoder.")
        k = k.replace("sam_mask_decoder.", "mask_decoder.")
        k = k.replace("patch_embed.proj.", "patch_embed.projection.")
        for a, b in [(".norm1.", ".layer_norm1."), (".norm2.", ".layer_norm2."),
                     (".norm3.", ".layer_norm3."), (".norm4.", ".layer_norm4."),
                     (".out_proj.", ".o_proj."),
                     ("transformer.norm_final_attn.",
                      "transformer.layer_norm_final_attn.")]:
            k = k.replace(a, b)
        k = re.sub(r"\.mlp\.layers\.0\.", ".mlp.proj_in.", k)
        k = re.sub(r"\.mlp\.layers\.1\.", ".mlp.proj_out.", k)
        k = re.sub(r"vision_encoder\.neck\.convs\.(\d+)\.conv\.",
                   r"vision_encoder.neck.convs.\1.", k)
        for a, b in [
                ("prompt_encoder.mask_downscaling.0.",
                 "prompt_encoder.mask_embed.conv1."),
                ("prompt_encoder.mask_downscaling.1.",
                 "prompt_encoder.mask_embed.layer_norm1."),
                ("prompt_encoder.mask_downscaling.3.",
                 "prompt_encoder.mask_embed.conv2."),
                ("prompt_encoder.mask_downscaling.4.",
                 "prompt_encoder.mask_embed.layer_norm2."),
                ("prompt_encoder.mask_downscaling.6.",
                 "prompt_encoder.mask_embed.conv3."),
                ("mask_decoder.output_upscaling.0.",
                 "mask_decoder.upscale_conv1."),
                ("mask_decoder.output_upscaling.1.",
                 "mask_decoder.upscale_layer_norm."),
                ("mask_decoder.output_upscaling.3.",
                 "mask_decoder.upscale_conv2.")]:
            k = k.replace(a, b)
        head = r"(output_hypernetworks_mlps\.\d+|iou_prediction_head|pred_obj_score_head)"
        k = re.sub(head + r"\.layers\.0\.", r"\1.proj_in.", k)
        k = re.sub(head + r"\.layers\.1\.", r"\1.layers.0.", k)
        k = re.sub(head + r"\.layers\.2\.", r"\1.proj_out.", k)
        return k

    out = {}
    for k, v in sd.items():
        mk = mapk(k)
        out[mk] = v
    # point embeddings: 4개 (1,256) -> (4,256)
    pts = [sd[f"sam_prompt_encoder.point_embeddings.{i}.weight"]
           for i in range(4)]
    import torch
    out["prompt_encoder.point_embed.weight"] = torch.cat(pts, dim=0)
    out["prompt_encoder.shared_embedding.positional_embedding"] = \
        out["shared_image_embedding.positional_embedding"]
    return out


def load_sam2(checkpoint, device="cuda"):
    import torch
    from transformers import Sam2Config, Sam2Model

    cfg = Sam2Config()
    cfg.vision_config.backbone_config.blocks_per_stage = [1, 2, 11, 2]
    cfg.vision_config.backbone_config.global_attention_blocks = [7, 10, 13]
    model = Sam2Model(cfg)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    converted = convert_checkpoint(ck["model"])
    missing, unexpected = model.load_state_dict(converted, strict=False)
    # 비디오 메모리 관련 텐서는 이미지 모델에 없으므로 unexpected가 정상이다.
    if missing:
        raise RuntimeError(f"SAM2 변환 누락 키: {missing}")
    model = model.to(device).eval()
    info = {"checkpoint": checkpoint, "converted_tensors": len(converted),
            "model_tensors": len(model.state_dict()),
            "unexpected_video_tensors": len(unexpected)}
    return model, info


def sam_masks(model, image_rgb, points_xy, device="cuda", chunk=64):
    """점 프롬프트마다 최고 예측 IoU 마스크 1개를 반환한다.

    반환: masks (N,H,W) bool, scores (N,)
    """
    import torch
    import torch.nn.functional as F

    h, w = image_rgb.shape[:2]
    if len(points_xy) == 0:
        return np.zeros((0, h, w), dtype=bool), np.zeros(0)
    # Sam2ImageProcessor 기본 전처리: 1024x1024 리사이즈 + ImageNet 정규화
    img = Image.fromarray(image_rgb).resize((1024, 1024), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    pixel = torch.from_numpy(((arr - mean) / std).transpose(2, 0, 1))[None]
    pixel = pixel.to(device)
    masks_all, scores_all = [], []
    with torch.no_grad():
        emb = model.get_image_embeddings(pixel)
        for i in range(0, len(points_xy), chunk):
            pts = np.asarray(points_xy[i:i + chunk], dtype=np.float32)
            scaled = pts * np.array([1024.0 / w, 1024.0 / h], dtype=np.float32)
            input_points = torch.from_numpy(scaled[None, :, None, :]).to(device)
            input_labels = torch.ones(
                (1, len(pts), 1), dtype=torch.long, device=device)
            out = model(image_embeddings=emb, input_points=input_points,
                        input_labels=input_labels, multimask_output=True)
            logits = out.pred_masks  # (N, num_masks, h, w) 또는 (1,N,...)
            if logits.ndim == 5:
                logits = logits[0]
            scores = out.iou_scores
            if scores.ndim == 3:
                scores = scores[0]
            best = torch.argmax(scores, dim=1)
            chosen = logits[torch.arange(len(pts), device=device), best]
            chosen = F.interpolate(chosen[:, None].float(), size=(h, w),
                                   mode="bilinear", align_corners=False)[:, 0]
            masks_all.append((chosen > 0).cpu().numpy())
            scores_all.append(
                scores[torch.arange(len(pts), device=device), best]
                .cpu().numpy())
    return np.concatenate(masks_all), np.concatenate(scores_all)


# ---------------------------------------------------------------- 유틸
def components(mask, min_area=100):
    """연결요소 목록 [(area, 중심점 xy, 마스크)] — cv2 사용."""
    import cv2
    n, lab, stats, _cent = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = lab == i
        # 거리 변환 최대점 = 요소 내부 대표점
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        out.append((area, (float(x), float(y)), comp))
    return out


def metric(tp, fp, fn):
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "recall": float(tp / max(tp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "iou": float(tp / max(tp + fp + fn, 1)),
    }


def add_counts(acc, pred, gt, valid):
    acc[0] += int((pred & gt & valid).sum())
    acc[1] += int((pred & ~gt & valid).sum())
    acc[2] += int((~pred & gt & valid).sum())


def mask_fraction_grid(mask):
    """(480,640) 마스크 -> DINO 패치 그리드 (27,36) 비율."""
    h, w = mask.shape
    ys = np.linspace(0, h, GRID_H + 1).astype(int)
    xs = np.linspace(0, w, GRID_W + 1).astype(int)
    out = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    for i in range(GRID_H):
        for j in range(GRID_W):
            out[i, j] = mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()
    return out


def ridge_fit_predict(x_train, y_train, x_test, classes, lam=10.0):
    """dinov2_lss.ridge_probe와 같은 클래스 가중 ridge, 예측 라벨 반환."""
    tr = np.isin(y_train, classes)
    x_tr, y_tr = x_train[tr], y_train[tr]
    mean, std = x_tr.mean(0), x_tr.std(0) + 1e-6
    x_tr = (x_tr - mean) / std
    x_te = (x_test - mean) / std
    y_onehot = np.zeros((len(y_tr), len(classes)))
    sample_w = np.zeros(len(y_tr))
    for i, c in enumerate(classes):
        y_onehot[y_tr == c, i] = 1.0
        sample_w[y_tr == c] = len(y_tr) / (len(classes) * (y_tr == c).sum())
    xw = x_tr * np.sqrt(sample_w)[:, None]
    yw = y_onehot * np.sqrt(sample_w)[:, None]
    w = np.linalg.solve(xw.T @ xw + lam * np.eye(x_tr.shape[1]),
                        xw.T @ yw)
    return np.array(classes)[np.argmax(x_te @ w, axis=1)]


def select_grid_masks(masks, scores, heights):
    """격자 프롬프트 마스크 중 객체 후보 선택 (GT 미사용).

    heights: 마스크별 (중앙 높이, p90 높이) — DA3 깊이 점 높이.
    조건: 예측 IoU>=0.75, 면적 비율 0.0005~0.35, 중앙 높이>0.25m.
    중복 마스크(IoU>0.9)는 점수 높은 것만 남긴다.
    """
    h, w = masks.shape[1:]
    order = np.argsort(-scores)
    kept = []
    for idx in order:
        area_frac = masks[idx].mean()
        if scores[idx] < 0.75 or not (0.0005 <= area_frac <= 0.35):
            continue
        if heights[idx][0] <= 0.25:
            continue
        dup = False
        for k in kept:
            inter = (masks[idx] & masks[k]).sum()
            union = (masks[idx] | masks[k]).sum()
            if inter / max(union, 1) > 0.9:
                dup = True
                break
        if not dup:
            kept.append(int(idx))
    if kept:
        union = np.any(masks[kept], axis=0)
    else:
        union = np.zeros((h, w), dtype=bool)
    return union, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-dirs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    ap.add_argument("--dino-weights", default=os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    ap.add_argument("--da3-model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--smoke", action="store_true",
                    help="첫 프레임 front/center만 SAM 오라클 스모크")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frame_dirs = [os.path.expanduser(p) for p in args.frame_dirs.split(",")]

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    sam, sam_info = load_sam2(args.checkpoint)
    print("SAM2.1 로드:", sam_info, f"{time.time()-t0:.1f}s", flush=True)

    if args.smoke:
        images, sems, _gt = load_frame(frame_dirs[0])
        sem_full = np.asarray(Image.fromarray(sems["front"]).resize(
            (images["front"].shape[1], images["front"].shape[0]),
            Image.NEAREST))
        view = unfold_view(images["front"], sem_full, "front", *VIEWS["center"])
        gt_vehicle = np.isin(view["sem"], VEHICLE_TAGS)
        comps = components(gt_vehicle, min_area=100)
        print("GT vehicle px", int(gt_vehicle.sum()), "components",
              [(a, p) for a, p, _ in comps], flush=True)
        t0 = time.time()
        masks, scores = sam_masks(sam, view["image"],
                                  [p for _a, p, _c in comps])
        torch.cuda.synchronize()
        union = np.any(masks, axis=0) if len(masks) else np.zeros_like(gt_vehicle)
        tp = int((union & gt_vehicle).sum())
        fp = int((union & ~gt_vehicle).sum())
        fn = int((~union & gt_vehicle).sum())
        print("smoke", metric(tp, fp, fn), "scores", scores.tolist(),
              f"{(time.time()-t0)*1000:.0f}ms",
              "VRAM", torch.cuda.max_memory_allocated() / 1024 ** 2, "MiB",
              flush=True)
        overlay = view["image"].copy()
        overlay[union] = (0.5 * overlay[union]
                          + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        Image.fromarray(np.concatenate([view["image"], overlay], axis=1)).save(
            os.path.join(args.out, "smoke_front_center.jpg"), quality=90)
        return

    from depth_anything_3.api import DepthAnything3
    dino, dino_info = build_dinov2_vits14(args.dino_weights)
    da3 = DepthAnything3.from_pretrained(args.da3_model).to("cuda").eval()
    print("DINO/DA3 로드 완료", flush=True)

    # 1) DINO+DA3 프레임 처리 (기존 파이프라인 재사용)
    results = [process_frame(fd, dino, da3) for fd in frame_dirs]
    all_feat = np.concatenate(
        [r["feat"] for res in results for r in res["view_records"]], axis=0)
    proj_all, _m, _c, _e = pca_project(all_feat)
    offset = 0
    for res in results:
        for r in res["view_records"]:
            n = len(r["feat"])
            r["feat64"] = proj_all[offset:offset + n]
            offset += n
        res["bev_by_mode"] = build_bev_modes(res["view_records"])

    groups = [[i for i in range(len(results)) if i % 2 == 0],
              [i for i in range(len(results)) if i % 2 == 1]]

    # 2) DINO 예측: BEV 차량 맵 + 뷰 패치 차량 맵 (반대 그룹 학습)
    veh_idx = CLASS_NAMES.index("vehicle")
    for te_g in (0, 1):
        tr_g = 1 - te_g
        # BEV 프로브
        xs, ys = [], []
        for i in groups[tr_g]:
            feat, weight = results[i]["bev_by_mode"]["da3_gauss"]
            lab = results[i]["label"]
            mask = (lab >= 0) & (weight > 0.01)
            xs.append(feat[mask]); ys.append(lab[mask])
        x_tr, y_tr = np.concatenate(xs), np.concatenate(ys)
        classes = [c for c in sorted(set(y_tr.tolist()))
                   if (y_tr == c).sum() >= 30]
        # 뷰 패치 프로브
        pxs, pys = [], []
        for i in groups[tr_g]:
            for r in results[i]["view_records"]:
                ok = r["patch_cls"] >= 0
                pxs.append(r["feat64"][ok]); pys.append(r["patch_cls"][ok])
        px_tr, py_tr = np.concatenate(pxs), np.concatenate(pys)
        pclasses = [c for c in sorted(set(py_tr.tolist()))
                    if (py_tr == c).sum() >= 50]
        for i in groups[te_g]:
            feat, weight = results[i]["bev_by_mode"]["da3_gauss"]
            pred = ridge_fit_predict(
                x_tr, y_tr, feat.reshape(-1, feat.shape[2]), classes)
            results[i]["dino_bev_pred"] = pred.reshape(BEV_N, BEV_N)
            for r in results[i]["view_records"]:
                ppred = ridge_fit_predict(px_tr, py_tr, r["feat64"], pclasses)
                r["patch_vehicle_pred"] = (ppred == veh_idx).reshape(
                    GRID_H, GRID_W)

    # 3) SAM 마스크 (뷰별)
    img_counts = {k: [0, 0, 0] for k in
                  ("oracle", "grid_object", "dino_prompt", "gt_semantic")}
    dyn_counts = {k: [0, 0, 0] for k in ("oracle", "grid_object", "dino_prompt")}
    sam_ms, prompt_counts = [], {"oracle": [], "grid": [], "dino_prompt": []}
    example = None
    for fi, (fd, res) in enumerate(zip(frame_dirs, results)):
        images, sems, gt_depths = load_frame(fd)
        rec_i = 0
        for name in CAMERAS:
            sem_full = np.asarray(Image.fromarray(sems[name]).resize(
                (images[name].shape[1], images[name].shape[0]), Image.NEAREST))
            for view_name in LSS_VIEWS:
                yaw, pitch = VIEWS[view_name]
                view = unfold_view(images[name], sem_full, name, yaw, pitch)
                rec = res["view_records"][rec_i]; rec_i += 1
                assert rec["cam"] == name and rec["view"] == view_name
                gt_vehicle = np.isin(view["sem"], VEHICLE_TAGS)
                gt_dynamic = np.isin(view["sem"], DYNAMIC_TAGS)
                # ego 차체 픽셀 제외 (GT 깊이 점이 footprint 안)
                gt_view_depth = gt_depths[name][view["src_v"], view["src_u"]]
                pts = np.array(RIG[name]["pos"])[None, None, :] \
                    + view["dirs"] * gt_view_depth[..., None]
                ego = ((np.abs(pts[..., 0]) < 2.6)
                       & (np.abs(pts[..., 1]) < 1.2) & (pts[..., 2] < 1.6)
                       & np.isfinite(gt_view_depth))
                valid = ~ego

                # oracle 프롬프트
                comps = [c for c in components(gt_vehicle & valid, 100)]
                t0 = time.time()
                omasks, oscores = sam_masks(
                    sam, view["image"], [p for _a, p, _c in comps])
                torch.cuda.synchronize()
                sam_ms.append((time.time() - t0) * 1000)
                prompt_counts["oracle"].append(len(comps))
                oracle = (np.any(omasks, axis=0) if len(omasks)
                          else np.zeros_like(gt_vehicle))

                # grid 자동 프롬프트
                gx = np.linspace(20, 620, 24)
                gy = np.linspace(15, 465, 18)
                grid_pts = [(float(x), float(y)) for y in gy for x in gx]
                t0 = time.time()
                gmasks, gscores = sam_masks(sam, view["image"], grid_pts)
                torch.cuda.synchronize()
                sam_ms.append((time.time() - t0) * 1000)
                prompt_counts["grid"].append(len(grid_pts))
                # DA3 깊이 점 높이 (rec의 패치 깊이를 뷰 해상도로 확대)
                da3_patch = rec["da3_depth"].reshape(GRID_H, GRID_W)
                da3_full = np.asarray(Image.fromarray(
                    da3_patch.astype(np.float32)).resize(
                    (640, 480), Image.BILINEAR))
                height_full = RIG[name]["pos"][2] \
                    + view["dirs"][..., 2] * da3_full
                heights = []
                for m in gmasks:
                    hv = height_full[m & np.isfinite(height_full)]
                    heights.append((float(np.median(hv)) if len(hv) else -9,
                                    float(np.percentile(hv, 90))
                                    if len(hv) else -9))
                grid_object, kept = select_grid_masks(gmasks, gscores, heights)

                # DINO 패치 예측 프롬프트
                patch_pred = rec["patch_vehicle_pred"]
                dcomps = components(patch_pred, min_area=2)
                dpts = []
                for _a, (px, py), _c in dcomps:
                    dpts.append(((px + 0.5) * 640 / GRID_W,
                                 (py + 0.5) * 480 / GRID_H))
                dmasks, dscores = sam_masks(sam, view["image"], dpts)
                prompt_counts["dino_prompt"].append(len(dpts))
                dino_prompt = (np.any(dmasks, axis=0) if len(dmasks)
                               else np.zeros_like(gt_vehicle))

                for key, pred in (("oracle", oracle),
                                  ("grid_object", grid_object),
                                  ("dino_prompt", dino_prompt),
                                  ("gt_semantic", gt_vehicle)):
                    add_counts(img_counts[key], pred, gt_vehicle, valid)
                for key, pred in (("oracle", oracle),
                                  ("grid_object", grid_object),
                                  ("dino_prompt", dino_prompt)):
                    add_counts(dyn_counts[key], pred, gt_dynamic, valid)

                rec["sam_masks"] = {"oracle": oracle,
                                    "grid_object": grid_object,
                                    "dino_prompt": dino_prompt,
                                    "gt_semantic": gt_vehicle}
                if fi == 4 and name == "front" and view_name == "center":
                    example = (view["image"], gt_vehicle, oracle, grid_object,
                               dino_prompt)
                print(f"{os.path.basename(fd)} {name}/{view_name} "
                      f"oracle_pts={len(comps)} grid_kept={len(kept)} "
                      f"dino_pts={len(dpts)}", flush=True)

    # 4) BEV 게이팅 평가
    bev_counts = {}
    def bev_add(key, pred, gt, valid):
        bev_counts.setdefault(key, [0, 0, 0])
        add_counts(bev_counts[key], pred, gt, valid)

    for res in results:
        lab = res["label"]
        _feat, weight = res["bev_by_mode"]["da3_gauss"]
        valid = (lab >= 0) & (weight > 0.01)
        gt_veh = lab == veh_idx
        dino_pred = res["dino_bev_pred"] == veh_idx
        bev_add("dino_baseline", dino_pred, gt_veh, valid)
        for mode in ("oracle", "grid_object", "dino_prompt", "gt_semantic"):
            parts = []
            for r in res["view_records"]:
                frac = mask_fraction_grid(r["sam_masks"][mode]).ravel()
                prob = depth_distribution(r["da3_depth"], "da3_gauss")
                vw = ((r["cos_axis"] + 1.0) / 2.0) ** 2
                prob = prob * vw[:, None]
                parts.append(splat_bev(
                    frac[:, None].astype(np.float32), r["dirs"],
                    np.array(RIG[r["cam"]]["pos"]), prob))
            score_map, _w = merge_bev(parts)
            # A안 기본 설정: 게이트 점수 맵도 빈 셀 1칸 채움
            score_map, _w = fill_empty(score_map, _w)
            score_map = score_map[:, :, 0]
            res.setdefault("sam_bev_score", {})[mode] = score_map
            for thr in THRESHOLDS:
                bev_add(f"{mode}_only@{thr}", score_map > thr, gt_veh, valid)
                bev_add(f"dino_gated_{mode}@{thr}",
                        dino_pred & (score_map > thr), gt_veh, valid)

    report = {
        "frames": [os.path.basename(p) for p in frame_dirs],
        "sam": sam_info,
        "sam_ms_per_call_median": float(np.median(sam_ms)),
        "prompt_counts_median": {k: float(np.median(v))
                                 for k, v in prompt_counts.items()},
        "vram_peak_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "image_vehicle_metrics": {k: metric(*v)
                                  for k, v in img_counts.items()},
        "image_dynamic_metrics": {k: metric(*v)
                                  for k, v in dyn_counts.items()},
        "bev_vehicle_metrics": {k: metric(*v)
                                for k, v in sorted(bev_counts.items())},
    }
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 그림: 예시 뷰 오버레이 + BEV 비교 + 지표 막대
    if example is not None:
        img, gt_v, oracle, grid_o, dino_p = example
        tiles = []
        for title, mask in (("RGB", None), ("GT vehicle", gt_v),
                            ("SAM oracle", oracle), ("SAM grid object", grid_o),
                            ("SAM dino-prompt", dino_p)):
            tile = img.copy()
            if mask is not None:
                tile[mask] = (0.45 * tile[mask]
                              + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
            canvas = Image.new("RGB", (640, 504), (20, 20, 20))
            canvas.paste(Image.fromarray(tile), (0, 24))
            ImageDraw.Draw(canvas).text((6, 6), title, fill=(255, 255, 0))
            tiles.append(canvas)
        sheet = Image.new("RGB", (640 * 3, 504 * 2), (20, 20, 20))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 3) * 640, (i // 3) * 504))
        sheet.save(os.path.join(args.out, "sam_view_compare.jpg"), quality=90)

    res = results[4]
    lab = res["label"]
    best_thr = max(THRESHOLDS,
                   key=lambda t: report["bev_vehicle_metrics"]
                   [f"dino_gated_grid_object@{t}"]["iou"])
    tiles = [("GT label", label_rgb(lab))]
    for title, pred in (
            ("DINO vehicle pred", res["dino_bev_pred"] == veh_idx),
            (f"DINO gated grid@{best_thr}",
             (res["dino_bev_pred"] == veh_idx)
             & (res["sam_bev_score"]["grid_object"] > best_thr)),
            (f"SAM grid only@{best_thr}",
             res["sam_bev_score"]["grid_object"] > best_thr),
            ("SAM oracle score>0.2",
             res["sam_bev_score"]["oracle"] > 0.2)):
        tile = label_rgb(lab)
        tile[pred] = (255, 40, 40)
        tiles.append((title, tile))
    sheet = Image.new("RGB", (360 * 3, 384 * 2), (20, 20, 20))
    for i, (title, tile) in enumerate(tiles):
        x, y = (i % 3) * 360, (i // 3) * 384
        sheet.paste(Image.fromarray(tile).resize((360, 360), Image.NEAREST),
                    (x, y + 24))
        ImageDraw.Draw(sheet).text((x + 6, y + 6), title,
                                   fill=(255, 255, 0))
    sheet.save(os.path.join(args.out, "sam_bev_compare.jpg"), quality=90)

    # 지표 막대 그림 (matplotlib 없이 PIL)
    keys = ["dino_baseline"] + [f"dino_gated_grid_object@{t}"
                                for t in THRESHOLDS] + \
           [f"grid_object_only@{t}" for t in THRESHOLDS]
    chart = Image.new("RGB", (1100, 560), (255, 255, 255))
    draw = ImageDraw.Draw(chart)
    draw.text((20, 10), "BEV vehicle: recall / precision / IoU",
              fill=(0, 0, 0))
    colors = [(70, 110, 180), (240, 140, 40), (70, 170, 90)]
    bw = 26
    for i, k in enumerate(keys):
        m = report["bev_vehicle_metrics"][k]
        x0 = 30 + i * 96
        for j, field in enumerate(("recall", "precision", "iou")):
            v = m[field]
            draw.rectangle([x0 + j * bw, 500 - v * 430,
                            x0 + (j + 1) * bw - 3, 500], fill=colors[j])
            draw.text((x0 + j * bw, 485 - v * 430), f"{v:.2f}",
                      fill=(0, 0, 0))
        draw.text((x0, 510), k.replace("dino_gated_", "gate\n")
                  .replace("grid_object_only", "sam\n")
                  .replace("dino_baseline", "baseline"), fill=(0, 0, 0))
    chart.save(os.path.join(args.out, "sam_bev_metrics.png"))

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
