#!/usr/bin/env python3
"""D안: 시맨틱 정답 의미 지도 조건 상한 확인 (2026-12-18, Lee 결정).

기존 615쌍(lora-dataset)에는 시맨틱/깊이 센서가 없어 같은 맵·날씨·
spawn·교통 seed 구성으로 시맨틱+깊이 어안을 붙여 재수집한다.
정답 의미 지도 = 시맨틱 어안 4대 + 깊이 GT 점구름 투표로 만든
BEV 라벨 지도(±15m, 0.25m, 120x120). 실차에서는 얻을 수 없는
조건이라 진단용이다: 천장이 낮으면 병목은 생성 모델/데이터/학습
규모, 높으면 조건 전달(C/E안 계열) 투자가 정당화된다.

공정 비교를 위해 C안과 동일하게 맞춘다:
- 조건 인코더/LoRA/학습 레시피 동일(c_cond_encoder.py 재사용).
  의미 지도는 클래스별 고정 코드 벡터(64차원)로 인코딩해 C안
  특징 BEV와 같은 66채널(코드64+유효 가중치+canny) 입력으로 넣는다.
- train 쌍 수/스텝 동일 목표(451쌍, 3,608스텝). 재수집이라 쌍이
  완전히 같지는 않으므로, 옛 canny LoRA도 새 쌍에서 평가해 같은
  쌍 기준 비교를 함께 낸다.

단계:
1. collect (collect.py --semantic --depth, run별) 후 build-run으로
   쌍 이미지(bev/canny/gt)+라벨 지도를 뽑고 원본 run은 삭제해
   디스크(여유 22G)를 지킨다.
2. finalize: manifest + C안 prep 형식(bev_feat.f16 등) 생성.
3. cache/train/eval은 c_cond_encoder.py 그대로 사용.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

# 세분 클래스 (CARLA 1.0 태그, temporal.py 실측 표)
D_CLASS_TAGS = {
    "road": (1,),
    "roadline": (24,),
    "sidewalk_ground": (2, 10, 25),
    "building_wall_fence": (3, 4, 5),
    "vegetation": (9,),
    "vehicle": (14, 15, 16, 18, 19),
    "pole_sign_light": (6, 7, 8, 28),
    "pedestrian_dynamic": (12, 13, 17, 21),
    "other_static": (20, 22, 23, 26, 27, 29),
}
D_CLASS_NAMES = list(D_CLASS_TAGS)
TAG_TO_DCLASS = {t: i for i, tags in enumerate(D_CLASS_TAGS.values())
                 for t in tags}
CODE_DIM = 64


def class_codebook(seed=0, dim=CODE_DIM, scale=1.0):
    """클래스별 고정 코드 벡터 (결정적). 미지 셀은 0 벡터."""
    rng = np.random.default_rng(seed)
    codes = rng.standard_normal((len(D_CLASS_NAMES), dim))
    codes /= np.linalg.norm(codes, axis=1, keepdims=True)
    return (codes * scale).astype(np.float32)


def encode_label(label, codes=None):
    """라벨 지도 (H,W) int(-1 미지) -> (H,W,64) float32 + 유효 마스크."""
    if codes is None:
        codes = class_codebook()
    valid = label >= 0
    feat = np.zeros(label.shape + (codes.shape[1],), dtype=np.float32)
    feat[valid] = codes[label[valid]]
    return feat, valid.astype(np.float32)


def semantic_bev_label(sems, gt_depths):
    """시맨틱+깊이 GT 점구름 투표 BEV 라벨 (dinov2_lss 방식, 세분 클래스).

    반환: label (120,120) int(-1 미지), purity, votes.
    """
    from dinov2_lss import (BEV_EXTENT, BEV_N, BEV_RES, CAMERAS, RIG,
                            ground_range)
    votes = np.zeros((BEV_N, BEV_N, len(D_CLASS_NAMES)), dtype=np.int32)
    for name in CAMERAS:
        sem, gt = sems[name], gt_depths[name]
        _t, _theta, dirs = ground_range(name, gt.shape[1], gt.shape[0])
        valid = np.isfinite(gt) & (gt > 0.5) & (gt < 30)
        cls = np.full(sem.shape, -1)
        for tag, ci in TAG_TO_DCLASS.items():
            cls[sem == tag] = ci
        valid &= cls >= 0
        pts = np.array(RIG[name]["pos"])[None, None, :] \
            + dirs * gt[..., None]
        valid &= ~((np.abs(pts[..., 0]) < 2.6)
                   & (np.abs(pts[..., 1]) < 1.2) & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + BEV_EXTENT) / BEV_RES).astype(int)
        iy = ((BEV_EXTENT - pts[..., 0]) / BEV_RES).astype(int)
        ok = valid & (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
        np.add.at(votes, (iy[ok], ix[ok], cls[ok]), 1)
    total = votes.sum(axis=2)
    label = np.argmax(votes, axis=2)
    purity = np.where(total > 0,
                      votes.max(axis=2) / np.maximum(total, 1), 0.0)
    cols = (np.arange(BEV_N) + 0.5) * BEV_RES - BEV_EXTENT
    rows = BEV_EXTENT - (np.arange(BEV_N) + 0.5) * BEV_RES
    yy, xx = np.meshgrid(cols, rows)
    ok = (total >= 5) & (purity >= 0.5) \
        & (np.hypot(xx, yy) <= BEV_EXTENT) \
        & ~((np.abs(xx) < 2.347) & (np.abs(yy) < 0.925))
    return np.where(ok, label, -1), purity, total


def fill_label_nearest(label, max_dist_cells=40):
    """미지 셀을 가장 가까운 라벨로 채운다 (완벽한 의미 지도 근사).

    점구름 투표 지도는 가림/원거리 때문에 성기다(커버리지 약 35%).
    D안 천장 측정에서는 지도 자체가 완전하다고 보고 최근접 채움을
    적용한다. ego footprint는 미지로 남긴다.
    반환: 채운 label, 가중치(거리 감쇠, 원본 1.0).
    """
    from collections import deque
    h, w = label.shape
    filled = label.copy()
    dist = np.full((h, w), -1, dtype=np.int32)
    q = deque()
    ys, xs = np.where(label >= 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        dist[y, x] = 0
        q.append((y, x))
    while q:
        y, x = q.popleft()
        if dist[y, x] >= max_dist_cells:
            continue
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] < 0:
                dist[ny, nx] = dist[y, x] + 1
                filled[ny, nx] = filled[y, x]
                q.append((ny, nx))
    # ego footprint 미지 유지 (셀 0.25m, 중심 기준)
    cols = (np.arange(w) + 0.5) * 0.25 - 15.0
    rows = 15.0 - (np.arange(h) + 0.5) * 0.25
    yy, xx = np.meshgrid(cols, rows)
    footprint = (np.abs(xx) < 2.347) & (np.abs(yy) < 0.925)
    outside = np.hypot(xx, yy) > 15.0
    filled[footprint | outside] = -1
    weight = np.where(dist >= 0, 0.7 + 0.3 * np.exp(-np.maximum(dist, 0) / 8.0), 0.0)
    weight[footprint | outside] = 0.0
    return filled, weight.astype(np.float32)


def cmd_build_run(args):
    """수집 run 하나 -> 쌍 이미지 + 라벨 지도 + manifest 조각."""
    from bev import CAMERA_NAMES, load_rig
    from dinov2_lss import decode_carla_depth
    from lora_dataset import (BevSampler, prompt_for_weather,
                              run_stats, select_frames)
    from sdxl_prep import INFER_RES, NEGATIVE, canny_edges
    t_start = time.time()
    frame_dirs = sorted(d for d in os.listdir(args.data_dir)
                        if d.startswith("frame_"))
    metas = []
    for d in frame_dirs:
        with open(os.path.join(args.data_dir, d, "meta.json")) as f:
            metas.append(json.load(f))
    selected = select_frames(metas, args.stride, 1.0, 10.0, 10)
    sampler = BevSampler(load_rig(args.rig))
    for kind in ("bev", "canny", "gt"):
        os.makedirs(os.path.join(args.dataset, args.split, kind),
                    exist_ok=True)
    os.makedirs(os.path.join(args.dataset, "labels"), exist_ok=True)
    pairs, coverages = [], []
    for i in selected:
        frame_dir = os.path.join(args.data_dir, frame_dirs[i])
        tag = f"{args.name}_frame_{i:06d}"
        images, sems, depths = {}, {}, {}
        for name in CAMERA_NAMES:
            images[name] = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
            sem = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}_semantic.png")))
            sems[name] = sem[:, :, 0] if sem.ndim == 3 else sem
            depths[name] = decode_carla_depth(np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}_depth.png"))
                .convert("RGB")))
        bev = sampler.make_bev(images)
        bev_img = Image.fromarray(bev.astype(np.uint8)).resize(
            INFER_RES, Image.LANCZOS)
        canny_img = Image.fromarray(canny_edges(np.asarray(bev_img)))
        gt_img = Image.open(os.path.join(frame_dir, "gt.png")) \
            .convert("RGB").resize(INFER_RES, Image.LANCZOS)
        bev_img.save(os.path.join(args.dataset, args.split, "bev",
                                  f"{tag}.png"))
        canny_img.save(os.path.join(args.dataset, args.split, "canny",
                                    f"{tag}.png"))
        gt_img.save(os.path.join(args.dataset, args.split, "gt",
                                 f"{tag}.png"))
        label, _purity, _votes = semantic_bev_label(sems, depths)
        np.save(os.path.join(args.dataset, "labels", f"{tag}.npy"),
                label.astype(np.int8))
        coverages.append(float((label >= 0).mean()))
        meta = metas[i]
        pairs.append({
            "id": tag, "split": args.split, "run": args.name,
            "map": args.map, "weather": args.weather,
            "spawn_index": args.spawn_index, "traffic": args.traffic,
            "source_frame_index": i,
            "ego_location": meta["ego_location"],
            "ego_yaw": meta["ego_rotation"]["yaw"],
            "prompt": prompt_for_weather(args.weather),
            "negative_prompt": NEGATIVE,
            "bev": f"{args.split}/bev/{tag}.png",
            "canny": f"{args.split}/canny/{tag}.png",
            "gt": f"{args.split}/gt/{tag}.png",
            "label": f"labels/{tag}.npy",
            "label_coverage": round(coverages[-1], 4)})
    frag = {"run": args.name, "split": args.split, "map": args.map,
            "weather": args.weather, "frames": len(metas),
            "selected_pairs": len(selected),
            "label_coverage_mean": round(float(np.mean(coverages)), 4)
            if coverages else None,
            "stats": run_stats(metas), "pairs": pairs,
            "elapsed_s": round(time.time() - t_start, 1)}
    os.makedirs(os.path.join(args.dataset, "fragments"), exist_ok=True)
    with open(os.path.join(args.dataset, "fragments",
                           f"{args.name}.json"), "w") as f:
        json.dump(frag, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: frag[k] for k in
                      ("run", "frames", "selected_pairs",
                       "label_coverage_mean", "elapsed_s")}))
    return frag


def cmd_finalize(args):
    """manifest 조각 합치기 + C안 prep 형식 생성."""
    frag_dir = os.path.join(args.dataset, "fragments")
    pairs, runs = [], {}
    for fn in sorted(os.listdir(frag_dir)):
        with open(os.path.join(frag_dir, fn)) as f:
            frag = json.load(f)
        pairs += frag.pop("pairs")
        runs[frag["run"]] = frag
    pairs.sort(key=lambda p: p["id"])
    with open(os.path.join(args.dataset, "manifest.json"), "w") as f:
        json.dump({"pairs": pairs}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.dataset, "summary.json"), "w") as f:
        json.dump({"runs": runs, "total_pairs": len(pairs),
                   "train_pairs": sum(p["split"] == "train"
                                      for p in pairs),
                   "eval_pairs": sum(p["split"] == "eval"
                                     for p in pairs)},
                  f, ensure_ascii=False, indent=2)
    os.makedirs(args.prep, exist_ok=True)
    n = len(pairs)
    feats = np.memmap(os.path.join(args.prep, "bev_feat.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, 120, 120, CODE_DIM))
    weights = np.memmap(os.path.join(args.prep, "bev_weight.f16"),
                        dtype=np.float16, mode="w+", shape=(n, 120, 120))
    canny = np.memmap(os.path.join(args.prep, "canny.u8"),
                      dtype=np.uint8, mode="w+", shape=(n, 432, 768))
    codes = class_codebook()
    class_counts = np.zeros(len(D_CLASS_NAMES), dtype=np.int64)
    coverages = []
    for i, p in enumerate(pairs):
        label = np.load(os.path.join(args.dataset, p["label"]))
        filled, weight = fill_label_nearest(label)
        feat, valid = encode_label(filled, codes)
        feats[i] = feat.astype(np.float16)
        weights[i] = weight.astype(np.float16)
        coverages.append(float(valid.mean()))
        for ci in range(len(D_CLASS_NAMES)):
            class_counts[ci] += int((label == ci).sum())
        c = np.asarray(Image.open(os.path.join(
            args.dataset, p["canny"])).convert("L"))
        canny[i] = (c > 0).astype(np.uint8) * 255
    feats.flush(); weights.flush(); canny.flush()
    meta = {"pairs": [{"id": p["id"], "split": p["split"],
                       "prompt": p["prompt"]} for p in pairs],
            "feat_mean": [0.0] * CODE_DIM,
            "feat_std": [1.0] * CODE_DIM,
            "coverage_mean": round(float(np.mean(coverages)), 4),
            "class_names": D_CLASS_NAMES,
            "class_cell_counts": class_counts.tolist(),
            "codebook_seed": 0}
    with open(os.path.join(args.prep, "prep_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({"pairs": n, "train": sum(
        p["split"] == "train" for p in pairs),
        "coverage_mean": meta["coverage_mean"],
        "class_cell_counts": dict(zip(D_CLASS_NAMES,
                                      class_counts.tolist()))}))
    return meta


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-run")
    b.add_argument("--data-dir", required=True)
    b.add_argument("--dataset", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--split", required=True)
    b.add_argument("--map", required=True)
    b.add_argument("--weather", required=True)
    b.add_argument("--spawn-index", type=int, default=0)
    b.add_argument("--traffic", type=int, default=0)
    b.add_argument("--rig", default="rig.yaml")
    b.add_argument("--stride", type=int, default=5)
    b.set_defaults(fn=cmd_build_run)
    f = sub.add_parser("finalize")
    f.add_argument("--dataset", required=True)
    f.add_argument("--prep", required=True)
    f.set_defaults(fn=cmd_finalize)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
