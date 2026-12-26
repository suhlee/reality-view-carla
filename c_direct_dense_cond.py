#!/usr/bin/env python3
"""(깊이센서) C안 A 없이 조밀 격자: 어안 원본에서 특징 직접 추출 72x54 (2026-12-26, 메인).

기존 C안(c_depth_cond.py)은 A안 방식(카메라당 가상 핀홀 3뷰 전개
-> 12뷰 특징을 센서 깊이로 BEV 셀에 가중평균+채움)으로 만든
특징 BEV를 조건 인코더에 넣었다(대표15 SSIM 0.400, cond0 0.402,
B안 0.428). 이번 팔은 A안 경유를 제거한다:

- 전개 없음: 어안 원본 1280x720 그대로 DINOv2 ViT-S 특징 추출
  (1008x756 리사이즈, 72x54 패치 격자, 카메라당 3888패치, 총 4대; 기존 504x378/36x27 대비 입력 각 변 2배·패치 4배).
- 깊이 bin/뷰 가중 없음: 패치 중심 광선 방향 x 센서 깊이의
  정확한 3D 위치를 BEV 셀에 직접 찍는다(exact splat). 같은 셀에
  여러 패치가 떨어지면 단순 평균(인코더 입력 격자가 BEV라 불가피한
  최소 집계이며, A안의 12뷰 가중 풀링과는 다르다).
- 빈 셀 1칸 채움, PCA64, 68채널 구성(특징64+높이+log깊이+
  커버리지+canny), 높이/깊이/커버리지/canny 채널은 기존 C안 prep과
  동일 파일 재사용(단일 변수: 특징 추출 경로만 교체).
- 데이터/학습/평가 동일: train 303쌍, 2,424스텝, LoRA r16 lr2e-4,
  인코더 lr5e-4, 대표15쌍, cond-scale 0/0.3/0.6/1.0, 표시 50.
  train/eval은 c_depth_cond.cmd_train/cmd_eval 재사용(조건 텐서
  형식이 같음). 시맨틱 GT 입력 없음.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

from c_cond_encoder import FEAT_DIM
from c_depth_cond import BEV_N, COND_CHANNELS, cmd_eval, cmd_train

OLD_PREP = "/mnt/data/c-depth-prep"
GRID_W, GRID_H = 72, 54
N_PATCH = GRID_W * GRID_H

def dino_features_dense(model, img, device="cuda"):
    """어안 원본 -> 1008x756 -> DINOv2 패치 특징 (54,72,384)."""
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
    resized = np.asarray(Image.fromarray(img).resize((1008, 756), Image.BILINEAR))
    x = torch.from_numpy(resized).to(device).permute(2,0,1)[None]
    x = (x.float()/255.0 - mean)/std
    with torch.no_grad():
        tok = model(x)[0]
    return tok.reshape(GRID_H, GRID_W, tok.shape[1]).float().cpu().numpy()


def cmd_prep(args):
    from da3_depth import CAMERAS, RIG, ground_range
    from da3_multiview import decode_carla_depth
    from dinov2_lss import build_dinov2, fill_empty, sample_grid
    t0 = time.time()
    with open(os.path.join(args.dataset, "manifest.json")) as f:
        pairs = json.load(f)["pairs"]
    n = len(pairs)
    os.makedirs(args.out, exist_ok=True)
    # 높이/깊이/커버리지/canny는 기존 C안과 동일 파일(하드링크)
    with open(os.path.join(OLD_PREP, "prep_meta.json")) as f:
        old_meta = json.load(f)
    assert [p["id"] for p in old_meta["pairs"]] == [p["id"] for p in pairs]
    for fn in ("bev_extra.f16", "canny.u8"):
        dst = os.path.join(args.out, fn)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(os.path.join(OLD_PREP, fn), dst)
        except OSError:
            shutil.copyfile(os.path.join(OLD_PREP, fn), dst)
    dino, info = build_dinov2(os.path.expanduser(args.dino_weights),
                              "vits14")
    assert not info["missing"], info
    raw = np.memmap(os.path.join(args.out, "raw_patch_feat.f16"),
                    dtype=np.float16, mode="w+", shape=(n, 4, N_PATCH, 384))
    grid_depth = np.memmap(os.path.join(args.out, "grid_depth.f16"),
                           dtype=np.float16, mode="w+", shape=(n, 4, N_PATCH))
    dirs_by_cam = {}
    for i, p in enumerate(pairs):
        frame_dir = os.path.join(args.data_root, p["run"],
                                 f"frame_{p['source_frame_index']:06d}")
        for ci, name in enumerate(CAMERAS):
            img = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
            depth = decode_carla_depth(np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}_depth.png"))
                .convert("RGB")))
            feat = dino_features_dense(dino, img)          # 54x72x384
            raw[i, ci] = feat.reshape(-1, 384).astype(np.float16)
            grid_depth[i, ci] = sample_grid(depth, GRID_H, GRID_W).ravel() \
                .astype(np.float16)
            if name not in dirs_by_cam:
                _t, _th, dirs_full = ground_range(
                    name, img.shape[1], img.shape[0])
                dirs_by_cam[name] = sample_grid(dirs_full, GRID_H, GRID_W) \
                    .reshape(-1, 3).astype(np.float32)
        if (i + 1) % 50 == 0:
            print(f"prep pass1 {i+1}/{n} {time.time()-t0:.0f}s",
                  flush=True)
    raw.flush(); grid_depth.flush()
    del dino
    import torch
    torch.cuda.empty_cache()

    train_idx = [i for i, p in enumerate(pairs) if p["split"] == "train"]
    samples = np.concatenate(
        [np.asarray(raw[i], dtype=np.float32).reshape(-1, 384)[::8]
         for i in train_idx], axis=0)
    mean = samples.mean(axis=0)
    cov = np.cov((samples - mean).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, comps = vals[order], vecs[:, order].T[:FEAT_DIM]
    print(f"pca64 var ratio {vals[:FEAT_DIM].sum()/vals.sum():.4f} "
          f"samples {len(samples)}", flush=True)
    del samples

    feats = np.memmap(os.path.join(args.out, "bev_feat.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, FEAT_DIM))
    weights = np.memmap(os.path.join(args.out, "bev_weight.f16"),
                        dtype=np.float16, mode="w+",
                        shape=(n, BEV_N, BEV_N))
    cov_pre, cov_post, patches_in = [], [], []
    for i, p in enumerate(pairs):
        acc = np.zeros((BEV_N * BEV_N, FEAT_DIM), dtype=np.float32)
        cnt = np.zeros(BEV_N * BEV_N, dtype=np.float32)
        for ci, name in enumerate(CAMERAS):
            feat64 = (np.asarray(raw[i, ci], dtype=np.float32)
                      - mean) @ comps.T
            depth = np.asarray(grid_depth[i, ci], dtype=np.float32)
            pts = np.array(RIG[name]["pos"], dtype=np.float32)[None, :] \
                + dirs_by_cam[name] * depth[:, None]
            ix = ((pts[:, 1] + 15.0) / 0.25).astype(int)
            iy = ((15.0 - pts[:, 0]) / 0.25).astype(int)
            ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N) \
                & np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
            cell = iy[ok] * BEV_N + ix[ok]
            np.add.at(acc, cell, feat64[ok])
            np.add.at(cnt, cell, 1.0)
            patches_in.append(float(ok.mean()))
        feat = acc / np.maximum(cnt, 1.0)[:, None]
        feat = feat.reshape(BEV_N, BEV_N, FEAT_DIM)
        weight = (cnt > 0).astype(np.float32).reshape(BEV_N, BEV_N)
        cov_pre.append(float((weight > 0.01).mean()))
        feat, weight = fill_empty(feat, weight)
        cov_post.append(float((weight > 0.01).mean()))
        feats[i] = feat.astype(np.float16)
        weights[i] = weight.astype(np.float16)
        if (i + 1) % 100 == 0:
            print(f"prep pass2 {i+1}/{n} {time.time()-t0:.0f}s",
                  flush=True)
    feats.flush(); weights.flush()
    rng = np.random.default_rng(0)
    cells_all = []
    for i in train_idx:
        w = np.asarray(weights[i], dtype=np.float32)
        cells = np.asarray(feats[i], dtype=np.float32)[w > 0.01]
        idx = rng.choice(len(cells), size=min(2000, len(cells)),
                         replace=False)
        cells_all.append(cells[idx])
    cells_all = np.concatenate(cells_all, axis=0)
    meta = {"pairs": [{"id": p["id"], "split": p["split"],
                       "prompt": p["prompt"]} for p in pairs],
            "feat_mean": cells_all.mean(axis=0).tolist(),
            "feat_std": cells_all.std(axis=0).tolist(),
            "cond_channels": COND_CHANNELS,
            "method": "fisheye-direct dense 72x54 exact splat, no unfold, no A pooling",
            "grid": [GRID_W, GRID_H], "input_resize": [1008, 756],
            "feat_coverage_pre_fill": round(float(np.mean(cov_pre)), 4),
            "feat_coverage_post_fill": round(float(np.mean(cov_post)), 4),
            "height_depth_coverage":
                old_meta["height_depth_coverage"],
            "pca64_var_ratio": round(
                float(vals[:FEAT_DIM].sum() / vals.sum()), 4),
            "patch_in_bev_ratio": round(float(np.mean(patches_in)), 4),
            "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "prep_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("feat_coverage_pre_fill",
                       "feat_coverage_post_fill", "pca64_var_ratio",
                       "patch_in_bev_ratio", "elapsed_s")}))
    return meta


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prep")
    pr.add_argument("--dataset", required=True)
    pr.add_argument("--data-root", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--dino-weights",
                    default="~/carla-work/dinov2-weights/"
                            "dinov2_vits14_pretrain.pth")
    pr.set_defaults(fn=cmd_prep)
    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cache", required=True)
    tr.add_argument("--model", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--prep", required=True)
    ev.add_argument("--cache", required=True)
    ev.add_argument("--model", required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", default="")
    ev.add_argument("--n-town15", type=int, default=6)
    ev.add_argument("--n-rain", type=int, default=6)
    ev.add_argument("--n-train", type=int, default=3)
    ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--cond-scale", type=float, default=0.6)
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
