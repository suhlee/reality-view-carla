#!/usr/bin/env python3
"""(깊이센서) 메인 C안 카메라 해상도 1280 vs 1920 prep (2026-12-28, Lee 지시).

같은 수집본(RGB 어안 1920x1080 + 깊이센서 1920x1080, 같은 7런 530쌍)에서
팔을 파생해 궤적/GT/장면 차이를 없앤다. 깊이는 전 팔 동일하게
1920 -> 640x360 중심 서브샘플(factor3, 기존 메인 C안 깊이 규격)로 고정.
변수: RGB 카메라 해상도와 그에 맞는 DINOv2(특징 추출 신경망) 입력 크기.
- cam1280: RGB 1920->1280 축소 후 DINO 입력 504x378 (36x27=972패치, 기존 규격)
- cam1920: RGB 1920 원본, DINO 입력 756x560 (54x40=2160패치, 1.5배 격자)
- cam1920d504: RGB 1920 원본을 DINO 입력 504x378로 바로 축소 (센서만 상향,
  특징 격자 고정; 학습 없이 대조 체크포인트 교차 평가용 진단 팔)
bev_extra(높이/log거리/관측)와 canny(윤곽)는 깊이 파생이라 전 팔 공유:
cam1280 팔에서 한 번 계산하고 나머지는 하드링크한다.
시맨틱 GT 없음. 자차 Model3, GT 뒤 8m/높이 5m는 데이터셋 쪽 고정.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

from c_cond_encoder import FEAT_DIM
from c_depth_cond import BEV_N, COND_CHANNELS

ARMS = {"dinol1920": (None, 756, 560)}  # cam1920과 동일, DINO만 ViT-L
EMBED_DIM = 1024


def dino_batch(model, imgs, w, h, device):
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    arrs = [np.asarray(Image.fromarray(im).resize((w, h), Image.BILINEAR))
            for im in imgs]
    x = torch.from_numpy(np.stack(arrs)).to(device).permute(0, 3, 1, 2)
    x = (x.float() / 255.0 - mean) / std
    with torch.no_grad():
        tok = model(x)  # (B,N,1024)
    return tok.float().cpu().numpy()


def height_depth_maps(depths, dirs_by_cam, rig_pos):
    """c_depthres_prep.height_depth_maps_torch와 동일 규칙, CPU numpy판."""
    extent, res = 15.0, 0.25
    height = np.full(BEV_N * BEV_N, -np.inf, dtype=np.float32)
    rng_min = np.full(BEV_N * BEV_N, np.inf, dtype=np.float32)
    for name, depth in depths.items():
        dirs = dirs_by_cam[name]
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
        pts = rig_pos[name][None, None, :] + dirs * depth[..., None]
        valid &= ~((np.abs(pts[..., 0]) < 2.6)
                   & (np.abs(pts[..., 1]) < 1.2) & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + extent) / res).astype(np.int64)
        iy = ((extent - pts[..., 0]) / res).astype(np.int64)
        ok = valid & (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
        cell = (iy[ok] * BEV_N + ix[ok]).ravel()
        np.maximum.at(height, cell, pts[..., 2][ok].ravel().astype(np.float32))
        np.minimum.at(rng_min, cell, depth[ok].ravel().astype(np.float32))
    h = height.reshape(BEV_N, BEV_N)
    r = rng_min.reshape(BEV_N, BEV_N)
    seen = np.isfinite(h)
    h[~seen] = 0.0
    r[~seen] = 0.0
    return h, r, seen.astype(np.float32)


def build_vitl14(weights_path, device):
    """DINOv2 ViT-L/14 (dim1024, heads16, blocks24) 최소 구현, 공식 가중치."""
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    dim, heads = EMBED_DIM, 16
    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads, self.head_dim = heads, dim // heads
            self.qkv = nn.Linear(dim, dim * 3, bias=True)
            self.proj = nn.Linear(dim, dim)
        def forward(self, x):
            b, n, c = x.shape
            qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            x = F.scaled_dot_product_attention(q, k, v)
            return self.proj(x.transpose(1, 2).reshape(b, n, c))
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = Attention()
            self.ls1 = nn.Parameter(torch.ones(dim))
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                     nn.Linear(dim * 4, dim))
            self.ls2 = nn.Parameter(torch.ones(dim))
        def forward(self, x):
            x = x + self.ls1 * self.attn(self.norm1(x))
            x = x + self.ls2 * self.mlp(self.norm2(x))
            return x
    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, dim, 14, 14)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1370, dim))
            self.blocks = nn.ModuleList([Block() for _ in range(24)])
            self.norm = nn.LayerNorm(dim)
        def forward(self, x):
            b = x.shape[0]
            x = self.patch_embed(x)
            gh, gw = x.shape[2], x.shape[3]
            x = x.flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(b, -1, -1)
            pos_cls, pos_patch = self.pos_embed[:, :1], self.pos_embed[:, 1:]
            side = int(math.sqrt(pos_patch.shape[1]))
            pos_patch = pos_patch.reshape(1, side, side, -1).permute(0, 3, 1, 2)
            pos_patch = F.interpolate(pos_patch, size=(gh, gw),
                                      mode="bicubic", align_corners=False)
            pos_patch = pos_patch.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)
            x = torch.cat([cls, x], dim=1) + torch.cat([pos_cls, pos_patch], dim=1)
            for blk in self.blocks:
                x = blk(x)
            return self.norm(x)[:, 1:]
    model = ViT()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    renamed = {}
    for k, v in state.items():
        nk = k.replace("patch_embed.proj.", "patch_embed.") \
              .replace(".ls1.gamma", ".ls1").replace(".ls2.gamma", ".ls2") \
              .replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.2.")
        renamed[nk] = v
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {"missing": list(missing), "unexpected": list(unexpected)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", required=True,
                   help="RGB1920+깊이1920 수집 루트 (run/frame_XXXXXX)")
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--out", required=True)
    p.add_argument("--shared-extra-from", default="",
                   help="bev_extra/canny 하드링크 원본 prep (없으면 직접 계산)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    t0 = time.time()
    pre_w, dino_w, dino_h = ARMS[args.arm]
    gw, gh = dino_w // 14, dino_h // 14
    n_patch = gw * gh
    from b_depth_dataset import depth_bev
    from da3_depth import CAMERAS, RIG, ground_range
    from da3_multiview import decode_carla_depth
    from dinov2_lss import fill_empty, sample_grid
    from sdxl_prep import canny_edges

    pairs = json.load(open(os.path.join(args.dataset, "manifest.json")))["pairs"]
    n = len(pairs)
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "prep_meta.json")):
        print("prep already done", args.out, flush=True)
        return

    dino, info = build_vitl14(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vitl14_pretrain.pth"),
        device=args.device)
    assert not info["missing"], info

    raw = np.memmap(os.path.join(args.out, "raw_patch_feat.f16"),
                    dtype=np.float16, mode="w+", shape=(n, 4, n_patch, EMBED_DIM))
    grid_depth = np.memmap(os.path.join(args.out, "grid_depth.f16"),
                           dtype=np.float16, mode="w+",
                           shape=(n, 4, n_patch))
    compute_extra = not args.shared_extra_from
    if compute_extra:
        extra = np.memmap(os.path.join(args.out, "bev_extra.f16"),
                          dtype=np.float16, mode="w+",
                          shape=(n, BEV_N, BEV_N, 3))
        canny = np.memmap(os.path.join(args.out, "canny.u8"),
                          dtype=np.uint8, mode="w+", shape=(n, 432, 768))
    # 깊이 640 격자 방향 (전 팔 동일 기하)
    dirs640, grid_dirs = {}, {}
    for name in CAMERAS:
        _t, _th, dirs_full = ground_range(name, 640, 360)
        dirs640[name] = dirs_full.astype(np.float32)
        grid_dirs[name] = sample_grid(dirs_full, gh, gw).reshape(-1, 3) \
            .astype(np.float32)
    rig_pos = {name: np.array(RIG[name]["pos"], dtype=np.float32)
               for name in CAMERAS}
    hd_cov, canny_cov, bev_cov = [], [], []
    for i, q in enumerate(pairs):
        frame = "frame_%06d" % q["source_frame_index"]
        imgs, depths, images1280 = [], {}, {}
        for name in CAMERAS:
            img = Image.open(os.path.join(
                args.data_root, q["run"], frame, name + ".png")).convert("RGB")
            # 누락 3프레임(sunset 283/289/295)은 기존 1280 수집으로 채워진
            # 상태라 1920으로 업스케일해 전 팔 공유한다 (학습 303장 중 3장).
            if img.size != (1920, 1080):
                img = img.resize((1920, 1080), Image.LANCZOS)
            if pre_w:
                img = img.resize((pre_w, pre_w * 9 // 16), Image.LANCZOS)
            imgs.append(np.asarray(img))
            d = decode_carla_depth(np.asarray(Image.open(os.path.join(
                args.data_root, q["run"], frame,
                name + "_depth.png")).convert("RGB")))
            assert d.shape == (1080, 1920), (q["id"], name, d.shape)
            depths[name] = d[1::3, 1::3]  # 640x360 중심 서브샘플
            assert depths[name].shape == (360, 640)
            if compute_extra:
                images1280[name] = np.asarray(
                    Image.open(os.path.join(
                        args.data_root, q["run"], frame,
                        name + ".png")).convert("RGB")
                    .resize((1280, 720), Image.LANCZOS))
        feat = dino_batch(dino, imgs, dino_w, dino_h, args.device)
        assert feat.shape == (4, n_patch, EMBED_DIM), feat.shape
        raw[i] = feat.astype(np.float16)
        for ci, name in enumerate(CAMERAS):
            grid_depth[i, ci] = sample_grid(depths[name], gh, gw) \
                .ravel().astype(np.float16)
        if compute_extra:
            height, rng_min, seen = height_depth_maps(
                depths, dirs640, rig_pos)
            extra[i, :, :, 0] = height
            extra[i, :, :, 1] = np.where(
                seen > 0, np.log(np.clip(rng_min, 0.5, 30.0)), 0.0)
            extra[i, :, :, 2] = seen
            hd_cov.append(float(seen.mean()))
            bev_arr, coverage = depth_bev(images1280, depths)
            bev_cov.append(coverage)
            bev_img = Image.fromarray(bev_arr.astype(np.uint8)).resize(
                (768, 432), Image.LANCZOS)
            c = canny_edges(np.asarray(bev_img))
            canny[i] = (c[..., 0] > 0).astype(np.uint8) * 255
            canny_cov.append(float((c > 0).mean()))
        if (i + 1) % 50 == 0:
            print(f"prep {args.arm} pass1 {i+1}/{n} "
                  f"{time.time()-t0:.0f}s", flush=True)
    raw.flush(); grid_depth.flush()
    del dino
    if compute_extra:
        extra.flush(); canny.flush()
    else:
        for fn in ("bev_extra.f16", "canny.u8"):
            dst = os.path.join(args.out, fn)
            if os.path.exists(dst):
                os.remove(dst)
            try:
                os.link(os.path.join(args.shared_extra_from, fn), dst)
            except OSError:
                shutil.copyfile(os.path.join(args.shared_extra_from, fn), dst)

    # PCA64 (기존 절차: train 표본, 패치 수 비례 stride로 표본 규모 맞춤)
    train_idx = [i for i, q in enumerate(pairs) if q["split"] == "train"]
    stride = max(1, round(n_patch / 972 * 2))
    samples = np.concatenate(
        [np.asarray(raw[i], dtype=np.float32).reshape(-1, EMBED_DIM)[::stride]
         for i in train_idx], axis=0)
    mean = samples.mean(axis=0)
    cov = np.cov((samples - mean).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, comps = vals[order], vecs[:, order].T[:FEAT_DIM]
    var_ratio = float(vals[:FEAT_DIM].sum() / vals.sum())
    print(f"pca64 var ratio {var_ratio:.4f} samples {len(samples)} "
          f"stride {stride}", flush=True)
    del samples

    feats = np.memmap(os.path.join(args.out, "bev_feat.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, FEAT_DIM))
    weights = np.memmap(os.path.join(args.out, "bev_weight.f16"),
                        dtype=np.float16, mode="w+",
                        shape=(n, BEV_N, BEV_N))
    cov_pre, cov_post, patches_in = [], [], []
    for i, q in enumerate(pairs):
        acc = np.zeros((BEV_N * BEV_N, FEAT_DIM), dtype=np.float32)
        cnt = np.zeros(BEV_N * BEV_N, dtype=np.float32)
        for ci, name in enumerate(CAMERAS):
            feat64 = (np.asarray(raw[i, ci], dtype=np.float32)
                      - mean) @ comps.T
            depth = np.asarray(grid_depth[i, ci], dtype=np.float32)
            pts = rig_pos[name][None, :] + grid_dirs[name] * depth[:, None]
            ix = ((pts[:, 1] + 15.0) / 0.25).astype(int)
            iy = ((15.0 - pts[:, 0]) / 0.25).astype(int)
            ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N) \
                & np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
            cell = iy[ok] * BEV_N + ix[ok]
            np.add.at(acc, cell, feat64[ok])
            np.add.at(cnt, cell, 1.0)
            patches_in.append(float(ok.mean()))
        feat = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
            BEV_N, BEV_N, FEAT_DIM)
        weight = (cnt > 0).astype(np.float32).reshape(BEV_N, BEV_N)
        cov_pre.append(float((weight > 0.01).mean()))
        feat, weight = fill_empty(feat, weight)
        cov_post.append(float((weight > 0.01).mean()))
        feats[i] = feat.astype(np.float16)
        weights[i] = weight.astype(np.float16)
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
    meta = {
        "pairs": [{"id": q["id"], "split": q["split"],
                   "prompt": q["prompt"]} for q in pairs],
        "feat_mean": cells_all.mean(axis=0).tolist(),
        "feat_std": cells_all.std(axis=0).tolist(),
        "cond_channels": COND_CHANNELS,
        "method": f"DINO ViT-L arm {args.arm}: RGB1920 source, DINOv2 vitl14 dim1024 (baseline cam1920 vits14 dim384), "
                  f"pre_downscale={pre_w}, DINO input {dino_w}x{dino_h} "
                  f"({gw}x{gh}={n_patch} patches/cam), depth fixed "
                  "640x360 (factor3 from 1920), fisheye-direct exact "
                  "splat, bev_extra/canny shared across arms",
        "camera_res": [pre_w or 1920, (pre_w or 1920) * 9 // 16],
        "dino_input": [dino_w, dino_h],
        "patches_per_cam": n_patch,
        "depth_res": [640, 360],
        "feat_coverage_pre_fill": round(float(np.mean(cov_pre)), 4),
        "feat_coverage_post_fill": round(float(np.mean(cov_post)), 4),
        "patch_in_bev_ratio": round(float(np.mean(patches_in)), 4),
        "pca64_var_ratio": round(var_ratio, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if compute_extra:
        meta["height_depth_coverage"] = round(float(np.mean(hd_cov)), 4)
        meta["bev_coverage"] = round(float(np.mean(bev_cov)), 4)
        meta["canny_coverage"] = round(float(np.mean(canny_cov)), 4)
    with open(os.path.join(args.out, "prep_meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in meta
                      if k not in ("pairs", "feat_mean", "feat_std")}),
          flush=True)


if __name__ == "__main__":
    main()
