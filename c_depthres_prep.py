#!/usr/bin/env python3
"""(깊이센서) 메인 C안 깊이 해상도 검증 prep (2026-12-28, Lee 지시).

질문: 깊이센서 해상도를 960x540 -> 1920x1080으로 올리면 C안
(학습된 조건 인코더 + SDXL LoRA, 512x288 생성) 조건이 좋아지는가.

감사 메모: 메인 C안 기존 수집 깊이는 640x360(face256)이다.
960x540은 서브1 G안/서브2 F안 고해상도 조건(RGB 1920+깊이 960)이었다.
그래서 이 실험은 깊이 1920x1080(face768)으로 같은 7런을 재수집한 뒤,
960 팔은 같은 프레임의 깊이를 중심 서브샘플(factor2)로 파생한다.
궤적/RGB/GT/DINO 특징이 두 팔에서 완전히 동일하므로 해상도만 변수다.
(네이티브 960 센서 face384 렌더링과의 차이는 2차 효과로 명시한다.)

단일 변수 유지:
- RGB 어안 1280x720, GT 1280x720(후방 8m/상방 5m), Model3 에고 고정.
- DINOv2 패치 특징은 기존 c-direct-prep raw_patch_feat 재사용,
  PCA64 기저는 같은 표본/절차로 재계산해 var ratio로 검증.
- feat_mean/std(정규화)는 기존 prep 값 고정.
- 깊이에서 파생되는 것만 팔별로 재생성: 패치 중심 깊이 샘플
  (특징 BEV splat 위치), bev_extra(높이/ log거리/관측), canny
  (깊이 투영 BEV 윤곽). 시맨틱 GT 없음.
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


def height_depth_maps_torch(depths, dirs_by_cam, rig_pos):
    """c_depth_cond._height_depth_maps와 동일 규칙, torch scatter 가속."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    extent, res = 15.0, 0.25
    height = torch.full((BEV_N * BEV_N,), -float("inf"),
                        dtype=torch.float32, device=dev)
    rng_min = torch.full((BEV_N * BEV_N,), float("inf"),
                         dtype=torch.float32, device=dev)
    for name, depth in depths.items():
        dirs = dirs_by_cam[name]
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
        pts = rig_pos[name][None, None, :] + dirs * depth[..., None]
        valid &= ~((np.abs(pts[..., 0]) < 2.6)
                   & (np.abs(pts[..., 1]) < 1.2) & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + extent) / res).astype(np.int64)
        iy = ((extent - pts[..., 0]) / res).astype(np.int64)
        ok = valid & (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
        cell = torch.from_numpy((iy[ok] * BEV_N + ix[ok]).astype(np.int64)).to(dev)
        z = torch.from_numpy(pts[..., 2][ok].astype(np.float32)).to(dev)
        d = torch.from_numpy(depth[ok].astype(np.float32)).to(dev)
        height.scatter_reduce_(0, cell, z, reduce="amax", include_self=True)
        rng_min.scatter_reduce_(0, cell, d, reduce="amin", include_self=True)
    h = height.cpu().numpy().reshape(BEV_N, BEV_N)
    r = rng_min.cpu().numpy().reshape(BEV_N, BEV_N)
    seen = np.isfinite(h)
    h[~seen] = 0.0
    r[~seen] = 0.0
    return h, r, seen.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--depth-root", required=True,
                   help="깊이 1920 재수집 루트 (run/frame_XXXXXX)")
    p.add_argument("--rgb-root", required=True,
                   help="기존 RGB 수집 루트 (canny BEV 색용)")
    p.add_argument("--old-prep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--factor", type=int, required=True,
                   help="1=1920x1080, 2=960x540 파생, 3=640x360 파생")
    p.add_argument("--shared-raw", default="",
                   help="공유 DINO raw 특징 파일 (없으면 추출해 저장)")
    args = p.parse_args()
    t0 = time.time()
    from b_depth_dataset import depth_bev
    from da3_depth import CAMERAS, RIG, ground_range
    from da3_multiview import decode_carla_depth
    from dinov2_lss import fill_empty, sample_grid
    from sdxl_prep import canny_edges

    with open(os.path.join(args.dataset, "manifest.json")) as f:
        pairs = json.load(f)["pairs"]
    n = len(pairs)
    with open(os.path.join(args.old_prep, "prep_meta.json")) as f:
        old_meta = json.load(f)
    assert [q["id"] for q in old_meta["pairs"]] == [q["id"] for q in pairs]
    os.makedirs(args.out, exist_ok=True)

    if args.shared_raw and os.path.exists(args.shared_raw):
        raw = np.memmap(args.shared_raw, dtype=np.float16, mode="r",
                        shape=(n, 4, 972, 384))
    elif args.shared_raw:
        # RGB1920 -> 1280 축소 후 DINO 특징 추출 (기존 RGB 규격과 동일)
        from dinov2_lss import build_dinov2, dino_features
        import torch as _t
        _dev = "cuda" if _t.cuda.is_available() else "cpu"
        dino, info = build_dinov2(os.path.expanduser(
            "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"),
            "vits14", device=_dev)
        assert not info["missing"], info
        raw_w = np.memmap(args.shared_raw, dtype=np.float16, mode="w+",
                          shape=(n, 4, 972, 384))
        for i, q in enumerate(pairs):
            fr = "frame_%06d" % q["source_frame_index"]
            for ci, name in enumerate(CAMERAS):
                img = Image.open(os.path.join(
                    args.rgb_root, q["run"], fr, name + ".png")) \
                    .convert("RGB")
                if img.size != (1280, 720):
                    img = img.resize((1280, 720), Image.LANCZOS)
                feat = dino_features(dino, [np.asarray(img)], device=_dev)[0]
                raw_w[i, ci] = feat.reshape(-1, 384).astype(np.float16)
            if (i + 1) % 50 == 0:
                print(f"dino raw {i+1}/{n} {time.time()-t0:.0f}s",
                      flush=True)
        raw_w.flush()
        del dino, raw_w
        raw = np.memmap(args.shared_raw, dtype=np.float16, mode="r",
                        shape=(n, 4, 972, 384))
    else:
        raw = np.memmap(os.path.join(args.old_prep, "raw_patch_feat.f16"),
                        dtype=np.float16, mode="r", shape=(n, 4, 972, 384))
    # PCA64 기저 재계산 (c_direct_cond와 같은 표본/절차)
    train_idx = [i for i, q in enumerate(pairs) if q["split"] == "train"]
    samples = np.concatenate(
        [np.asarray(raw[i], dtype=np.float32).reshape(-1, 384)[::2]
         for i in train_idx], axis=0)
    mean = samples.mean(axis=0)
    cov = np.cov((samples - mean).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, comps = vals[order], vecs[:, order].T[:FEAT_DIM]
    var_ratio = float(vals[:FEAT_DIM].sum() / vals.sum())
    print(f"pca64 var ratio {var_ratio:.4f} "
          f"(old {old_meta['pca64_var_ratio']}) samples {len(samples)}",
          flush=True)
    del samples

    f = args.factor
    arm_w, arm_h = 1920 // f, 1080 // f
    dirs_by_cam, grid_dirs = {}, {}
    for name in CAMERAS:
        _t, _th, dirs_full = ground_range(name, arm_w, arm_h)
        dirs_by_cam[name] = dirs_full.astype(np.float32)
        grid_dirs[name] = sample_grid(dirs_full).reshape(-1, 3).astype(np.float32)
    rig_pos = {name: np.array(RIG[name]["pos"], dtype=np.float32)
               for name in CAMERAS}

    feats = np.memmap(os.path.join(args.out, "bev_feat.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, FEAT_DIM))
    weights = np.memmap(os.path.join(args.out, "bev_weight.f16"),
                        dtype=np.float16, mode="w+",
                        shape=(n, BEV_N, BEV_N))
    extra = np.memmap(os.path.join(args.out, "bev_extra.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, 3))
    canny = np.memmap(os.path.join(args.out, "canny.u8"),
                      dtype=np.uint8, mode="w+", shape=(n, 432, 768))
    grid_depth = np.memmap(os.path.join(args.out, "grid_depth.f16"),
                           dtype=np.float16, mode="w+",
                           shape=(n, 4, 972))
    cov_pre, cov_post, hd_cov, canny_cov, bev_cov = [], [], [], [], []
    for i, q in enumerate(pairs):
        frame = f"frame_{q['source_frame_index']:06d}"
        depths, images = {}, {}
        for name in CAMERAS:
            d = decode_carla_depth(np.asarray(Image.open(os.path.join(
                args.depth_root, q["run"], frame,
                f"{name}_depth.png")).convert("RGB")))
            assert d.shape == (1080, 1920), (q["id"], name, d.shape)
            if f > 1:
                off = f // 2
                d = d[off::f, off::f]
            assert d.shape == (arm_h, arm_w), (q["id"], name, d.shape)
            depths[name] = d
            _img = Image.open(os.path.join(
                args.rgb_root, q["run"], frame,
                f"{name}.png")).convert("RGB")
            if _img.size != (1280, 720):
                _img = _img.resize((1280, 720), Image.LANCZOS)
            images[name] = np.asarray(_img)
        # 특징 BEV splat (패치 중심 깊이)
        acc = np.zeros((BEV_N * BEV_N, FEAT_DIM), dtype=np.float32)
        cnt = np.zeros(BEV_N * BEV_N, dtype=np.float32)
        for ci, name in enumerate(CAMERAS):
            feat64 = (np.asarray(raw[i, ci], dtype=np.float32)
                      - mean) @ comps.T
            depth = sample_grid(depths[name]).ravel()
            grid_depth[i, ci] = depth.astype(np.float16)
            pts = rig_pos[name][None, :] + grid_dirs[name] * depth[:, None]
            ix = ((pts[:, 1] + 15.0) / 0.25).astype(int)
            iy = ((15.0 - pts[:, 0]) / 0.25).astype(int)
            ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N) \
                & np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
            cell = iy[ok] * BEV_N + ix[ok]
            np.add.at(acc, cell, feat64[ok])
            np.add.at(cnt, cell, 1.0)
        feat = (acc / np.maximum(cnt, 1.0)[:, None]).reshape(
            BEV_N, BEV_N, FEAT_DIM)
        weight = (cnt > 0).astype(np.float32).reshape(BEV_N, BEV_N)
        cov_pre.append(float((weight > 0.01).mean()))
        feat, weight = fill_empty(feat, weight)
        cov_post.append(float((weight > 0.01).mean()))
        feats[i] = feat.astype(np.float16)
        weights[i] = weight.astype(np.float16)
        # 높이/거리/관측 (전해상도 깊이)
        height, rng_min, seen = height_depth_maps_torch(
            depths, dirs_by_cam, rig_pos)
        extra[i, :, :, 0] = height
        extra[i, :, :, 1] = np.where(
            seen > 0, np.log(np.clip(rng_min, 0.5, 30.0)), 0.0)
        extra[i, :, :, 2] = seen
        hd_cov.append(float(seen.mean()))
        # canny (깊이 투영 BEV 윤곽, B안 조건과 동일 절차)
        bev_arr, coverage = depth_bev(images, depths)
        bev_cov.append(coverage)
        bev_img = Image.fromarray(bev_arr.astype(np.uint8)).resize(
            (768, 432), Image.LANCZOS)
        c = canny_edges(np.asarray(bev_img))
        if c.ndim == 3:
            c = c[..., 0]
        canny[i] = (c > 0).astype(np.uint8) * 255
        canny_cov.append(float((c > 0).mean()))
        if (i + 1) % 50 == 0:
            print(f"prep factor{f} {i+1}/{n} {time.time()-t0:.0f}s",
                  flush=True)
    for mm in (feats, weights, extra, canny, grid_depth):
        mm.flush()
    # raw 특징 하드링크 (완전성/대조용)
    dst = os.path.join(args.out, "raw_patch_feat.f16")
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(args.shared_raw or os.path.join(
            args.old_prep, "raw_patch_feat.f16"), dst)
    except OSError:
        shutil.copyfile(args.shared_raw or os.path.join(
            args.old_prep, "raw_patch_feat.f16"), dst)
    meta = {"pairs": old_meta["pairs"],
            "feat_mean": old_meta["feat_mean"],
            "feat_std": old_meta["feat_std"],
            "cond_channels": COND_CHANNELS,
            "method": f"depth-res arm {arm_w}x{arm_h} (factor {f} from "
                      "1920 collection), fisheye-direct exact splat, "
                      "DINO raw/PCA/normalization reused from c-direct",
            "depth_res": [arm_w, arm_h],
            "feat_coverage_pre_fill": round(float(np.mean(cov_pre)), 4),
            "feat_coverage_post_fill": round(float(np.mean(cov_post)), 4),
            "height_depth_coverage": round(float(np.mean(hd_cov)), 4),
            "bev_coverage": round(float(np.mean(bev_cov)), 4),
            "canny_coverage": round(float(np.mean(canny_cov)), 4),
            "pca64_var_ratio": round(var_ratio, 4),
            "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "prep_meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("depth_res", "feat_coverage_pre_fill",
                       "feat_coverage_post_fill", "height_depth_coverage",
                       "bev_coverage", "canny_coverage",
                       "pca64_var_ratio", "elapsed_s")}))


if __name__ == "__main__":
    main()
