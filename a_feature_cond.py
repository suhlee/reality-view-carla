#!/usr/bin/env python3
"""A안 특징 지도를 B안 조건으로 넣는 조합 실험 (2026-12-18, Lee 선택).

설계: A 파이프라인(DINOv2 ViT-S/14 동결 특징 + DA3-BASE 깊이 분포
LSS splat, A_PATH_DEFAULTS: 어안4x가상핀홀3뷰, sigma_log=0.10,
빈 셀 1칸 채움)으로 기존 LoRA 쌍(train451/eval164)의 특징 BEV
(±15m, 0.25m, PCA64)를 만들고, 이를 RGB 조건 이미지로 렌더링해
기존 B안(SDXL+동결 canny ControlNet+LoRA) 조건 자리에 넣는다.

조건 렌더링:
- 특징 BEV를 pooled PCA 3채널로 투영해 고정 정규화(2/98 백분위)로
  RGB화한다. PCA 기저·정규화는 전 쌍 공통이라 색 의미가 프레임 간
  일관된다 (프레임별 PCA는 성분 순서/부호가 달라 금지).
- 관측 없는 셀(weight<=0.01)은 검정, ego 차체는 BEV 조건과 같은
  draw_ego_body로 그린다.
- 기존 canny 엣지를 흰색으로 오버레이한다 (색 조건 실험과 같은
  방식 — 윤곽 가이드를 유지하면서 의미 색을 얹는 비교).
- 120x120 정사각 -> 768x432 리사이즈로 기존 bev/canny와 같은
  좌표 변환을 탄다.

기존 쌍 원본(lora-data)은 rgb+GT만 있고 시맨틱/깊이 센서가 없다.
그래서 DA3 깊이 정렬 마스크는 GT 시맨틱 대신 기하 마스크
(지면 광선 거리 2-25m) + 강건 트림(align_depth_z 내부 median/
잔차 트림)을 쓴다. 실차에서 쓸 수 있는 방식이라는 장점이 있지만,
A안 기본값 검증(시맨틱 마스크)보다 정렬 품질이 낮을 수 있다.
SAM 게이팅은 조건 생성에 쓰지 않는다 (특징 지도 자체가 조건).

두 단계:
1. extract: 쌍마다 뷰 기록(특징 fp16/방향/DA3 정렬 깊이)을 캐시하고
   pooled PCA64 공분산을 누적한다.
2. render: PCA64 투영 -> splat -> 빈 셀 채움 -> PCA3 렌더 ->
   조건 데이터셋(manifest의 canny 경로를 condfeat로 교체,
   bev/gt는 symlink) 생성.

CARLA와 동시 실행 금지 (순차 실행 원칙). 서버 venv-da3 사용.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from da3_depth import CAMERAS, RIG
from da3_multiview import VIEWS, align_depth_z, unfold_view
from dinov2_lss import (A_PATH_DEFAULTS, BEV_EXTENT, BEV_N, BEV_RES,
                        DEFAULT_ENCODER, LSS_VIEWS, PCA_DIM,
                        build_dinov2, build_bev_modes, dino_features,
                        sample_grid)

COND_RES = (768, 432)     # 기존 bev/canny와 동일
WEIGHT_THRESH = 0.01


# ---------- 순수 함수 (단위 테스트 대상) ----------

def pca_basis_from_cov(cov, mean, dim):
    """공분산 행렬 -> (mean, comps (dim,C), eigvals 내림차순).

    부호 규약: 각 성분에서 절댓값 최대 원소가 양수가 되게 뒤집어
    실행 간 재현성을 보장한다.
    """
    cov = np.asarray(cov, dtype=np.float64)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    comps = vecs[:, :dim].T.copy()
    for i in range(dim):
        j = int(np.argmax(np.abs(comps[i])))
        if comps[i, j] < 0:
            comps[i] = -comps[i]
    return np.asarray(mean, dtype=np.float64), comps, vals


def render_feature_condition(feat_bev, weight, mean3, comps3, lo, hi,
                             canny_rgb=None):
    """특징 BEV (N,N,C) -> 조건 RGB (768x432 uint8).

    PCA3 투영을 고정 lo/hi로 정규화하고, 미관측 셀은 검정,
    ego 차체를 그린 뒤 canny 흰색 오버레이를 얹는다.
    """
    n = feat_bev.shape[0]
    proj = (feat_bev.reshape(-1, feat_bev.shape[2]).astype(np.float64)
            - mean3) @ comps3.T
    rgb = np.clip((proj - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    img = (rgb.reshape(n, n, 3) * 255).astype(np.uint8)
    img[weight <= WEIGHT_THRESH] = 0
    from bev import draw_ego_body
    # draw_ego_body는 고해상도 BEV 전제라 4배 업스케일 후 그린다
    img = np.asarray(Image.fromarray(img).resize(
        (n * 4, n * 4), Image.NEAREST))
    img = draw_ego_body(img, extent=BEV_EXTENT, res=BEV_RES / 4)
    img = np.array(Image.fromarray(img).resize(COND_RES, Image.BILINEAR))
    if canny_rgb is not None:
        if canny_rgb.shape != img.shape:
            raise ValueError("canny shape mismatch")
        img[np.any(canny_rgb > 0, axis=-1)] = 255
    return img


def geometry_align_mask(ground_t, lo=2.0, hi=25.0):
    """시맨틱 없는 DA3 정렬 마스크: 지면 광선 거리 범위만.

    비지면 픽셀(차량/건물)은 align_depth_z의 강건 트림이 걸러낸다.
    """
    return np.isfinite(ground_t) & (ground_t > lo) & (ground_t < hi)


# ---------- extract ----------

def extract_pair(frame_dir, dino, da3, device="cuda"):
    """한 프레임 -> 뷰 기록 목록 (feat/dirs/da3_depth/cos_axis/cam)."""
    import torch
    images = {name: np.asarray(Image.open(
        os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        for name in CAMERAS}
    records = []
    for name in CAMERAS:
        dummy_sem = np.zeros(images[name].shape[:2], dtype=np.uint8)
        for view_name in LSS_VIEWS:
            yaw, pitch = VIEWS[view_name]
            view = unfold_view(images[name], dummy_sem, name, yaw, pitch)
            feat = dino_features(dino, [view["image"]], device)[0]
            import tempfile
            fd, path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            Image.fromarray(view["image"]).save(path)
            with torch.no_grad():
                pred = da3.inference([path])
            os.unlink(path)
            d = np.asarray(pred.depth[0], dtype=np.float32)
            if d.shape != view["image"].shape[:2]:
                d = np.asarray(Image.fromarray(d).resize(
                    (view["image"].shape[1], view["image"].shape[0]),
                    Image.BILINEAR))
            mask = geometry_align_mask(view["ground_t"])
            _m, aligned = align_depth_z(
                d, np.cos(view["axis_angle"]), view["ground_t"], mask)
            records.append({
                "cam": name, "view": view_name,
                "feat": feat.reshape(-1, feat.shape[2]).astype(np.float32),
                "dirs": sample_grid(view["dirs"]).reshape(-1, 3),
                "da3_depth": sample_grid(aligned).ravel(),
                "cos_axis": sample_grid(np.cos(view["axis_angle"])).ravel(),
            })
    return records


def cmd_extract(args):
    import torch
    from depth_anything_3.api import DepthAnything3
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(args.dataset, "manifest.json")) as f:
        pairs = json.load(f)["pairs"]
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    os.makedirs(args.cache, exist_ok=True)
    weights = os.path.expanduser(
        f"~/carla-work/dinov2-weights/dinov2_{DEFAULT_ENCODER}_pretrain.pth")
    dino, load_info = build_dinov2(weights, DEFAULT_ENCODER)
    print("DINOv2 로드:", load_info, flush=True)
    da3 = DepthAnything3.from_pretrained(os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE")).to("cuda").eval()

    dim = None
    cov = mean = None
    n_total = 0
    coverages = []
    for i, p in enumerate(pairs):
        cache_path = os.path.join(args.cache, f"{p['id']}.npz")
        frame_dir = os.path.join(args.data_root, p["run"],
                                 f"frame_{p['source_frame_index']:06d}")
        records = extract_pair(frame_dir, dino, da3)
        feats = np.concatenate([r["feat"] for r in records], axis=0)
        if dim is None:
            dim = feats.shape[1]
            cov = np.zeros((dim, dim), dtype=np.float64)
            mean = np.zeros(dim, dtype=np.float64)
        # pooled 공분산 누적 (Chan 병렬 갱신 단순형: 합/제곱합)
        mean += feats.sum(axis=0, dtype=np.float64)
        cov += feats.astype(np.float64).T @ feats.astype(np.float64)
        n_total += len(feats)
        np.savez_compressed(
            cache_path,
            **{f"feat_{k}": r["feat"].astype(np.float16)
               for k, r in enumerate(records)},
            **{f"dirs_{k}": r["dirs"].astype(np.float16)
               for k, r in enumerate(records)},
            **{f"depth_{k}": r["da3_depth"].astype(np.float32)
               for k, r in enumerate(records)},
            **{f"cos_{k}": r["cos_axis"].astype(np.float32)
               for k, r in enumerate(records)},
            cams=np.array([r["cam"] for r in records]))
        if (i + 1) % 25 == 0 or i == 0:
            el = time.time() - t_start
            print(f"extract {i+1}/{len(pairs)} {el:.0f}s "
                  f"({el/(i+1):.2f}s/pair) eta "
                  f"{el/(i+1)*(len(pairs)-i-1):.0f}s", flush=True)
    mean /= n_total
    cov = cov / n_total - np.outer(mean, mean)
    np.savez(os.path.join(args.cache, "pca64_basis.npz"),
             mean=mean, cov=cov, n=n_total)
    summary = {"pairs": len(pairs), "patch_features": int(n_total),
               "elapsed_s": round(time.time() - t_start, 1),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2),
               "a_path_defaults": A_PATH_DEFAULTS}
    with open(os.path.join(args.cache, "extract_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    return summary


# ---------- render ----------

def load_records(cache_path):
    z = np.load(cache_path, allow_pickle=False)
    records = []
    for k, cam in enumerate(z["cams"]):
        records.append({
            "cam": str(cam),
            "feat": z[f"feat_{k}"].astype(np.float32),
            "dirs": z[f"dirs_{k}"].astype(np.float32),
            "da3_depth": z[f"depth_{k}"],
            "cos_axis": z[f"cos_{k}"],
        })
    return records


def cmd_render(args):
    t_start = time.time()
    with open(os.path.join(args.dataset, "manifest.json")) as f:
        manifest = json.load(f)
    pairs = manifest["pairs"]
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    basis = np.load(os.path.join(args.cache, "pca64_basis.npz"))
    mean64, comps64, vals = pca_basis_from_cov(
        basis["cov"], basis["mean"], PCA_DIM)
    var_ratio = float(vals[:PCA_DIM].sum() / vals.sum())
    print(f"PCA64 설명분산 {var_ratio:.3f}", flush=True)

    # 1패스: 특징 BEV 계산 + 보관 (615 x 120x120x64 fp16 약 1.1GB)
    bev_feats, bev_weights = [], []
    for i, p in enumerate(pairs):
        records = load_records(os.path.join(args.cache, f"{p['id']}.npz"))
        for r in records:
            r["feat64"] = ((r["feat"] - mean64) @ comps64.T).astype(
                np.float32)
        bev_by_mode = build_bev_modes(records)
        feat, weight = bev_by_mode["da3_gauss"]
        bev_feats.append(feat.astype(np.float16))
        bev_weights.append(weight.astype(np.float32))
        if (i + 1) % 100 == 0:
            print(f"bev {i+1}/{len(pairs)} {time.time()-t_start:.0f}s",
                  flush=True)
    coverage = [float((w > WEIGHT_THRESH).mean()) for w in bev_weights]

    # PCA3 기저: train 쌍 관측 셀 표본으로 적합 (eval 누수 방지)
    rng = np.random.default_rng(0)
    samples = []
    for p, feat, weight in zip(pairs, bev_feats, bev_weights):
        if p["split"] != "train":
            continue
        cells = feat[weight > WEIGHT_THRESH].astype(np.float64)
        idx = rng.choice(len(cells), size=min(2000, len(cells)),
                         replace=False)
        samples.append(cells[idx])
    samples = np.concatenate(samples, axis=0)
    mean3 = samples.mean(axis=0)
    cov3 = np.cov((samples - mean3).T)
    _m, comps3, vals3 = pca_basis_from_cov(cov3, mean3, 3)
    proj = (samples - mean3) @ comps3.T
    lo = np.percentile(proj, 2, axis=0)
    hi = np.percentile(proj, 98, axis=0)
    print(f"PCA3 설명분산(특징BEV 내) "
          f"{float(vals3[:3].sum()/vals3.sum()):.3f} lo={lo} hi={hi}",
          flush=True)

    # 2패스: 조건 데이터셋 생성 (condcolor와 같은 구조)
    src_abs = os.path.abspath(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    for split in sorted({p["split"] for p in pairs}):
        os.makedirs(os.path.join(args.out, split, "condfeat"),
                    exist_ok=True)
        for kind in ("bev", "gt"):
            link = os.path.join(args.out, split, kind)
            target = os.path.join(src_abs, split, kind)
            if os.path.islink(link):
                os.unlink(link)
            if not os.path.exists(link):
                os.symlink(target, link)
    for p, feat, weight in zip(pairs, bev_feats, bev_weights):
        canny = np.asarray(Image.open(
            os.path.join(args.dataset, p["canny"])).convert("RGB"))
        cond = render_feature_condition(
            feat.astype(np.float32), weight, mean3, comps3, lo, hi, canny)
        rel = os.path.join(p["split"], "condfeat",
                           os.path.basename(p["canny"]))
        Image.fromarray(cond).save(os.path.join(args.out, rel))
        p["canny"] = rel
    manifest["condition"] = {
        "kind": "a_feature_bev_pca3_plus_canny_white_overlay",
        "a_path_defaults": A_PATH_DEFAULTS,
        "depth_align_mask": "geometry_only_2_25m_robust_trim",
        "pca64_var_ratio": round(var_ratio, 4),
        "pca3_var_ratio_in_bev": round(
            float(vals3[:3].sum() / vals3.sum()), 4),
        "bev_coverage_mean": round(float(np.mean(coverage)), 4),
        "source_dataset": os.path.basename(src_abs)}
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    summary = {"pairs": len(pairs),
               "bev_coverage_mean": round(float(np.mean(coverage)), 4),
               "bev_coverage_min": round(float(np.min(coverage)), 4),
               "pca64_var_ratio": round(var_ratio, 4),
               "elapsed_s": round(time.time() - t_start, 1)}
    print(json.dumps(summary))
    return summary


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--dataset", required=True)
    e.add_argument("--data-root", required=True)
    e.add_argument("--cache", required=True)
    e.add_argument("--max-pairs", type=int, default=0)
    e.set_defaults(fn=cmd_extract)
    r = sub.add_parser("render")
    r.add_argument("--dataset", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max-pairs", type=int, default=0)
    r.set_defaults(fn=cmd_render)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
