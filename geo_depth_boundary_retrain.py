#!/usr/bin/env python3
"""메인 트랙: 깊이 경계 혼합 변형 + 가우시안 헤드 재학습 (2026-12-23).

geo_depth_boundary.py(추론 전용)에서는 깊이 오차가 줄어도 화면이
떨어지는 변형이 있었다. 기존 최고 헤드는 혼합된 깊이 분포
(뷰 log평균+교차 log평균)로 학습됐으므로, 깊이 분포를 바꾸면
헤드와의 불일치가 결과를 오염시킨다. 여기서는 상위 변형마다
헤드를 같은 예산(학습 580장, 2400스텝, 시드 1234, 진폭 0.25,
규제 0.03, 거울상 DINO 입력)으로 재학습해 공정 비교한다.
base_best 재학습이 대조군이다(기존 최고 0.6041 재현 기대).

기하 특징(법선/밀도)은 GPU 벡터화판으로 계산한다. 수식은
geo_gaussian_head2.geom_features와 같고, 스모크에서 CPU판과
일치를 검증한다. 모든 변형에 같은 특징 계산을 쓴다.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
from geo_nosem import warmup_splat_kernel, points_from_depths_gpu
from geo_3dgs_render import build_gaussians
from geo_ego_separated import filter_ego_points
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN
from geo_cand_offset_expand import CandHead, make_gs, sample_dino, \
    train_arm
from geo_depth_boundary import VARIANTS, depth_for_variant

TRAIN_RUNS = [("geo-nosem-data/town15_clear", list(range(0, 501, 1))),
              ("geo-nosem-data/town12_clear", list(range(0, 82, 1)))]


def geom_features_gpu(torch, pts_np):
    """head2.geom_features의 GPU 벡터화판 (법선3+밀도2)."""
    pts = torch.tensor(pts_np, device="cuda")
    n = len(pts)
    # 밀도: 복셀 점유 수 log (0.25m, 0.75m)
    dens = []
    for size in (0.25, 0.75):
        keys = torch.floor(pts / size).long()
        # 충돌 없는 키: 좌표 범위를 오프셋해 pack (점 범위 < 64m 가정,
        # 복셀 0.25 기준 키 범위 약 +-512)
        packed = ((keys[:, 0] + 1024) * 4096 + (keys[:, 1] + 1024)) \
            * 4096 + (keys[:, 2] + 1024)
        uniq, inverse, counts = torch.unique(
            packed, return_inverse=True, return_counts=True)
        dens.append(torch.log1p(counts[inverse].float())[:, None])
    # 법선: 1m 복셀 공분산 최소 고유벡터
    keys = torch.floor(pts / 1.0).long()
    packed = ((keys[:, 0] + 1024) * 4096 + (keys[:, 1] + 1024)) \
        * 4096 + (keys[:, 2] + 1024)
    uniq, inverse, counts = torch.unique(
        packed, return_inverse=True, return_counts=True)
    nvox = len(uniq)
    sums = torch.zeros(nvox, 3, device="cuda")
    sums.index_add_(0, inverse, pts)
    means = sums / counts[:, None].float()
    centered = pts - means[inverse]
    cov = torch.zeros(nvox, 3, 3, device="cuda")
    outer = centered[:, :, None] * centered[:, None, :]
    cov.index_add_(0, inverse, outer)
    cov = cov / (counts - 1).clamp(min=1)[:, None, None].float()
    # 대칭 행렬 고유분해 (복셀 수 ~수만, 배치 처리)
    normals_vox = torch.zeros(nvox, 3, device="cuda")
    normals_vox[:, 2] = 1.0
    ok = counts >= 6
    if ok.any():
        evals, evecs = torch.linalg.eigh(cov[ok])
        nrm = evecs[:, :, 0]
        ref = means[ok].clone()
        ref[:, 2] = 2.0
        sign = torch.where((nrm * ref).sum(1) < 0, -1.0, 1.0)
        normals_vox[ok] = nrm * sign[:, None]
    normals = normals_vox[inverse]
    out = torch.cat([normals] + dens, dim=1)
    return out.cpu().numpy().astype(np.float32)


def collect_variant(da3, torch, dino, spec, runs, is_eval=False):
    items = []
    for run, indices in runs:
        for idx in indices:
            fd = os.path.join(ROOT, run, f"frame_{idx:06d}")
            if not os.path.isdir(fd):
                continue
            depth_t, rgb_t, _ = depth_for_variant(da3, torch, fd, spec)
            pts_t, cols_t = points_from_depths_gpu(depth_t, rgb_t)
            pts, cols = filter_ego_points(pts_t, cols_t)
            pts = pts.detach().cpu().numpy().astype(np.float32)
            cols = np.clip(cols.detach().cpu().numpy(), 0, 255) \
                .astype(np.uint8)
            g = build_gaussians(pts, cols, scale_mode="iso_dist",
                                opacity=0.15, dist_coef=0.009,
                                max_gaussians=1500000)
            maps = dino.patch_maps(run, idx)
            item = {"run": run, "index": idx, "g": g,
                    "gt": _load_gt(ROOT, run, idx),
                    "base": base_features(g["means"],
                                          g["colors"] * 255,
                                          g["scales"]),
                    "geom": geom_features_gpu(torch, g["means"]),
                    "dino_fixed": sample_dino(dino, maps, g["means"],
                                              mirror=True),
                    "cand": np.zeros(len(g["means"]), bool),
                    "oracle": np.zeros(len(g["means"]), bool)}
            items.append(item)
            del depth_t, rgb_t, pts_t, cols_t
            if len(items) % 100 == 0:
                print("collect", len(items), flush=True)
    torch.cuda.empty_cache()
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    da3 = make_depth_src("da3", A())
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    names = [n for n in args.variants.split(",") if n in VARIANTS]
    summary = {"variants": {}, "steps": args.steps,
               "train_runs": [r for r, _ in TRAIN_RUNS]}

    def save():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    if args.smoke:
        # GPU 기하 특징 vs CPU판 일치 검증 + 수집 속도
        fd = os.path.join(ROOT, EVAL_RUN, f"frame_{KEYS[13]:06d}")
        depth_t, rgb_t, _ = depth_for_variant(
            da3, torch, fd, VARIANTS["base_best"])
        pts_t, cols_t = points_from_depths_gpu(depth_t, rgb_t)
        pts, cols = filter_ego_points(pts_t, cols_t)
        pts = pts.detach().cpu().numpy().astype(np.float32)
        t0 = time.perf_counter()
        fast = geom_features_gpu(torch, pts)
        print("geom gpu s", round(time.perf_counter() - t0, 3),
              flush=True)
        t0 = time.perf_counter()
        slow = head2.geom_features(pts)
        print("geom cpu s", round(time.perf_counter() - t0, 3),
              flush=True)
        print("geom max abs diff",
              float(np.abs(fast - slow).max()),
              "mean abs diff", float(np.abs(fast - slow).mean()),
              flush=True)
        print("SMOKE_DONE", flush=True)
        return

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    spec_head = {"flag": "none", "amp": (0.25, 0.25),
                 "reg": (0.03, 0.03)}
    images = {}
    for name in names:
        spec = VARIANTS[name]
        print("=== variant", name, spec, flush=True)
        t0 = time.perf_counter()
        train_items = collect_variant(da3, torch, dino, spec,
                                      TRAIN_RUNS)
        collect_s = time.perf_counter() - t0
        print("train items", len(train_items), "collect_s",
              round(collect_s, 1), flush=True)
        torch.manual_seed(1234)
        head = CandHead(torch, 32)
        t0 = time.perf_counter()
        losses = train_arm(head, train_items, spec_head, args.steps,
                           torch)
        train_s = time.perf_counter() - t0
        torch.save(head.net.state_dict(),
                   os.path.join(args.out, f"head_{name}.pt"))
        del train_items
        torch.cuda.empty_cache()
        eval_items = collect_variant(da3, torch, dino, spec,
                                     [(EVAL_RUN, KEYS)], is_eval=True)
        renders, ms = [], []
        for item in eval_items:
            t1 = time.perf_counter()
            gs, feat, cand_t = make_gs(item, spec_head, torch)
            with torch.no_grad():
                head.apply(gs, feat, cand_t, 0.25, 0.25)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t1) * 1000)
            del gs, feat, cand_t
            torch.cuda.empty_cache()
        del eval_items
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["sidecar"] = sidecar_diag(imgs, gts)
        m["collect_train_s"] = round(collect_s, 1)
        m["train_s"] = round(train_s, 1)
        m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
        m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"],
              "sidecar", m["sidecar"]["mae"], flush=True)
        save()
        del head
        torch.cuda.empty_cache()
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name in names:
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], images[name][mid],
            f"main depth-boundary-retrain {name} SSIM "
            f"{m['ssim_mean']} edge {m['edge_f1']} "
            f"cov {m['coverage_mean']}", smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    ranked = sorted(names, key=lambda n:
                    -summary["variants"][n]["ssim_mean"])
    for name in list(dict.fromkeys(["base_best"] + ranked[:2]))[:3]:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main depth-boundary-retrain {name} frame "
                         f"{INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
