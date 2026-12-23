#!/usr/bin/env python3
"""메인 트랙: 어안 거울상 투영 수정 재학습 3팔 대조 (2026-12-23 Lee 지시).

발견(로그 153): geo_gaussian_head2.project_fisheye의 right 벡터가
펼치기 규약(camera_axes r)과 반대라 점별 DINO 특징 샘플링이 좌우
거울상이었다. 본선 0.6041(580장/2400스텝/진폭0.25/규제0.03)은
거울상 DINO 조건이라, DINO 진짜 기여가 과소평가됐을 수 있다.

같은 데이터·예산·시드로 3팔:
  1 mirror       : 거울상 그대로 재학습 (분산 대조군)
  2 fixed        : 수정 투영 재학습 (본 실험)
  3 fixed_nodino : 수정 투영 + DINO 특징 0 (DINO 기여 분리)
기준 재현: 규칙 + 기존 최고 가중치(거울상 특징) 평가.
평가 town10_day 표시 50프레임, 자차 분리, 현재 프레임만.
SAM 마스크 특징은 넣지 않는다(변수 분리).
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
# gsplat JIT에는 CUDA 툴킷이 필요하다. venv의 pip nvidia/cu13를 쓴다
# (없으면 수집 30분 뒤 렌더에서 죽는다 — 2026-12-23 1차 실행 실패).
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from da3_depth import CAMERAS, RIG, camera_axes
from geo_3dgs_render import build_gaussians
from geo_ego_separated import filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
import geo_gaussian_head2 as head2
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta

EVAL_RUN = "geo-night-ped-data/town10_day"
# 확대본(0.6041)과 동일: town15 전체 + town12 전체 = 580장.
TRAIN_RUNS = [("geo-nosem-data/town15_clear", list(range(0, 501, 1))),
              ("geo-nosem-data/town12_clear", list(range(0, 82, 1)))]
SEED = 1234
STEPS, AMP, REG = 2400, 0.25, 0.03


def synthetic_test():
    """4개 카메라 오른쪽/위 합성 점: 수정 vs 거울상 투영 좌표."""
    out = {}
    for cam in CAMERAS:
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        pos = np.array(RIG[cam]["pos"], np.float64)
        pts = np.stack([pos + (f + 0.5 * r) * 10,
                        pos + (f - 0.5 * r) * 10,
                        pos + (f + 0.5 * u) * 10])
        uv, _, _ = head2.project_fisheye(pts, cam)
        uvm, _, _ = head2.project_fisheye(pts, cam, mirror=True)
        out[cam] = {
            "right_u_fixed": round(float(uv[0, 0]), 1),
            "right_u_mirror": round(float(uvm[0, 0]), 1),
            "left_u_fixed": round(float(uv[1, 0]), 1),
            "up_v_fixed": round(float(uv[2, 1]), 1),
            "up_v_mirror": round(float(uvm[2, 1]), 1),
            "center": [640.0, 360.0]}
    return out


def sample_dino(dino, maps, pts, mirror):
    best_theta = np.full(len(pts), 1e9)
    best = np.zeros((len(pts), maps[0].shape[2]), np.float32)
    for cam, fmap in zip(CAMERAS, maps):
        uv, valid, theta = head2.project_fisheye(pts, cam, mirror=mirror)
        gh, gw = fmap.shape[:2]
        gx = np.clip((uv[:, 0] / 1280.0 * gw).astype(int), 0, gw - 1)
        gy = np.clip((uv[:, 1] / 720.0 * gh).astype(int), 0, gh - 1)
        take = valid & (theta < best_theta)
        best[take] = fmap[gy[take], gx[take]]
        best_theta[take] = theta[take]
    return dino.transform(best)


def collect_both(cache, run, indices, dino):
    """점/기본/기하 특징은 한 번, DINO 16차원은 거울상·수정 둘 다."""
    out, skipped, dino_ms = [], 0, []
    for i in indices:
        if not os.path.isdir(os.path.join(ROOT, run, f"frame_{i:06d}")):
            skipped += 1
            continue
        pts, cols = filter_ego_points(
            *cache.collect_gpu(ROOT, run, i, offsets=(0,)))
        pts = pts.detach().cpu().numpy().astype(np.float32)
        cols = np.clip(cols.detach().cpu().numpy(), 0, 255).astype(np.uint8)
        g = build_gaussians(pts, cols, scale_mode="iso_dist", opacity=0.15,
                            dist_coef=0.009, max_gaussians=1500000)
        t0 = time.perf_counter()
        maps = dino.patch_maps(run, i)
        d_fixed = sample_dino(dino, maps, g["means"], mirror=False)
        d_mirror = sample_dino(dino, maps, g["means"], mirror=True)
        dino_ms.append((time.perf_counter() - t0) * 1000)
        out.append({"g": g, "gt": _load_gt(ROOT, run, i),
                    "base": head2.base_features(g["means"],
                                                g["colors"] * 255,
                                                g["scales"]),
                    "geom": head2.geom_features(g["means"]),
                    "dino_fixed": d_fixed, "dino_mirror": d_mirror})
        if len(out) % 50 == 0:
            print("collected", run, len(out), flush=True)
    print("collect done", run, len(out), "skipped", skipped,
          "dino_median_ms", round(statistics.median(dino_ms), 1),
          flush=True)
    return out, statistics.median(dino_ms)


def arm_items(data, kind):
    if kind == "mirror":
        return [{**it, "dino_raw": it["dino_mirror"]} for it in data]
    if kind == "fixed":
        return [{**it, "dino_raw": it["dino_fixed"]} for it in data]
    return [{**it, "dino_raw": np.zeros((len(it["base"]),
                                         head2.DINO_DIM), np.float32)}
            for it in data]  # fixed_nodino


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--best-weights", default=os.path.expanduser(
        "~/carla-work/sidecar-rescue-out/"
        "head_exp2400_amp025_reg003.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    summary = {"synthetic": synthetic_test(), "seed": SEED,
               "steps": args.steps, "offset_amp": AMP, "offset_reg": REG,
               "variants": {}}
    print("synthetic", json.dumps(summary["synthetic"]), flush=True)

    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok, "DINO weights missing"
    # 확대본과 동일 PCA 적합 구간.
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    train_data = []
    for run, idx in TRAIN_RUNS:
        items, _ = collect_both(cache, run, idx, dino)
        train_data += items
    eval_data, eval_dino_ms = collect_both(cache, EVAL_RUN, KEYS, dino)
    cache.clear(); torch.cuda.empty_cache()
    summary["train_frames"] = len(train_data)
    summary["eval_dino_median_ms"] = round(eval_dino_ms, 1)
    print("train frames", len(train_data), flush=True)

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    images = {}

    def evaluate(name, data, head=None):
        renders, ms = [], []
        for item in data:
            t0 = time.perf_counter()
            gs, feat = head2.make_gs(item, "offset", dino, torch)
            if head is not None:
                with torch.no_grad():
                    head.apply(gs, feat)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat; torch.cuda.empty_cache()
        elapsed = [121 + x for x in ms]  # 깊이 추론 기존 추정 포함
        m, imgs = evaluate_sequence(name, renders, gts, metas, elapsed)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        m["sidecar"] = sidecar_diag(imgs, gts)
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return m

    rule = evaluate("rule", arm_items(eval_data, "fixed"))
    if os.path.exists(args.best_weights):
        head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                           offset_amp=AMP)
        head.net.load_state_dict(torch.load(args.best_weights))
        evaluate("best_existing_mirror", arm_items(eval_data, "mirror"),
                 head)
        del head; torch.cuda.empty_cache()

    for kind in ("mirror", "fixed", "fixed_nodino"):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                           offset_amp=AMP)
        t0 = time.time()
        losses = head2.train(head, arm_items(train_data, kind), "offset",
                             dino, args.steps, torch, offset_reg=REG)
        train_min = round((time.time() - t0) / 60, 1)
        m = evaluate(kind, arm_items(eval_data, kind), head)
        m["delta_vs_rule"] = round(m["ssim_mean"] - rule["ssim_mean"], 4)
        m["edge_key_retention_vs_rule"] = round(
            m["edge_f1_key"] / max(rule["edge_f1_key"], 1e-9), 4)
        m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
        m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
        m["train_minutes"] = train_min
        torch.save(head.net.state_dict(),
                   os.path.join(args.out, f"head_{kind}.pt"))
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print("arm done", kind, m["ssim_mean"], train_min, "min",
              flush=True)
        del head; torch.cuda.empty_cache()

    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main mirror-fix {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name in ("mirror", "fixed", "fixed_nodino"):
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main mirror-fix {name} frame {INDICES[n]}",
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
