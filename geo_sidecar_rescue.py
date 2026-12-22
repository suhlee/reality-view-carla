#!/usr/bin/env python3
"""메인 트랙: 옆 검정 차 살리기 (2026-12-22 Lee 지시).

옆 SUV가 연기처럼 번지는 원인 후보를 분리해 검토한다.
1) 움직이는 물체 분리: 과거 프레임 누적에서 비지면 점을 빼면
   (현재 프레임만 / 지면만 누적 / 정확 복셀 일치만) 옆 차가
   또렷해지는가. 점구름 베이스와 3DGS 규칙·헤드D에서 같은 비교.
2) 가우시안 헤드 위치 보정 확대: 학습 데이터 272장 -> 약 580장,
   스텝 1200/2400, 오프셋 진폭·규제 변형.
3) 깊이 개선은 별도 실험(층별 토큰/광선 임베딩/깊이 헤드)에서.

옆 차 진단 지표: GT 화면 왼쪽 영역의 어두운 픽셀(검정 SUV 근사)
위치에서 결과 밝기와 윤곽을 잰다. 게이트 지표가 아니라 진단용이다.
게이트: 베이스 0.5753+0.01, 엣지 유지 80% 이상, 커버리지 0.85
이상. 헤드 비교 기준은 규칙 0.5903 / 헤드D 0.6037.
평가 town10_day 표시 50장, 자차 분리, slerp2+ema0.5.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from geo_ego_separated import filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import (INDICES, KEYS, Gaussians,
                                  evaluate_sequence, render_gt_view)
import geo_gaussian_head2 as head2
from geo_nosem import (EGO_HALF, GROUND_Z_MAX, VOXEL, ego_matrix,
                       load_meta, render, warmup_splat_kernel)
from geo_video import _load_gt, _load_meta

RUN = "geo-night-ped-data/town10_day"
ACCUM = {"cur": (0,), "a04": (0, -4, -8),
         "a08": (0, -4, -8, -12, -16)}


def sidecar_diag(imgs, gts):
    """GT 왼쪽 어두운 영역(검정 SUV 근사)에서 결과 밝기/차이."""
    rows = []
    for img, gt in zip(imgs, gts):
        h, w = gt.shape[:2]
        lum_gt = gt.mean(-1)
        mask = np.zeros((h, w), bool)
        mask[int(h * 0.25):int(h * 0.75), :int(w * 0.32)] = True
        mask &= lum_gt < 70
        if mask.sum() < 200:
            continue
        rows.append({
            "n": int(mask.sum()),
            "gt_lum": float(lum_gt[mask].mean()),
            "res_lum": float(img.mean(-1)[mask].mean()),
            "mae": float(np.abs(img.astype(float)
                                - gt.astype(float))[mask].mean()),
        })
    if not rows:
        return {}
    return {k: round(statistics.mean([r[k] for r in rows]), 2)
            for k in rows[0]}


def collect_variant(cache, index, accum_name, mode, torch):
    """과거 점 유지 규칙 mode: default|ground|exact|none."""
    import torch.nn.functional as F
    offsets = ACCUM[accum_name]
    cur_dir = os.path.join(ROOT, RUN, f"frame_{index:06d}")
    cur_meta = load_meta(cur_dir)
    cur_pts, cur_cols = cache.frame_points_gpu(cur_dir)
    pts_list, col_list = [cur_pts], [cur_cols]
    if mode == "none" or len(offsets) == 1:
        return cur_pts, cur_cols
    cell = torch.clamp(torch.floor(cur_pts / VOXEL).long() + 256, 0, 511)
    lo = torch.clamp(cell.amin(0) - 1, 0, 511)
    hi = torch.clamp(cell.amax(0) + 1, 0, 511)
    dims = (hi - lo + 1).tolist()
    grid = torch.zeros(dims, dtype=torch.bool, device="cuda")
    q = cell - lo
    grid[q[:, 0], q[:, 1], q[:, 2]] = True
    dilated = F.max_pool3d(grid.float()[None, None], 3, stride=1,
                           padding=1)[0, 0] > 0
    r_to, t_to = ego_matrix(cur_meta)
    for off in offsets[1:]:
        idx = index + off
        frame_dir = os.path.join(ROOT, RUN, f"frame_{idx:06d}")
        if idx < 0 or not os.path.isdir(frame_dir):
            continue
        pts, cols = cache.frame_points_gpu(frame_dir)
        r_from, t_from = ego_matrix(load_meta(frame_dir))
        matrix = torch.as_tensor((r_from.T @ r_to).astype(np.float32),
                                 device="cuda")
        offset = torch.as_tensor(((t_from - t_to) @ r_to)
                                 .astype(np.float32), device="cuda")
        pts = pts @ matrix + offset
        ego_keep = ~((pts[:, 0].abs() < EGO_HALF[0] + 0.25)
                     & (pts[:, 1].abs() < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
        cell = torch.clamp(torch.floor(pts / VOXEL).long() + 256, 0, 511)
        inside = ((cell >= lo) & (cell <= hi)).all(dim=1)

        def lookup(g):
            hit = torch.zeros(len(pts), dtype=torch.bool, device="cuda")
            qq = cell[inside] - lo
            hit[inside] = g[qq[:, 0], qq[:, 1], qq[:, 2]]
            return hit
        ground = pts[:, 2] < GROUND_Z_MAX
        if mode == "default":
            keep = ego_keep & (ground | lookup(dilated))
        elif mode == "ground":
            keep = ego_keep & ground
        elif mode == "exact":
            keep = ego_keep & (ground | lookup(grid))
        elif mode == "ground_static_low":
            keep = ego_keep & (ground
                               | (lookup(dilated) & (pts[:, 2] < 1.0)))
        else:
            raise ValueError(mode)
        pts_list.append(pts[keep]); col_list.append(cols[keep])
    return torch.cat(pts_list), torch.cat(col_list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="dynamic,gaussian")
    ap.add_argument("--head-weights", default=os.path.expanduser(
        "~/carla-work/gaussian-head2-out/head_offset.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)

    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    summary = {"variants": {}}
    images = {}

    def record(name, m, imgs):
        m["sidecar_diag"] = sidecar_diag(imgs, gts)
        summary["variants"][name] = m
        images[name] = imgs
        print("record", name, m["ssim_mean"], m["sidecar_diag"],
              flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    if "dynamic" in args.part:
        variants = [("cur", "none"), ("a04", "default"),
                    ("a04", "ground"), ("a04", "exact"),
                    ("a04", "ground_static_low"), ("a08", "ground")]
        key_points = {}
        for accum, mode in variants:
            name = f"{accum}_{mode}"
            kps, ms = [], []
            for index in KEYS:
                t0 = time.perf_counter()
                kps.append(collect_variant(cache, index, accum, mode,
                                           torch))
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - t0) * 1000)
            key_points[name] = (kps, ms)
            print("collected", name,
                  "pts", int(np.mean([len(p) for p, _ in kps])),
                  flush=True)
        # 점구름 렌더
        for name, (kps, ms) in key_points.items():
            renders, rms = [], []
            for pts, cols in kps:
                t0 = time.perf_counter()
                img, cov, zbuf = render(
                    pts, cols, modes=("soft_r2",), return_zbuf=True,
                    ego_brightness=1.0, splat_mode="scale30_tol15",
                    ego=False)["soft_r2"]
                rms.append((time.perf_counter() - t0) * 1000)
                renders.append((img, cov, zbuf))
            elapsed = [121 + a + b for a, b in zip(ms, rms)]
            m, imgs = evaluate_sequence(f"pc_{name}", renders, gts,
                                        metas, elapsed)
            record(f"pc_{name}", m, imgs)
        # 3DGS 규칙 렌더
        for name, (kps, ms) in key_points.items():
            renders, rms = [], []
            for pts, cols in kps:
                t0 = time.perf_counter()
                p, c = filter_ego_points(pts, cols)
                p = p.detach().cpu().numpy()
                c = np.clip(c.detach().cpu().numpy(), 0, 255) \
                    .astype(np.uint8)
                gs = Gaussians(p, c, torch)
                renders.append(render_gt_view(gs, torch))
                rms.append((time.perf_counter() - t0) * 1000)
                del gs; torch.cuda.empty_cache()
            elapsed = [121 + a + b for a, b in zip(ms, rms)]
            m, imgs = evaluate_sequence(f"gs_rule_{name}", renders, gts,
                                        metas, elapsed)
            record(f"gs_rule_{name}", m, imgs)
        # 헤드D 기존 가중치로 cur/ground/default 비교
        if os.path.exists(args.head_weights):
            dino = head2.DinoFeaturizer(os.path.expanduser(
                "~/carla-work/dinov2-weights/"
                "dinov2_vits14_pretrain.pth"))
            if dino.ok:
                dino.fit_pca_from_runs(
                    "geo-nosem-data/town15_clear",
                    list(range(40, 461, 2))[:20])
            head = head2.Head2(torch, head2.FEAT_DIMS["offset"],
                               offset=True)
            head.net.load_state_dict(torch.load(args.head_weights))
            for name in ["cur_none", "a04_default", "a04_ground"]:
                kps, ms = key_points[name]
                renders, rms = [], []
                for index, (pts, cols) in zip(KEYS, kps):
                    t0 = time.perf_counter()
                    p, c = filter_ego_points(pts, cols)
                    p = p.detach().cpu().numpy().astype(np.float32)
                    c = np.clip(c.detach().cpu().numpy(), 0, 255) \
                        .astype(np.uint8)
                    from geo_3dgs_render import build_gaussians
                    g = build_gaussians(p, c, scale_mode="iso_dist",
                                        opacity=0.15, dist_coef=0.009,
                                        max_gaussians=1500000)
                    item = {"g": g,
                            "base": head2.base_features(
                                g["means"], g["colors"] * 255,
                                g["scales"]),
                            "geom": head2.geom_features(g["means"]),
                            "dino_raw": (dino.transform(
                                dino.point_features_raw(
                                    RUN, index, g["means"]))
                                if dino.ok else None)}
                    gs, feat = head2.make_gs(item, "offset", dino, torch)
                    with torch.no_grad():
                        head.apply(gs, feat)
                    renders.append(render_gt_view(gs, torch))
                    rms.append((time.perf_counter() - t0) * 1000)
                    del gs, feat; torch.cuda.empty_cache()
                elapsed = [121 + a + b for a, b in zip(ms, rms)]
                m, imgs = evaluate_sequence(f"gs_headD_{name}", renders,
                                            gts, metas, elapsed)
                record(f"gs_headD_{name}", m, imgs)
            del dino, head
            torch.cuda.empty_cache()

    if "gaussian" in args.part:
        # 데이터 확대: town15 전체 + town12 전체 (평가 town10 분리)
        dino = head2.DinoFeaturizer(os.path.expanduser(
            "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
        if dino.ok:
            dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                                   list(range(0, 501, 25)))
        train_runs = [("geo-nosem-data/town15_clear",
                       list(range(0, 501, 1))),
                      ("geo-nosem-data/town12_clear",
                       list(range(0, 82, 1)))]
        train_data = []
        for run, idx in train_runs:
            train_data += head2.collect(cache, run, idx, dino)
        eval_data = head2.collect(cache, RUN, KEYS, dino)
        cache.clear(); torch.cuda.empty_cache()
        summary["gaussian_train_frames"] = len(train_data)
        summary["dino_used"] = bool(dino.ok)
        print("gaussian train frames", len(train_data), flush=True)

        def evaluate_head(name, head=None):
            renders, ms = [], []
            for item in eval_data:
                t0 = time.perf_counter()
                gs, feat = head2.make_gs(item, "offset", dino, torch)
                if head is not None:
                    with torch.no_grad():
                        head.apply(gs, feat)
                renders.append(render_gt_view(gs, torch))
                ms.append((time.perf_counter() - t0) * 1000)
                del gs, feat; torch.cuda.empty_cache()
            elapsed = [121 + x for x in ms]
            m, imgs = evaluate_sequence(name, renders, gts, metas,
                                        elapsed)
            m["render_median_ms"] = round(statistics.median(ms), 1)
            record(name, m, imgs)
            return m

        rule = evaluate_head("gs_rule_cur_recheck")
        for name, steps, amp, reg in [
                ("head_exp1200", 1200, 0.15, 0.01),
                ("head_exp2400", 2400, 0.15, 0.01),
                ("head_exp2400_amp025_reg003", 2400, 0.25, 0.03)]:
            head = head2.Head2(torch, head2.FEAT_DIMS["offset"],
                               offset=True, offset_amp=amp)
            losses = head2.train(head, train_data, "offset", dino,
                                 steps, torch, offset_reg=reg)
            m = evaluate_head(name, head)
            m["delta_vs_rule"] = round(m["ssim_mean"]
                                       - rule["ssim_mean"], 4)
            m["steps"] = steps; m["offset_amp"] = amp
            m["offset_reg"] = reg
            m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
            m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
            torch.save(head.net.state_dict(),
                       os.path.join(args.out, f"{name}.pt"))
            with open(os.path.join(args.out, "summary.json"), "w") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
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
            f"main sidecar {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    best = max(images, key=lambda k: summary["variants"][k]["ssim_mean"])
    for name in {best, "pc_a04_default", "gs_rule_cur_none"} & set(images):
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main sidecar {name} frame {INDICES[n]}",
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
