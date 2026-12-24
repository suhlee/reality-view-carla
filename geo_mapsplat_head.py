#!/usr/bin/env python3
"""메인: MapSplat 레시피 이식 — 가우시안 헤드에 novel-view 깊이 손실.

MapSplat(arXiv 2612.25145) 핵심: 백본 동결, Gaussian 헤드만 학습,
손실은 입력 뷰 + 학습 때만 아는 새 시점(novel view)에 렌더한
depth map의 log-depth + gradient. RGB 손실은 기하를 망가뜨린다고
경고한다. 공개 가중치는 CC BY-NC라 쓰지 않는다. 레시피만 이식해
우리 본선(어안4 -> 가상 핀홀 -> DA3 -> post_snap_far 깊이 ->
가우시안 헤드, SSIM 0.6061)에 붙인다. 상업 클린 경로 유지.

novel view GT depth: 학습 프레임(town15/town12)에는 어안 GT depth
(640x360)가 있다. 그 점구름을 GT 시점(뒤 8m, 위 5m, 입력 카메라
어디와도 다른 새 시점)에 z-buffer 투영해 pseudo-GT depth를 만든다.
가려짐은 z-buffer가 처리하고, 구멍/자차 영역은 마스크로 제외한다.
평가 town10에는 GT depth가 없어 평가에 쓰지 않는다(학습 전용).

팔 (같은 수집 580장, 2400스텝, 시드 1234, 진폭 0.25, 규제 0.03):
  control_rgb     기존 RGB+윤곽+alpha 손실 (0.6061 재현 대조)
  depth_only      MapSplat 순수: log-depth+gradient+alpha만
  rgb_depth_w05   RGB + 0.5 * depth 손실
  rgb_depth_w2    RGB + 2.0 * depth 손실
게이트: 대조 대비 SSIM +0.01, 엣지 유지 80%+, 커버리지 0.85+.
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

from da3_depth import CAMERAS
from da3_multiview import decode_carla_depth
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    grad_loss, render_gt_view, render_torch
from geo_nosem import warmup_splat_kernel, points_from_depths_gpu
from geo_3dgs_render import build_gaussians, gt_camera
from geo_ego_separated import ego_pixel_mask, filter_ego_points
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN
from geo_cand_offset_expand import CandHead, make_gs, sample_dino, TW, TH
from geo_depth_boundary import VARIANTS, depth_for_variant
from geo_depth_boundary_retrain import TRAIN_RUNS, geom_features_gpu

SPEC = VARIANTS["post_snap_far"]
SPEC_HEAD = {"flag": "none", "amp": (0.25, 0.25), "reg": (0.03, 0.03)}
ARMS = {"control_rgb": 0.0, "depth_only": -1.0,
        "rgb_depth_w05": 0.5, "rgb_depth_w2": 2.0}


def pseudo_gt_depth(torch, frame_dir):
    """어안 GT depth 점구름 -> GT 시점 z-buffer depth (TH,TW)+마스크."""
    depths = []
    for cam in CAMERAS:
        p = os.path.join(frame_dir, f"{cam}_depth.png")
        if not os.path.exists(p):
            return None, None
        depths.append(decode_carla_depth(
            np.asarray(Image.open(p).convert("RGB"))).astype(np.float32))
    depth_t = torch.tensor(np.stack(depths), device="cuda")
    rgb_t = torch.zeros((*depth_t.shape, 3), dtype=torch.uint8,
                        device="cuda")
    pts, _ = points_from_depths_gpu(depth_t, rgb_t)
    pts, _ = filter_ego_points(pts, torch.zeros(
        (len(pts), 3), dtype=torch.uint8, device="cuda"))
    pts = pts.detach().cpu().numpy().astype(np.float64)
    viewmat, k = gt_camera(TW, TH)
    rot = viewmat[:3, :3].astype(np.float64)
    cam_pos = -rot.T @ viewmat[:3, 3].astype(np.float64)
    rel = pts - cam_pos
    z = rel @ rot[2]
    # rot 행 = (r, -u, f). gsplat/OpenCV 규약이라 v는 + 부호다
    # (project_gt_reference의 v = H/2 - fx*(d@u)/z와 같은 식).
    u = TW / 2.0 + k[0, 0] * (rel @ rot[0]) / np.maximum(z, 1e-6)
    v = TH / 2.0 + k[1, 1] * (rel @ rot[1]) / np.maximum(z, 1e-6)
    ok = (z > 0.5) & (z < 60.0) & (u >= 0) & (u < TW) & (v >= 0) \
        & (v < TH)
    u, v, z = u[ok].astype(int), v[ok].astype(int), z[ok]
    order = np.argsort(-z)  # 먼 것부터, 가까운 것이 덮는다
    depth = np.full((TH, TW), np.nan, np.float32)
    depth[v[order], u[order]] = z[order].astype(np.float32)
    # 640x360 깊이 점은 512x288 화면에서 성기다(커버리지 약 0.41).
    # 2x2 팽창으로 구멍을 메우되 가까운 깊이를 우선한다.
    padded = np.pad(depth, 1, constant_values=np.nan)
    cands = [padded[dy:dy + TH, dx:dx + TW]
             for dy in (0, 1, 2) for dx in (0, 1, 2)]
    with np.errstate(all="ignore"):
        depth = np.nanmin(np.stack(cands), axis=0).astype(np.float32)
    mask = np.isfinite(depth) & (~ego_pixel_mask(TW, TH))
    return depth, mask


def collect(da3, torch, dino, runs, with_depth):
    items = []
    for run, indices in runs:
        for idx in indices:
            fd = os.path.join(ROOT, run, f"frame_{idx:06d}")
            if not os.path.isdir(fd):
                continue
            depth_t, rgb_t, _ = depth_for_variant(da3, torch, fd, SPEC)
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
            if with_depth:
                gd, gm = pseudo_gt_depth(torch, fd)
                item["gt_depth"] = gd
                item["gt_depth_mask"] = gm
            items.append(item)
            del depth_t, rgb_t, pts_t, cols_t
            if len(items) % 100 == 0:
                print("collect", len(items), flush=True)
    torch.cuda.empty_cache()
    return items


def render_depth(gs, torch):
    """GT 시점 depth 렌더 (미분 가능). 반환 depth(TH,TW), alpha."""
    from gsplat import rasterization
    viewmat, k = gt_camera(TW, TH)
    rot = viewmat[:3, :3].astype(np.float64)
    cam_pos = -rot.T @ viewmat[:3, 3].astype(np.float64)
    means, quats, scales, opac, _ = gs.tensors()
    z = (means - torch.tensor(cam_pos, dtype=means.dtype,
                              device="cuda")) @ torch.tensor(
        rot[2], dtype=means.dtype, device="cuda")
    renders, alphas, _ = rasterization(
        means, quats, scales, opac, z[:, None].clamp(0.1, 200.0),
        torch.tensor(viewmat[None], device="cuda"),
        torch.tensor(k[None], device="cuda"),
        TW, TH, near_plane=0.5, far_plane=200.0)
    alpha = alphas[0, ..., 0]
    depth = renders[0, ..., 0] / alpha.clamp_min(1e-4)
    return depth, alpha


def train_arm_ms(head, data, depth_w, steps, torch, lr=1e-3):
    """depth_w: 0=RGB만, -1=depth만, >0=RGB+depth_w*depth."""
    opt = torch.optim.Adam(head.net.parameters(), lr=lr)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    rng = np.random.default_rng(0)
    losses, dl = [], []
    for step in range(1, steps + 1):
        item = data[rng.integers(len(data))]
        gs, feat, cand_t = make_gs(item, SPEC_HEAD, torch)
        d = head.apply(gs, feat, cand_t, 0.25, 0.25)
        reg = (0.03 * torch.tanh(d[:, 2:5]) ** 2).mean()
        loss = reg
        if depth_w >= 0:
            rgb, alpha = render_torch(gs, vm, kk, TW, TH)
            tgt = torch.tensor(
                np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
                .astype(np.float32) / 255.0, device="cuda")[None]
            l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
            l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
            loss = loss + l1 + 2.0 * grad_loss(rgb, tgt, mask) \
                + 0.05 * l_alpha
        if depth_w != 0:
            pred_d, alpha_d = render_depth(gs, torch)
            gt_d = torch.tensor(
                np.nan_to_num(item["gt_depth"], nan=1.0), device="cuda")
            dm = torch.tensor(item["gt_depth_mask"].astype(np.float32),
                              device="cuda")
            # alpha가 있는 곳에서만 depth를 벌준다 (구멍은 alpha 손실)
            w = dm * (alpha_d.detach() > 0.05).float()
            log_p = torch.log(pred_d.clamp(0.5, 60.0))
            log_g = torch.log(gt_d.clamp(0.5, 60.0))
            l_depth = ((log_p - log_g).abs() * w).sum() \
                / w.sum().clamp_min(1)
            l_dgrad = grad_loss(log_p[None, ..., None],
                                log_g[None, ..., None], w[None])
            l_alpha_d = ((1.0 - alpha_d) * dm).sum() / dm.sum()
            dloss = l_depth + 0.5 * l_dgrad + 0.05 * l_alpha_d
            loss = loss + (dloss if depth_w < 0 else depth_w * dloss)
            dl.append(float(l_depth.detach()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 400 == 0:
            print("step", step, "loss",
                  round(statistics.mean(losses[-100:]), 5),
                  "logdepth", round(statistics.mean(dl[-100:]), 5)
                  if dl else None, flush=True)
        del gs, feat, cand_t
        torch.cuda.empty_cache()
    return losses, dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--arms", default=",".join(ARMS))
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

    if args.smoke:
        items = collect(da3, torch, dino,
                        [("geo-nosem-data/town15_clear", [0, 40])], True)
        for it in items:
            m = it["gt_depth_mask"]
            print("SMOKE", it["index"], "gaussians",
                  len(it["g"]["means"]), "depth_cov",
                  round(float(m.mean()), 4), "depth_med",
                  round(float(np.nanmedian(it["gt_depth"][m])), 2),
                  flush=True)
        torch.manual_seed(1234)
        head = CandHead(torch, 32)
        losses, dl = train_arm_ms(head, items, 0.5, 3, torch)
        print("SMOKE train", losses, dl, flush=True)
        # depth 렌더 기울기가 offset으로 흐르는지 확인
        gs, feat, cand_t = make_gs(items[0], SPEC_HEAD, torch)
        d = head.apply(gs, feat, cand_t, 0.25, 0.25)
        pred_d, _ = render_depth(gs, torch)
        pred_d.mean().backward()
        print("SMOKE depth grad norm",
              float(head.net[-1].weight.grad.norm()), flush=True)
        print("SMOKE_DONE", flush=True)
        return

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    summary = {"variants": {}, "steps": args.steps,
               "recipe": "MapSplat novel-view log-depth loss transplant",
               "ref": {"snap_far": 0.6061, "mainline": 0.6041}}
    def save():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    t0 = time.perf_counter()
    train_items = collect(da3, torch, dino, TRAIN_RUNS, True)
    cov = float(np.mean([it["gt_depth_mask"].mean()
                         for it in train_items]))
    print("train items", len(train_items), "depth_cov_mean",
          round(cov, 4), "collect_s", round(time.perf_counter() - t0, 1),
          flush=True)
    summary["depth_cov_mean"] = round(cov, 4)
    heads = {}
    for name in [n for n in args.arms.split(",") if n in ARMS]:
        torch.manual_seed(1234)
        head = CandHead(torch, 32)
        t0 = time.perf_counter()
        losses, dl = train_arm_ms(head, train_items, ARMS[name],
                                  args.steps, torch)
        torch.save(head.net.state_dict(),
                   os.path.join(args.out, f"head_{name}.pt"))
        heads[name] = (head, losses, dl, time.perf_counter() - t0)
        print("trained", name, flush=True)
    del train_items
    torch.cuda.empty_cache()
    eval_items = collect(da3, torch, dino, [(EVAL_RUN, KEYS)], False)
    images = {}
    for name, (head, losses, dl, train_s) in heads.items():
        renders, ms = [], []
        for item in eval_items:
            t1 = time.perf_counter()
            gs, feat, cand_t = make_gs(item, SPEC_HEAD, torch)
            with torch.no_grad():
                head.apply(gs, feat, cand_t, 0.25, 0.25)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t1) * 1000)
            del gs, feat, cand_t
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["sidecar"] = sidecar_diag(imgs, gts)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        m["train_s"] = round(train_s, 1)
        m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
        m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
        if dl:
            m["logdepth_first100"] = round(
                statistics.mean(dl[:100]), 5)
            m["logdepth_last100"] = round(statistics.mean(dl[-100:]), 5)
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"], "sidecar",
              m["sidecar"]["mae"], flush=True)
        save()
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main mapsplat-head {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    ranked = sorted(images, key=lambda n: -summary["variants"][n]
                    ["ssim_mean"])
    for name in list(dict.fromkeys(["control_rgb"] + ranked[:2]))[:3]:
        if name not in images:
            continue
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main mapsplat-head {name} frame {INDICES[n]}",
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
