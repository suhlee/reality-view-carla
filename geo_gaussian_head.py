#!/usr/bin/env python3
"""메인 트랙: 가우시안 헤드 학습 (2026-12-22).

천장 측정(오라클 0.7986, 규칙 0.5876, 관측 최적화 무이득) 후속.
점별 특징(위치·거리·색·기본 크기)에서 크기 배율과 불투명도
오프셋을 예측하는 작은 MLP 헤드를 학습한다. 위치·색은 고정.
학습 구간(town15+town12)과 평가 구간(town10_day)을 분리하고,
손실에는 자차 마스크를 적용한다(자차 영역은 그리지 않는다).
초기 출력 0이라 시작점은 규칙 기반 2번 설정과 동일하다.
gsplat(Apache-2.0)만 쓴다.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from geo_3dgs_render import build_gaussians, gt_camera
from geo_ego_separated import (composite_ego_opaque, ego_pixel_mask,
                               filter_ego_points)
from geo_flicker import label_frame
from geo_gaussian_ceiling import (INDICES, KEYS, KEY_POS, Gaussians,
                                  evaluate_sequence, grad_loss,
                                  render_gt_view, render_torch)
from geo_video import _load_gt, _load_meta

TRAIN_RUNS = [("geo-nosem-data/town15_clear", list(range(40, 461, 20))),
              ("geo-nosem-data/town12_clear", list(range(10, 71, 10)))]
EVAL_RUN = "geo-night-ped-data/town10_day"
TW, TH = 512, 288


def features(means, colors, scales):
    dist = np.linalg.norm(means, axis=1, keepdims=True)
    f = np.concatenate([
        means / np.array([15.0, 15.0, 3.0], np.float32),
        dist / 20.0,
        colors.astype(np.float32) / 255.0,
        np.log(np.maximum(scales, 1e-4)),
        (means[:, 2:3] < 0.3).astype(np.float32),
    ], axis=1)
    return f.astype(np.float32)


class Head:
    def __init__(self, torch, color=False, scale_amp=0.7, op_amp=2.0):
        self.scale_amp, self.op_amp = scale_amp, op_amp
        self.torch = torch
        self.color = color
        out = 5 if color else 2
        self.net = torch.nn.Sequential(
            torch.nn.Linear(11, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, out)).cuda()
        with torch.no_grad():
            self.net[-1].weight.zero_(); self.net[-1].bias.zero_()

    def apply(self, gs, feat):
        torch = self.torch
        d = self.net(feat)
        # Parameter로 감싸면 기울기가 끊긴다. 일반 텐서로 둔다.
        gs.log_scales = gs.log_scales0 + torch.tanh(d[:, 0:1]) * self.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * self.op_amp
        if self.color:
            gs.col_logit = gs.col_logit0 + torch.tanh(d[:, 2:5]) * 1.0
        return d


def collect(cache, run, indices):
    out = []
    for i in indices:
        pts, cols = filter_ego_points(
            *cache.collect_gpu(ROOT, run, i, offsets=(0,)))
        pts = pts.detach().cpu().numpy() if hasattr(pts, "detach") else pts
        cols = cols.detach().cpu().numpy() if hasattr(cols, "detach") else cols
        g = build_gaussians(pts.astype(np.float32),
                            np.clip(cols, 0, 255).astype(np.uint8),
                            scale_mode="iso_dist", opacity=0.15,
                            dist_coef=0.009, max_gaussians=1500000)
        out.append((g, _load_gt(ROOT, run, i)))
        print("collected", run, i, len(g["means"]), flush=True)
    return out


def make_gs(g, torch):
    gs = Gaussians.__new__(Gaussians)
    gs.torch = torch
    gs.means0 = torch.tensor(g["means"], device="cuda")
    gs.means = torch.nn.Parameter(gs.means0.clone())
    gs.log_scales = torch.nn.Parameter(torch.tensor(
        np.log(np.maximum(g["scales"], 1e-4)), device="cuda"))
    gs.quats = torch.nn.Parameter(torch.tensor(g["quats"], device="cuda"))
    op = np.clip(g["opacities"], 1e-4, 1 - 1e-4)
    gs.op_logit = torch.nn.Parameter(torch.tensor(
        np.log(op / (1 - op)).astype(np.float32), device="cuda"))
    col = np.clip(g["colors"], 1e-4, 1 - 1e-4)
    gs.col_logit = torch.nn.Parameter(torch.tensor(
        np.log(col / (1 - col)).astype(np.float32), device="cuda"))
    gs.n = len(g["means"])
    gs.log_scales0 = gs.log_scales.detach().clone()
    gs.op_logit0 = gs.op_logit.detach().clone()
    gs.col_logit0 = gs.col_logit.detach().clone()
    feat = torch.tensor(features(g["means"], (g["colors"] * 255), g["scales"]),
                        device="cuda")
    return gs, feat


def train(head, data, steps, torch, lr=1e-3, grad_w=0.5):
    opt = torch.optim.Adam(head.net.parameters(), lr=lr)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    rng = np.random.default_rng(0)
    losses = []
    for step in range(1, steps + 1):
        g, gt = data[rng.integers(len(data))]
        gs, feat = make_gs(g, torch)
        head.apply(gs, feat)
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(gt).resize((TW, TH))).astype(np.float32)
            / 255.0, device="cuda")[None]
        m = mask
        l1 = ((rgb - tgt).abs().mean(-1) * m).sum() / m.sum()
        l_alpha = ((1.0 - alpha) * m).sum() / m.sum()
        loss = l1 + grad_w * grad_loss(rgb, tgt, m) + 0.05 * l_alpha
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0:
            print("step", step, "loss", round(statistics.mean(losses[-50:]), 5),
                  flush=True)
        del gs, feat, rgb, alpha
        torch.cuda.empty_cache()
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--color-steps", type=int, default=300)
    ap.add_argument("--scale-amp", type=float, default=0.7)
    ap.add_argument("--op-amp", type=float, default=2.0)
    ap.add_argument("--grad-w", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)

    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    train_data = []
    for run, idx in TRAIN_RUNS:
        train_data += collect(cache, run, idx)
    eval_data = collect(cache, EVAL_RUN, KEYS)
    cache.clear(); torch.cuda.empty_cache()

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    summary = {"train_frames": len(train_data), "steps": args.steps,
               "variants": {}}
    images = {}

    def evaluate(name, head=None):
        renders, ms = [], []
        for g, gt in eval_data:
            t0 = time.perf_counter()
            gs, feat = make_gs(g, torch)
            if head is not None:
                with torch.no_grad():
                    head.apply(gs, feat)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat; torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        summary["variants"][name] = m
        images[name] = imgs
        return m

    evaluate("rule")
    head = Head(torch, scale_amp=args.scale_amp, op_amp=args.op_amp)
    losses = train(head, train_data, args.steps, torch, lr=args.lr, grad_w=args.grad_w)
    summary["loss_first50"] = round(statistics.mean(losses[:50]), 5)
    summary["loss_last50"] = round(statistics.mean(losses[-50:]), 5)
    evaluate("head_size_opacity", head)
    torch.save(head.net.state_dict(),
               os.path.join(args.out, "head_size_opacity.pt"))

    if args.color_steps > 0:
        head2 = Head(torch, color=True, scale_amp=args.scale_amp, op_amp=args.op_amp)
        with torch.no_grad():
            head2.net[0].load_state_dict(head.net[0].state_dict())
            head2.net[2].load_state_dict(head.net[2].state_dict())
            head2.net[4].weight[:2] = head.net[4].weight
            head2.net[4].bias[:2] = head.net[4].bias
        losses2 = train(head2, train_data, args.color_steps, torch, lr=5e-4)
        summary["color_loss_last50"] = round(statistics.mean(losses2[-50:]), 5)
        evaluate("head_size_opacity_color", head2)
        torch.save(head2.net.state_dict(),
                   os.path.join(args.out, "head_size_opacity_color.pt"))

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}), flush=True)

    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main gaussian-head {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name, imgs in images.items():
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"main head {name} frame {INDICES[n]}",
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
