#!/usr/bin/env python3
"""메인 트랙: 픽셀별 광선 임베딩 + 깊이 헤드 미세조정 (2026-12-22 후속).

층별 토큰(로그 148)은 깊이 log MAE를 1.20->0.24로 줄였지만 화면
0.44로 게이트 실패였다. 남은 가설 두 가지를 같은 조건으로 검토한다.

1) 광선 임베딩: 토큰은 전역 신호라 패치마다 다른 어안 왜곡 방향을
   알려주지 못한다. 패치 중심 광선 방향을 MLP로 768차원에 올려
   패치 토큰에 더한다. 마지막 층 0 초기화라 시작점은 직접 입력과
   정확히 같다(초기 섭동 0).
   - ray_local_input: 카메라 로컬 광선+theta, 입력(0층 앞)에만
   - ray_ego_all12: 자차 좌표계 광선+theta+카메라 위치, 12층 전부
     (층별 게이트 스칼라 학습)
   - ray_ego_all12+층별 토큰(카메라별): 보완 관계 확인
2) 깊이 헤드 미세조정: DualDPT 헤드 15.4M 중 보조(ray) 가지를
   빼고 본선만 학습률 1e-5로 연다. 백본은 얼린다.
   - head_ft 단독 / head_ft+광선 / head_ft+층별 토큰

공통: 어안 4장 동시 644x364 직접 입력, 펼치기 없음, 깊이는 광선
거리 해석, 지면 앵커 배율, 신뢰도 스윕은 최고 조건에서.
학습 town15+town12 140장, 깊이 평가 town10_rain 20장, 화면
town10_day 표시 50장 분리, 자차 분리, 1000스텝 동일.
게이트 베이스 0.5753+0.01, 엣지 유지 80% 이상, 커버리지 0.85 이상.
학습 파일은 서버에만, GitHub 제외.
"""
import argparse, json, os, random, statistics, subprocess, sys, time
from functools import partial
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_da3_fisheye_token as base
import geo_da3_layer_token as layer
from geo_da3_fisheye_token import (BASE, H_IN, INDICES, NEEDED, RUN,
                                   W_IN, collect, depth_loss, evaluate,
                                   load_frame)
from da3_depth import CAMERAS, RIG, camera_axes, fisheye_rays
from geo_flicker import label_frame
from geo_video import _load_gt, _load_meta

PATCH = 14
PW, PH = W_IN // PATCH, H_IN // PATCH          # 46 x 26
N_PATCH = PW * PH                              # 1196


def ray_features(kind):
    """패치 중심 광선 특징 (4, N_PATCH, F)."""
    # 패치 중심 픽셀 좌표에서 등거리 어안 광선 계산
    us = (np.arange(PW) + 0.5) * PATCH
    vs = (np.arange(PH) + 0.5) * PATCH
    uu, vv = np.meshgrid(us, vs)
    # fisheye_rays와 같은 규약으로 중심 좌표만 다시 계산
    import math
    f_px = (H_IN / 2.0) / math.radians(95.0)
    du, dv = uu - W_IN / 2.0, H_IN / 2.0 - vv
    rho = np.hypot(du, dv)
    theta = rho / f_px
    sin_t = np.sin(theta)
    a = np.where(rho > 1e-9, sin_t * du / np.maximum(rho, 1e-9), 0)
    b = np.where(rho > 1e-9, sin_t * dv / np.maximum(rho, 1e-9), 0)
    local = np.stack([np.cos(theta), a, b], axis=-1)   # f,r,u
    feats = []
    for cam in CAMERAS:
        f, r, u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        ego = (local[..., 0:1] * f + local[..., 1:2] * r
               + local[..., 2:3] * u)
        pos = np.array(RIG[cam]["pos"], np.float32) / 2.4
        if kind == "local":
            feat = np.concatenate(
                [local, (theta / math.radians(95.0))[..., None]], axis=-1)
        else:
            feat = np.concatenate(
                [ego, local,
                 (theta / math.radians(95.0))[..., None],
                 np.broadcast_to(pos, ego.shape)], axis=-1)
        feats.append(feat.reshape(N_PATCH, -1).astype(np.float32))
    return np.stack(feats)


class RayEmbed:
    """패치 토큰에 광선 임베딩을 더한다. 마지막 층 0 초기화."""

    def __init__(self, blocks, kind, layers, torch, seed=0):
        self.torch = torch
        self.layers = layers
        feats = ray_features(kind)
        self.feats = torch.tensor(feats, device="cuda")      # (4,P,F)
        torch.manual_seed(seed)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(feats.shape[-1], 256), torch.nn.GELU(),
            torch.nn.Linear(256, layer.EMBED)).cuda()
        with torch.no_grad():
            self.mlp[-1].weight.zero_(); self.mlp[-1].bias.zero_()
        self.gates = {i: torch.nn.Parameter(
            torch.ones(1, device="cuda")) for i in layers}
        self._orig = {}
        for i in layers:
            blk = blocks[i]
            self._orig[i] = blk.forward
            blk.forward = partial(self._forward, i, blk.forward)

    def parameters(self):
        return list(self.mlp.parameters()) + list(self.gates.values())

    def _emb(self):
        return self.mlp(self.feats)                          # (4,P,768)

    def _forward(self, i, forward, x, pos=None, attn_mask=None):
        emb = self._emb() * self.gates[i]
        if x.shape[0] == 4:          # local: 행=카메라, 토큰0=CLS
            x = self.torch.cat([x[:, :1], x[:, 1:1 + N_PATCH] + emb,
                           x[:, 1 + N_PATCH:]], dim=1) \
                if x.shape[1] > 1 + N_PATCH else \
                self.torch.cat([x[:, :1], x[:, 1:] + emb], dim=1)
        else:                        # global: 행=장면, 카메라 구간 반복
            parts = []
            for c in range(4):
                seg = x[:, c * (1 + N_PATCH):(c + 1) * (1 + N_PATCH)]
                parts.append(self.torch.cat(
                    [seg[:, :1], seg[:, 1:] + emb[c:c + 1]], dim=1))
            rest = x[:, 4 * (1 + N_PATCH):]
            x = self.torch.cat(parts + [rest], dim=1) if rest.shape[1] \
                else self.torch.cat(parts, dim=1)
        return forward(x, pos=pos, attn_mask=attn_mask)

    def restore(self, blocks):
        for i, fwd in self._orig.items():
            blocks[i].forward = fwd

    def state(self):
        return {"mlp": {k: v.detach().cpu()
                        for k, v in self.mlp.state_dict().items()},
                "gates": {str(i): float(g.detach())
                          for i, g in self.gates.items()}}


class RayHeadNet(layer.LayerNet):
    def forward_layer(self, x, backbone_grad=True):
        if backbone_grad:
            feats, _ = self.net.backbone(x)
        else:
            with self.torch.no_grad():
                feats, _ = self.net.backbone(x)
            feats = [(f[0].detach(), f[1].detach()) for f in feats]
        out = self.net._process_depth_head(feats, H_IN, W_IN)
        return out["depth"][0], out["depth_conf"][0]


def head_params(net):
    """DualDPT 본선만 (보조 ray 가지 제외)."""
    out, names = [], []
    for name, p in net.net.head.named_parameters():
        if "_aux" in name:
            continue
        out.append(p); names.append(name)
    return out, names


def train_variant(net, name, spec, steps, train_frames, out_dir):
    torch = net.torch
    torch.manual_seed(0); random.seed(0)
    groups, modules = [], []
    backbone_grad = True
    if spec.get("layer_tokens"):
        lt = layer.LayerTokens(net.blocks, list(range(12)), 64, True,
                               torch)
        modules.append(lt)
        groups.append({"params": lt.parameters(), "lr": 3e-4,
                       "weight_decay": 0.0})
    if spec.get("ray"):
        ray = RayEmbed(net.blocks, spec["ray_kind"], spec["ray_layers"],
                       torch)
        modules.append(ray)
        groups.append({"params": ray.parameters(), "lr": spec["ray_lr"],
                       "weight_decay": 0.0})
    head_state0 = None
    if spec.get("head_ft"):
        params, names = head_params(net)
        for p in params:
            p.requires_grad_(True)
        head_state0 = {k: v.detach().cpu().clone()
                       for k, v in net.net.head.state_dict().items()}
        groups.append({"params": params, "lr": spec["head_lr"],
                       "weight_decay": 0.01})
        backbone_grad = bool(spec.get("ray") or spec.get("layer_tokens"))
        print(name, "head trainable params",
              sum(p.numel() for p in params), flush=True)
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    order = train_frames[:]; random.shuffle(order)
    losses, t0, ckpts = [], time.time(), {}
    net.net.train()
    for step in range(1, steps + 1):
        fd = order[(step - 1) % len(order)]
        x, gt = load_frame(fd, torch, with_gt=True)
        pred, _ = net.forward_layer(x, backbone_grad=backbone_grad)
        loss = depth_loss(pred, gt, torch, spec.get("grad_w", 0.0))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in groups for p in g["params"]], 1.0)
        opt.step(); sched.step(); losses.append(float(loss))
        if step in (200, 500):
            ckpts[step] = True
        if step % 100 == 0:
            print(name, "step", step, "loss",
                  round(statistics.mean(losses[-100:]), 4),
                  "peakMiB", torch.cuda.max_memory_allocated() // 1048576,
                  "s", round(time.time() - t0), flush=True)
    info = {"loss_first100": round(statistics.mean(losses[:100]), 4),
            "loss_last100": round(statistics.mean(losses[-100:]), 4),
            "train_s": round(time.time() - t0, 1),
            "trainable_params": int(sum(p.numel() for g in groups
                                        for p in g["params"]))}
    # 학습 파일 저장 (서버에만)
    save = {}
    for mod in modules:
        if isinstance(mod, RayEmbed):
            save["ray"] = mod.state()
            info["ray_gates"] = save["ray"]["gates"]
        else:
            save["layer_tokens"] = {str(i): p.detach().cpu()
                                    for i, p in mod.params.items()}
    if head_state0 is not None:
        save["head"] = {k: v.detach().cpu()
                        for k, v in net.net.head.state_dict().items()}
    torch.save(save, os.path.join(out_dir, f"weights_{name}.pt"))

    def cleanup():
        for mod in modules:
            mod.restore(net.blocks)
        if head_state0 is not None:
            net.net.head.load_state_dict(head_state0)
            for p in net.net.head.parameters():
                p.requires_grad_(False)
    return info, cleanup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--variants", default=(
        "ray_local_input,ray_ego_all12,ray_ego_layer,head_ft,"
        "head_ray,head_layer"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("splat warmup", base.warmup_splat_kernel(), flush=True)
    for idx in NEEDED:
        base.META[idx] = base.load_meta(
            os.path.join(ROOT, RUN, f"frame_{idx:06d}"))
        for cam in CAMERAS:
            base.RGB[(idx, cam)] = np.asarray(Image.open(os.path.join(
                ROOT, RUN, f"frame_{idx:06d}", f"{cam}.png"))
                .convert("RGB").resize((base.TW, base.TH), Image.BILINEAR))
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]

    def frames(run, lo, hi, stride):
        b = os.path.join(ROOT, "geo-nosem-data", run)
        return [os.path.join(b, f"frame_{i:06d}")
                for i in range(lo, hi, stride)
                if os.path.isdir(os.path.join(b, f"frame_{i:06d}"))]
    train_frames = frames("town15_clear", 0, 500, 5) + \
        frames("town12_clear", 0, 80, 2)
    eval_frames = frames("town10_rain", 0, 500, 25)
    print("train", len(train_frames), "eval_depth", len(eval_frames),
          flush=True)

    net = RayHeadNet()
    print("load_s", net.load_s, flush=True)
    summary = {"base": BASE, "steps": args.steps,
               "train_frames": len(train_frames), "variants": {}}
    images = {}

    def run_variant(name, extra=None):
        cache, infer_ms = layer.predict_screen_layer(net)
        scales = [cache[i]["scale"] for i in NEEDED]
        kp, cms = collect(cache, 1.0, "a04")
        m, imgs = evaluate(name, kp, cms, infer_ms, gts, metas,
                           "scale30_tol15", 0.5)
        m["depth_eval"] = layer.eval_depth_layer(net, eval_frames)
        m["scale_median"] = round(float(np.median(scales)), 4)
        m["scale_iqr"] = round(float(np.percentile(scales, 75)
                                     - np.percentile(scales, 25)), 4)
        if extra:
            m.update(extra)
        summary["variants"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return cache, m

    run_variant("direct_none")
    specs = {
        "ray_local_input": dict(ray=True, ray_kind="local",
                                ray_layers=[0], ray_lr=1e-3),
        "ray_ego_all12": dict(ray=True, ray_kind="ego",
                              ray_layers=list(range(12)), ray_lr=1e-3),
        "ray_ego_layer": dict(ray=True, ray_kind="ego",
                              ray_layers=list(range(12)), ray_lr=1e-3,
                              layer_tokens=True),
        "head_ft": dict(head_ft=True, head_lr=1e-5),
        "head_ray": dict(head_ft=True, head_lr=1e-5, ray=True,
                         ray_kind="ego", ray_layers=list(range(12)),
                         ray_lr=1e-3),
        "head_layer": dict(head_ft=True, head_lr=1e-5,
                           layer_tokens=True),
    }
    best_cache, best_name = None, None
    for name in args.variants.split(","):
        spec = specs[name]
        info, cleanup = train_variant(net, name, spec, args.steps,
                                      train_frames, args.out)
        cache, m = run_variant(name, {**{k: v for k, v in spec.items()
                                         if k != "ray_layers"}, **info})
        cleanup()
        if best_name is None or m["ssim_mean"] > \
                summary["variants"][best_name]["ssim_mean"]:
            best_cache, best_name = cache, name

    infer_ms = summary["variants"][best_name]["infer_ms"]
    for conf_keep, splat, accum, alpha in [
            (1.0, "scale40_tol30", "a04", 0.5),
            (1.0, "scale50_tol40", "a04", 0.5),
            (1.0, "scale60_tol50", "a08", 0.35),
            (1.0, "scale30_tol15", "cur", 0.5),
            (1.0, "scale30_tol15", "a08", 0.5),
            (1.0, "scale30_tol15", "a04", 0.35),
            (1.0, "scale40_tol30", "a08", 0.35),
            (0.65, "scale30_tol15", "a04", 0.5),
            (0.5, "scale40_tol30", "a08", 0.35),
            (0.8, "scale30_tol15", "a04", 0.5)]:
        name = f"{best_name}_conf{conf_keep}_{splat}_{accum}_ema{alpha}"
        kp, cms = collect(best_cache, conf_keep, accum)
        m, imgs = evaluate(name, kp, cms, infer_ms, gts, metas,
                           splat, alpha)
        summary["variants"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

    summary["best"] = max(summary["variants"],
                          key=lambda k: summary["variants"][k]["ssim_mean"])
    summary["best_trained"] = best_name
    summary["peak_vram_mib"] = int(
        net.torch.cuda.max_memory_allocated() // 1048576)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v["ssim_mean"] for k, v in
                                 summary["variants"].items()}), flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name in ["direct_none", best_name, summary["best"]]:
        if name in images and name not in [r[0] for r in rows]:
            m = summary["variants"][name]
            rows.append((name, label_frame(
                gts[mid], images[name][mid],
                f"main da3-ray-head {name} SSIM {m['ssim_mean']} "
                f"edge {m['edge_f1']} cov {m['coverage_mean']}",
                smoothing="ego_separated")))
    Image.fromarray(np.vstack([r[1] for r in rows])).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name in {best_name, summary["best"]}:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main da3-ray-head {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"), "-c:v",
                        "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(args.out, f"gt_vs_{name}.mp4")],
                       check=True, capture_output=True)
    print("DONE best", summary["best"], flush=True)


if __name__ == "__main__":
    main()
