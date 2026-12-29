#!/usr/bin/env python3
"""서브1 G안 깊이 기반 엣지 가중 손실 (2026-12-29 Lee 승인, Gemini 제안).

단일 변수: 깊이1920+alpha0 레시피에서 픽셀 L1 손실 가중치만 변경.
GT 시점 렌더 깊이 지도의 불연속 영역(|Δlog z|>0.10, 3x3 팽창)에
가중치 2배, 그 외 1배. 나머지는 기준선과 동일.
"""
import argparse, copy, json, math, os, statistics, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_depth1920 as D
import geo_depth_g_clear_sweep as S
import geo_depth_head as H
import geo_depth_g_mix_retrain as M
from geo_3dgs_render import gt_camera
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch

OUT = D.OUT
TW, TH = S.TW, S.TH
EDGE_FACTOR = 2.0
LOGZ_THRESH = 0.10


def depth_edge_weight(gs, vm, kk, torch):
    """현재 가우시안 깊이를 GT 시점으로 렌더해 불연속 가중 지도 반환.
    기울기 없음. 반환 shape (1, TH, TW), 값 1 또는 EDGE_FACTOR."""
    from gsplat import rasterization
    with torch.no_grad():
        means, quats, scales, opac, _colors = gs.tensors()
        viewmat = vm[0].double().cpu().numpy()
        rot = viewmat[:3, :3]
        cam_pos = -rot.T @ viewmat[:3, 3]
        depth = (means.double().cpu().numpy() - cam_pos) @ rot[2]
        colors4 = torch.zeros((len(means), 4), device="cuda")
        colors4[:, 3] = torch.tensor(depth.astype(np.float32),
                                     device="cuda")
        renders, alphas, _ = rasterization(
            means.detach(), quats.detach(), scales.detach(),
            opac.detach(), colors4, vm, kk, TW, TH,
            near_plane=0.1, far_plane=200.0)
        alpha = alphas[..., 0]
        z = renders[..., 3] / alpha.clamp_min(1e-4)
        valid = (alpha > 0.05) & (z > 0.1)
        logz = torch.log(z.clamp_min(0.1))
        gx = torch.zeros_like(logz)
        gy = torch.zeros_like(logz)
        gx[:, :, 1:] = (logz[:, :, 1:] - logz[:, :, :-1]).abs()
        gx[:, :, :-1] = torch.maximum(gx[:, :, :-1], gx[:, :, 1:])
        gy[:, 1:] = (logz[:, 1:] - logz[:, :-1]).abs()
        gy[:, :-1] = torch.maximum(gy[:, :-1], gy[:, 1:])
        edge = ((torch.maximum(gx, gy) > LOGZ_THRESH) & valid).float()
        edge = torch.nn.functional.max_pool2d(
            edge[:, None], 3, stride=1, padding=1)[:, 0]
        w = 1.0 + (EDGE_FACTOR - 1.0) * edge
        frac = float(edge.mean().detach())
    return w, frac


def train_arm_depth_edge(name, head, pool, torch, steps=800,
                         lr0=1e-3, lr1=1e-4, edge_w=8.0, alpha_w=0.0,
                         augment=True):
    """S.train_arm과 동일하되 픽셀 L1에 깊이 불연속 가중 적용."""
    rng = np.random.default_rng(1)
    schedule = [(int(rng.integers(len(pool))),
                 int(rng.choice(M.PAST_CHOICES, p=M.PAST_PROBS)))
                for _ in range(steps)]
    opt = torch.optim.Adam(head.net.parameters(), lr=lr0)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    head.net.train()
    losses, edge_fracs = [], []
    t0 = time.time()
    for step, (fi, n) in enumerate(schedule, 1):
        lr = lr1 + 0.5 * (lr0 - lr1) * (
            1 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
        for gp in opt.param_groups:
            gp["lr"] = lr
        run, idx = pool[fi]
        cur = S.load_frame(run, idx)
        item = S.merge_var(cur, S.past_list(run, idx, n),
                           op=0.3 if n == 8 else 1.0)
        if augment:
            item = copy.deepcopy(item)
            g = item["g"]
            gain = rng.uniform(0.85, 1.15, 3).astype(np.float32)
            g["colors"] = np.clip(g["colors"] * gain, 0, 1)
            keep = rng.random(len(g["means"])) > 0.15
            for key in g:
                g[key] = g[key][keep]
            item["feat"] = item["feat"][keep]
        gs, feat = H.make_gs(item, "offset", torch)
        if getattr(head, "in_dim", 32) == 36:
            feat = torch.cat([feat, torch.tensor(
                S.extra_feat(item["g"]["means"]), device="cuda")], dim=1)
        ds = []
        for s in range(0, len(feat), M.CHUNK):
            f = feat[s:s + M.CHUNK]
            ds.append(torch.utils.checkpoint.checkpoint(
                lambda x: head.net(x), f, use_reentrant=False))
        d = torch.cat(ds)
        gs.log_scales = gs.log_scales0 + torch.tanh(d[:, 0:1]) * head.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
        gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * head.offset_amp
        gs.col_logit = gs.col_logit0 + torch.tanh(d[:, 5:8]) * head.color_amp
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        w, frac = depth_edge_weight(gs, vm, kk, torch)
        edge_fracs.append(frac)
        wm = w * mask
        l1 = ((rgb - tgt).abs().mean(-1) * wm).sum() / wm.sum()
        l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
        loss = l1 + edge_w * grad_loss(rgb, tgt, mask) + alpha_w * l_alpha
        loss = loss + 0.01 * (torch.tanh(d[:, 2:5]) ** 2).mean()
        loss = loss + 0.01 * (torch.tanh(d[:, 5:8]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print(name, "step", step,
                  round(statistics.mean(losses[-100:]), 5),
                  "edge_frac", round(statistics.mean(edge_fracs[-100:]), 4),
                  round(time.time() - t0), "s", flush=True)
        del item, gs, feat, rgb, alpha, d, w
        torch.cuda.empty_cache()
    head.net.eval()
    torch.save(head.net.state_dict(), os.path.join(OUT, f"{name}.pt"))
    return {"steps": steps, "lr": f"{lr0}->{lr1}", "edge_w": edge_w,
            "alpha_w": alpha_w, "pool": len(pool),
            "depth_edge_factor": EDGE_FACTOR,
            "depth_logz_thresh": LOGZ_THRESH,
            "edge_frac_mean": round(statistics.mean(edge_fracs), 4),
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "train_sec": round(time.time() - t0, 1)}


def stage_train(seed):
    data = D.setup_main()
    torch = D.R.init_dino(data)
    pool = D.pool1301(data)
    name = f"depth1920_alpha0_dedge2_s{seed}"
    if os.path.exists(os.path.join(OUT, name + ".pt")):
        print("skip trained", name, flush=True)
        return
    S.OUT = OUT
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    head = S.make_head(torch, weights=D.BODY_W, in_dim=36)
    orig = np.random.default_rng
    np.random.default_rng = lambda s=None: orig(1000 + seed)
    try:
        info = train_arm_depth_edge(name, head, pool, torch, steps=800)
    finally:
        np.random.default_rng = orig
    info["seed"] = seed
    info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    info["wall_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, f"train_info_{name}.json"), "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(name, "done", json.dumps(info), flush=True)


def stage_eval():
    specs = {}
    for s in (0, 1, 2):
        for hk in (f"depth1920_alpha0_s{s}",
                   f"depth1920_alpha0_dedge2_s{s}"):
            specs[hk + "_scale090"] = {"head": hk, "n": 4, "scale": 0.9}
            specs[hk + "_scale08"] = {"head": hk, "n": 4, "scale": 0.8}

    def extra(torch):
        heads = {}
        for s in (0, 1, 2):
            for hk in (f"depth1920_alpha0_s{s}",
                       f"depth1920_alpha0_dedge2_s{s}"):
                heads[hk] = D.F.load36(
                    torch, os.path.join(OUT, hk + ".pt"))
        return heads

    D.stage_eval([0], tag="eval_depth_edge_loss", specs=specs,
                 heads_extra=extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("train", "eval"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.stage == "train":
        stage_train(args.seed)
    else:
        stage_eval()
