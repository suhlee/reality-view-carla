#!/usr/bin/env python3
"""AC redesign re-experiment (sub2): Pixel MeanFlow Hourglass DiT, reduced self-implementation.

Redesign vs 2027-01-02 collapsed AC probe (eval15 0.2696, hole_mae ~47.5):
- effective batch 16 (micro 8 x accum 2), was batch 4
- lr probe (5e-4/1e-3/2e-3, 40 flow-matching steps each on deepcopy) -> pick lr
- stage0: 8-scene overfit gate, fixed noise/t, 300 steps; drop <70% => NO main training
- stage1: flow matching 6000 steps (r=t), stage2: MeanFlow 6000 steps (r<t)
- exact JVP for MeanFlow identity target (torch.func.jvp, no finite-diff)
- pseudo-Huber velocity loss (masked repair), x-prediction hole L1 auxiliary
- warmup + cosine LR per stage, grad clip 1.0, EMA 0.998 (eval raw + EMA)
- InfoNCE separated: own projection head, positive = same-scene noise-augmented
  pooled branch token, in-batch negatives; logged separately, weight 0.05
  (previous probe wrongly pulled correct tokens toward far-scene tokens)
- branch CNNs get GroupNorm + no-bias convs (geometry cosine was 0.99998)
- diagnostic gate: branch far-cosine >=0.99 abort, target <=0.95; attention
  entropy, branch grad norms logged
- correct MeanFlow convention: z_t=(1-t)x + t*noise, x in [-1,1],
  u = average velocity, x_hat = z_t - t*u(z_t,0,t); 1-step from t=1
- 384x216 only; 512/768 expansion allowed only after 384 hole_l1<0.05 AND
  eval15 SSIM>0.55 (recorded in summary, not auto-run)
- gate eval15 SSIM 0.6888, edge retention >=80%, fusion>remove AND >far-shuffle
- no_feather/no_harmonic, observed fixed, hole+boundary(dilate9) only,
  ego mask absent in cache (ego not separated, labelled), semantic diagnostic
  only, instance/actor-box BLOCKED, pcache 768x432 not native1920,
  official MeanFlow weights/code unverified - no claim, no external code/weights
"""
import argparse, copy, json, math, os, subprocess, sys, time
import numpy as np

PCACHE = "/mnt/hdd/suhlee/v-orv-probe-20261231/probe3_parallel/pcache"
GH, GW = 216, 384
AH, AW = 54, 96
DIM = 192
MICRO, ACCUM = 8, 2          # effective batch 16
BR = ["raw", "geometry", "semantic", "plucker", "dino"]

def load_cache():
    with open(os.path.join(PCACHE, "DONE.json")) as f:
        pids = json.load(f)["pids"]
    assert len(pids) == 665, len(pids)
    mm = {}
    spec = {"base": ((432, 768, 3), np.uint8), "gt": ((432, 768, 3), np.uint8),
            "hole": ((432, 768), np.bool_),
            "rgb_small": ((4, 144, 256, 3), np.uint8),
            "depth_small": ((4, 144, 256), np.float16),
            "sem_idx": ((4, 72, 128), np.uint8),
            "cam_pose": ((4, 5), np.float32)}
    for name, (tail, dt) in spec.items():
        mm[name] = np.lib.format.open_memmap(os.path.join(PCACHE, name + ".npy"),
                                             mode="r", dtype=dt, shape=(665,) + tail)
    dino = np.lib.format.open_memmap(os.path.join(PCACHE, "dino_tok.npy"),
        mode="r", dtype=np.float16, shape=(665, 4, 8, 14, 384))
    return pids, mm, dino

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", choices=["on", "off"], required=True)
    ap.add_argument("--stage1-steps", type=int, default=6000)
    ap.add_argument("--stage2-steps", type=int, default=6000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--resume-stage1", default=None)
    ap.add_argument("--base-lr", type=float, default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch, torch.nn as nn, torch.nn.functional as F
    # forward-AD (JVP) unsupported by flash/efficient SDPA: force math backend
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free={free/1048576:.0f}MiB total={total/1048576:.0f}MiB "
          f"free_frac={free/total:.3f} rule>=0.30", flush=True)
    if free < 0.30 * total:
        print("VRAM_RULE_WAIT free<30%, abort start", flush=True); return 4
    dev = "cuda"
    pids, mm, dino = load_cache()
    t_start = time.time()

    def batch(idxs, src=None):
        src = src if src is not None else idxs
        b = {}
        b["base"] = torch.as_tensor(np.stack([np.asarray(mm["base"][i]) for i in idxs]), device=dev).float() / 255.
        b["gt"] = torch.as_tensor(np.stack([np.asarray(mm["gt"][i]) for i in idxs]), device=dev).float() / 255.
        b["hole"] = torch.as_tensor(np.stack([np.asarray(mm["hole"][i]) for i in idxs]), device=dev)
        rgb = np.stack([np.asarray(mm["rgb_small"][i]) for i in src])
        b["rgb"] = torch.as_tensor(rgb, device=dev).float().permute(0, 1, 4, 2, 3).reshape(len(idxs), 12, 144, 256) / 127.5 - 1
        dep = np.stack([np.asarray(mm["depth_small"][i], np.float32) for i in src])
        # depth_small is already normalized [0,1] (measured mean0.67 std0.31);
        # previous probe divided by 50 again, killing the depth signal
        b["depth"] = torch.clamp(torch.as_tensor(dep, device=dev), 0, 1) * 2 - 1
        # src-scene base/hole for branch inputs: far-shuffle must shuffle the
        # whole geometry branch, not keep correct-scene base/hole (cosine 0.99998)
        b["base_src"] = torch.as_tensor(np.stack([np.asarray(mm["base"][i]) for i in src]), device=dev).float() / 255.
        b["hole_src"] = torch.as_tensor(np.stack([np.asarray(mm["hole"][i]) for i in src]), device=dev)
        sem = np.stack([np.asarray(mm["sem_idx"][i]) for i in src])
        b["sem"] = torch.as_tensor(sem.astype(np.int64), device=dev)
        dn = np.stack([np.asarray(dino[i], np.float32) for i in src])
        b["dino"] = torch.as_tensor(dn, device=dev).mean(1).permute(0, 3, 1, 2)
        b["dino_reg_proxy"] = torch.as_tensor(dn, device=dev).mean((2, 3))
        pose = np.stack([np.asarray(mm["cam_pose"][i], np.float32) for i in src])
        b["pose"] = torch.as_tensor(pose, device=dev)
        return b

    def cnn(cin, cout=64):
        # GroupNorm + no-bias: fixes geometry token collapse (cosine 0.99998)
        return nn.Sequential(
            nn.Conv2d(cin, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, cout, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU())

    def plucker_map(pose):
        B = pose.shape[0]
        yy, xx = torch.meshgrid(torch.linspace(-0.5, 0.5, AH, device=dev),
                                torch.linspace(-1, 1, AW, device=dev), indexing="ij")
        yaw = torch.atan2(pose[:, :, 3], pose[:, :, 2].clamp_min(1e-3)).mean(1)
        cy, sy = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
        dx = xx[None] * cy - 0.5 * sy; dy = yy[None].expand(B, -1, -1); dz = xx[None] * sy + 0.5 * cy
        d = torch.stack([dx, dy, dz], 1)
        d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
        o = pose[:, :, :3].mean(1)[:, :, None, None].expand(-1, -1, AH, AW)
        m = torch.cross(o, d, dim=1)
        return torch.cat([d, m], 1)

    class Block(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
            self.cross = nn.MultiheadAttention(dim, 4, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
            self.n1 = nn.LayerNorm(dim); self.n2 = nn.LayerNorm(dim); self.n3 = nn.LayerNorm(dim)
        def forward(self, x, cond=None):
            h = self.n1(x); x = x + self.attn(h, h, h, need_weights=False)[0]
            if cond is not None:
                h = self.n2(x); x = x + self.cross(h, cond, cond, need_weights=False)[0]
            x = x + self.mlp(self.n3(x))
            return x

    class Net(nn.Module):
        def __init__(self, layer_on):
            super().__init__(); self.layer_on = layer_on
            self.raw = cnn(12); self.geo = cnn(4 + 3 + 1); self.sem_cnn = cnn(32)
            self.sem_emb = nn.Embedding(64, 8)
            self.dino_proj = nn.Conv2d(384, 64, 1)
            self.plk = nn.Sequential(nn.Conv2d(6, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
                                     nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU())
            self.reg = nn.Parameter(torch.randn(4, DIM) * 0.02)
            self.reg_proj = nn.Linear(384, DIM)
            self.cond_proj = nn.Conv2d(64 * 4, DIM, 1)
            self.patch = nn.Conv2d(3 + 3 + 1, DIM, 8, stride=8)  # z, base, repair
            self.time_emb = nn.Sequential(nn.Linear(4, DIM), nn.GELU(), nn.Linear(DIM, DIM))
            self.pos = nn.Parameter(torch.randn(1, (GH // 8) * (GW // 8), DIM) * 0.02)
            self.blocks1 = nn.ModuleList([Block(DIM) for _ in range(2)])
            self.down = nn.Conv2d(DIM, DIM, 2, stride=2)
            self.blocks2 = nn.ModuleList([Block(DIM) for _ in range(2)])
            self.up = nn.ConvTranspose2d(DIM, DIM, 2, stride=2)
            self.blocks3 = nn.ModuleList([Block(DIM) for _ in range(2)])
            self.head = nn.Conv2d(DIM, 3 * 64, 1)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
            # separated InfoNCE projection head (per-branch pooled 64 -> 64)
            self.infonce_proj = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
        def branches(self, b, drop=()):
            B = b["base"].shape[0]
            base_s = F.interpolate(b["base_src"].permute(0, 3, 1, 2), (144, 256), mode="area")
            hole_s = F.interpolate(b["hole_src"].float()[:, None], (144, 256), mode="nearest")
            raw = self.raw(b["rgb"]) + F.interpolate(self.dino_proj(b["dino"]), (36, 64), mode="bilinear", align_corners=False)
            geo = self.geo(torch.cat([b["depth"], base_s * 2 - 1, hole_s], 1))
            sem = self.sem_emb(b["sem"].clamp(0, 63)).permute(0, 1, 4, 2, 3).reshape(B, 32, 72, 128)
            sem = self.sem_cnn(sem)
            plk = self.plk(plucker_map(b["pose"]))
            toks = {}
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, AH, device=dev),
                                    torch.linspace(-1, 1, AW, device=dev), indexing="ij")
            for name, t in [("raw", raw), ("geometry", geo), ("semantic", sem), ("plucker", plk)]:
                t = F.interpolate(t, (AH, AW), mode="bilinear", align_corners=False)
                # LayerNorm -> token centering -> xy (standing order)
                t = F.layer_norm(t.permute(0, 2, 3, 1), (64,)).permute(0, 3, 1, 2)
                t = t - t.mean(dim=(2, 3), keepdim=True)
                xy = torch.zeros(B, 64, AH, AW, device=dev); xy[:, 0] = xx; xy[:, 1] = yy
                t = t + 0.1 * xy
                if name in drop: t = torch.zeros_like(t)
                toks[name] = t
            reg = self.reg_proj(b["dino_reg_proxy"]) + self.reg[None]
            if "dino" in drop: reg = torch.zeros_like(reg)
            toks["dino"] = reg
            return toks
        def cond_tokens(self, toks):
            m = torch.cat([toks["raw"], toks["geometry"], toks["semantic"], toks["plucker"]], 1)
            m = F.interpolate(m, (GH // 8, GW // 8), mode="area")
            m = self.cond_proj(m).flatten(2).transpose(1, 2)
            return torch.cat([m, toks["dino"]], 1)
        def forward(self, z, base_g, repair_g, t, r, toks):
            B = z.shape[0]
            x = self.patch(torch.cat([z, base_g, repair_g], 1)).flatten(2).transpose(1, 2)
            te = self.time_emb(torch.stack([t, r, t - r, torch.sin(3.14159 * t)], 1))[:, None]
            x = x + self.pos + te
            cond = self.cond_tokens(toks)
            if not self.layer_on:
                x = x + cond[:, :x.shape[1]]
                cond_in = None
            else:
                cond_in = cond
            for blk in self.blocks1: x = blk(x, cond_in)
            h = x.transpose(1, 2).reshape(B, DIM, GH // 8, GW // 8)
            h = self.down(F.pad(h, (0, 0, 0, 1)))
            y = h.flatten(2).transpose(1, 2)
            for blk in self.blocks2: y = blk(y, cond_in)
            h = y.transpose(1, 2).reshape(B, DIM, 14, 24)
            h = self.up(h)[:, :, :GH // 8, :]
            x = x + h.flatten(2).transpose(1, 2)
            for blk in self.blocks3: x = blk(x, cond_in)
            out = self.head(x.transpose(1, 2).reshape(B, DIM, GH // 8, GW // 8))
            out = out.reshape(B, 3, 8, 8, GH // 8, GW // 8).permute(0, 1, 4, 2, 5, 3).reshape(B, 3, GH, GW)
            return out

    def prep(b):
        base_g = F.interpolate(b["base"].permute(0, 3, 1, 2), (GH, GW), mode="area")
        gt_g = F.interpolate(b["gt"].permute(0, 3, 1, 2), (GH, GW), mode="area")
        hole = b["hole"].float()[:, None]
        repair = F.max_pool2d(hole, 9, stride=1, padding=4)
        repair_g = F.interpolate(repair, (GH, GW), mode="nearest")
        return base_g, gt_g, hole, repair, repair_g

    def sample(net, b, toks, steps=4, seed=0):
        base_g, gt_g, hole, repair, repair_g = prep(b)
        g = torch.Generator(device=dev).manual_seed(seed)
        noise = torch.randn(base_g.shape, device=dev, generator=g)
        z = (base_g * 2 - 1) * (1 - repair_g) + noise * repair_g
        ts = [1.0 - i / steps for i in range(steps + 1)]
        for i in range(steps):
            t = torch.full((z.shape[0],), ts[i], device=dev)
            r = torch.full((z.shape[0],), ts[i + 1], device=dev)
            u = net(z, base_g, repair_g, t, r, toks)
            z = z - (ts[i] - ts[i + 1]) * u
            z = (base_g * 2 - 1) * (1 - repair_g) + z * repair_g
        gen_full = F.interpolate((z.clamp(-1, 1) + 1) / 2, (432, 768), mode="bilinear", align_corners=False)
        final = b["base"].permute(0, 3, 1, 2) * (1 - repair) + gen_full * repair
        return final

    def pseudo_huber(diff, w, c=0.1):
        # mean over masked pixels/channels of sqrt(diff^2 + c^2) - c
        return ((torch.sqrt(diff * diff + c * c) - c) * w).sum() / w.sum().clamp_min(1) / 3

    def train_loss(net, b, drop, stage, rng_torch=None):
        """Returns (loss, parts dict, toks). stage1 flow-matching, stage2 MeanFlow."""
        toks = net.branches(b, drop)
        for t_ in toks.values():
            if t_.requires_grad: t_.retain_grad()
        base_g, gt_g, hole, repair, repair_g = prep(b)
        x = gt_g * 2 - 1
        B = x.shape[0]
        noise = torch.randn_like(x)
        # t sampling: logit-normal-ish via sigmoid(normal), clipped
        t = torch.sigmoid(torch.randn(B, device=dev) * 1.0 - 0.5).clamp(0.02, 0.98)
        if stage == 1:
            r = t
        else:
            # r<t for 75%, r=t for 25% (flow-matching anchor, MeanFlow paper style)
            u01 = torch.rand(B, device=dev)
            r = torch.where(u01 < 0.25, t, t * torch.rand(B, device=dev))
        z = (1 - t[:, None, None, None]) * x + t[:, None, None, None] * noise
        z = (base_g * 2 - 1) * (1 - repair_g) + z * repair_g
        v = noise - x
        u = net(z, base_g, repair_g, t, r, toks)
        if stage == 1:
            u_tgt = v
        else:
            # exact JVP: du/dt total, dz/dt=v (repair-masked), dt/dt=1, dr/dt=0
            toks_det = {k: v_.detach() for k, v_ in toks.items()}
            def f(z_in, t_in):
                return net(z_in, base_g, repair_g, t_in, r, toks_det)
            with torch.no_grad():
                _, dudt = torch.func.jvp(f, (z.detach(), t.detach()),
                                         (v * repair_g, torch.ones_like(t)))
            u_tgt = v - (t - r)[:, None, None, None] * dudt
        w = repair_g
        loss_vel = pseudo_huber(u - u_tgt.detach(), w)
        x_hat = z - t[:, None, None, None] * u
        hole_g = F.interpolate(hole, (GH, GW), mode="nearest")
        hole_l1 = ((x_hat.clamp(-1, 1) - x).abs() * hole_g).sum() / hole_g.sum().clamp_min(1) / 3 / 2  # /2 -> [0,1] scale
        # separated InfoNCE: own proj head, positive = same-scene augmented pooled
        pooled = []
        for k in ["raw", "geometry", "semantic", "plucker"]:
            # RMS pooling: spatial mean is exactly 0 after token centering,
            # which pinned InfoNCE at ln(32) in the first launch
            pooled.append(torch.sqrt((toks[k] ** 2).mean((2, 3)) + 1e-6))  # B,64
        pooled = torch.stack(pooled, 1)                    # B,4,64
        aug = pooled + 0.05 * torch.randn_like(pooled)
        pa = F.normalize(net.infonce_proj(pooled.reshape(-1, 64)), dim=1)
        pb = F.normalize(net.infonce_proj(aug.reshape(-1, 64)), dim=1)
        logits = pa @ pb.T / 0.1
        infonce = F.cross_entropy(logits, torch.arange(pa.shape[0], device=dev))
        loss = loss_vel * 4.0 + hole_l1 * 2.0 + 0.05 * infonce
        parts = {"loss": float(loss.detach()), "loss_vel": float(loss_vel.detach()),
                 "hole_l1": float(hole_l1.detach()), "infonce": float(infonce.detach())}
        return loss, parts, toks

    net = Net(args.layer == "on").to(dev)
    if args.resume_stage1:
        net.load_state_dict(torch.load(os.path.join(args.resume_stage1, "stage1_final.pt"), map_location=dev))
        print(f"RESUME_STAGE1 {args.resume_stage1}", flush=True)
    rng = np.random.default_rng(args.seed)
    summary = {"probe": "AC redesign Pixel MeanFlow Hourglass DiT (reduced self-implemented, no VAE, pixel 384x216 from 768 cache axis)",
               "layer_mode": args.layer, "seed": args.seed,
               "effective_batch": MICRO * ACCUM, "micro": MICRO, "accum": ACCUM,
               "stage1_steps": args.stage1_steps, "stage2_steps": args.stage2_steps,
               "license": "official weights/code unverified - no claim, no external code/weights used",
               "conditions": {"cache": "pcache 768x432 not native1920, 384 only; 512/768 only after hole_l1<0.05 and eval15>0.55",
                              "composite": "no_feather/no_harmonic, observed fixed, hole+boundary(dilate9) gen only, ego mask absent so ego not separated",
                              "meanflow": "stage1 flow-matching 6000 -> stage2 MeanFlow 6000, exact JVP identity, pseudo-Huber",
                              "infonce": "separated proj head, same-scene augmented positive, in-batch negatives, w=0.05",
                              "semantic": "diagnostic branch only, instance/actor-box BLOCKED"}}

    # ---- diagnostics: far cosine, attention entropy ----
    diag = {}
    with torch.no_grad():
        idx = list(range(16)); far = [(i + 300) % 600 for i in idx]
        t1 = net.branches(batch(idx)); t2 = net.branches(batch(idx, far))
        for k in t1:
            a = t1[k].flatten(1); c = t2[k].flatten(1)
            diag[k + "_cosine_far"] = float(F.cosine_similarity(a, c, 1).mean())
        # cross-attention entropy probe: q = cond tokens of first 4, k = cond
        cond = net.cond_tokens({k: v[:4] for k, v in t1.items()})
        att = torch.softmax(cond @ cond.transpose(1, 2) / math.sqrt(DIM), dim=-1)
        ent = -(att * att.clamp_min(1e-9).log()).sum(-1) / math.log(att.shape[-1])
        diag["attn_entropy_norm"] = float(ent.mean())
    print("DIAG", json.dumps(diag), flush=True)
    summary["diagnostics"] = diag
    max_cos = max(v for k, v in diag.items() if k.endswith("_cosine_far"))
    diag_gate = {"max_branch_cosine_far": max_cos, "cosine_target_le_0.95": max_cos <= 0.95,
                 "cosine_abort_ge_0.99": max_cos >= 0.99,
                 "attn_entropy_norm": diag["attn_entropy_norm"],
                 "entropy_target_le_0.95": diag["attn_entropy_norm"] <= 0.95}
    summary["diagnostic_gate"] = diag_gate
    if args.diag_only:
        print("DIAG_ONLY_DONE", json.dumps(diag_gate), flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as f: json.dump(summary, f, indent=1)
        return 0
    if max_cos >= 0.99:
        summary["aborted"] = "diagnostic gate: branch cosine >=0.99, main training forbidden"
        print("DIAG_GATE_ABORT", json.dumps(diag_gate), flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as f: json.dump(summary, f, indent=1)
        return 5

    # ---- lr probe ----
    probe_results = {}
    for cand in [5e-4, 1e-3, 2e-3]:
        torch.manual_seed(args.seed)
        pnet = copy.deepcopy(net)
        popt = torch.optim.AdamW(pnet.parameters(), lr=cand, weight_decay=1e-4)
        prng = np.random.default_rng(123)
        losses = []
        ok = True
        for s in range(40):
            idx = prng.integers(0, 600, MICRO).tolist()
            loss, parts, _ = train_loss(pnet, batch(idx), (), stage=1)
            if not math.isfinite(parts["loss"]):
                ok = False; break
            popt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pnet.parameters(), 1.0)
            popt.step(); losses.append(parts["loss"])
        probe_results[str(cand)] = {"ok": ok,
            "loss_first5": float(np.mean(losses[:5])) if losses else None,
            "loss_last5": float(np.mean(losses[-5:])) if len(losses) >= 5 else None}
        del pnet, popt; torch.cuda.empty_cache()
    print("LR_PROBE", json.dumps(probe_results), flush=True)
    valid = [(v["loss_last5"], float(k)) for k, v in probe_results.items() if v["ok"] and v["loss_last5"] is not None]
    base_lr = args.base_lr if args.base_lr else (min(valid)[1] if valid else 1e-3)
    summary["lr_probe"] = probe_results; summary["base_lr"] = base_lr
    print(f"LR_CHOSEN {base_lr}", flush=True)

    # ---- stage0: 8-scene overfit gate (>=70% drop or no main training) ----
    torch.manual_seed(args.seed)
    onet = copy.deepcopy(net)
    oopt = torch.optim.AdamW(onet.parameters(), lr=max(base_lr, 1e-3), weight_decay=0.0)
    ob = batch(list(range(8)))
    base_g, gt_g, hole, repair, repair_g = prep(ob)
    x = gt_g * 2 - 1
    g = torch.Generator(device=dev).manual_seed(7)
    onoise = torch.randn(x.shape, device=dev, generator=g)
    ot = torch.full((8,), 0.5, device=dev)
    oz = (1 - 0.5) * x + 0.5 * onoise
    oz = (base_g * 2 - 1) * (1 - repair_g) + oz * repair_g
    ov = onoise - x
    olosses = []
    for s in range(300):
        otoks = onet.branches(ob)
        u = onet(oz, base_g, repair_g, ot, ot, otoks)
        loss = pseudo_huber(u - ov, repair_g) * 4.0
        oopt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(onet.parameters(), 1.0)
        oopt.step(); olosses.append(float(loss.detach()))
    drop_frac = 1 - float(np.mean(olosses[-10:])) / max(float(np.mean(olosses[:10])), 1e-9)
    summary["stage0_overfit8"] = {"steps": 300, "loss_first10": float(np.mean(olosses[:10])),
                                  "loss_last10": float(np.mean(olosses[-10:])),
                                  "drop_frac": drop_frac, "gate_ge_0.70": drop_frac >= 0.70}
    print("STAGE0_OVERFIT", json.dumps(summary["stage0_overfit8"]), flush=True)
    del onet, oopt; torch.cuda.empty_cache()
    if drop_frac < 0.70:
        summary["aborted"] = "stage0 overfit drop <70%, main training forbidden"
        with open(os.path.join(args.out, "summary.json"), "w") as f: json.dump(summary, f, indent=1)
        print("STAGE0_GATE_FAIL_NO_MAIN_TRAINING", flush=True)
        return 6

    # ---- main training: stage1 flow-matching -> stage2 MeanFlow ----
    ema = copy.deepcopy(net)
    if args.resume_stage1:
        ema.load_state_dict(torch.load(os.path.join(args.resume_stage1, "stage1_ema.pt"), map_location=dev))
    for p in ema.parameters(): p.requires_grad_(False)
    hist = []
    def run_stage(stage, steps, lr_peak, warmup):
        opt = torch.optim.AdamW(net.parameters(), lr=lr_peak, weight_decay=1e-4,
                                betas=(0.9, 0.95))
        def lr_at(step):
            if step <= warmup:
                return lr_peak * step / warmup
            p = (step - warmup) / max(steps - warmup, 1)
            return lr_peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
        for step in range(1, steps + 1):
            for pg in opt.param_groups: pg["lr"] = lr_at(step)
            opt.zero_grad()
            agg = {"loss": 0, "loss_vel": 0, "hole_l1": 0, "infonce": 0}
            gn = {}
            for a in range(ACCUM):
                idx = rng.integers(0, 600, MICRO).tolist()
                drop = ()
                if rng.random() < 0.25:
                    drop = (BR[rng.integers(0, len(BR))],)
                loss, parts, toks = train_loss(net, batch(idx), drop, stage=stage)
                (loss / ACCUM).backward()
                for k in agg: agg[k] += parts[k] / ACCUM
                if a == ACCUM - 1:
                    gn = {k: float(t_.grad.norm()) if t_.grad is not None else 0.0
                          for k, t_ in toks.items()}
            gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(0.998).add_(pn.detach(), alpha=0.002)
                for be, bn in zip(ema.buffers(), net.buffers()):
                    be.copy_(bn)
            if step % 100 == 0 or step == 1:
                free, _ = torch.cuda.mem_get_info()
                rec = {"stage": stage, "step": step, "lr": lr_at(step),
                       **agg, "grad_norm_preclip": gnorm, "grad_norms": gn,
                       "vram_free_mib": free / 1048576,
                       "elapsed_s": time.time() - t_start}
                hist.append(rec); print("STEP", json.dumps(rec), flush=True)
                if free < 6 * 1024 * 1048576:
                    print("GUARD_STOP free<6GiB", flush=True); return False
        return True

    if not run_stage(1, args.stage1_steps, base_lr, warmup=200):
        summary["aborted"] = "guard stop stage1"
    torch.save(net.state_dict(), os.path.join(args.out, "stage1_final.pt"))
    torch.save(ema.state_dict(), os.path.join(args.out, "stage1_ema.pt"))
    print("STAGE1_DONE", flush=True)
    if "aborted" not in summary:
        if not run_stage(2, args.stage2_steps, base_lr * 0.5, warmup=100):
            summary["aborted"] = "guard stop stage2"
    torch.save(net.state_dict(), os.path.join(args.out, "adapter_final.pt"))
    torch.save(ema.state_dict(), os.path.join(args.out, "adapter_ema.pt"))
    print("STAGE2_DONE", flush=True)
    summary["hist_tail"] = hist[-5:]
    summary["hist_stage1_tail"] = [h for h in hist if h["stage"] == 1][-3:]

    # ---- evaluation ----
    def ssim(x, y):
        k = 11; sig = 1.5
        ax = torch.arange(k, device=x.device).float() - k // 2
        g = torch.exp(-ax ** 2 / (2 * sig ** 2)); g = (g / g.sum())
        ker = (g[:, None] * g[None, :]).expand(3, 1, k, k)
        def f(v): return F.conv2d(F.pad(v, (5, 5, 5, 5), mode="reflect"), ker, groups=3)
        mx, my = f(x), f(y); sx = f(x * x) - mx * mx; sy = f(y * y) - my * my; sxy = f(x * y) - mx * my
        return float((((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx * mx + my * my + 1e-4) * (sx + sy + 9e-4))).mean())

    def edge_retention(final, gt, hole):
        def grad_mag(v):
            gx = F.pad(v[:, :, :, 1:] - v[:, :, :, :-1], (0, 1, 0, 0))
            gy = F.pad(v[:, :, 1:, :] - v[:, :, :-1, :], (0, 0, 0, 1))
            return (gx.abs() + gy.abs()).mean(1, keepdim=True)
        hf = hole.float()[:, None]
        num = float((grad_mag(final) * hf).sum() / hf.sum().clamp_min(1))
        den = float((grad_mag(gt) * hf).sum() / hf.sum().clamp_min(1))
        return num / max(den, 1e-9)

    def evaluate(model, idxs, drop=(), shuffle=None, steps=4):
        ss = []; hm = []; er = []; finals = []
        model.eval()
        with torch.no_grad():
            for i in idxs:
                src = [shuffle[i]] if shuffle else None
                b = batch([i], src); toks = model.branches(b, drop)
                final = sample(model, b, toks, steps=steps, seed=1000 + i)
                gt = b["gt"].permute(0, 3, 1, 2); hole = b["hole"]
                ss.append(ssim(final, gt))
                hm.append(float(((final - gt).abs() * hole.float()[:, None]).sum() / hole.float().sum().clamp_min(1) / 3 * 255))
                er.append(edge_retention(final, gt, hole))
                finals.append((final[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        return {"ssim": float(np.mean(ss)), "hole_mae": float(np.mean(hm)),
                "hole_l1": float(np.mean(hm)) / 255.0,
                "edge_retention": float(np.mean(er))}, finals

    eval_idx = list(range(600, 615)); disp_idx = list(range(615, 665))
    far_eval = {i: (i - 600 + 300) % 600 for i in eval_idx + disp_idx}
    arms = {}
    for name, drop, sh in [("fusion", (), None), ("all_remove", tuple(BR), None),
                           ("all_shuffle", (), far_eval)] + \
                          [(f"remove_{k}", (k,), None) for k in BR]:
        arms[name], _ = evaluate(ema, eval_idx, drop, sh)
    arms["fusion_raw"], _ = evaluate(net, eval_idx)
    arms["fusion_1step"], _ = evaluate(ema, eval_idx, steps=1)
    arms["disp50_fusion"], disp_finals = evaluate(ema, disp_idx)
    with torch.no_grad():
        inp_ss = [ssim(batch([i])["base"].permute(0, 3, 1, 2), batch([i])["gt"].permute(0, 3, 1, 2)) for i in eval_idx]
    arms["input"] = {"ssim": float(np.mean(inp_ss))}
    summary["arms_eval15"] = arms
    summary["gate"] = {"target_ssim": 0.6888,
                       "fusion_ge_gate": arms["fusion"]["ssim"] >= 0.6888,
                       "fusion_gt_remove": arms["fusion"]["ssim"] > arms["all_remove"]["ssim"],
                       "fusion_gt_shuffle": arms["fusion"]["ssim"] > arms["all_shuffle"]["ssim"],
                       "hole_mae_fusion": arms["fusion"]["hole_mae"],
                       "hole_l1_fusion": arms["fusion"]["hole_l1"],
                       "edge_retention_fusion": arms["fusion"]["edge_retention"],
                       "edge_ge_0.80": arms["fusion"]["edge_retention"] >= 0.80,
                       "expand_512_768_allowed": bool(arms["fusion"]["hole_l1"] < 0.05 and arms["fusion"]["ssim"] > 0.55)}
    summary["elapsed_s"] = time.time() - t_start
    with open(os.path.join(args.out, "summary.json"), "w") as f: json.dump(summary, f, indent=1)
    print("SUMMARY", json.dumps(arms), json.dumps(summary["gate"]), flush=True)
    try:
        from PIL import Image
        media = os.path.join(args.out, "media"); os.makedirs(media, exist_ok=True)
        frames = os.path.join(media, "frames"); os.makedirs(frames, exist_ok=True)
        for j, i in enumerate(disp_idx):
            pair = np.concatenate([np.asarray(mm["gt"][i]), disp_finals[j]], axis=1)
            Image.fromarray(pair).resize((1024, 288)).save(os.path.join(frames, f"{j:03d}.png"))
        subprocess.run(["/usr/bin/ffmpeg", "-y", "-framerate", "10", "-i", os.path.join(frames, "%03d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "10", "-movflags", "+faststart",
                        os.path.join(media, "gt_vs_fusion.mp4")], check=True, capture_output=True)
        _, ef = evaluate(ema, eval_idx[:6])
        tiles = [np.concatenate([np.asarray(mm["gt"][i]), ef[j]], axis=1) for j, i in enumerate(eval_idx[:6])]
        Image.fromarray(np.concatenate(tiles, axis=0)).resize((1024, 288 * 3)).save(os.path.join(media, "contact.jpg"), quality=88)
        print("MEDIA_DONE", flush=True)
    except Exception as e:
        print("MEDIA_FAIL", repr(e), flush=True)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(f"# AC redesign layer={args.layer}\n\n```json\n{json.dumps(summary, indent=1)}\n```\n")
    return 0

if __name__ == "__main__":
    sys.exit(main())
