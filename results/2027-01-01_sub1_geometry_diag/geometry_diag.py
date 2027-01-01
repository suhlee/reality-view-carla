#!/usr/bin/env python3
"""Sub1 pre-training diagnostic: revive geometry token distinction + branch gradient.

Lee instruction 2027-01-01 07:55 KST. This is NOT main training and NOT a
W/V2 score experiment. Small surrogate Spatial Adapter + decoder on the
existing sub1 U cache (264 train frames) compares three geometry packages:
  A baseline_maskonly: geometry = cond channels 3:9 (mask/cnt/rain/ego/x/y),
    no base RGB, no xy, no token norm/centering (previous U geometry style).
  B geom_rgb_xy_norm_center: geometry = cond channels 0:9 (base RGB + masks),
    xy embedding, LayerNorm, per-sample token mean centering.
  C geom_strengthened_aux_contrastive: B + geometry auxiliary prediction
    (base RGB + observed mask at token grid) + far-scene InfoNCE on geometry
    global embedding. Branch dropout 0.25 for all variants in short training.
Raw branch (DINOv2 tokens + fisheye RGB CNN) is identical across variants.
Previous generated screen is not used. Diagnostic semantic/map/instance/box
channels 9:45 are not used.
Metrics: correct vs far-shuffle (different run) cosine raw/geometry/all and
adapter output, branch gradient norms (main loss only, and total loss),
attention entropy, injection RMS ratio, 8-scene overfit probe (150 steps)
with geometry-shuffle and all-shuffle gaps, plus 400-step short diagnostic
training post metrics. Pass criteria are proposed by the assistant for this
diagnostic (not Lee-set gates): geometry cosine <=0.95, geometry/raw grad
ratio 0.2..5, normalized entropy <=0.95, overfit loss drop >=30% and
geometry-shuffle gap >=0.005 L1.
VRAM: start only if free >=30% of total; cap our process at 8% of GPU memory
to protect other users; other users' jobs are never touched.
Cache limits labelled: cond is atlas-derived 384x384 (not output-aligned
depth projection, not native 1920); camera pose/ray not in this cache, so
camera-index embedding is a placeholder, not exact ray/pose.
"""
import json, math, os, random, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "/mnt/data/suhlee/u-flux-20261231"
CACHE = os.path.join(ROOT, "cache")
OUT = "/mnt/data/suhlee/geometry-diag-20270101"
os.makedirs(OUT, exist_ok=True)
DIM = 128
DEV = "cuda"

free, total = torch.cuda.mem_get_info()
print(f"VRAM free={free} total={total} frac={free/total:.3f}", flush=True)
assert free / total >= 0.30, "VRAM 30% start rule not met; not starting"
torch.cuda.set_per_process_memory_fraction(0.08, 0)

meta = json.load(open(os.path.join(CACHE, "meta.json")))
pids = meta["train_pids"]
N = len(pids)
runs = [p.rsplit("_frame_", 1)[0] for p in pids]
cond = np.memmap(os.path.join(CACHE, "cond_train_u8.dat"), dtype=np.uint8,
                 mode="r", shape=(N, 384, 384, 45))
fish = np.memmap(os.path.join(CACHE, "fish_train_u8.dat"), dtype=np.uint8,
                 mode="r", shape=(N, 4, 144, 256, 3))
dino = np.memmap(os.path.join(CACHE, "dino_train_f16.dat"), dtype=np.float16,
                 mode="r", shape=(N, 4, 18, 24, 384))
gt = np.memmap(os.path.join(CACHE, "gt_train_u8.dat"), dtype=np.uint8,
               mode="r", shape=(N, 288, 512, 3))
print("cache N", N, "runs", len(set(runs)), flush=True)

rng = random.Random(0)
by_run = {}
for i, r in enumerate(runs):
    by_run.setdefault(r, []).append(i)
run_list = sorted(by_run)

def far_partner(i, r):
    for _ in range(100):
        j = r.randrange(N)
        if runs[j] != runs[i]:
            return j
    raise RuntimeError("no far partner")

# 8 diverse scenes + far partners; 32-scene cosine set
idx8 = []
for r in run_list[:: max(1, len(run_list) // 8)][:8]:
    idx8.append(by_run[r][len(by_run[r]) // 2])
while len(idx8) < 8:
    idx8.append((idx8[-1] + 37) % N)
idx8 = idx8[:8]
far8 = [far_partner(i, random.Random(100 + i)) for i in idx8]
idx32 = [by_run[r][len(by_run[r]) // 2] for r in run_list]
idx32 = (idx32 * 3)[:32]
far32 = [far_partner(i, random.Random(200 + i)) for i in idx32]
print("idx8", idx8, [runs[i] for i in idx8], flush=True)
print("far8", far8, [runs[i] for i in far8], flush=True)

def batch(idxs):
    idxs = list(idxs)
    c = torch.as_tensor(np.ascontiguousarray(np.asarray(cond[idxs])),
                        device=DEV).float() / 255.0
    c = c.permute(0, 3, 1, 2)  # B,45,384,384
    c[:, 7:9] = c[:, 7:9] * 2 - 1  # signed x/y
    f = torch.as_tensor(np.ascontiguousarray(np.asarray(fish[idxs])),
                        device=DEV).float() / 255.0
    f = f.permute(0, 1, 4, 2, 3)  # B,4,3,144,256
    d = torch.as_tensor(np.ascontiguousarray(np.asarray(dino[idxs])),
                        device=DEV).float()  # B,4,18,24,384
    y = torch.as_tensor(np.ascontiguousarray(np.asarray(gt[idxs])),
                        device=DEV).float() / 127.5 - 1.0
    y = y.permute(0, 3, 1, 2)
    y = F.interpolate(y, size=(144, 256), mode="area")
    return {"cond": c, "fish": f, "dino": d, "y": y}

def xy_grid(h, w):
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], -1).reshape(-1, 2)

class CNN(nn.Module):
    def __init__(self, cin, widths, strides, norm=False):
        super().__init__()
        layers, c = [], cin
        for w, s in zip(widths, strides):
            layers.append(nn.Conv2d(c, w, 3, stride=s, padding=1))
            if norm:
                layers.append(nn.GroupNorm(8, w))
            layers.append(nn.SiLU())
            c = w
        self.net = nn.Sequential(*layers)
        self.out = c
    def forward(self, x):
        return self.net(x)

AUX_CON_WEIGHTS = {
    "geom_strengthened_aux_contrastive": (1.0, 0.5),
    "geom_aux03_con01": (0.3, 0.1),
    "geom_contrastive_only": (0.0, 0.5),
    "geom_aux_only03": (0.3, 0.0),
}

class DiagModel(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        # raw branch (identical all variants)
        self.dino_proj = nn.Linear(384, DIM)
        self.fish_cnn = CNN(3, [24, 48, 72], [2, 2, 2])
        self.fish_proj = nn.Linear(72, DIM)
        self.cam_emb = nn.Parameter(torch.randn(4, DIM) * 0.02)
        # geometry branch
        gin = 6 if variant == "baseline_maskonly" else 9
        gnorm = variant != "baseline_maskonly"
        self.geom_cnn = CNN(gin, [32, 64, 96], [4, 2, 2], norm=gnorm)
        # 384 -> 96 -> 48 -> 24
        self.geom_proj = nn.Linear(96, DIM)
        self.geom_norm = nn.LayerNorm(DIM)
        self.geom_global = nn.Sequential(nn.Linear(96, DIM), nn.SiLU(),
                                         nn.Linear(DIM, DIM))
        self.aux_head = nn.Linear(DIM, 4)
        self.xy_mlp = nn.Sequential(nn.Linear(2, DIM), nn.SiLU(),
                                    nn.Linear(DIM, DIM))
        self.modality = nn.Parameter(torch.randn(2, DIM) * 0.02)
        self.register_buffer("xy_geom", xy_grid(24, 24))
        self.register_buffer("xy_cam", xy_grid(9, 12))
        self.register_buffer("xy_q", xy_grid(18, 32))
        # spatial adapter: learned output queries cross-attend branch tokens
        self.query = nn.Parameter(torch.randn(18 * 32, DIM) * 0.02)
        self.attn = nn.MultiheadAttention(DIM, 4, batch_first=True)
        self.attn_norm = nn.LayerNorm(DIM)
        self.ffn = nn.Sequential(nn.Linear(DIM, DIM * 2), nn.SiLU(),
                                 nn.Linear(DIM * 2, DIM))
        self.ffn_norm = nn.LayerNorm(DIM)
        self.decoder = nn.Sequential(
            nn.Conv2d(DIM, 64, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 3, 3, padding=1))
        nn.init.normal_(self.decoder[-1].weight, std=0.01)
        nn.init.zeros_(self.decoder[-1].bias)
        self.last_entropy = None
        self.last_rms_ratio = None

    def raw_tokens(self, b):
        B = b["dino"].shape[0]
        d = b["dino"].reshape(B * 4, 18, 24, 384).permute(0, 3, 1, 2)
        d = F.adaptive_avg_pool2d(d, (9, 12)).permute(0, 2, 3, 1)
        d = d.reshape(B, 4, 108, 384)
        dtok = self.dino_proj(d)
        f = b["fish"].reshape(B * 4, 3, 144, 256)
        ff = self.fish_cnn(f)  # 72,18,32
        ff = F.adaptive_avg_pool2d(ff, (9, 12)).permute(0, 2, 3, 1)
        ftok = self.fish_proj(ff.reshape(B, 4, 108, 72))
        tok = dtok + ftok
        if self.variant != "baseline_maskonly":
            tok = tok + self.xy_mlp(self.xy_cam)[None, None]
        tok = tok + self.cam_emb[None, :, None] + self.modality[0]
        return tok.reshape(B, 4 * 108, DIM)

    def geom_tokens(self, b, return_feat=False):
        if self.variant == "baseline_maskonly":
            x = b["cond"][:, 3:9]
        else:
            x = b["cond"][:, 0:9]
        feat = self.geom_cnn(x)  # B,96,24,24
        tok = self.geom_proj(feat.flatten(2).transpose(1, 2))  # B,576,DIM
        if self.variant != "baseline_maskonly":
            tok = self.geom_norm(tok)
            tok = tok - tok.mean(dim=1, keepdim=True)  # remove common mode
            tok = tok + self.xy_mlp(self.xy_geom)[None]
        tok = tok + self.modality[1]
        if return_feat:
            return tok, feat
        return tok

    def branch_tokens(self, b):
        return {"raw": self.raw_tokens(b), "geometry": self.geom_tokens(b)}

    def forward(self, b, drop=None, override=None):
        toks = self.branch_tokens(b)
        if override:
            toks = dict(toks)
            toks.update(override)
        parts = []
        for name in ("raw", "geometry"):
            t = toks[name]
            if drop is not None and name in drop:
                keep = (1 - drop[name].float()).view(-1, 1, 1)
                t = t * keep
            parts.append(t)
        tokens = torch.cat(parts, 1)
        B = b["y"].shape[0]
        q = self.query[None].expand(B, -1, -1) + self.xy_mlp(self.xy_q)[None]
        att_out, att_w = self.attn(self.attn_norm(q), tokens, tokens,
                                   need_weights=True, average_attn_weights=True)
        with torch.no_grad():
            ent = -(att_w.clamp_min(1e-9).log() * att_w).sum(-1).mean()
            self.last_entropy = float(ent)
            self.last_rms_ratio = float(
                att_out.float().pow(2).mean().sqrt() /
                (q.float().pow(2).mean().sqrt() + 1e-6))
        h = q + att_out
        h = h + self.ffn(self.ffn_norm(h))
        img = self.decoder(h.transpose(1, 2).reshape(B, DIM, 18, 32))
        return img, toks

    def losses(self, b, drop=None):
        img, toks = self.forward(b, drop=drop)
        y = b["y"]
        g = y.mean(1, keepdim=True)
        edge = (g[:, :, :, 1:] - g[:, :, :, :-1]).abs()
        edge = F.pad(edge, (0, 1, 0, 0))
        edge = edge + F.pad((g[:, :, 1:, :] - g[:, :, :-1, :]).abs(),
                            (0, 0, 0, 1))
        w = 1.0 + 4.0 * edge.clamp(0, 1)
        main = (w * (img - y).abs()).mean()
        total, aux, con = main, torch.zeros((), device=DEV), torch.zeros((), device=DEV)
        aux_w, con_w = AUX_CON_WEIGHTS.get(self.variant, (0.0, 0.0))
        if aux_w or con_w:
            _tok, feat = self.geom_tokens(b, return_feat=True)
            tok = self.geom_tokens(b)
            pred = self.aux_head(tok)  # B,576,4
            target = F.interpolate(b["cond"][:, 0:4], size=(24, 24),
                                   mode="area").flatten(2).transpose(1, 2)
            aux = (pred - target).abs().mean()
            emb = F.normalize(self.geom_global(feat.mean(dim=(2, 3))), dim=-1)
            logits = emb @ emb.T / 0.1
            labels = torch.arange(emb.shape[0], device=DEV)
            con = F.cross_entropy(logits, labels)
            total = main + aux_w * aux + con_w * con
        return total, main, aux, con

def grad_norm(mods):
    s = 0.0
    for m in mods:
        for p in m.parameters():
            if p.grad is not None:
                s += float(p.grad.float().pow(2).sum())
    return math.sqrt(s)

def cosine_metrics(model):
    model.eval()
    cos = {"raw": [], "geometry": [], "all": [], "adapter_out": []}
    ents, rms = [], []
    with torch.no_grad():
        for s in range(0, 32, 8):
            b = batch(idx32[s:s + 8])
            bh = batch(far32[s:s + 8])
            t, th = model.branch_tokens(b), model.branch_tokens(bh)
            for name in ("raw", "geometry"):
                cos[name].append(float(F.cosine_similarity(
                    t[name].flatten(1), th[name].flatten(1), dim=1).mean()))
            a = torch.cat([t["raw"], t["geometry"]], 1).flatten(1)
            ah = torch.cat([th["raw"], th["geometry"]], 1).flatten(1)
            cos["all"].append(float(F.cosine_similarity(a, ah, dim=1).mean()))
            img, _ = model(b)
            img_h, _ = model(b, override={"geometry": th["geometry"],
                                          "raw": th["raw"]})
            cos["adapter_out"].append(float(F.cosine_similarity(
                img.flatten(1), img_h.flatten(1), dim=1).mean()))
            ents.append(model.last_entropy)
            rms.append(model.last_rms_ratio)
    out = {k: round(float(np.mean(v)), 5) for k, v in cos.items()}
    out["attention_entropy"] = round(float(np.mean(ents)), 4)
    out["attention_entropy_max"] = round(math.log(432 + 576), 4)
    out["attention_entropy_norm"] = round(
        float(np.mean(ents)) / math.log(432 + 576), 4)
    out["inject_rms_ratio"] = round(float(np.mean(rms)), 5)
    model.train()
    return out

def gradient_metrics(model):
    model.train()
    b = batch(idx8)
    res = {}
    for label, use_total in (("main_loss", False), ("total_loss", True)):
        for p in model.parameters():
            p.grad = None
        total, main, aux, con = model.losses(b)
        (total if use_total else main).backward()
        raw = grad_norm([model.dino_proj, model.fish_cnn, model.fish_proj])
        geom = grad_norm([model.geom_cnn, model.geom_proj])
        adapter = grad_norm([model.attn, model.ffn])
        res[label] = {"raw": round(raw, 5), "geometry": round(geom, 5),
                      "adapter": round(adapter, 5),
                      "geometry_over_raw": round(geom / (raw + 1e-9), 4),
                      "loss_main": round(float(main), 5),
                      "loss_aux": round(float(aux), 5),
                      "loss_contrastive": round(float(con), 5)}
    for p in model.parameters():
        p.grad = None
    return res

def sample_batch(r):
    chosen_runs = r.sample(run_list, 8)
    idxs = [r.choice(by_run[run]) for run in chosen_runs]
    return batch(idxs)

def short_train(model, steps=400):
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.0)
    r = random.Random(7)
    hist = []
    for step in range(steps):
        b = sample_batch(r)
        drop = {}
        for name in ("raw", "geometry"):
            drop[name] = (torch.rand(8, device=DEV) < 0.25).float()
        both = (drop["raw"] + drop["geometry"] >= 2)
        drop["raw"][both] = 0
        opt.zero_grad()
        total, main, aux, con = model.losses(b, drop=drop)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            hist.append({"step": step, "total": round(float(total), 5),
                         "main": round(float(main), 5),
                         "aux": round(float(aux), 5),
                         "contrastive": round(float(con), 5)})
            print(model.variant, hist[-1], flush=True)
    return hist

def overfit_probe(variant):
    torch.manual_seed(0)
    model = DiagModel(variant).to(DEV)
    b, bh = batch(idx8), batch(far8)
    def main_loss(override=None):
        img, _ = model(b, override=override)
        return (img - b["y"]).abs().mean()
    with torch.no_grad():
        l0 = float(main_loss())
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.0)
    for _ in range(150):
        opt.zero_grad()
        total, _m, _a, _c = model.losses(b)
        total.backward()
        opt.step()
    with torch.no_grad():
        l1 = float(main_loss())
        th = model.branch_tokens(bh)
        l_geom_sh = float(main_loss(override={"geometry": th["geometry"]}))
        l_all_sh = float(main_loss(override={"geometry": th["geometry"],
                                             "raw": th["raw"]}))
        # remove controls: zero tokens via override
        t = model.branch_tokens(b)
        l_geom_rm = float(main_loss(override={
            "geometry": torch.zeros_like(t["geometry"])}))
    del model, opt
    torch.cuda.empty_cache()
    return {"loss0": round(l0, 5), "loss150": round(l1, 5),
            "drop_frac": round((l0 - l1) / max(l0, 1e-9), 4),
            "geometry_shuffle_loss": round(l_geom_sh, 5),
            "geometry_shuffle_gap": round(l_geom_sh - l1, 5),
            "geometry_remove_loss": round(l_geom_rm, 5),
            "geometry_remove_gap": round(l_geom_rm - l1, 5),
            "all_shuffle_loss": round(l_all_sh, 5),
            "all_shuffle_gap": round(l_all_sh - l1, 5)}

VARIANTS = ["baseline_maskonly", "geom_rgb_xy_norm_center",
            "geom_strengthened_aux_contrastive", "geom_aux03_con01",
            "geom_contrastive_only", "geom_aux_only03"]
summary = {
    "experiment": "sub1 pre-training geometry token distinction + branch gradient diagnostic (not main training)",
    "instruction": "Lee 2027-01-01 07:55 KST",
    "server": "sub1 sub-server, account suhlee",
    "vram_free_start_bytes": free, "vram_total_bytes": total,
    "vram_free_frac_start": round(free / total, 4),
    "our_memory_cap_frac": 0.08,
    "cache": "U cache 264 train frames; cond atlas-derived 384x384x45, fish 4x144x256, DINO tokens 4x18x24x384, GT 512x288 downsampled 256x144 for surrogate decoder; not native 1920, not output-aligned depth projection",
    "branches": "raw DINO+fisheye CNN (432 tokens) + geometry (576 tokens); diagnostic channels 9:45 unused; previous screen unused",
    "far_shuffle": "different run scene",
    "pass_criteria_proposed_by_assistant": {
        "geometry_cosine_max": 0.95,
        "geometry_over_raw_grad_ratio_range": [0.2, 5.0],
        "attention_entropy_norm_max": 0.95,
        "overfit_drop_frac_min": 0.30,
        "overfit_geometry_shuffle_gap_min": 0.005},
    "idx8": idx8, "far8": far8,
    "variants": {}}
t0 = time.time()
for variant in VARIANTS:
    print("VARIANT", variant, flush=True)
    torch.manual_seed(0)
    model = DiagModel(variant).to(DEV)
    entry = {"init": {"cosine": cosine_metrics(model),
                      "gradient": gradient_metrics(model)}}
    entry["short_train400"] = short_train(model, 400)
    entry["post400"] = {"cosine": cosine_metrics(model),
                        "gradient": gradient_metrics(model)}
    del model
    torch.cuda.empty_cache()
    entry["overfit8_150"] = overfit_probe(variant)
    c = entry["post400"]["cosine"]
    g = entry["post400"]["gradient"]["main_loss"]
    o = entry["overfit8_150"]
    entry["pass"] = {
        "geometry_cosine": c["geometry"] <= 0.95,
        "grad_ratio": 0.2 <= g["geometry_over_raw"] <= 5.0,
        "entropy": c["attention_entropy_norm"] <= 0.95,
        "overfit_drop": o["drop_frac"] >= 0.30,
        "overfit_geometry_shuffle_gap": o["geometry_shuffle_gap"] >= 0.005}
    entry["pass"]["all"] = all(entry["pass"].values())
    summary["variants"][variant] = entry
    print("RESULT", variant, json.dumps(entry["pass"]),
          "geom_cos", c["geometry"], "grad_ratio", g["geometry_over_raw"],
          "entropy_norm", c["attention_entropy_norm"], "overfit", o, flush=True)
summary["elapsed_sec"] = round(time.time() - t0, 1)
free2, total2 = torch.cuda.mem_get_info()
summary["vram_free_end_bytes"] = free2
summary["our_peak_alloc_bytes"] = torch.cuda.max_memory_allocated()
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1, ensure_ascii=False)
print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
print("DONE", summary["elapsed_sec"], flush=True)
