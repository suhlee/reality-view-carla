#!/usr/bin/env python3
"""U안 FLUX schnell 병렬 인코더 구조 본실험 (서브1, Lee 2026-12-31 15:51).

기존 전용 인코더 융합 실행(2600/3000스텝, 체크포인트 보존, 평가 없음)을
중단하고 병렬 branch 구조로 재설계한다. probe 없이 본실험 규모
(3000스텝 x 쌍4, 팔마다 동일 예산).

병렬 branch:
  rgb      원본 어안4 RGB: DINOv2 ViT-S/14 동결 특징(사전계산 캐시)
           + 어안 CNN branch (카메라 공유 가중치, 카메라 임베딩)
  geom     깊이·기하 latent+마스크: 아틀라스 base 중 관측 마스크/
           log개수/비/자차/좌표 (깊이센서 투영에서 유도) CNN
  temporal 시간: 이전 생성 잠재 토큰 (학습은 이전 GT 잠재+노이즈/블러
           증강으로 자기 오류 모사, 표시50 평가는 자기 이전 생성 사용,
           대표15는 시간 입력 0 = 첫 프레임 조건)
  diag     진단 입력: 시맨틱/지도/인스턴스/박스 하위 인코더 각각
융합: Spatial Adapter cross-attention. 학습된 공간 쿼리 토큰
(18x32=576)이 branch 토큰 전체를 cross-attention으로 읽고,
FLUX 이중 블록 0/6/12/18 + 단일 블록 0/12/24/37 (초기·중간·후기)
8곳에 잔차 반복 주입한다.
branch dropout 0.15 (표본별 branch 전체 끄기), hard negative 대조
손실, 경계 가중 + x0 보조 손실, long-tail 가중 샘플링 유지.
대조군: 채널 추가(교차어텐션 없는 조기 융합), branch별 제거/셔플,
전체 제거/셔플. 입력 사용 증거는 fusion이 remove와 shuffle보다
모두 높을 때만 인정한다.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u_flux_schnell as U

ROOT = U.ROOT
OUT = os.path.join(ROOT, "out_parallel")
CACHE = U.CACHE
CAMS = ["front", "rear", "left", "right"]
BRANCHES = ["rgb", "geom", "temporal", "diag"]
DIM = 256


# ------------------------------------------------------------------ prep
def prep_parallel():
    os.makedirs(CACHE, exist_ok=True)
    meta, _ct, _ce, _gt, _ge = U.load_cache()
    jobs = [("train", meta["train_pids"], U.TRAIN_DATA, 3),
            ("eval", meta["eval_pids"], U.EVAL_DATA, 1)]
    for split, pids, root, prev_off in jobs:
        fish_path = os.path.join(CACHE, f"fish_{split}_u8.dat")
        prev_path = os.path.join(CACHE, f"prevgt_{split}_u8.dat")
        if not os.path.isfile(fish_path):
            fish = np.memmap(fish_path, dtype=np.uint8, mode="w+",
                             shape=(len(pids), 4, 144, 256, 3))
            prev = np.memmap(prev_path, dtype=np.uint8, mode="w+",
                             shape=(len(pids), U.GEN_H, U.GEN_W, 3))
            for i, pid in enumerate(pids):
                run, idx = pid.rsplit("_frame_", 1)
                idx = int(idx)
                for c, cam in enumerate(CAMS):
                    im = Image.open(os.path.join(
                        root, run, f"frame_{idx:06d}",
                        f"{cam}.png")).convert("RGB")
                    fish[i, c] = np.asarray(
                        im.resize((256, 144), Image.BILINEAR))
                prev_idx = idx - prev_off
                if not os.path.isfile(os.path.join(
                        root, run, f"frame_{prev_idx:06d}", "gt.png")):
                    avail = sorted(
                        int(x.split("_")[1]) for x in
                        os.listdir(os.path.join(root, run))
                        if x.startswith("frame_"))
                    cand = [a for a in avail if a < idx]
                    prev_idx = cand[-1] if cand else idx
                pim = Image.open(os.path.join(
                    root, run, f"frame_{prev_idx:06d}",
                    "gt.png")).convert("RGB")
                prev[i] = np.asarray(
                    pim.resize((U.GEN_W, U.GEN_H), Image.LANCZOS))
                if i % 64 == 0:
                    fish.flush(); prev.flush()
                    print("prep fish", split, i, pid, flush=True)
            fish.flush(); prev.flush()
        dino_path = os.path.join(CACHE, f"dino_{split}_f16.dat")
        if not os.path.isfile(dino_path):
            import torch
            sys.path.insert(0, "/mnt/data/suhlee/g-plan-20261227/code")
            from dinov2_lss import build_dinov2
            model, info = build_dinov2(
                "/mnt/data/suhlee/g-plan-20261227/dinov2-weights/"
                "dinov2_vits14_pretrain.pth", "vits14", "cuda")
            print("dino loaded", info, flush=True)
            fish = np.memmap(fish_path, dtype=np.uint8, mode="r",
                             shape=(len(pids), 4, 144, 256, 3))
            dino = np.memmap(dino_path, dtype=np.float16, mode="w+",
                             shape=(len(pids), 4, 18, 24, 384))
            mean = torch.tensor([0.485, 0.456, 0.406],
                                device="cuda").view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225],
                               device="cuda").view(1, 3, 1, 1)
            with torch.no_grad():
                for i in range(len(pids)):
                    # 256x144 -> 336x252 (patch14 grid 24x18)
                    arr = np.stack([np.asarray(Image.fromarray(
                        np.asarray(fish[i, c])).resize(
                        (336, 252), Image.BILINEAR)) for c in range(4)])
                    x = torch.as_tensor(arr, device="cuda") \
                        .permute(0, 3, 1, 2).float() / 255.0
                    x = (x - mean) / std
                    tok = model(x)  # 4,432,384
                    dino[i] = tok.reshape(4, 18, 24, 384) \
                        .half().cpu().numpy()
                    if i % 64 == 0:
                        dino.flush()
                        print("prep dino", split, i, flush=True)
            dino.flush()
            del model
            torch.cuda.empty_cache()
    print("PREP_PARALLEL_DONE", flush=True)


def load_parallel_cache():
    meta, cond_tr, cond_ev, gt_tr, gt_ev = U.load_cache()
    n_tr, n_ev = len(meta["train_pids"]), len(meta["eval_pids"])
    def mm(name, dt, shape):
        return np.memmap(os.path.join(CACHE, name), dtype=dt,
                         mode="r", shape=shape)
    data = {
        "meta": meta, "cond_train": cond_tr, "cond_eval": cond_ev,
        "gt_train": gt_tr, "gt_eval": gt_ev,
        "fish_train": mm("fish_train_u8.dat", np.uint8,
                         (n_tr, 4, 144, 256, 3)),
        "fish_eval": mm("fish_eval_u8.dat", np.uint8,
                        (n_ev, 4, 144, 256, 3)),
        "dino_train": mm("dino_train_f16.dat", np.float16,
                         (n_tr, 4, 18, 24, 384)),
        "dino_eval": mm("dino_eval_f16.dat", np.float16,
                        (n_ev, 4, 18, 24, 384)),
        "prevgt_train": mm("prevgt_train_u8.dat", np.uint8,
                           (n_tr, U.GEN_H, U.GEN_W, 3)),
        "prevgt_eval": mm("prevgt_eval_u8.dat", np.uint8,
                          (n_ev, U.GEN_H, U.GEN_W, 3)),
    }
    return data


# ------------------------------------------------------------------ model
def build_parallel(torch, mode):
    nn = torch.nn
    F = nn.functional

    class CNN(nn.Module):
        def __init__(self, cin, width=32):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(cin, width, 5, stride=2, padding=2),
                nn.GroupNorm(8, width), nn.SiLU(),
                nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
                nn.GroupNorm(8, width * 2), nn.SiLU(),
                nn.Conv2d(width * 2, width * 3, 3, stride=2, padding=1),
                nn.GroupNorm(8, width * 3), nn.SiLU(),
                nn.Conv2d(width * 3, width * 3, 3, padding=1),
                nn.GroupNorm(8, width * 3), nn.SiLU())

        def forward(self, x):
            return self.net(x)

    class Parallel(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            # rgb branch
            self.dino_proj = nn.Linear(384, DIM)
            self.cam_emb = nn.Parameter(torch.randn(4, 1, DIM) * 0.02)
            self.fish_cnn = CNN(3, 24)
            self.fish_proj = nn.Linear(72, DIM)
            # geom branch: base channels 3..8 (mask/cnt/rain/ego/x/y)
            self.geom_cnn = CNN(6, 32)
            self.geom_proj = nn.Linear(96, DIM)
            # diag branch sub-encoders
            self.diag_cnn = nn.ModuleDict({
                g: CNN(U.GROUPS[g][1] - U.GROUPS[g][0], 24)
                for g in ("sem", "map", "instance", "box")})
            self.diag_proj = nn.Linear(72, DIM)
            # temporal branch: prev packed latent 64 + valid flag
            self.temp_proj = nn.Sequential(
                nn.Linear(65, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
            self.branch_emb = nn.Parameter(
                torch.randn(len(BRANCHES), 1, DIM) * 0.02)
            # spatial adapter cross-attention
            self.query = nn.Parameter(
                torch.randn(1, U.TOK_H * U.TOK_W, DIM) * 0.02)
            self.cross = nn.ModuleList([
                nn.MultiheadAttention(DIM, 4, batch_first=True,
                                      dropout=0.0)
                for _ in range(2)])
            self.cross_norm = nn.ModuleList(
                [nn.LayerNorm(DIM) for _ in range(2)])
            self.ffn = nn.ModuleList([
                nn.Sequential(nn.Linear(DIM, DIM * 2), nn.SiLU(),
                              nn.Linear(DIM * 2, DIM))
                for _ in range(2)])
            self.ffn_norm = nn.ModuleList(
                [nn.LayerNorm(DIM) for _ in range(2)])
            # channel-add control fuse (no cross-attention)
            self.chan_fuse = nn.Sequential(
                nn.Conv2d(DIM * 2, DIM, 1), nn.GroupNorm(8, DIM),
                nn.SiLU(), nn.Conv2d(DIM, DIM, 3, padding=1),
                nn.GroupNorm(8, DIM), nn.SiLU())
            sites = [f"d{i}" for i in U.DOUBLE_SITES] + \
                    [f"s{i}" for i in U.SINGLE_SITES]
            self.proj = nn.ModuleDict(
                {s: nn.Linear(DIM, 3072) for s in sites})
            for p in self.proj.values():
                nn.init.normal_(p.weight, std=0.01)
                nn.init.zeros_(p.bias)
            self.raw_scale = nn.Parameter(
                torch.full((len(sites),), 0.2027))
            self.sites = sites

        def branch_tokens(self, batch):
            """batch dict of cuda tensors -> {branch: (B,N,DIM)}"""
            out = {}
            b = batch["cond"].shape[0]
            # rgb: DINO pooled 18x24 -> 9x12 per cam + fish CNN
            dino = batch["dino"].float()  # B,4,18,24,384
            dino = dino.reshape(b * 4, 18, 24, 384).permute(0, 3, 1, 2)
            dino = F.adaptive_avg_pool2d(dino, (9, 12))
            dino = dino.permute(0, 2, 3, 1).reshape(b, 4, 108, 384)
            dino_tok = self.dino_proj(dino) + \
                self.cam_emb[None]
            dino_tok = dino_tok.reshape(b, 4 * 108, DIM)
            fish = batch["fish"].float() / 255.0  # B,4,144,256,3
            fish = fish.reshape(b * 4, 144, 256, 3).permute(0, 3, 1, 2)
            ff = self.fish_cnn(fish)  # 72 x 18 x 32
            ff = F.adaptive_avg_pool2d(ff, (9, 16))
            ff = ff.permute(0, 2, 3, 1).reshape(b, 4, 144, 72)
            fish_tok = (self.fish_proj(ff) +
                        self.cam_emb[None]).reshape(b, 4 * 144, DIM)
            out["rgb"] = torch.cat([dino_tok, fish_tok], 1)
            # geom
            cond = batch["cond"]
            gf = self.geom_cnn(cond[:, 3:9])  # 96x48x48
            gf = F.adaptive_avg_pool2d(gf, (24, 24))
            out["geom"] = self.geom_proj(
                gf.permute(0, 2, 3, 1).reshape(b, 576, 96))
            # diag
            parts = []
            for g in ("sem", "map", "instance", "box"):
                a, bb = U.GROUPS[g]
                df = self.diag_cnn[g](cond[:, a:bb])
                df = F.adaptive_avg_pool2d(df, (12, 12))
                parts.append(self.diag_proj(
                    df.permute(0, 2, 3, 1).reshape(b, 144, 72)))
            out["diag"] = torch.cat(parts, 1)
            # temporal
            prev = batch["prev_lat"]  # B,576,64
            valid = batch["prev_valid"].reshape(b, 1, 1).expand(
                b, prev.shape[1], 1)
            out["temporal"] = self.temp_proj(
                torch.cat([prev.float(), valid.float()], -1))
            return out

        def forward(self, batch, branch_drop=None):
            """branch_drop: dict branch->(B,) bool drop mask"""
            toks = self.branch_tokens(batch)
            b = batch["cond"].shape[0]
            if self.mode == "channel_add":
                # early fusion: pool each branch to 18x32 grid, concat
                maps = []
                for name in BRANCHES:
                    t = toks[name]
                    if branch_drop is not None and name in branch_drop:
                        keep = (~branch_drop[name]).float()
                        t = t * keep.reshape(b, 1, 1)
                    # token count -> grid via adaptive pool on sequence
                    g = t.transpose(1, 2)  # B,DIM,N
                    g = F.adaptive_avg_pool1d(
                        g, U.TOK_H * U.TOK_W).reshape(
                        b, DIM, U.TOK_H, U.TOK_W)
                    maps.append(g)
                fused = self.chan_fuse(
                    torch.cat([maps[0] + maps[1],
                               maps[2] + maps[3]], 1))
                tok = fused.flatten(2).transpose(1, 2)
            else:
                keys, key_mask = [], []
                for bi, name in enumerate(BRANCHES):
                    t = toks[name] + self.branch_emb[bi]
                    keys.append(t)
                    if branch_drop is not None and name in branch_drop:
                        m = branch_drop[name].reshape(b, 1).expand(
                            b, t.shape[1])
                    else:
                        m = torch.zeros(b, t.shape[1], dtype=torch.bool,
                                        device=t.device)
                    key_mask.append(m)
                kv = torch.cat(keys, 1)
                mask = torch.cat(key_mask, 1)
                q = self.query.expand(b, -1, -1)
                for cross, cn, ffn, fn in zip(
                        self.cross, self.cross_norm,
                        self.ffn, self.ffn_norm):
                    attn, _w = cross(q, kv, kv,
                                     key_padding_mask=mask,
                                     need_weights=False)
                    q = cn(q + attn)
                    q = fn(q + ffn(q))
                tok = q
            scales = 0.5 * torch.tanh(self.raw_scale)
            return {s: scales[i] * self.proj[s](tok)
                    for i, s in enumerate(self.sites)}

    return Parallel().cuda()


def make_batch(torch, data, split, idxs, prev_lat=None):
    cond = U.cond_tensor(torch, data[f"cond_{split}"][idxs])
    fish = torch.as_tensor(np.ascontiguousarray(
        np.asarray(data[f"fish_{split}"][idxs])),
        device="cuda", dtype=torch.uint8)
    dino = torch.as_tensor(np.ascontiguousarray(
        np.asarray(data[f"dino_{split}"][idxs])),
        device="cuda", dtype=torch.float16)
    if prev_lat is None:
        prev_lat = torch.zeros(len(idxs), U.TOK_H * U.TOK_W, 64,
                               device="cuda")
        valid = torch.zeros(len(idxs), device="cuda")
    else:
        valid = torch.ones(len(idxs), device="cuda")
    return {"cond": cond, "fish": fish, "dino": dino,
            "prev_lat": prev_lat, "prev_valid": valid}


def shuffle_batch(batch, branches):
    """Replace branch inputs with rolled (other-sample) versions."""
    out = dict(batch)
    cond = batch["cond"].clone()
    if "geom" in branches:
        cond[:, 3:9] = torch.roll(cond[:, 3:9], 1, 0)
    if "diag" in branches:
        cond[:, 9:45] = torch.roll(cond[:, 9:45], 1, 0)
    out["cond"] = cond
    if "rgb" in branches:
        out["fish"] = torch.roll(batch["fish"], 1, 0)
        out["dino"] = torch.roll(batch["dino"], 1, 0)
    if "temporal" in branches:
        out["prev_lat"] = torch.roll(batch["prev_lat"], 1, 0)
    return out


def zero_batch(batch, branches):
    out = dict(batch)
    cond = batch["cond"].clone()
    if "geom" in branches:
        cond[:, 3:9] = 0
    if "diag" in branches:
        cond[:, 9:45] = 0
    out["cond"] = cond
    if "rgb" in branches:
        out["fish"] = torch.zeros_like(batch["fish"])
        out["dino"] = torch.zeros_like(batch["dino"])
    if "temporal" in branches:
        out["prev_lat"] = torch.zeros_like(batch["prev_lat"])
        out["prev_valid"] = torch.zeros_like(batch["prev_valid"])
    return out


# ------------------------------------------------------------------ train
def train(torch, pipe, arm, steps, pairs=4, lr=2e-4, seed=0,
          resume_path="", grad_ckpt=False):
    data = load_parallel_cache()
    meta = data["meta"]
    pids = meta["train_pids"]
    train_idx = [i for i, p in enumerate(pids)
                 if p.rsplit("_frame_", 1)[0] not in U.HOLDOUT_RUNS]
    weights = np.array([meta["weights"][i] for i in train_idx],
                       np.float64)
    weights /= weights.sum()
    print(arm, "train frames", len(train_idx), flush=True)
    gt_lat = U.encode_gt_latents(torch, pipe, data["gt_train"])
    prev_lat_all = U.encode_gt_latents(torch, pipe,
                                       data["prevgt_train"])
    emb, pooled = U.prompt_embeds(torch, pipe)
    sigmas, _ts = U.sigmas_for(torch, pipe, 4)
    print("sigmas", sigmas, flush=True)
    adapter = build_parallel(torch, arm)
    if resume_path:
        ck = torch.load(resume_path, map_location="cuda")
        adapter.load_state_dict(ck["adapter"])
        print(arm, "resumed", resume_path, ck.get("steps"),
              flush=True)
    if grad_ckpt:
        pipe.transformer.enable_gradient_checkpointing()
    npar = sum(p.numel() for p in adapter.parameters())
    print(arm, "adapter params", npar, flush=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    inj = U.Injector(pipe.transformer)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hist, t0 = [], time.time()
    os.makedirs(OUT, exist_ok=True)
    for step in range(1, steps + 1):
        idx = [train_idx[i] for i in
               rng.choice(len(train_idx), size=pairs, p=weights)]
        # temporal input: prev GT latent + noise aug (self-error sim),
        # 20% dropped to zero (first-frame condition)
        prev = prev_lat_all[idx].cuda().float()
        prev = prev + 0.15 * torch.randn_like(prev)
        keep_t = torch.as_tensor(
            (rng.random((pairs, 1, 1)) >= 0.2).astype(np.float32),
            device="cuda")
        prev = prev * keep_t
        batch = make_batch(torch, data, "train", idx, prev_lat=prev)
        batch["prev_valid"] = keep_t.reshape(pairs)
        neg = shuffle_batch(batch, BRANCHES)
        if step % 3 == 0:
            # same scene wrong position for atlas branches
            neg = dict(batch)
            cond = batch["cond"].clone()
            cond[:, 3:45] = torch.roll(cond[:, 3:45],
                                       shifts=(96, 96), dims=(2, 3))
            neg["cond"] = cond
            neg["prev_lat"] = torch.roll(batch["prev_lat"], 1, 0)
        drop = {}
        for name in BRANCHES:
            drop[name] = torch.as_tensor(
                rng.random(pairs) < 0.15, device="cuda")
        # keep at least one branch per sample
        all_drop = drop[BRANCHES[0]].clone()
        for name in BRANCHES[1:]:
            all_drop &= drop[name]
        drop["rgb"] = drop["rgb"] & ~all_drop
        x0 = gt_lat[idx].cuda().float()
        noise = torch.randn_like(x0)
        sigma = float(rng.choice(sigmas)) if rng.random() < 0.8 \
            else float(rng.uniform(0.25, 1.0))
        xt = (1 - sigma) * x0 + sigma * noise
        target_v = noise - x0
        ew = torch.as_tensor(U.edge_weights(data["gt_train"][idx]),
                             device="cuda")
        xt2 = torch.cat([xt, xt], 0)
        feats_c = adapter(batch, branch_drop=drop)
        feats_n = adapter(neg)
        feats = {s: torch.cat([feats_c[s], feats_n[s]], 0)
                 for s in feats_c}
        inj.feats = feats
        pred = U.transformer_fwd(
            torch, pipe, xt2.to(torch.bfloat16), sigma,
            emb.repeat(2 * pairs, 1, 1),
            pooled.repeat(2 * pairs, 1), 2 * pairs).float()
        inj.feats = None
        per = ((pred - target_v.repeat(2, 1, 1)) ** 2).mean(-1)
        per = (per * ew.repeat(2, 1)).sum(1) / ew.sum(1).repeat(2)
        loss_c, loss_n = per[:pairs], per[pairs:]
        x0_hat = xt - sigma * pred[:pairs]
        loss_x0 = ((x0_hat - x0).abs().mean(-1) * ew).sum(1) / ew.sum(1)
        loss_contrast = torch.relu(0.02 - (loss_n - loss_c)).mean()
        loss = loss_c.mean() + 0.5 * loss_x0.mean() + loss_contrast
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == steps:
            free, _tot = U.vram_guard(torch)
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "loss_c": round(float(loss_c.mean().detach()), 5),
                   "loss_neg": round(float(loss_n.mean().detach()), 5),
                   "gap": round(float((loss_n - loss_c).mean()
                                      .detach()), 5),
                   "contrast": round(float(loss_contrast.detach()), 5),
                   "sigma": round(sigma, 3),
                   "grad_norm": round(float(gn), 3),
                   "scales": [round(float(s), 3) for s in
                              (0.5 * torch.tanh(adapter.raw_scale))
                              .detach().cpu()],
                   "hook_rms": {k: round(v, 3)
                                for k, v in inj.rms.items()},
                   "free_mib": int(free),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print(arm, row, flush=True)
            torch.save({"adapter": adapter.state_dict(), "arm": arm,
                        "steps": step, "pairs": pairs, "lr": lr,
                        "params": npar, "hist": hist},
                       os.path.join(OUT, f"{arm}_ckpt.pt"))
    inj.close()
    torch.save({"adapter": adapter.state_dict(), "arm": arm,
                "steps": steps, "pairs": pairs, "lr": lr,
                "params": npar, "hist": hist},
               os.path.join(OUT, f"{arm}.pt"))
    return adapter, {"steps": steps, "pairs": pairs, "lr": lr,
                     "params": npar, "hist": hist,
                     "train_sec": round(time.time() - t0, 1),
                     "sigmas": sigmas, "resume_from": resume_path,
                     "grad_ckpt": grad_ckpt}


# ------------------------------------------------------------------ eval
def generate_seq(torch, pipe, adapter, data, idxs, sequential=False,
                 zero_branches=(), shuffle_branches=()):
    """Generate frames; sequential uses own previous generation latent
    as temporal input (disp50). Otherwise temporal zero (eval15)."""
    from geo_ego_separated import composite_ego_opaque
    emb, pooled = U.prompt_embeds(torch, pipe)
    sigmas, _ts = U.sigmas_for(torch, pipe, 4)
    inj = U.Injector(pipe.transformer) if adapter is not None else None
    imgs, prev_lat = [], None
    n_all = len(data["cond_eval"])
    # shuffle source batches prebuilt per frame from idx+25
    for n, idx in enumerate(idxs):
        batch = make_batch(torch, data, "eval", [idx],
                           prev_lat=prev_lat if sequential else None)
        if shuffle_branches:
            other = make_batch(torch, data, "eval",
                               [(idx + 25) % n_all],
                               prev_lat=prev_lat if sequential else None)
            # replace branch inputs with other frame's
            cond = batch["cond"].clone()
            if "geom" in shuffle_branches:
                cond[:, 3:9] = other["cond"][:, 3:9]
            if "diag" in shuffle_branches:
                cond[:, 9:45] = other["cond"][:, 9:45]
            batch["cond"] = cond
            if "rgb" in shuffle_branches:
                batch["fish"] = other["fish"]
                batch["dino"] = other["dino"]
            if "temporal" in shuffle_branches and sequential:
                # wrong previous: prev GT latent of another frame
                other_idx = (idx + 25) % n_all
                batch["prev_lat"] = U.encode_gt_latents(
                    torch, pipe,
                    data["prevgt_eval"][other_idx:other_idx + 1]
                ).cuda().float()
                batch["prev_valid"] = torch.ones(
                    1, device="cuda")
        if zero_branches:
            batch = zero_batch(batch, list(zero_branches))
        g = torch.Generator("cuda").manual_seed(1000 + idx)
        x = torch.randn(1, U.TOK_H * U.TOK_W, 64, device="cuda",
                        generator=g)
        with torch.no_grad():
            feats = adapter(batch) if adapter is not None else None
            for k, sigma in enumerate(sigmas):
                sigma_next = sigmas[k + 1] if k + 1 < len(sigmas) \
                    else 0.0
                if inj is not None:
                    inj.feats = feats
                v = U.transformer_fwd(
                    torch, pipe, x.to(torch.bfloat16), sigma,
                    emb, pooled, 1).float()
                if inj is not None:
                    inj.feats = None
                x = x + (sigma_next - sigma) * v
        prev_lat = x.clone()
        raw = U.decode_packed(torch, pipe, x)[0]
        up = np.asarray(Image.fromarray(raw).resize(
            (768, 432), Image.LANCZOS))
        imgs.append(composite_ego_opaque(up))
        if n % 16 == 0:
            U.vram_guard(torch)
    if inj is not None:
        inj.close()
    return imgs


def evaluate_arm(torch, pipe, arm, adapter, controls=False):
    data = load_parallel_cache()
    eval_idx, disp_idx = list(range(15)), list(range(15, 65))
    eval_gts = [np.asarray(data["gt_eval"][i]) for i in eval_idx]
    disp_gts = [np.asarray(data["gt_eval"][i]) for i in disp_idx]
    t0 = time.time()
    eval_imgs = generate_seq(torch, pipe, adapter, data, eval_idx,
                             sequential=False)
    disp_imgs = generate_seq(torch, pipe, adapter, data, disp_idx,
                             sequential=True)
    ea, er = U.summarize(eval_imgs, eval_gts)
    da, dr = U.summarize(disp_imgs, disp_gts)
    U.OUT = OUT
    contact, video, sha = U.media(f"par_{arm}", eval_imgs, eval_gts,
                                  disp_imgs, disp_gts)
    result = {"eval15": ea, "disp50": da,
              "disp50_bg_motion": U.bg_motion(disp_imgs, disp_gts),
              "eval_rows": er, "disp_rows": dr,
              "contact": contact, "video": video, "sha256": sha,
              "eval_sec": round(time.time() - t0, 1)}
    print("EVAL", arm, ea, da, result["disp50_bg_motion"], flush=True)
    if controls:
        ctrl = {}
        for name in BRANCHES + ["all"]:
            zb = BRANCHES if name == "all" else [name]
            imgs = generate_seq(torch, pipe, adapter, data, disp_idx,
                                sequential=True, zero_branches=zb)
            a, _r = U.summarize(imgs, disp_gts)
            ctrl[f"remove_{name}"] = a
            print("CONTROL", arm, f"remove_{name}", a["ssim"],
                  flush=True)
            imgs = generate_seq(torch, pipe, adapter, data, disp_idx,
                                sequential=True, shuffle_branches=zb)
            a, _r = U.summarize(imgs, disp_gts)
            ctrl[f"shuffle_{name}"] = a
            print("CONTROL", arm, f"shuffle_{name}", a["ssim"],
                  flush=True)
        result["controls_disp50"] = ctrl
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prep", "train", "eval",
                                        "zero", "all"), default="all")
    ap.add_argument("--arm", choices=("fusion", "channel_add"),
                    default="fusion")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()
    if args.stage == "prep":
        U.prep(); prep_parallel(); return
    U.prep(); prep_parallel()
    import torch
    free, total = U.vram_guard(torch)
    print(f"VRAM free {free}MiB / {total}MiB ({100*free/total:.0f}%)",
          flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule: free <30%")
    os.makedirs(OUT, exist_ok=True)
    summary_path = os.path.join(OUT, "summary_parallel.json")
    summary = json.load(open(summary_path)) \
        if os.path.isfile(summary_path) else {
            "definition": "U FLUX schnell parallel-branch spatial "
                          "adapter, sub1, main experiment",
            "branches": {
                "rgb": "fisheye4 DINOv2 ViT-S/14 frozen + fish CNN",
                "geom": "atlas mask/cnt/rain/ego/xy CNN "
                        "(depth-sensor projection)",
                "temporal": "prev generation latent tokens; train "
                            "prev GT + noise aug, disp50 own prev",
                "diag": "sem/map/instance/box sub-encoders"},
            "fusion": "spatial query cross-attention x2, inject "
                      "double 0/6/12/18 + single 0/12/24/37",
            "gate": {"baseline_f2_eval15": 0.6230,
                     "baseline_f2_disp50": 0.5883,
                     "delta_ssim": 0.01, "edge_retention": 0.80,
                     "f2_edge_eval15": 0.2071,
                     "f2_edge_disp50": 0.1600, "coverage": 0.85},
            "input_use_criterion": "fusion > remove AND fusion > "
                                   "shuffle, else no evidence",
            "stopped_prev_run": "dedicated-encoder fusion stopped "
                                "2026-12-31 15:52 at 2600/3000 steps "
                                "(2400 + resume 200), ckpt "
                                "out/dedicated_ckpt.pt, no eval/media; "
                                "earlier guard kill at ~2400 due to "
                                "other-user VRAM (free 790MiB)",
            "arms": {}}
    def save():
        json.dump(summary, open(summary_path, "w"),
                  ensure_ascii=False, indent=1)
    pipe = U.load_pipe(torch)
    print("pipe loaded", flush=True)
    if args.stage in ("train", "all"):
        adapter, info = train(torch, pipe, args.arm, args.steps,
                              args.pairs, args.lr,
                              resume_path=args.resume_from,
                              grad_ckpt=args.grad_ckpt)
        summary["arms"].setdefault(args.arm, {})["train"] = info
        save()
    elif args.stage == "eval":
        adapter = build_parallel(torch, args.arm)
        ck = torch.load(os.path.join(OUT, f"{args.arm}.pt"),
                        map_location="cuda")
        adapter.load_state_dict(ck["adapter"]); adapter.eval()
    else:
        adapter = None
    if args.stage in ("eval", "all"):
        res = evaluate_arm(torch, pipe, args.arm, adapter,
                           controls=(args.arm == "fusion"))
        summary["arms"].setdefault(args.arm, {}).update(res)
        save()
    if args.stage == "zero":
        res = evaluate_arm(torch, pipe, "zero_adapter", None)
        summary["arms"]["zero_adapter"] = res
        save()
    print("DONE u-flux-parallel", args.stage, args.arm, flush=True)


if __name__ == "__main__":
    main()
