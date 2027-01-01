#!/usr/bin/env python3
"""T input-fusion parallel-encoder + Spatial Adapter re-experiment (sub1).

Lee 2027-01-01 09:42 KST: take next sub1 queue item (T parallel re-run);
W re-run stays at queue tail (not this run). Stage-d shuffle NOT run here.

Design (depth-sensor mode, fisheye4 RGB+depth main line only;
semantic/map/waypoint/instance/actor-box diagnostic inputs are NOT read):
  - T generator = atlas1536 (+-15m) completion UNet (base32), render1920,
    same target/composite/eval as t_dedicated_fusion_bcd stages a-c.
  - Adapter branches: raw + geometry ONLY (diagnostic/temporal removed).
      raw      = original fisheye RGB: frozen DINOv2 ViT-S/14 tokens
                 (392x224/cam from native1920, pooled 8x14/cam) + trainable
                 RGB CNN feature map pooled to the same token grid.
      geometry = atlas-aligned (T output-aligned) depth-projection RGB
                 latent input: harmonic RGB base + obs/hole masks +
                 log-count + rain + ego + X/Y + radial distance, CNN
                 encoder to stride-16 tokens. Base RGB included.
  - Geometry passing combo from 2027-01-01 diagnostic: base RGB + xy
    embedding + LayerNorm + token centering + far-scene InfoNCE 0.5 only;
    NO geometry aux reconstruction loss.
  - Adapter delivery: every token carries patch xy, camera ray, camera
    pos/pose (yaw sin/cos, pitch sin/cos), time (=0, single frame label),
    modality embedding; geometry projected aligned to atlas output grid
    (not left for cross-attention to convert top-down); branch dropout
    0.2/branch; injection RMS ratio vs hidden recorded per site.
  - UNet stem receives ONLY coord/mask (obs, ego, X, Y) + 16 adapter-map
    channels. ON arm: adapter-map channels zero, Spatial Adapter
    cross-attention layer injection at enc2/enc3/bottleneck/dec2.
    OFF arm: no layer injection, adapter map concatenated at stem only.
    Same architecture/params; only routing differs.
  - Controls (eval-time, branch-dropout trained): fusion, remove_raw,
    farshuffle_raw, remove_geom, farshuffle_geom, remove_all,
    farshuffle_all. Input-use evidence only if fusion > remove AND
    fusion > far-shuffle, per branch.
  - Gate: eval15 delta SSIM >= +0.01 vs base_atlas1536_rainfb (0.7285),
    edge retention >= 80%, disp50 no decline, photo check.
  - Resolution axes: camera/depth native1920 collected; raw branch input
    392x224/cam (labelled downscale); atlas1536 +-15m; train crop768;
    render/supervision screen 1920x1080 (GT resized to 1920, labelled
    GT1920up as in stages a-c); generation = atlas completion (not
    native-1920 generation). No flip-TTA (labelled change vs stages a-c).
  - VRAM: start only if free >= 30%; free < 6GiB guard stops our job.
    No deletion; existing caches/checkpoints preserved (memmap_stage_d
    base arrays read-only, semantic channels in that memmap NOT read).
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
from PIL import Image, ImageDraw

import t_cam_sem_diag as C
import t_stage1 as S
import t_stage3_unet as U
import t_render_res as RR

RES = C.RES          # 1536 atlas
CROP = 768
D = 192              # adapter token dim
RAW_W, RAW_H = 392, 224
TOK_H, TOK_W = 8, 14  # pooled raw token grid per cam
CONDITION = (
    "T parallel raw+geometry Spatial Adapter; atlas1536 +-15m crop768 "
    "bs4 1500 steps/arm; raw=DINOv2vits14 frozen 392x224/cam pooled8x14"
    "+RGB CNN; geometry=atlas-aligned harmRGB+obs/hole/logcnt/rain/ego/"
    "XY/radial CNN stride16 tokens, baseRGB+xy+LN+centering+farInfoNCE0.5"
    " no-aux; stem coord/mask only; ON=cross-attn injection enc2/enc3/"
    "bot/dec2 RMS-ratio target0.15, OFF=adapter-map stem concat only; "
    "branch dropout0.2; render1920x1080 GT1920up; no flip-TTA; "
    "diagnostic inputs not read")


# ------------------------------------------------------------------ raw prep
def raw_prep_one(job):
    pid, root, run, idx = job
    imgs = []
    for cam in S.CAMERAS:
        p = os.path.join(root, run, f"frame_{idx:06d}", f"{cam}.png")
        im = Image.open(p).convert("RGB").resize((RAW_W, RAW_H),
                                                  Image.LANCZOS)
        imgs.append(np.asarray(im))
    return pid, np.stack(imgs)


def ensure_raw_cache(args, train_pids, eval_pids):
    cache_dir = os.path.join(args.out, "raw_cache")
    os.makedirs(cache_dir, exist_ok=True)
    done = os.path.join(cache_dir, "done.json")
    pids = train_pids + eval_pids
    shape = (len(pids), 4, RAW_H, RAW_W, 3)
    path = os.path.join(cache_dir, "raw_u8.dat")
    if os.path.isfile(done):
        meta = json.load(open(done))
        assert meta["pids"] == pids, "raw cache pid mismatch"
        arr = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
        print("raw cache loaded", len(pids), flush=True)
        return arr, {p: i for i, p in enumerate(pids)}
    jobs = []
    for pid in train_pids:
        run, idx = pid.rsplit("_frame_", 1)
        jobs.append((pid, args.data, run, int(idx)))
    for pid in eval_pids:
        run, idx = pid.rsplit("_frame_", 1)
        jobs.append((pid, args.eval_data, run, int(idx)))
    arr = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    pos = {p: i for i, p in enumerate(pids)}
    import multiprocessing as mp
    with mp.Pool(args.workers) as pool:
        for n, (pid, imgs) in enumerate(
                pool.imap_unordered(raw_prep_one, jobs), 1):
            arr[pos[pid]] = imgs
            if n % 50 == 0 or n == len(jobs):
                arr.flush()
                print("raw prep", n, "/", len(jobs), flush=True)
    arr.flush()
    with open(done, "w") as f:
        json.dump({"pids": pids, "shape": list(shape),
                   "raw_input": f"{RAW_W}x{RAW_H}/cam from native1920"}, f)
    return np.memmap(path, dtype=np.uint8, mode="r", shape=shape), pos


# ------------------------------------------------------------------ data
class Data:
    """Read-only views: memmap_stage_d base (sem channels NOT read),
    raw cache, eval prep. Train split from U.select_frames()."""

    def __init__(self, args):
        self.args = args
        mm = os.path.join(args.fusion_out, "memmap_stage_d")
        self.pids = json.load(open(os.path.join(mm, "done.json")))["pids"]
        n = len(self.pids)
        self.base_u8 = np.memmap(os.path.join(mm, "base_u8.dat"),
                                 dtype=np.uint8, mode="r",
                                 shape=(n, RES, RES, 16))
        self.base_f16 = np.memmap(os.path.join(mm, "base_f16.dat"),
                                  dtype=np.float16, mode="r",
                                  shape=(n, RES, RES, 3))
        self.col_t = np.memmap(os.path.join(mm, "col_t.dat"),
                               dtype=np.uint8, mode="r",
                               shape=(n, RES, RES, 3))
        self.obs_t = np.memmap(os.path.join(mm, "obs_t.dat"), dtype=bool,
                               mode="r", shape=(n, RES, RES))
        self.obs_a = np.memmap(os.path.join(mm, "obs_a.dat"), dtype=bool,
                               mode="r", shape=(n, RES, RES))
        self.pos = {p: i for i, p in enumerate(self.pids)}
        jobs = U.select_frames()
        self.train_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs
                          if s == "train" and f"{r}_frame_{i:06d}" in self.pos]
        self.hold_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs
                         if s == "holdout"
                         and f"{r}_frame_{i:06d}" in self.pos]
        self.eval_pids = [f"{r}_frame_{i:06d}" for r, i in S.EVAL15 + S.DISP]
        self.raw, self.raw_pos = ensure_raw_cache(args, self.pids,
                                                  self.eval_pids)
        print("data train", len(self.train_ids), "hold", len(self.hold_ids),
              "memmap", n, "eval", len(self.eval_pids), flush=True)

    def geom_from_base9(self, x9):
        """x9 HxWx9 float32 -> geom HxWx11 (add hole + radial)."""
        hole = 1.0 - x9[..., 3:4]
        radial = np.sqrt(x9[..., 7:8] ** 2 + x9[..., 8:9] ** 2) / 1.4142
        return np.concatenate([x9, hole, radial], -1).astype(np.float32)

    def train_geom(self, pid, sl):
        i = self.pos[pid]
        u8 = self.base_u8[i][sl][..., :6].astype(np.float32) / 255.0
        f16 = self.base_f16[i][sl].astype(np.float32)
        x9 = np.zeros(u8.shape[:2] + (9,), np.float32)
        x9[..., [0, 1, 2, 3, 5, 6]] = u8      # harm,obs,rain,ego
        x9[..., [4, 7, 8]] = f16              # logcnt,X,Y
        return self.geom_from_base9(x9)

    def eval_geom(self, prep):
        x9, harm = C.make_input_res(prep["col_a"], prep["obs_a"],
                                    prep["cnt_a"], bool(prep["rain"]))
        return self.geom_from_base9(x9), harm


# ------------------------------------------------------------------ model
def build_model(torch, inject=True, base=32):
    nn = torch.nn
    F = torch.nn.functional

    class Block(nn.Module):
        def __init__(self, c0, c1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(c0, c1, 3, padding=1), nn.GroupNorm(8, c1),
                nn.SiLU(), nn.Conv2d(c1, c1, 3, padding=1),
                nn.GroupNorm(8, c1), nn.SiLU())

        def forward(self, x):
            return self.net(x)

    class Down(nn.Module):
        def __init__(self, c0, c1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(c0, c1, 3, stride=2, padding=1),
                nn.GroupNorm(8, c1), nn.SiLU(),
                nn.Conv2d(c1, c1, 3, padding=1),
                nn.GroupNorm(8, c1), nn.SiLU())

        def forward(self, x):
            return self.net(x)

    class Inject(nn.Module):
        """Cross-attention from hidden map queries to adapter tokens.
        Delta RMS-normalised to ratio*hidden RMS (detached scale),
        learnable gate init 1; actual ratio recorded in self.last_ratio."""
        def __init__(self, ch, ratio=0.15):
            super().__init__()
            self.ratio = ratio
            self.q = nn.Linear(ch, D)
            self.k = nn.Linear(D, D)
            self.v = nn.Linear(D, D)
            self.o = nn.Linear(D, ch)
            self.norm = nn.LayerNorm(ch)
            self.gate = nn.Parameter(torch.ones(1))
            self.last_ratio = None
            self.last_entropy = None

        def forward(self, h, tokens, want_entropy=False):
            b, c, hh, ww = h.shape
            pool = 2 if hh > 96 else 1
            hq = F.avg_pool2d(h, pool) if pool > 1 else h
            qh, qw = hq.shape[2], hq.shape[3]
            q = self.q(self.norm(hq.permute(0, 2, 3, 1).reshape(b, qh * qw, c)))
            q = q.reshape(b, qh * qw, 4, D // 4).transpose(1, 2)
            k = self.k(tokens).reshape(b, -1, 4, D // 4).transpose(1, 2)
            v = self.v(tokens).reshape(b, -1, 4, D // 4).transpose(1, 2)
            att = F.scaled_dot_product_attention(q, k, v)
            delta = self.o(att.transpose(1, 2).reshape(b, qh * qw, D))
            delta = delta.reshape(b, qh, qw, c).permute(0, 3, 1, 2)
            if pool > 1:
                delta = F.interpolate(delta, size=(hh, ww), mode="bilinear",
                                      align_corners=False)
            with torch.no_grad():
                hr = h.float().pow(2).mean().sqrt()
                dr = delta.float().pow(2).mean().sqrt().clamp_min(1e-6)
                scale = (self.ratio * hr / dr).detach()
            out_delta = delta * scale.to(delta.dtype) * self.gate
            with torch.no_grad():
                self.last_ratio = float(
                    out_delta.float().pow(2).mean().sqrt()
                    / h.float().pow(2).mean().sqrt().clamp_min(1e-6))
                if want_entropy:
                    qs = q[:, :, :512].float()
                    logits = qs @ k.float().transpose(-1, -2) / math.sqrt(D // 4)
                    p = logits.softmax(-1)
                    ent = -(p * (p + 1e-9).log()).sum(-1).mean()
                    self.last_entropy = float(ent / math.log(k.shape[2]))
            return h + out_delta

    class ParallelT(nn.Module):
        def __init__(self):
            super().__init__()
            self.inject_on = inject
            ch = [base, base * 2, base * 4, base * 8]
            self.ch = ch
            # geometry encoder: stride16 tokens
            self.geom_enc = nn.Sequential(
                Down(11, 64), Down(64, 96), Down(96, 128), Down(128, D))
            self.geom_ln = nn.LayerNorm(D)
            self.geom_desc = nn.Linear(4, D)     # x,y,radial,obs_frac
            # raw branch
            self.dino_proj = nn.Linear(384, D)
            self.rgb_cnn = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1),
                nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.GroupNorm(8, 64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.GroupNorm(8, 64), nn.SiLU())
            self.cnn_proj = nn.Linear(64, D)
            self.raw_ln = nn.LayerNorm(D)
            self.raw_desc = nn.Linear(13, D)
            self.modality = nn.Embedding(2, D)   # 0 raw, 1 geometry
            self.time_emb = nn.Embedding(1, D)   # single frame t=0 label
            self.adapter_ln = nn.LayerNorm(D)
            self.adapter_ffn = nn.Sequential(
                nn.Linear(D, D * 2), nn.SiLU(), nn.Linear(D * 2, D))
            self.stem_map_proj = nn.Conv2d(D, 16, 1)
            self.info_q = nn.Linear(D, 128)
            self.info_k = nn.Linear(2 * D, 128)
            # UNet, stem = coord/mask4 + adapter-map16 (zero in ON arm)
            self.enc = nn.ModuleList()
            c = 20
            for co in ch:
                self.enc.append(Block(c, co)); c = co
            self.pool = nn.MaxPool2d(2)
            self.bot = Block(ch[-1], ch[-1] * 2)
            self.up = nn.ModuleList(); self.dec = nn.ModuleList()
            c = ch[-1] * 2
            for co in reversed(ch):
                self.up.append(nn.ConvTranspose2d(c, co, 2, stride=2))
                self.dec.append(Block(co * 2, co)); c = co
            self.head = nn.Conv2d(ch[0], 3, 1)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
            nn.init.zeros_(self.stem_map_proj.weight)
            nn.init.zeros_(self.stem_map_proj.bias)
            nn.init.zeros_(self.adapter_ffn[-1].weight)
            nn.init.zeros_(self.adapter_ffn[-1].bias)
            self.inj = nn.ModuleDict({
                "enc2": Inject(ch[2]), "enc3": Inject(ch[3]),
                "bot": Inject(ch[-1] * 2), "dec2": Inject(ch[2])})
            # raw token descriptors (4,TOK_H,TOK_W,13):
            # u,v, ray xyz, cam pos xyz/3, yaw sin/cos, pitch sin/cos, t=0
            desc = np.zeros((4, TOK_H, TOK_W, 13), np.float32)
            for ci, cam in enumerate(S.CAMERAS):
                dirs, _ = S.cam_dirs(cam, TOK_W, TOK_H)
                rig = S.RIG[cam]
                yaw, pitch = math.radians(rig["yaw"]), math.radians(rig["pitch"])
                us = (np.arange(TOK_W) + 0.5) / TOK_W * 2 - 1
                vs = (np.arange(TOK_H) + 0.5) / TOK_H * 2 - 1
                desc[ci, ..., 0] = us[None, :]
                desc[ci, ..., 1] = vs[:, None]
                desc[ci, ..., 2:5] = dirs
                desc[ci, ..., 5:8] = np.array(rig["pos"], np.float32) / 3.0
                desc[ci, ..., 8] = math.sin(yaw)
                desc[ci, ..., 9] = math.cos(yaw)
                desc[ci, ..., 10] = math.sin(pitch)
                desc[ci, ..., 11] = math.cos(pitch)
                desc[ci, ..., 12] = 0.0
            self.register_buffer("raw_desc_buf",
                                 torch.as_tensor(desc), persistent=False)
            self.last_ratios = {}

        def raw_tokens(self, dino_tok, raw_rgb, flip=False):
            # dino_tok (b,4,16,28,384) -> pool 8x14; raw_rgb (b,4,3,224,392)
            b = dino_tok.shape[0]
            dt = dino_tok.reshape(b * 4, 16, 28, 384).permute(0, 3, 1, 2)
            dt = F.avg_pool2d(dt, 2)                       # 8x14
            cnn_in = F.avg_pool2d(
                raw_rgb.reshape(b * 4, 3, RAW_H, RAW_W), 2)  # 112x196
            cnn = self.rgb_cnn(cnn_in)                     # 28x49
            cnn = F.adaptive_avg_pool2d(cnn, (TOK_H, TOK_W))
            tok = (self.dino_proj(dt.permute(0, 2, 3, 1))
                   + self.cnn_proj(cnn.permute(0, 2, 3, 1)))
            tok = tok.reshape(b, 4, TOK_H, TOK_W, D)
            desc = self.raw_desc_buf
            if flip:
                desc = desc[[0, 1, 3, 2]].flip(2).clone()
                desc[..., 3] *= -1   # ray y
                desc[..., 6] *= -1   # cam pos y
                desc[..., 8] *= -1   # yaw sin
                desc[..., 0] *= -1   # patch u
            pooled_content = tok.reshape(b, -1, D).mean(1)
            tok = tok + self.raw_desc(desc.to(tok.dtype))[None]
            tok = self.raw_ln(tok)
            return tok.reshape(b, 4 * TOK_H * TOK_W, D), pooled_content

        def geom_tokens(self, geom):
            # geom (b,11,H,W) -> stride16 tokens, LN + centering + xy desc
            feat = self.geom_enc(geom)                     # (b,D,H/16,W/16)
            b, _, th, tw = feat.shape
            desc_src = F.avg_pool2d(geom[:, [7, 8, 10, 3]], 16)
            tok = feat.permute(0, 2, 3, 1).reshape(b, th * tw, D)
            tok = self.geom_ln(tok)
            pooled_content = torch.cat(
                [tok.mean(1), tok.std(1)], -1)  # pre-centering content
            tok = tok - tok.mean(1, keepdim=True)          # centering
            d = desc_src.permute(0, 2, 3, 1).reshape(b, th * tw, 4)
            tok = tok + self.geom_desc(d.to(tok.dtype))
            return tok, (th, tw), pooled_content

        def adapter(self, geom, dino_tok, raw_rgb, flip=False,
                    drop_raw=None, drop_geom=None,
                    far_geom=None, far_dino=None, far_rgb=None):
            """Returns fused tokens, geom grid, pooled raw/geom (InfoNCE).
            drop_*: bool tensor (b,) zeroing that branch (remove control
            uses all-True). far_*: replace branch input (far-shuffle)."""
            g_in = far_geom if far_geom is not None else geom
            gt, grid, pooled_geom = self.geom_tokens(g_in)
            if far_dino is not None:
                rt, pooled_raw = self.raw_tokens(far_dino, far_rgb,
                                                 flip=False)
            else:
                rt, pooled_raw = self.raw_tokens(dino_tok, raw_rgb,
                                                 flip=flip)
            if drop_raw is not None:
                rt = rt * (~drop_raw).to(rt.dtype)[:, None, None]
            if drop_geom is not None:
                gt = gt * (~drop_geom).to(gt.dtype)[:, None, None]
            if drop_raw is not None:
                pooled_raw = pooled_raw * (~drop_raw).to(
                    pooled_raw.dtype)[:, None]
            if drop_geom is not None:
                pooled_geom = pooled_geom * (~drop_geom).to(
                    pooled_geom.dtype)[:, None]
            rt = rt + self.modality.weight[0] + self.time_emb.weight[0]
            gt = gt + self.modality.weight[1] + self.time_emb.weight[0]
            tokens = torch.cat([rt, gt], 1)
            tokens = tokens + self.adapter_ffn(self.adapter_ln(tokens))
            return tokens, grid, pooled_raw, pooled_geom

        def forward(self, geom, dino_tok, raw_rgb, flip=False,
                    drop_raw=None, drop_geom=None,
                    far_geom=None, far_dino=None, far_rgb=None,
                    want_entropy=False):
            tokens, grid, pr, pg = self.adapter(
                geom, dino_tok, raw_rgb, flip, drop_raw, drop_geom,
                far_geom, far_dino, far_rgb)
            b, _, hh, ww = geom.shape
            coord = geom[:, [3, 6, 7, 8]]                  # obs,ego,X,Y
            if self.inject_on:
                amap = torch.zeros(b, 16, hh, ww, device=geom.device,
                                   dtype=geom.dtype)
            else:
                n_raw = 4 * TOK_H * TOK_W
                gmap = tokens[:, n_raw:].reshape(b, grid[0], grid[1], D)
                gmap = gmap.permute(0, 3, 1, 2)
                amap = F.interpolate(self.stem_map_proj(gmap),
                                     size=(hh, ww), mode="bilinear",
                                     align_corners=False)
            h = torch.cat([coord, amap], 1)
            skips = []
            for level, blk in enumerate(self.enc):
                h = blk(h)
                if self.inject_on and level == 2:
                    h = self.inj["enc2"](h, tokens)
                if self.inject_on and level == 3:
                    h = self.inj["enc3"](h, tokens)
                skips.append(h); h = self.pool(h)
            h = self.bot(h)
            if self.inject_on:
                h = self.inj["bot"](h, tokens, want_entropy=want_entropy)
            for di, (up, dec, sk) in enumerate(
                    zip(self.up, self.dec, reversed(skips))):
                h = dec(torch.cat([up(h), sk], 1))
                if self.inject_on and di == 1:
                    h = self.inj["dec2"](h, tokens)
            self.last_ratios = {k: m.last_ratio
                                for k, m in self.inj.items()} \
                if self.inject_on else {}
            pred = geom[:, :3] + self.head(h)
            return pred, pr, pg

    return ParallelT()


# ------------------------------------------------------------------ batch
class Batcher:
    def __init__(self, data, dino, torch):
        self.data, self.dino, self.torch = data, dino, torch
        self.mean = torch.tensor([0.485, 0.456, 0.406],
                                 device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225],
                                device="cuda").view(1, 3, 1, 1)

    def dino_tokens(self, raw_rgb):
        # raw_rgb (b,4,3,224,392) float 0..1 -> (b,4,16,28,384)
        torch = self.torch
        b = raw_rgb.shape[0]
        x = raw_rgb.reshape(b * 4, 3, RAW_H, RAW_W)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            tok = self.dino(x.float())                     # (b*4,448,384)
        return tok.reshape(b, 4, 16, 28, 384).to(raw_rgb.dtype)

    def raw_tensor(self, pids):
        torch = self.torch
        arr = np.stack([self.data.raw[self.data.raw_pos[p]] for p in pids])
        t = torch.as_tensor(arr, device="cuda")            # b,4,224,392,3
        return t.permute(0, 1, 4, 2, 3).float() / 255.0

    def train_batch(self, ids, augment=True, crop=CROP):
        torch, data = self.torch, self.data
        geoms, ys, ws = [], [], []
        flip = bool(augment and np.random.rand() < 0.5)
        for pid in ids:
            i = data.pos[pid]
            if augment and crop < RES:
                y0 = np.random.randint(0, RES - crop + 1)
                x0 = np.random.randint(0, RES - crop + 1)
                sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))
            else:
                sl = (slice(None), slice(None))
            g = data.train_geom(pid, sl)
            yt = data.col_t[i][sl].astype(np.float32) / 255.0
            w = np.zeros(g.shape[:2], np.float32)
            obs_t, obs_a = data.obs_t[i][sl], data.obs_a[i][sl]
            w[obs_t & ~obs_a] = 1.0
            w[obs_t & obs_a] = 0.15
            w[C.EGO_M[sl] & obs_t] = 1.0
            if flip:
                g = g[:, ::-1].copy(); g[..., 8] *= -1     # Y sign
                yt, w = yt[:, ::-1].copy(), w[:, ::-1].copy()
            geoms.append(np.ascontiguousarray(g.transpose(2, 0, 1)))
            ys.append(np.ascontiguousarray(yt.transpose(2, 0, 1)))
            ws.append(np.ascontiguousarray(w[None]))
        raw = self.raw_tensor(ids)
        if flip:
            raw = raw[:, [0, 1, 3, 2]].flip(-1).contiguous()
        return (torch.as_tensor(np.stack(geoms), device="cuda"),
                self.dino_tokens(raw), raw,
                torch.as_tensor(np.stack(ys), device="cuda"),
                torch.as_tensor(np.stack(ws), device="cuda"), flip)


def loss_fn(torch, pred, y, w, model, pr, pg):
    l1 = ((pred.float() - y).abs() * w).sum() / (w.sum() * 3)
    gx = (pred.float()[..., 1:] - pred.float()[..., :-1]
          - (y[..., 1:] - y[..., :-1])).abs()
    gy = (pred.float()[..., 1:, :] - pred.float()[..., :-1, :]
          - (y[..., 1:, :] - y[..., :-1, :])).abs()
    wx = torch.minimum(w[..., 1:], w[..., :-1])
    wy = torch.minimum(w[..., 1:, :], w[..., :-1, :])
    grad = (gx * wx).sum() / (wx.sum() * 3 + 1e-6) \
        + (gy * wy).sum() / (wy.sum() * 3 + 1e-6)
    # far-scene InfoNCE 0.5 only (raw pooled -> geometry pooled,
    # in-batch far scenes as negatives); no geometry aux recon loss.
    q = torch.nn.functional.normalize(model.info_q(pr.float()), dim=-1)
    k = torch.nn.functional.normalize(model.info_k(pg.float()), dim=-1)
    logits = q @ k.T / 0.1
    labels = torch.arange(q.shape[0], device=q.device)
    info = torch.nn.functional.cross_entropy(logits, labels)
    return l1 + 0.5 * grad + 0.5 * info, float(l1.detach()), float(info.detach())


def vram_guard(torch, where):
    free, total = torch.cuda.mem_get_info()
    if free < 6144 * 1024 * 1024:
        raise RuntimeError(f"VRAM guard free {free//2**20}MiB at {where}")
    return free, total


# ------------------------------------------------------------------ diag
def diagnostics(torch, data, batcher, seed=0):
    print("DIAG start (actual T condition, crop768 bs4)", flush=True)
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(torch, inject=True).cuda()
    model.train()
    rng = np.random.default_rng(seed)
    # 4 distinct-run train samples + far samples from other runs
    ids, runs = [], set()
    order = rng.permutation(len(data.train_ids))
    for j in order:
        pid = data.train_ids[j]
        run = pid.rsplit("_frame_", 1)[0]
        if run not in runs:
            ids.append(pid); runs.add(run)
        if len(ids) == 4:
            break
    far_ids = []
    for j in order[::-1]:
        pid = data.train_ids[j]
        if pid.rsplit("_frame_", 1)[0] not in runs:
            far_ids.append(pid)
        if len(far_ids) == 4:
            break
    geom, dtok, raw, y, w, flip = batcher.train_batch(ids, augment=False)
    fgeom, fdtok, fraw, _, _, _ = batcher.train_batch(far_ids,
                                                      augment=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok_c, _, pr_c, pg_c = model.adapter(geom, dtok, raw)
        tok_g, _, _, pg_g = model.adapter(geom, dtok, raw, far_geom=fgeom)
        tok_r, _, pr_r, _ = model.adapter(geom, dtok, raw,
                                          far_dino=fdtok, far_rgb=fraw)
    cos = torch.nn.functional.cosine_similarity
    diag = {
        "ids": ids, "far_ids": far_ids,
        "geom_correct_vs_farshuffle_cosine": round(float(
            cos(pg_c.float(), pg_g.float(), dim=-1).mean()), 5),
        "raw_correct_vs_farshuffle_cosine": round(float(
            cos(pr_c.float(), pr_r.float(), dim=-1).mean()), 5),
        "adapter_correct_vs_geomfar_cosine": round(float(
            cos(tok_c.float().mean(1), tok_g.float().mean(1),
                dim=-1).mean()), 5),
    }
    # branch gradients + entropy + injection ratios, one main-loss step
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, pr, pg = model(geom, dtok, raw, want_entropy=True)
        loss, l1, info = loss_fn(torch, pred, y, w, model, pr, pg)
    opt.zero_grad(); loss.backward()

    def gnorm(params):
        s = 0.0
        for p in params:
            if p.grad is not None:
                s += float(p.grad.float().pow(2).sum())
        return math.sqrt(s)
    g_raw = gnorm(list(model.dino_proj.parameters())
                  + list(model.rgb_cnn.parameters())
                  + list(model.cnn_proj.parameters()))
    g_geom = gnorm(model.geom_enc.parameters())
    diag.update({
        "loss": round(float(loss.detach()), 5), "l1": round(l1, 5),
        "infonce": round(info, 5),
        "grad_raw": round(g_raw, 6), "grad_geom": round(g_geom, 6),
        "grad_geom_over_raw": round(g_geom / max(g_raw, 1e-9), 4),
        "attention_entropy_norm_bot": model.inj["bot"].last_entropy,
        "injection_rms_ratios": model.last_ratios,
    })
    # 8-scene overfit probe: same 8 samples, 60 steps bs4 crop768
    probe_ids = ids + far_ids
    batches = [batcher.train_batch(probe_ids[:4], augment=False),
               batcher.train_batch(probe_ids[4:], augment=False)]
    losses = []
    for step in range(60):
        geom, dtok, raw, y, w, flip = batches[step % 2]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, pr, pg = model(geom, dtok, raw)
            loss, l1, info = loss_fn(torch, pred, y, w, model, pr, pg)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 20 == 0:
            print("DIAG overfit step", step, round(losses[-1], 5),
                  flush=True)
    diag["overfit8"] = {
        "steps": 60, "first5_mean": round(float(np.mean(losses[:5])), 5),
        "last5_mean": round(float(np.mean(losses[-5:])), 5),
        "decrease_frac": round(1 - float(np.mean(losses[-5:]))
                               / max(float(np.mean(losses[:5])), 1e-9), 4)}
    free, total = vram_guard(torch, "diag")
    diag["vram_free_mib"] = free // 2**20
    print("DIAG", json.dumps(diag, ensure_ascii=False), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return diag


# ------------------------------------------------------------------ train
def train_arm(torch, args, data, batcher, arm, inject, steps=1500, bs=4,
              lr=2e-4, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(torch, inject=inject).cuda()
    nparam = sum(p.numel() for p in model.parameters())
    print(arm, "inject", inject, "params", nparam, "train",
          len(data.train_ids), "hold", len(data.hold_ids), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(seed)
    # run index for distinct-run batches (far-scene InfoNCE negatives)
    run_of = {p: p.rsplit("_frame_", 1)[0] for p in data.train_ids}
    hist, t0 = [], time.time()
    for step in range(1, steps + 1):
        ids, seen = [], set()
        while len(ids) < bs:
            pid = data.train_ids[rng.integers(0, len(data.train_ids))]
            if run_of[pid] not in seen:
                ids.append(pid); seen.add(run_of[pid])
        geom, dtok, raw, y, w, flip = batcher.train_batch(ids, augment=True)
        drop_raw = torch.rand(bs, device="cuda") < 0.2
        drop_geom = (torch.rand(bs, device="cuda") < 0.2) & ~drop_raw
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, pr, pg = model(geom, dtok, raw, flip=flip,
                                 drop_raw=drop_raw, drop_geom=drop_geom)
            loss, l1, info = loss_fn(torch, pred, y, w, model, pr, pg)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == 1 or step == steps:
            free, total = vram_guard(torch, f"{arm} step{step}")
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "l1": round(l1, 5), "infonce": round(info, 5),
                   "sec": round(time.time() - t0, 1),
                   "vram_free_mib": free // 2**20,
                   "injection_rms_ratios": model.last_ratios}
            print(arm, row, flush=True)
            if step % 500 == 0 or step == steps:
                row.update(holdout(torch, data, batcher, model))
                hist.append(row)
                print(arm, "holdout", row, flush=True)
    torch.save({"model": model.state_dict(), "arm": arm, "inject": inject,
                "steps": steps, "hist": hist, "condition": CONDITION},
               os.path.join(args.out, arm + ".pt"))
    return model, hist


def holdout(torch, data, batcher, model):
    model.eval()
    num = den = hnum = enum = eden = 0.0
    with torch.no_grad():
        for pid in data.hold_ids:
            geom, dtok, raw, y, w, flip = batcher.train_batch(
                [pid], augment=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _, _ = model(geom, dtok, raw)
            pred = pred.float()
            m = (w > 0.5).float()
            num += float(((pred - y).abs() * m).sum())
            hnum += float(((geom[:, :3].float() - y).abs() * m).sum())
            den += float(m.sum()) * 3
            pgx, ygx = pred[..., 1:] - pred[..., :-1], y[..., 1:] - y[..., :-1]
            pgy, ygy = pred[..., 1:, :] - pred[..., :-1, :], \
                y[..., 1:, :] - y[..., :-1, :]
            wx = torch.minimum(m[..., 1:], m[..., :-1])
            wy = torch.minimum(m[..., 1:, :], m[..., :-1, :])
            enum += float(((pgx - ygx).abs() * wx).sum()
                          + ((pgy - ygy).abs() * wy).sum())
            eden += float(wx.sum() + wy.sum()) * 3
    model.train()
    return {"holdout_l1_unobs": round(num / max(den, 1), 5),
            "harmonic_l1_unobs": round(hnum / max(den, 1), 5),
            "holdout_grad_l1_unobs": round(enum / max(eden, 1), 5)}


# ------------------------------------------------------------------ eval
VARIANTS = ["fusion", "remove_raw", "farshuffle_raw", "remove_geom",
            "farshuffle_geom", "remove_all", "farshuffle_all"]


def far_pid(pid, eval_pids):
    run = pid.rsplit("_frame_", 1)[0]
    i = eval_pids.index(pid)
    for k in range(1, len(eval_pids)):
        cand = eval_pids[(i + 37 * k) % len(eval_pids)]
        if cand.rsplit("_frame_", 1)[0] != run:
            return cand
    raise RuntimeError("no far pid")


def predict_variant(torch, data, batcher, model, pid, prep, variant):
    geom_np, harm = data.eval_geom(prep)
    geom = torch.as_tensor(geom_np.transpose(2, 0, 1)[None], device="cuda")
    raw = batcher.raw_tensor([pid])
    dtok = batcher.dino_tokens(raw)
    kw = {}
    one = torch.ones(1, dtype=torch.bool, device="cuda")
    if variant in ("remove_raw", "remove_all"):
        kw["drop_raw"] = one
    if variant in ("remove_geom", "remove_all"):
        kw["drop_geom"] = one
    if variant in ("farshuffle_raw", "farshuffle_geom", "farshuffle_all"):
        fpid = far_pid(pid, data.eval_pids)
        fprep = dict(np.load(os.path.join(
            data.args.prep_out, "eval_prep1920", fpid + ".npz")))
        fgeom_np, _ = data.eval_geom(fprep)
        if variant in ("farshuffle_geom", "farshuffle_all"):
            kw["far_geom"] = torch.as_tensor(
                fgeom_np.transpose(2, 0, 1)[None], device="cuda")
        if variant in ("farshuffle_raw", "farshuffle_all"):
            fraw = batcher.raw_tensor([fpid])
            kw["far_rgb"] = fraw
            kw["far_dino"] = batcher.dino_tokens(fraw)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred, _, _ = model(geom, dtok, raw, **kw)
    pred = pred.float()[0].cpu().numpy().transpose(1, 2, 0)
    return np.clip(pred * 255.0, 0, 255), harm


def evaluate(torch, args, data, batcher, models):
    rows, finals = [], {a: {} for a in models}
    for run, idx in S.EVAL15 + S.DISP:
        pid = f"{run}_frame_{idx:06d}"
        prep = dict(np.load(os.path.join(args.prep_out, "eval_prep1920",
                                         pid + ".npz")))
        gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H)
        arms = {}
        base_final = C.apply_ego1920(prep["base"].copy())
        arms["base_harmonic"] = C.metrics_both(base_final, gt, prep["hole"])
        harm = C.fast_harmonic_res(prep["col_a"], prep["obs_a"])
        atlas_base = base_final if bool(prep["rain"]) else \
            C.apply_ego1920(S.apply_atlas(prep["base"], harm, prep["gx"],
                                          prep["gy"], prep["gvalid"]))
        arms["base_atlas1536_rainfb"] = C.metrics_both(atlas_base, gt,
                                                       prep["hole"])
        for arm, model in models.items():
            model.eval()
            for variant in VARIANTS:
                pred, harm2 = predict_variant(torch, data, batcher, model,
                                              pid, prep, variant)
                comp = C.composite_res(prep, pred, harm2)["unet_fixed"]
                img = S.apply_atlas(prep["base"], comp, prep["gx"],
                                    prep["gy"], prep["gvalid"])
                final = C.apply_ego1920(img)
                fb = base_final if bool(prep["rain"]) else final
                key = f"{arm}_{variant}"
                arms[key + "_unet_fixed"] = C.metrics_both(final, gt,
                                                           prep["hole"])
                arms[key + "_unet_fixed_rainfb"] = C.metrics_both(
                    fb, gt, prep["hole"])
                if variant == "fusion" and (pid in S.REP
                                            or run == "town10_disp"):
                    finals[arm][pid] = fb
                if arm == "par_on" and variant in (
                        "remove_geom", "farshuffle_geom") and pid in S.REP:
                    finals.setdefault("par_on_" + variant, {})[pid] = fb
        rows.append({"id": pid, "run": run, "index": idx,
                     "rain": bool(prep["rain"]), "arms": arms})
        print("eval", pid, {a: arms[a + "_fusion_unet_fixed_rainfb"]
                            ["ssim_gt"] for a in models},
              "base1536", arms["base_atlas1536_rainfb"]["ssim_gt"],
              flush=True)
    agg = C.aggregate_res(rows)
    return rows, agg, finals


def verdict(agg):
    out = {}
    for arm in ("par_on", "par_off"):
        e = agg["eval15"]["arms"]
        d = agg["disp50"]["arms"]
        fus = e[f"{arm}_fusion_unet_fixed_rainfb"]
        v = {"eval15_ssim": fus["ssim_gt"],
             "delta_vs_base1536": fus["delta_vs_base_atlas1536_rainfb"],
             "edge_ret": fus["edge_ret"],
             "disp50_ssim": d[f"{arm}_fusion_unet_fixed_rainfb"]["ssim_gt"],
             "disp50_delta": d[f"{arm}_fusion_unet_fixed_rainfb"]
             ["delta_vs_base_atlas1536_rainfb"]}
        for branch in ("raw", "geom", "all"):
            rem = e[f"{arm}_remove_{branch}_unet_fixed_rainfb"]["ssim_gt"]
            shuf = e[f"{arm}_farshuffle_{branch}_unet_fixed_rainfb"]["ssim_gt"]
            v[f"{branch}_remove_ssim"] = rem
            v[f"{branch}_farshuffle_ssim"] = shuf
            v[f"{branch}_input_use_evidence"] = bool(
                fus["ssim_gt"] > rem and fus["ssim_gt"] > shuf)
        v["gate_pass"] = bool(v["delta_vs_base1536"] >= 0.01
                              and v["edge_ret"] >= 0.80
                              and v["disp50_delta"] >= 0)
        out[arm] = v
    return out


def make_media(args, finals):
    rows = []
    for pid in S.REP:
        run, idx = pid.rsplit("_frame_", 1)
        gt = RR.load_gt_wh(run, int(idx), C.RENDER_W, C.RENDER_H)
        prep = dict(np.load(os.path.join(args.prep_out, "eval_prep1920",
                                         pid + ".npz")))
        base = C.apply_ego1920(prep["base"].copy())
        harm = C.fast_harmonic_res(prep["col_a"], prep["obs_a"])
        base1536 = base if bool(prep["rain"]) else C.apply_ego1920(
            S.apply_atlas(prep["base"], harm, prep["gx"], prep["gy"],
                          prep["gvalid"]))
        items = [(gt, "GT1920up"), (base1536, "base_atlas1536"),
                 (finals["par_on"][pid], "par_on fusion"),
                 (finals["par_off"][pid], "par_off fusion"),
                 (finals["par_on_remove_geom"][pid], "par_on remove_geom"),
                 (finals["par_on_farshuffle_geom"][pid],
                  "par_on farshuffle_geom")]
        cells = []
        for im, tag in items:
            im = np.asarray(Image.fromarray(im).resize((512, 288),
                                                       Image.LANCZOS))
            cells.append(S.label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    contact = os.path.join(args.out, "contact_t_parallel.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    videos = {}
    for arm in ("par_on", "par_off"):
        fdir = os.path.join(args.out, f"frames_{arm}")
        os.makedirs(fdir, exist_ok=True)
        for n, (run, idx) in enumerate(S.DISP):
            pid = f"{run}_frame_{idx:06d}"
            gt = RR.load_gt_wh(run, idx, C.RENDER_W, C.RENDER_H)
            pair = np.hstack([
                S.label(np.asarray(Image.fromarray(gt).resize((512, 288))),
                        "GT"),
                S.label(np.asarray(Image.fromarray(finals[arm][pid])
                                   .resize((512, 288))), arm)])
            Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
        video = os.path.join(args.out, f"gt_vs_{arm}.mp4")
        subprocess.run([args.ffmpeg, "-y", "-framerate", "10", "-i",
                        os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", video],
                       check=False, capture_output=True)
        videos[arm] = video
    return {"contact": contact, "videos": videos}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--prep-out", required=True)
    ap.add_argument("--fusion-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dino-weights", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--smoke", action="store_true",
                    help="diag + 3 steps/arm, no eval")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    for k in ("data", "eval_data", "code", "prep_out", "fusion_out", "out"):
        setattr(args, k, os.path.abspath(getattr(args, k)))
    cfg = {"data": args.data, "code": args.code, "out": args.prep_out,
           "median_out": "", "stage2_out": "", "ffmpeg": args.ffmpeg,
           "g_img": ""}
    U._init(cfg); C.CFG.update(cfg)
    os.makedirs(args.out, exist_ok=True)
    print("CONDITION", CONDITION, flush=True)
    import torch
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "total", total // 2**20,
          "free_frac", round(free / total, 4), flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule: free <30%")
    sys.path.insert(0, args.code)
    from dinov2_lss import build_dinov2
    dino, info = build_dinov2(args.dino_weights, "vits14")
    print("DINOv2 loaded", info, flush=True)
    data = Data(args)
    batcher = Batcher(data, dino, torch)
    summary_path = os.path.join(args.out, "summary_t_parallel.json")
    summary = {"experiment": "T parallel raw+geometry Spatial Adapter",
               "condition": CONDITION, "steps_per_arm": args.steps,
               "resolution_axes": {
                   "camera_depth_native": "1920x1080 collected",
                   "raw_branch_input": "392x224/cam downscale, tokens 8x14/cam",
                   "atlas": "1536x1536 +-15m", "train_crop": 768,
                   "render_supervision_screen": "1920x1080 GT1920up",
                   "generation": "atlas completion, not native1920 gen"},
               "vram_start_free_mib": free // 2**20}
    if not args.eval_only:
        summary["diagnostics"] = diagnostics(torch, data, batcher)
        with open(summary_path, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    models, results = {}, {}
    steps = 3 if args.smoke else args.steps
    for arm, inject in (("par_on", True), ("par_off", False)):
        ckpt_path = os.path.join(args.out, arm + ".pt")
        resume = False
        if os.path.isfile(ckpt_path) and not args.smoke:
            ckpt = torch.load(ckpt_path, map_location="cuda")
            resume = bool(args.eval_only
                          or ckpt.get("steps", 0) >= args.steps)
        if resume:
            model = build_model(torch, inject=inject).cuda()
            model.load_state_dict(ckpt["model"]); model.eval()
            hist = ckpt["hist"]
            print("loaded", arm, hist[-1] if hist else None, flush=True)
        else:
            model, hist = train_arm(torch, args, data, batcher, arm,
                                    inject, steps=steps)
        models[arm] = model
        results[arm] = {"inject": inject, "steps": steps, "hist": hist,
                        "final": hist[-1] if hist else None}
        print("ARM TRAIN DONE", arm, results[arm]["final"], flush=True)
        summary["arms"] = results
        with open(summary_path, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    if args.smoke:
        print("SMOKE_DONE", flush=True)
        return
    cfg["data"] = args.eval_data
    U._init(cfg); C.CFG.update(cfg)
    rows, agg, finals = evaluate(torch, args, data, batcher, models)
    summary["agg"] = agg
    summary["verdict"] = verdict(agg)
    summary["media"] = make_media(args, finals)
    summary["rows"] = rows
    with open(summary_path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("VERDICT", json.dumps(summary["verdict"], ensure_ascii=False),
          flush=True)
    print("T_PARALLEL_DONE", summary_path, flush=True)


if __name__ == "__main__":
    main()
