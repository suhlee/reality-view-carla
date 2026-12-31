#!/usr/bin/env python3
"""V안 ORV probe3: parallel-encoder redesign on sub2.

Lee instruction 2026-12-31 15:51 KST: stop probe2 and redesign as parallel
modality encoders instead of adding inputs to a strong geometry screen.

Branches (parallel, none is the generator stem):
  rgb        original fisheye RGB: frozen DINOv2 tokens + shared CNN branch
  depth_geom fisheye depth CNN + geometry/mask latent CNN
             (mask/hole/lod/dist/prev_hole; no base/g RGB shortcut)
  temporal   prev_hole + hole change + blurred base change CNN
  diag       diagnostic camera-semantic branch (parallel_diag arm only;
             map/instance/actor-box are not in this cache and not included)
Spatial Adapter: branch tokens carry camera-pose, grid-xy, modality and
time embeddings, are concatenated, and cross-attention injects them into
generator e2/e3/e4/d3/d2 (early/mid/late). Generator stem sees only
coordinate grid + mask/hole scaffold.
Branch dropout p=0.15 per branch (learned null tokens). Controls:
all/branch remove (null) and shuffle (hard-negative scene branch tokens).
Input-use evidence only if fusion > remove AND fusion > shuffle.
Hard-negative contrastive: all-branch shuffle gap, margin 0.02 weight 2.
Semantic GT target view is not an input; camera semantic is diagnostic
branch only. sem_tag target is used only for long-tail sampling weights.
Supervision/render 768x432 cache continuity; 1920 is upscaled diagnostic.
"""
import argparse, json, math, os, re, subprocess, sys, time
import multiprocessing as mp
import numpy as np
import cv2
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/o2-flux-queue-20261230"
Q14 = os.path.join(ROOT, "q14_semantic")
CACHE = os.path.join(Q14, "cache")
SEM_CACHE = os.path.join(Q14, "sem_cache")
DATA = os.path.join(Q14, "data")
BASE_OUT = "/mnt/hdd/suhlee/v-orv-probe-20261231"
OUT = os.path.join(BASE_OUT, "probe3_parallel")
PCACHE = os.path.join(OUT, "pcache")
DINO_W = os.path.expanduser("~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth")
CAMS = ["front", "left", "right", "rear"]
EVAL15 = [("town15_clear", 10), ("town15_clear", 82), ("town15_clear", 124),
          ("town15_clear", 163), ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34), ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
W, H = 384, 216
DINO_WPX, DINO_HPX = 728, 406
GRID_W, GRID_H = DINO_WPX // 14, DINO_HPX // 14
POOL_W, POOL_H = 14, 8
TOK_CAM = POOL_W * POOL_H

# name -> (shape tail, dtype)
ARRAYS = {
    "weak": ((5, H, W), np.float16),
    "temporal": ((5, H, W), np.float16),
    "y": ((3, H, W), np.float16),
    "weight": ((H, W), np.float16),
    "mask": ((H, W), np.float16),
    "lod": ((H, W), np.float16),
    "base": ((432, 768, 3), np.uint8),
    "gt": ((432, 768, 3), np.uint8),
    "hole": ((432, 768), np.bool_),
    "rgb_small": ((4, 144, 256, 3), np.uint8),
    "dino_img": ((4, DINO_HPX, DINO_WPX, 3), np.uint8),
    "depth_small": ((4, 144, 256), np.float16),
    "sem_idx": ((4, 72, 128), np.uint8),
    "cam_pose": ((4, 5), np.float32),
    "plan": ((2,), np.float32),
    "meta_num": ((4,), np.float32),  # plan_valid, sample_w, hole_ratio, idx
}
MM = {}
PIDS = []
CACHE_PIDS = set()


def vram_free_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total",
         "--format=csv,noheader"], text=True)
    free, total = [int(x) for x in re.findall(r"\d+", out)[:2]]
    return free, total


def wait_vram_start(max_wait=1800):
    t0 = time.time()
    while True:
        free, total = vram_free_mib()
        print(f"VRAM free={free} total={total} frac={free/total:.3f}", flush=True)
        if free >= 0.30 * total:
            return free, total
        if time.time() - t0 > max_wait:
            raise SystemExit("VRAM 30% start rule not met within timeout")
        time.sleep(60)


def guard():
    waited = 0
    while vram_free_mib()[0] < 6144:
        print("GUARD_WAIT free<6144MiB", waited, flush=True)
        time.sleep(60)
        waited += 60
        if waited > 1800:
            raise SystemExit("GUARD_STOP timeout")


def parse_pid(pid):
    m = re.match(r"(.+)_frame_(\d+)$", pid)
    return m.group(1), int(m.group(2))


def open_memmaps(n, mode):
    os.makedirs(PCACHE, exist_ok=True)
    out = {}
    for name, (tail, dtype) in ARRAYS.items():
        path = os.path.join(PCACHE, name + ".npy")
        out[name] = np.lib.format.open_memmap(
            path, mode=mode, dtype=dtype, shape=(n,) + tail)
    return out


def _init_worker(n, pids, cache_pids):
    global MM, PIDS, CACHE_PIDS
    MM = open_memmaps(n, "r+")
    PIDS = pids
    CACHE_PIDS = set(cache_pids)


def _planner(run, idx):
    def meta(i):
        p = os.path.join(DATA, run, f"frame_{i:06d}", "meta.json")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)

    m0 = meta(idx)
    if m0 is None:
        return np.zeros(2, np.float32), 0.0, None
    yaw = math.radians(m0["ego_rotation"]["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)

    def to_ego(dx, dy):
        return np.array([c * dx + s * dy, -s * dx + c * dy], np.float32)

    plan, valid = None, 0.0
    for step in (30, 10, 3, 1):
        m1 = meta(idx + step)
        if m1 is not None:
            d = to_ego(m1["ego_location"]["x"] - m0["ego_location"]["x"],
                       m1["ego_location"]["y"] - m0["ego_location"]["y"])
            plan = np.clip(d / 10.0, -2, 2).astype(np.float32)
            valid = 1.0
            break
    if plan is None:
        v = m0.get("ego_velocity", {})
        plan = np.clip(to_ego(v.get("x", 0), v.get("y", 0)) / 10.0,
                       -2, 2).astype(np.float32)
        valid = 1.0
    return plan, valid, m0


def _build_one(i):
    pid = PIDS[i]
    run, idx = parse_pid(pid)
    d = np.load(os.path.join(CACHE, pid + ".npz"))
    prev_pid = f"{run}_frame_{idx-3:06d}"
    if prev_pid not in CACHE_PIDS:
        prev_pid = f"{run}_frame_{idx-1:06d}"
    if prev_pid not in CACHE_PIDS:
        prev_pid = pid
    pd = np.load(os.path.join(CACHE, prev_pid + ".npz"))
    base, gt = d["base_pre"], d["gt"]
    hole, lod = d["hole"].astype(bool), d["lod"].astype(np.float32)
    mask = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    weak = [mask.astype(np.float32), hole.astype(np.float32),
            np.clip(lod / 3.0, 0, 1),
            np.clip(dist / 48.0, 0, 1).astype(np.float32),
            pd["hole"].astype(np.float32)]
    diff = (base.astype(np.float32) - pd["base_pre"].astype(np.float32)) / 127.5
    diff = cv2.GaussianBlur(diff, (0, 0), 4)
    temporal = [pd["hole"].astype(np.float32),
                hole.astype(np.float32) - pd["hole"].astype(np.float32)]
    temporal += [diff[..., k] for k in range(3)]
    MM["weak"][i] = np.stack(
        [cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA) for c in weak])
    MM["temporal"][i] = np.stack(
        [cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA) for c in temporal])
    y = (gt.astype(np.float32) - base.astype(np.float32)) / 127.5
    MM["y"][i] = np.moveaxis(
        cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA), -1, 0)
    gt_gray = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gt_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gt_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_w = np.clip(np.sqrt(gx * gx + gy * gy) * 4.0, 0, 1)
    near = np.linspace(0, 1, gt.shape[0], dtype=np.float32)[:, None]
    weight = 1.0 + 3.0 * mask + 2.0 * edge_w + 0.5 * near
    weight = cv2.resize(weight.astype(np.float32), (W, H),
                        interpolation=cv2.INTER_AREA)
    MM["weight"][i] = weight / max(weight.mean(), 1e-6)
    MM["mask"][i] = cv2.resize(mask.astype(np.float32), (W, H),
                               interpolation=cv2.INTER_AREA)
    MM["lod"][i] = cv2.resize(np.clip(lod / 3.0, 0, 1), (W, H),
                              interpolation=cv2.INTER_AREA)
    MM["base"][i] = base
    MM["gt"][i] = gt
    MM["hole"][i] = hole
    sem = np.load(os.path.join(SEM_CACHE, pid + ".npz"))["sem_tag"]
    vehicle = np.isin(sem, [14, 15, 16, 18, 19]).mean()
    roadline = (sem == 24).mean()
    hole_ratio = float(hole.mean())
    sample_w = 1.0 + 2.0 * hole_ratio + 3.0 * float(vehicle) + 2.0 * float(roadline)
    plan, valid, m0 = _planner(run, idx)
    MM["plan"][i] = plan
    MM["meta_num"][i] = [valid, sample_w, hole_ratio, idx]
    frame_dir = os.path.join(DATA, run, f"frame_{idx:06d}")
    ego = m0["ego_location"] if m0 else {"x": 0, "y": 0, "z": 0}
    ego_yaw = m0["ego_rotation"]["yaw"] if m0 else 0.0
    for ci, cam in enumerate(CAMS):
        with Image.open(os.path.join(frame_dir, cam + ".png")) as im:
            rgb = im.convert("RGB")
            MM["dino_img"][i, ci] = np.asarray(
                rgb.resize((DINO_WPX, DINO_HPX), Image.BILINEAR))
            MM["rgb_small"][i, ci] = np.asarray(
                rgb.resize((256, 144), Image.BILINEAR))
        with Image.open(os.path.join(frame_dir, cam + "_depth.png")) as im:
            dep = np.asarray(im).astype(np.float64)
        norm = (dep[..., 0] + dep[..., 1] * 256.0
                + dep[..., 2] * 65536.0) / (256.0 ** 3 - 1.0)
        meters = np.maximum(norm * 1000.0, 0.1)
        logd = np.clip(np.log(meters / 0.1) / np.log(1000.0), 0, 1)
        MM["depth_small"][i, ci] = cv2.resize(
            logd.astype(np.float32), (256, 144), interpolation=cv2.INTER_AREA)
        with Image.open(os.path.join(frame_dir, cam + "_semantic.png")) as im:
            tag = np.asarray(im)[..., 0]
        MM["sem_idx"][i, ci] = cv2.resize(
            tag, (128, 72), interpolation=cv2.INTER_NEAREST)
        if m0 and cam in m0.get("cameras", {}):
            loc = m0["cameras"][cam]["location"]
            rot = m0["cameras"][cam]["rotation"]
            yaw_d = (rot["yaw"] - ego_yaw + 180.0) % 360.0 - 180.0
            MM["cam_pose"][i, ci] = [
                (loc["x"] - ego["x"]) / 5.0, (loc["y"] - ego["y"]) / 5.0,
                (loc["z"] - ego["z"]) / 2.0, yaw_d / 180.0,
                rot["pitch"] / 45.0]
    return i


def build_cache(pids, cache_pids, workers=8):
    marker = os.path.join(PCACHE, "DONE.json")
    if os.path.exists(marker):
        with open(marker) as f:
            info = json.load(f)
        if info.get("pids") == pids:
            print("pcache reuse", flush=True)
            return open_memmaps(len(pids), "r+"), 0.0
    t0 = time.time()
    mm = open_memmaps(len(pids), "w+")
    del mm
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init_worker,
                  initargs=(len(pids), pids, sorted(cache_pids))) as pool:
        for k, _ in enumerate(pool.imap_unordered(
                _build_one, range(len(pids)), chunksize=4), 1):
            if k % 50 == 0:
                print(f"pcache {k}/{len(pids)} sec={time.time()-t0:.1f}",
                      flush=True)
    with open(marker, "w") as f:
        json.dump({"pids": pids}, f)
    print(f"pcache done sec={time.time()-t0:.1f}", flush=True)
    return open_memmaps(len(pids), "r+"), time.time() - t0


def build_dino(torch):
    nn = torch.nn
    F = torch.nn.functional
    dim, heads = 384, 6

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.qkv = nn.Linear(dim, dim * 3, bias=True)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            b, n, c = x.shape
            qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            x = F.scaled_dot_product_attention(q, k, v)
            return self.proj(x.transpose(1, 2).reshape(b, n, c))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = Attention()
            self.ls1 = nn.Parameter(torch.ones(dim))
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                     nn.Linear(dim * 4, dim))
            self.ls2 = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            x = x + self.ls1 * self.attn(self.norm1(x))
            x = x + self.ls2 * self.mlp(self.norm2(x))
            return x

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, dim, 14, 14)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1370, dim))
            self.blocks = nn.ModuleList([Block() for _ in range(12)])
            self.norm = nn.LayerNorm(dim)

        def forward(self, x):
            b = x.shape[0]
            x = self.patch_embed(x)
            gh, gw = x.shape[2], x.shape[3]
            x = x.flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(b, -1, -1)
            pos_cls, pos_patch = self.pos_embed[:, :1], self.pos_embed[:, 1:]
            side = int(math.sqrt(pos_patch.shape[1]))
            pos_patch = pos_patch.reshape(1, side, side, -1).permute(0, 3, 1, 2)
            pos_patch = F.interpolate(pos_patch, size=(gh, gw), mode="bicubic",
                                      align_corners=False)
            pos_patch = pos_patch.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)
            x = torch.cat([cls, x], 1) + torch.cat([pos_cls, pos_patch], 1)
            for blk in self.blocks:
                x = blk(x)
            return self.norm(x)[:, 1:]

    model = ViT()
    state = torch.load(DINO_W, map_location="cpu", weights_only=True)
    renamed = {}
    for k, v in state.items():
        nk = (k.replace("patch_embed.proj.", "patch_embed.")
              .replace(".ls1.gamma", ".ls1").replace(".ls2.gamma", ".ls2")
              .replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.2."))
        renamed[nk] = v
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    print("DINO missing", missing, "unexpected", unexpected, flush=True)
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def dino_tokens(torch, mm, n):
    path = os.path.join(PCACHE, "dino_tok.npy")
    shape = (n, 4, POOL_H, POOL_W, 384)
    marker = os.path.join(PCACHE, "DINO_DONE")
    if os.path.exists(marker) and os.path.exists(path):
        print("dino token cache reuse", flush=True)
        return np.lib.format.open_memmap(path, mode="r+", dtype=np.float16,
                                         shape=shape), 0.0
    F = torch.nn.functional
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16,
                                    shape=shape)
    model = build_dino(torch)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, 16):
            if i % 160 == 0:
                guard()
            batch = np.asarray(mm["dino_img"][i:i + 16]).reshape(
                -1, DINO_HPX, DINO_WPX, 3)
            x = torch.from_numpy(np.ascontiguousarray(batch)).cuda()
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tok = model(x)
            tok = tok.float().reshape(-1, GRID_H, GRID_W, 384).permute(0, 3, 1, 2)
            tok = F.adaptive_avg_pool2d(tok, (POOL_H, POOL_W))
            tok = tok.permute(0, 2, 3, 1).cpu().half().numpy()
            out[i:i + 16] = tok.reshape(-1, 4, POOL_H, POOL_W, 384)
            if i % 160 == 0:
                print(f"DINO {min(i+16, n)}/{n} sec={time.time()-t0:.1f}",
                      flush=True)
    out.flush()
    with open(marker, "w") as f:
        f.write("done")
    del model
    torch.cuda.empty_cache()
    print(f"DINO done sec={time.time()-t0:.1f}", flush=True)
    return out, time.time() - t0


BRANCHES = ["rgb", "depth_geom", "temporal", "diag"]


def build_model(torch, use_diag):
    nn = torch.nn
    F = torch.nn.functional
    base = 24
    branches = BRANCHES if use_diag else BRANCHES[:3]

    def block(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
            nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())

    def down_cnn(in_ch, chans=(32, 64, 128)):
        layers, c = [], in_ch
        for oc in chans:
            layers += [nn.Conv2d(c, oc, 3, stride=2, padding=1),
                       nn.GroupNorm(8, oc), nn.SiLU(),
                       nn.Conv2d(oc, oc, 3, padding=1),
                       nn.GroupNorm(8, oc), nn.SiLU()]
            c = oc
        return nn.Sequential(*layers)

    class CrossInject(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.norm = nn.GroupNorm(8, dim)
            self.q = nn.Conv2d(dim, dim, 1)
            self.kv = nn.Linear(128, dim * 2)
            self.out = nn.Conv2d(dim, dim, 1)
            self.gate = nn.Parameter(torch.tensor(0.5))
            self.heads = 4

        def forward(self, x, tokens):
            b, c, h, w = x.shape
            q = self.q(self.norm(x)).flatten(2).transpose(1, 2)
            k, v = self.kv(tokens).chunk(2, dim=-1)
            hd = c // self.heads
            q = q.reshape(b, h * w, self.heads, hd).transpose(1, 2)
            k = k.reshape(b, tokens.shape[1], self.heads, hd).transpose(1, 2)
            v = v.reshape(b, tokens.shape[1], self.heads, hd).transpose(1, 2)
            att = F.scaled_dot_product_attention(q, k, v)
            att = att.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)
            return x + self.gate * self.out(att)

    class ParallelV(nn.Module):
        def __init__(self):
            super().__init__()
            self.branches = branches
            # RGB branch: DINO proj + token-grid CNN + image CNN
            self.dino_proj = nn.Linear(384, 128)
            self.dino_norm = nn.LayerNorm(128)
            self.dino_cnn = nn.Sequential(
                nn.Conv2d(128, 128, 3, padding=1, groups=128),
                nn.Conv2d(128, 128, 1), nn.SiLU())
            self.rgb_cnn = down_cnn(3)
            self.rgb_proj = nn.Conv2d(128, 128, 1)
            # Depth/geometry branch
            self.depth_cnn = down_cnn(1)
            self.depth_proj = nn.Conv2d(128, 128, 1)
            self.geom_cnn = down_cnn(5, (32, 64, 128))
            self.geom_proj = nn.Conv2d(128, 128, 1)
            # Temporal branch
            self.temp_cnn = down_cnn(5, (32, 64, 128))
            self.temp_proj = nn.Conv2d(128, 128, 1)
            # Diagnostic camera-semantic branch
            self.sem_embed = nn.Embedding(32, 64)
            self.sem_cnn = down_cnn(64, (64, 128, 128))
            self.sem_proj = nn.Conv2d(128, 128, 1)
            # Position / modality / null embeddings
            self.cam_pose_mlp = nn.Sequential(
                nn.Linear(5, 128), nn.SiLU(), nn.Linear(128, 128))
            self.modality = nn.Parameter(torch.zeros(4, 1, 128))
            nn.init.normal_(self.modality, std=0.02)
            self.null_tok = nn.Parameter(torch.zeros(4, 1, 128))
            nn.init.normal_(self.null_tok, std=0.02)
            self.time_embed = nn.Parameter(torch.zeros(1, 1, 128))
            nn.init.normal_(self.time_embed, std=0.02)
            xy = []
            for yy in range(POOL_H):
                for xx in range(POOL_W):
                    xy.append([xx / max(POOL_W - 1, 1) * 2 - 1,
                               yy / max(POOL_H - 1, 1) * 2 - 1])
            self.register_buffer("xy_cam", torch.tensor(xy, dtype=torch.float32))
            xy2 = []
            for yy in range(12):
                for xx in range(24):
                    xy2.append([xx / 23 * 2 - 1, yy / 11 * 2 - 1])
            self.register_buffer("xy_map", torch.tensor(xy2, dtype=torch.float32))
            self.xy_mlp = nn.Sequential(nn.Linear(2, 128), nn.SiLU(),
                                        nn.Linear(128, 128))
            # Generator: stem = coord2 + mask + hole
            self.e1 = block(4, base)
            self.e2 = block(base, base * 2)
            self.e3 = block(base * 2, base * 4)
            self.e4 = block(base * 4, base * 8)
            self.pool = nn.MaxPool2d(2)
            self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
            self.d3 = block(base * 8, base * 4)
            self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
            self.d2 = block(base * 4, base * 2)
            self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.d1 = block(base * 2, base)
            self.inject2 = CrossInject(base * 2)
            self.inject3 = CrossInject(base * 4)
            self.inject4 = CrossInject(base * 8)
            self.injectd3 = CrossInject(base * 4)
            self.injectd2 = CrossInject(base * 2)
            self.gen_head = nn.Conv2d(base, 3, 1)
            self.gauss_head = nn.Conv2d(base, 5, 1)
            self.planner = nn.Sequential(
                nn.Linear(base * 8, 128), nn.SiLU(), nn.Linear(128, 2))
            for head in (self.gen_head, self.gauss_head):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            kernel = torch.tensor([[1., 4., 7., 4., 1.],
                                   [4., 16., 26., 16., 4.],
                                   [7., 26., 41., 26., 7.],
                                   [4., 16., 26., 16., 4.],
                                   [1., 4., 7., 4., 1.]])
            kernel = kernel / kernel.sum()
            self.register_buffer("blur_kernel",
                                 kernel.view(1, 1, 5, 5).repeat(3, 1, 1, 1))
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, H), torch.linspace(-1, 1, W),
                indexing="ij")
            self.register_buffer("coord", torch.stack([xx, yy])[None])

        def cam_tokens(self, feat, cam_pose, modality_idx):
            # feat B,4,128,POOL_H,POOL_W -> B,4*TOK_CAM,128
            b = feat.shape[0]
            t = feat.permute(0, 1, 3, 4, 2).reshape(b, 4, TOK_CAM, 128)
            pose = self.cam_pose_mlp(cam_pose.float())[:, :, None, :]
            xy = self.xy_mlp(self.xy_cam)[None, None]
            t = t + pose + xy + self.modality[modality_idx]
            return t.reshape(b, 4 * TOK_CAM, 128)

        def map_tokens(self, feat, modality_idx, temporal=False):
            # feat B,128,h,w -> B,288,128
            b = feat.shape[0]
            f = F.adaptive_avg_pool2d(feat, (12, 24))
            t = f.flatten(2).transpose(1, 2)
            t = t + self.xy_mlp(self.xy_map)[None] + self.modality[modality_idx]
            if temporal:
                t = t + self.time_embed
            return t

        def branch_tokens(self, bt):
            b = bt["dino"].shape[0]
            out = {}
            # RGB: DINO + CNN
            dino = self.dino_norm(self.dino_proj(bt["dino"].float()))
            dino = dino.permute(0, 1, 4, 2, 3)  # B,4,128,POOL_H,POOL_W
            dino = dino.reshape(b * 4, 128, POOL_H, POOL_W)
            dino = dino + self.dino_cnn(dino)
            dino = dino.reshape(b, 4, 128, POOL_H, POOL_W)
            rgb = bt["rgb"].float() / 127.5 - 1.0
            rgb = rgb.reshape(b * 4, 3, 144, 256)
            rgb_f = self.rgb_proj(self.rgb_cnn(rgb))
            rgb_f = F.adaptive_avg_pool2d(rgb_f, (POOL_H, POOL_W))
            rgb_f = rgb_f.reshape(b, 4, 128, POOL_H, POOL_W)
            out["rgb"] = self.cam_tokens(dino + rgb_f, bt["cam_pose"], 0)
            # Depth + geometry
            dep = bt["depth"].float().reshape(b * 4, 1, 144, 256)
            dep_f = self.depth_proj(self.depth_cnn(dep))
            dep_f = F.adaptive_avg_pool2d(dep_f, (POOL_H, POOL_W))
            dep_f = dep_f.reshape(b, 4, 128, POOL_H, POOL_W)
            geom_f = self.geom_proj(self.geom_cnn(bt["weak"].float()))
            out["depth_geom"] = torch.cat([
                self.cam_tokens(dep_f, bt["cam_pose"], 1),
                self.map_tokens(geom_f, 1)], dim=1)
            # Temporal
            temp_f = self.temp_proj(self.temp_cnn(bt["temporal"].float()))
            out["temporal"] = self.map_tokens(temp_f, 2, temporal=True)
            # Diagnostic semantic
            if "diag" in self.branches:
                sem = self.sem_embed(bt["sem"].long().clamp(0, 31))
                sem = sem.permute(0, 1, 4, 2, 3).reshape(b * 4, 64, 72, 128)
                sem_f = self.sem_proj(self.sem_cnn(sem))
                sem_f = F.adaptive_avg_pool2d(sem_f, (POOL_H, POOL_W))
                sem_f = sem_f.reshape(b, 4, 128, POOL_H, POOL_W)
                out["diag"] = self.cam_tokens(sem_f, bt["cam_pose"], 3)
            return out

        def forward(self, bt, drop=None, override=None):
            # drop: dict branch -> bool tensor B (True = null tokens)
            # override: dict branch -> token tensor from another scene
            toks = self.branch_tokens(bt)
            parts = []
            for bi, name in enumerate(self.branches):
                t = toks[name]
                if override is not None and name in override:
                    t = override[name]
                if drop is not None and name in drop:
                    null = self.null_tok[bi].expand_as(t)
                    m = drop[name].float().view(-1, 1, 1)
                    t = t * (1 - m) + null * m
                parts.append(t)
            tokens = torch.cat(parts, dim=1)
            b = bt["weak"].shape[0]
            stem = torch.cat([
                self.coord.expand(b, -1, -1, -1),
                bt["mask"].float(), bt["hole_small"].float()], dim=1)
            e1 = self.e1(stem)
            e2 = self.inject2(self.e2(self.pool(e1)), tokens)
            e3 = self.inject3(self.e3(self.pool(e2)), tokens)
            e4 = self.inject4(self.e4(self.pool(e3)), tokens)
            d3 = self.injectd3(self.d3(torch.cat([self.up3(e4), e3], 1)), tokens)
            d2 = self.injectd2(self.d2(torch.cat([self.up2(d3), e2], 1)), tokens)
            d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
            gen = self.gen_head(d1)
            gauss = self.gauss_head(d1)
            gauss_rgb = gauss[:, :3]
            opacity = torch.sigmoid(gauss[:, 3:4])
            scale = torch.sigmoid(gauss[:, 4:5])
            blurred = F.conv2d(gauss_rgb, self.blur_kernel, padding=2, groups=3)
            gauss_render = (1 - scale) * gauss_rgb + scale * blurred
            residual = 0.5 * gen + 0.5 * opacity * gauss_render
            planner = self.planner(e4.mean(dim=(2, 3)))
            return {"residual": residual, "gauss_rgb": gauss_rgb,
                    "opacity_logit": gauss[:, 3:4], "scale": scale,
                    "planner": planner}

    return ParallelV().cuda()


def flip_cam_array(a):
    # a (4,...) camera order front,left,right,rear; flip width last spatial
    order = [0, 2, 1, 3]
    return a[order][..., ::-1] if a.ndim >= 3 else a[order]


def batch_tensors(torch, mm, dino_tok, idxs, flips, src_idxs=None):
    """src_idxs: per-sample source index for branch inputs (shuffle)."""
    rows = []
    for j, i in enumerate(idxs):
        src = int(src_idxs[j]) if src_idxs is not None else int(i)
        flip = bool(flips[j])
        weak = np.asarray(mm["weak"][i], np.float32)
        temporal = np.asarray(mm["temporal"][src], np.float32)
        # geometry branch uses weak of src, stem mask/hole of i
        weak_src = np.asarray(mm["weak"][src], np.float32)
        y = np.asarray(mm["y"][i], np.float32)
        w = np.asarray(mm["weight"][i], np.float32)
        mask = np.asarray(mm["mask"][i], np.float32)
        lod = np.asarray(mm["lod"][i], np.float32)
        dino = np.asarray(dino_tok[src], np.float32)
        rgb = np.asarray(mm["rgb_small"][src])
        depth = np.asarray(mm["depth_small"][src], np.float32)
        sem = np.asarray(mm["sem_idx"][src])
        cam_pose = np.asarray(mm["cam_pose"][src], np.float32).copy()
        plan = np.asarray(mm["plan"][i], np.float32).copy()
        if flip:
            weak = weak[:, :, ::-1]
            weak_src = weak_src[:, :, ::-1]
            temporal = temporal[:, :, ::-1]
            y, w = y[:, :, ::-1], w[:, ::-1]
            mask, lod = mask[:, ::-1], lod[:, ::-1]
            dino = dino[[0, 2, 1, 3]][:, :, ::-1, :]
            rgb = rgb[[0, 2, 1, 3]][:, :, ::-1, :]
            depth = depth[[0, 2, 1, 3]][:, :, ::-1]
            sem = sem[[0, 2, 1, 3]][:, :, ::-1]
            cam_pose = cam_pose[[0, 2, 1, 3]].copy()
            cam_pose[:, 1] *= -1
            cam_pose[:, 3] *= -1
            plan[1] = -plan[1]
        rows.append({
            "weak": np.ascontiguousarray(weak_src),
            "temporal": np.ascontiguousarray(temporal),
            "y": np.ascontiguousarray(y), "w": np.ascontiguousarray(w),
            "mask": np.ascontiguousarray(mask),
            "hole_small": np.ascontiguousarray(weak[1]),
            "lod": np.ascontiguousarray(lod),
            "dino": np.ascontiguousarray(dino),
            "rgb": np.ascontiguousarray(rgb),
            "depth": np.ascontiguousarray(depth),
            "sem": np.ascontiguousarray(sem),
            "cam_pose": cam_pose, "plan": plan,
            "plan_valid": float(mm["meta_num"][i][0]),
        })
    dev = "cuda"
    bt = {}
    for k in rows[0]:
        arr = np.stack([r[k] for r in rows])
        bt[k] = torch.as_tensor(arr, device=dev)
    bt["w"] = bt["w"][:, None]
    bt["mask"] = bt["mask"][:, None]
    bt["hole_small"] = bt["hole_small"][:, None]
    bt["lod"] = bt["lod"][:, None]
    return bt


def loss_fn(torch, out, bt):
    F = torch.nn.functional
    w = bt["w"]
    final_l1 = (w * (out["residual"] - bt["y"]).abs()).mean()
    final_mse = (w * (out["residual"] - bt["y"]) ** 2).mean()
    gauss_l1 = (w * bt["mask"] * (out["gauss_rgb"] - bt["y"]).abs()).mean()
    opacity = F.binary_cross_entropy_with_logits(out["opacity_logit"], bt["mask"])
    scale = F.mse_loss(out["scale"], bt["lod"])
    if bt["plan_valid"].sum() > 0:
        planner = (((out["planner"] - bt["plan"]) ** 2).mean(1)
                   * bt["plan_valid"]).sum() / bt["plan_valid"].sum()
    else:
        planner = torch.zeros((), device="cuda")
    total = (final_l1 + 0.5 * final_mse + 0.2 * gauss_l1 + 0.05 * opacity
             + 0.02 * scale + 0.1 * planner)
    return total, {"final_l1": final_l1, "planner": planner}


def train_arm(torch, mode, mm, dino_tok, train_idx, hard_idx, schedule, steps):
    use_diag = mode == "parallel_diag"
    torch.manual_seed(0)
    model = build_model(torch, use_diag)
    print(mode, "params", sum(p.numel() for p in model.parameters()),
          "branches", model.branches, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if step % 10 == 1:
            guard()
        idx, flips, drops = schedule[step - 1]
        opt.zero_grad()
        agg = {"loss": 0.0, "l1": 0.0, "contrast": 0.0, "gap": 0.0,
               "planner": 0.0}
        # Microbatch 2 + accumulation: same batch-8 schedule, but other
        # users can fill VRAM between guard checks (OOM 2026-12-31 16:13).
        for a, b in ((0, 2), (2, 4), (4, 6), (6, 8)):
            bt = batch_tensors(torch, mm, dino_tok, idx[a:b], flips[a:b])
            drop = {name: torch.as_tensor(drops[bi][a:b], device="cuda")
                    for bi, name in enumerate(model.branches)}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt, drop=drop)
            loss, parts = loss_fn(torch, out, bt)
            hard_src = [hard_idx[int(i)] for i in idx[a:b]]
            bt_h = batch_tensors(torch, mm, dino_tok, idx[a:b], flips[a:b],
                                 src_idxs=hard_src)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_h = model(bt_h, drop=drop)
            l1_h = (bt["w"] * (out_h["residual"] - bt["y"]).abs()).mean()
            gap = l1_h - parts["final_l1"]
            contrast = torch.relu(0.02 - gap) * 2.0
            loss = loss + contrast
            (loss / 4.0).backward()
            agg["loss"] += float(loss.detach()) / 4.0
            agg["l1"] += float(parts["final_l1"].detach()) / 4.0
            agg["contrast"] += float(contrast.detach()) / 4.0
            agg["gap"] += float(gap.detach()) / 4.0
            agg["planner"] += float(parts["planner"].detach()) / 4.0
            del bt, bt_h, out, out_h, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            row = {"step": step, "loss": round(agg["loss"], 5),
                   "l1": round(agg["l1"], 5),
                   "contrast": round(agg["contrast"], 5),
                   "gap": round(agg["gap"], 5),
                   "planner": round(agg["planner"], 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print(mode, row, flush=True)
    gates = {k: round(float(v.detach()), 5) for k, v in
             [("inject2", model.inject2.gate), ("inject3", model.inject3.gate),
              ("inject4", model.inject4.gate),
              ("injectd3", model.injectd3.gate),
              ("injectd2", model.injectd2.gate)]}
    torch.save({"state": model.state_dict(), "mode": mode, "hist": hist,
                "gates": gates}, os.path.join(OUT, f"{mode}.pt"))
    model.eval()
    return model, hist, gates, time.time() - t0


def box_blur(x, win=7):
    pad = win // 2
    xp = np.pad(x, pad, mode="reflect")
    c = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = x.shape
    return (c[win:win + h, win:win + w] - c[0:h, win:win + w]
            - c[win:win + h, 0:w] + c[0:h, 0:w]) / (win * win)


def ssim_gray(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = box_blur(a), box_blur(b)
    var_a = np.maximum(box_blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(box_blur(b * b) - mu_b ** 2, 0)
    cov = box_blur(a * b) - mu_a * mu_b
    return float(np.mean((2 * mu_a * mu_b + c1) * (2 * cov + c2) /
                         ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))))


def edge_f1(gen, gt, tol=2):
    eg = cv2.Canny(cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY), 100, 200) > 0
    et = cv2.Canny(cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY), 100, 200) > 0
    if eg.sum() == 0 or et.sum() == 0:
        return 0.0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    prec = float((eg & (cv2.dilate(et.astype(np.uint8), k) > 0)).sum() / eg.sum())
    rec = float((et & (cv2.dilate(eg.astype(np.uint8), k) > 0)).sum() / et.sum())
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def metrics(final, gt, hole):
    mse = float(np.mean((final.astype(np.float64) - gt.astype(np.float64)) ** 2))
    out = {"ssim": ssim_gray(final.mean(-1), gt.mean(-1)),
           "psnr": 10 * math.log10(255 ** 2 / max(mse, 1e-9)),
           "edge_f1": edge_f1(final, gt)}
    if hole.any():
        d = final[hole].astype(np.float64) - gt[hole].astype(np.float64)
        out["hole_mae"] = float(np.abs(d).mean())
        out["hole_psnr"] = 10 * math.log10(
            255 ** 2 / max(float((d ** 2).mean()), 1e-9))
    return out


def predict(torch, model, mm, dino_tok, idxs, hard_map,
            drop_branches=(), shuffle_branches=()):
    preds = {}
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(idxs), 2):
            batch_idx = idxs[s:s + 2]
            flips = np.zeros(len(batch_idx), bool)
            bt = batch_tensors(torch, mm, dino_tok, batch_idx, flips)
            override = None
            if shuffle_branches:
                hard_src = [hard_map[int(i)] for i in batch_idx]
                bt_h = batch_tensors(torch, mm, dino_tok, batch_idx, flips,
                                     src_idxs=hard_src)
                toks_h = model.branch_tokens(bt_h)
                override = {name: toks_h[name] for name in shuffle_branches}
            drop = None
            if drop_branches:
                drop = {name: torch.ones(len(batch_idx), dtype=torch.bool,
                                         device="cuda")
                        for name in drop_branches}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt, drop=drop, override=override)
            resid = out["residual"].float().cpu().numpy()
            for i, r in zip(batch_idx, resid):
                base = np.asarray(mm["base"][i])
                hole = np.asarray(mm["hole"][i])
                r768 = cv2.resize(np.moveaxis(r, 0, -1), (768, 432),
                                  interpolation=cv2.INTER_LINEAR)
                raw = np.clip(base.astype(np.float32) + r768 * 127.5, 0, 255)
                mask = cv2.dilate(hole.astype(np.uint8),
                                  np.ones((9, 9), np.uint8)) > 0
                dm = cv2.distanceTransform(mask.astype(np.uint8),
                                           cv2.DIST_L2, 5)
                alpha = np.clip(dm / 48.0, 0, 1) * 0.30
                comp = np.clip(np.round(base.astype(np.float32)
                                        + alpha[..., None] *
                                        (raw - base.astype(np.float32))),
                               0, 255).astype(np.uint8)
                preds[int(i)] = comp
    return preds, (time.time() - t0) / max(len(idxs), 1)


def aggregate(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in rows[0].keys()}


def label(img, text):
    pil = Image.fromarray(img.copy())
    dr = ImageDraw.Draw(pil)
    dr.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    dr.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "media"), exist_ok=True)
    free, total = wait_vram_start()
    cache_pids = {f[:-4] for f in os.listdir(CACHE) if f.endswith(".npz")}
    train_pids = sorted(p for p in cache_pids if p.startswith("o2best_"))
    eval15_pids = [f"{r}_frame_{i:06d}" for r, i in EVAL15]
    disp_pids = [f"{r}_frame_{i:06d}" for r, i in DISP]
    pids = train_pids + eval15_pids + disp_pids
    n_train, n_eval = len(train_pids), len(eval15_pids)
    train_idx = list(range(n_train))
    eval_idx = list(range(n_train, n_train + n_eval))
    disp_idx = list(range(n_train + n_eval, len(pids)))
    print("train/eval15/disp", n_train, n_eval, len(disp_idx), flush=True)
    mm, cache_sec = build_cache(pids, cache_pids, workers=args.workers)
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0), flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    dino_tok, dino_sec = dino_tokens(torch, mm, len(pids))

    runs = [parse_pid(p)[0] for p in pids]
    hole_ratio = np.asarray(mm["meta_num"][:, 2], np.float64)
    hard_idx = {}
    for i in train_idx:
        cands = [j for j in train_idx if runs[j] == runs[i]
                 and abs(int(mm["meta_num"][j][3])
                         - int(mm["meta_num"][i][3])) > 60]
        hard_idx[i] = min(cands, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))

    def eval_hard(idxs):
        return {i: min((j for j in idxs if j != i),
                       key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))
                for i in idxs}

    rng_sample = np.random.default_rng(0)
    rng_aug = np.random.default_rng(100)
    probs = np.asarray(mm["meta_num"][train_idx, 1], np.float64)
    probs = probs / probs.sum()
    schedule = []
    for _ in range(args.steps):
        pos = rng_sample.choice(n_train, size=8, p=probs)
        idx = np.array([train_idx[p] for p in pos])
        flips = rng_aug.random(8) < 0.5
        drops = rng_aug.random((4, 8)) < 0.15
        schedule.append((idx, flips, drops))

    models, hists, gates, train_sec = {}, {}, {}, {}
    for mode in ("parallel", "parallel_diag"):
        wait_vram_start(max_wait=3600)
        models[mode], hists[mode], gates[mode], train_sec[mode] = train_arm(
            torch, mode, mm, dino_tok, train_idx, hard_idx, schedule, args.steps)

    pred_sets, infer_sec = {}, {}
    for set_name, idxs in (("eval15", eval_idx), ("disp50", disp_idx)):
        hard = eval_hard(idxs)
        pred_sets[set_name] = {
            "input": {i: np.asarray(mm["base"][i]).copy() for i in idxs}}
        for mode in ("parallel", "parallel_diag"):
            model = models[mode]
            preds, sec = predict(torch, model, mm, dino_tok, idxs, hard)
            pred_sets[set_name][mode] = preds
            infer_sec[f"{set_name}_{mode}"] = round(sec, 4)
            pred_sets[set_name][mode + "_all_remove"], _ = predict(
                torch, model, mm, dino_tok, idxs, hard,
                drop_branches=model.branches)
            pred_sets[set_name][mode + "_all_shuffle"], _ = predict(
                torch, model, mm, dino_tok, idxs, hard,
                shuffle_branches=model.branches)
            for branch in model.branches:
                pred_sets[set_name][f"{mode}_remove_{branch}"], _ = predict(
                    torch, model, mm, dino_tok, idxs, hard,
                    drop_branches=[branch])
                pred_sets[set_name][f"{mode}_shuffle_{branch}"], _ = predict(
                    torch, model, mm, dino_tok, idxs, hard,
                    shuffle_branches=[branch])

    sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from geo_depth_o_boundary_color import apply_ego
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    summary = {
        "probe": "V ORV probe3 parallel-encoder redesign (not official ORV)",
        "stopped_probe2": "weak_channel trained; weak_fusion stopped at "
                          "1750/2000 steps by Lee instruction 2026-12-31 "
                          "15:51 KST; no probe2 eval scores",
        "conditions": {
            "server": "sub2",
            "vram_free_start_mib": free,
            "vram_total_mib": total,
            "steps_per_arm": args.steps,
            "batch": 8,
            "train_frames": n_train,
            "branches": {
                "rgb": "fisheye 1920x1080 DINOv2 ViT-S/14 (728x406 resize, "
                       "pooled 8x14/camera) + shared CNN on 256x144 RGB",
                "depth_geom": "fisheye depth CNN (log depth) + geometry/mask "
                              "CNN (mask/hole/lod/dist/prev_hole)",
                "temporal": "prev_hole + hole change + blurred base change CNN",
                "diag": "camera semantic embedding+CNN, parallel_diag only; "
                        "map/instance/actor-box not included",
            },
            "adapter": "Spatial Adapter cross-attention e2/e3/e4/d3/d2, "
                       "camera-pose + grid-xy + modality + time embeddings, "
                       "gate init 0.5",
            "generator_stem": "coordinate grid + mask + hole only",
            "branch_dropout": 0.15,
            "contrastive": "all-branch hard-negative shuffle margin0.02 "
                           "weight2.0",
            "semantic_target_input": False,
            "supervision_render": "768x432 cache continuity; 1920 scores are "
                                  "upscaled-GT diagnostic only",
            "composite": "feather48_a30 + Model3 ego",
            "heads": ["generation residual",
                      "Gaussian-proxy opacity/scale/color",
                      "planner displacement"],
            "cache_sec": round(cache_sec, 1),
            "dino_sec": round(dino_sec, 1),
            "train_sec": {k: round(v, 1) for k, v in train_sec.items()},
            "infer_sec_per_frame_model_only": infer_sec,
        },
        "hist": hists, "gates": gates, "arms": {},
    }
    final_imgs = {}
    for set_name, idxs in (("eval15", eval_idx), ("disp50", disp_idx)):
        summary["arms"][set_name] = {}
        final_imgs[set_name] = {}
        for arm, preds in pred_sets[set_name].items():
            rows, rows1920, imgs = [], [], {}
            for i in idxs:
                gt = np.asarray(mm["gt"][i])
                hole = np.asarray(mm["hole"][i])
                final = apply_ego(preds[i])
                imgs[i] = final
                rows.append(metrics(final, gt, hole))
                f1920 = cv2.resize(final, (1920, 1080),
                                   interpolation=cv2.INTER_LINEAR)
                g1920 = cv2.resize(gt, (1920, 1080),
                                   interpolation=cv2.INTER_LINEAR)
                mse = float(np.mean((f1920.astype(np.float64)
                                     - g1920.astype(np.float64)) ** 2))
                rows1920.append({
                    "ssim1920_upscaled_gt": ssim_gray(f1920.mean(-1),
                                                      g1920.mean(-1)),
                    "psnr1920_upscaled_gt": 10 * math.log10(
                        255 ** 2 / max(mse, 1e-9))})
            agg = aggregate(rows)
            agg.update(aggregate(rows1920))
            if set_name == "disp50":
                gt_motion = np.mean([
                    np.abs(np.asarray(mm["gt"][idxs[k + 1]]).astype(float)
                           - np.asarray(mm["gt"][idxs[k]]).astype(float)).mean()
                    for k in range(len(idxs) - 1)])
                motion = np.mean([
                    np.abs(imgs[idxs[k + 1]].astype(float)
                           - imgs[idxs[k]].astype(float)).mean()
                    for k in range(len(idxs) - 1)])
                agg["background_motion_ratio"] = round(
                    float(motion / gt_motion), 4)
            summary["arms"][set_name][arm] = agg
            final_imgs[set_name][arm] = imgs
            print(set_name, arm, agg, flush=True)

    rep = [eval_idx[k] for k in (0, 3, 6, 9, 12, 14)]
    arms_media = ["input", "parallel", "parallel_all_remove",
                  "parallel_all_shuffle", "parallel_diag",
                  "parallel_diag_all_shuffle"]
    rows_img = []
    for i in rep:
        cells = [label(cv2.resize(np.asarray(mm["gt"][i]), (256, 144)),
                       "GT " + pids[i])]
        for arm in arms_media:
            cells.append(label(cv2.resize(
                final_imgs["eval15"][arm][i], (256, 144)), arm))
        rows_img.append(np.concatenate(cells, axis=1))
    Image.fromarray(np.concatenate(rows_img, axis=0)).save(
        os.path.join(OUT, "media", "contact_v_probe3.jpg"), quality=90)
    for arm in ("parallel", "parallel_diag", "parallel_all_shuffle"):
        frames_dir = os.path.join(OUT, "media", f"frames_{arm}")
        os.makedirs(frames_dir, exist_ok=True)
        for k, i in enumerate(disp_idx):
            gt = cv2.resize(np.asarray(mm["gt"][i]), (512, 288))
            pr = cv2.resize(final_imgs["disp50"][arm][i], (512, 288))
            frame = np.concatenate([label(gt, "GT"), label(pr, arm)], axis=1)
            Image.fromarray(frame).save(os.path.join(frames_dir, f"{k:03d}.png"))
        subprocess.run([
            "ffmpeg", "-y", "-framerate", "10", "-i",
            os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            os.path.join(OUT, "media", f"gt_vs_{arm}.mp4")],
            check=True, capture_output=True)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("DONE", json.dumps(summary["arms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
