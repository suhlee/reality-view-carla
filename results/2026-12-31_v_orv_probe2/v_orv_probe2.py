#!/usr/bin/env python3
"""V안 ORV follow-up probe2 on sub2.

Official ORV code/models are not released, so this is not official ORV.
It tests the published structure in miniature with the missing piece from
probe1: frozen DINOv2 tokens from the original four fisheye cameras
(front/left/right/rear, 1920x1080 source) fused directly into a shared
scene representation, compared against a weak-geometry arm.

Arms (same data, steps, batch, sample order, hard negatives):
  weak_channel   weak geometry (mask/hole/lod/dist/prev_hole, no RGB/edge)
                 + fisheye-4 DINO channel-concat control
  weak_fusion    weak geometry + fisheye-4 DINO cross-attention fusion
  strong_fusion  strong geometry (base/g/prev RGB + weak channels + edge)
                 + same fisheye-4 DINO cross-attention fusion
Controls per fusion arm: remove (DINO zero), shuffle (hard-negative scene
DINO), camera_shuffle (camera order permuted, diagnostic).
Input-use evidence only if fusion > remove AND fusion > shuffle.

Input-use design: hard-negative contrastive (margin 0.02, weight 2.0),
cross-attention repeated at e2/e3/e4/d3/d2 with gate init 0.5, DINO
bottleneck (per-camera 12x20 tokens -> 128d), DINO group dropout 0.15,
temporal dropout 0.15 (strong arm), long-tail oversampling, hole/edge/near
weighted target loss. Semantic GT is not an input; sem_tag is used only for
long-tail sampling weights. Planner meta is training supervision only.
Supervision/render use the 768x432 cache for continuity with probe1;
1920 scores are upscaled-GT diagnostics only, not native-1920 evidence.
DINO reads each 1920x1080 fisheye resized to 728x406 (patch grid 52x29),
then tokens are pooled per camera to 12x20 before fusion.
"""
import argparse, json, math, os, re, subprocess, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/o2-flux-queue-20261230"
Q14 = os.path.join(ROOT, "q14_semantic")
CACHE = os.path.join(Q14, "cache")
SEM_CACHE = os.path.join(Q14, "sem_cache")
DATA = os.path.join(Q14, "data")
OUT = "/mnt/hdd/suhlee/v-orv-probe-20261231/probe2_fisheye4_weakgeom"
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
GRID_W, GRID_H = DINO_WPX // 14, DINO_HPX // 14  # 52 x 29
POOL_W, POOL_H = 20, 12
TOK_PER_CAM = POOL_W * POOL_H  # 240, total 960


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


def planner_target(pid):
    run, idx = parse_pid(pid)

    def meta(i):
        p = os.path.join(DATA, run, f"frame_{i:06d}", "meta.json")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)

    m0 = meta(idx)
    if m0 is None:
        return np.zeros(2, np.float32), 0.0
    yaw = math.radians(m0["ego_rotation"]["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)

    def to_ego(dx, dy):
        return np.array([c * dx + s * dy, -s * dx + c * dy], np.float32)

    for step in (30, 10, 3, 1):
        m1 = meta(idx + step)
        if m1 is not None:
            d = to_ego(m1["ego_location"]["x"] - m0["ego_location"]["x"],
                       m1["ego_location"]["y"] - m0["ego_location"]["y"])
            return np.clip(d / 10.0, -2, 2).astype(np.float32), 1.0
    v = m0.get("ego_velocity", {})
    return np.clip(to_ego(v.get("x", 0), v.get("y", 0)) / 10.0,
                   -2, 2).astype(np.float32), 1.0


def resize(arr, interp=cv2.INTER_AREA):
    return cv2.resize(arr, (W, H), interpolation=interp)


def load_sample(pid, cache_pids):
    d = np.load(os.path.join(CACHE, pid + ".npz"))
    run, idx = parse_pid(pid)
    prev_pid = f"{run}_frame_{idx-3:06d}"
    if prev_pid not in cache_pids:
        prev_pid = f"{run}_frame_{idx-1:06d}"
    if prev_pid not in cache_pids:
        prev_pid = pid
    pd = np.load(os.path.join(CACHE, prev_pid + ".npz"))
    base, g, gt = d["base_pre"], d["g"], d["gt"]
    hole, lod = d["hole"].astype(bool), d["lod"].astype(np.float32)
    mask = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    weak = [mask.astype(np.float32), hole.astype(np.float32),
            np.clip(lod / 3.0, 0, 1),
            np.clip(dist / 48.0, 0, 1).astype(np.float32),
            pd["hole"].astype(np.float32)]
    strong = [base[..., i].astype(np.float32) / 127.5 - 1 for i in range(3)]
    strong += [g[..., i].astype(np.float32) / 127.5 - 1 for i in range(3)]
    strong += [pd["base_pre"][..., i].astype(np.float32) / 127.5 - 1
               for i in range(3)]
    strong += weak[:3] + [edge] + weak[3:]
    x_weak = np.stack([resize(c) for c in weak]).astype(np.float32)
    x_strong = np.stack([resize(c) for c in strong]).astype(np.float32)
    y = (gt.astype(np.float32) - base.astype(np.float32)) / 127.5
    y = np.moveaxis(resize(y), -1, 0).astype(np.float32)
    gt_gray = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gt_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gt_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_w = np.clip(np.sqrt(gx * gx + gy * gy) * 4.0, 0, 1)
    near = np.linspace(0, 1, gt.shape[0], dtype=np.float32)[:, None]
    weight = 1.0 + 3.0 * mask + 2.0 * edge_w + 0.5 * near
    weight = resize(weight.astype(np.float32))
    weight = (weight / max(weight.mean(), 1e-6)).astype(np.float32)
    sem = np.load(os.path.join(SEM_CACHE, pid + ".npz"))["sem_tag"]
    vehicle = np.isin(sem, [14, 15, 16, 18, 19]).mean()
    roadline = (sem == 24).mean()
    hole_ratio = float(hole.mean())
    sample_w = 1.0 + 2.0 * hole_ratio + 3.0 * float(vehicle) + 2.0 * float(roadline)
    plan, plan_valid = planner_target(pid)
    frame_dir = os.path.join(DATA, run, f"frame_{idx:06d}")
    cam_paths = [os.path.join(frame_dir, cam + ".png") for cam in CAMS]
    for p in cam_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    return {
        "pid": pid, "run": run, "idx": idx,
        "x_weak": x_weak, "x_strong": x_strong, "y": y,
        "weight": weight, "mask": resize(mask.astype(np.float32)),
        "lod": resize(np.clip(lod / 3.0, 0, 1)),
        "base": base, "gt": gt, "hole": hole,
        "hole_ratio": hole_ratio, "sample_w": float(sample_w),
        "plan": plan, "plan_valid": plan_valid, "cam_paths": cam_paths,
    }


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


def precompute_dino(torch, samples):
    """Return dict pid -> float16 array (4, POOL_H, POOL_W, 384)."""
    F = torch.nn.functional
    model = build_dino(torch)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    feats = {}
    jobs = [(s, ci) for s in samples for ci in range(4)]
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(jobs), 32):
            if i % (32 * 20) == 0:
                guard()
            batch = jobs[i:i + 32]
            imgs = []
            for s, ci in batch:
                with Image.open(s["cam_paths"][ci]) as im:
                    im = im.convert("RGB").resize((DINO_WPX, DINO_HPX),
                                                  Image.BILINEAR)
                    imgs.append(np.asarray(im))
            x = torch.from_numpy(np.stack(imgs)).cuda().permute(0, 3, 1, 2)
            x = (x.float() / 255.0 - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tok = model(x)
            tok = tok.float().reshape(-1, GRID_H, GRID_W, 384).permute(0, 3, 1, 2)
            tok = F.adaptive_avg_pool2d(tok, (POOL_H, POOL_W))
            tok = tok.permute(0, 2, 3, 1).cpu().half().numpy()
            for (s, ci), t in zip(batch, tok):
                if s["pid"] not in feats:
                    feats[s["pid"]] = np.zeros((4, POOL_H, POOL_W, 384),
                                               np.float16)
                feats[s["pid"]][ci] = t
            if (i // 32) % 10 == 0:
                print(f"DINO fisheye {min(i+32, len(jobs))}/{len(jobs)} "
                      f"sec={time.time()-t0:.1f}", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"DINO done sec={time.time()-t0:.1f}", flush=True)
    return feats, time.time() - t0


def build_model(torch, mode):
    nn = torch.nn
    F = torch.nn.functional
    base = 24
    geom_ch = 5 if mode.startswith("weak") else 15
    in_ch = geom_ch + (16 if mode == "weak_channel" else 0)

    def block(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
            nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())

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
            kv = self.kv(tokens)
            k, v = kv.chunk(2, dim=-1)
            hd = c // self.heads
            q = q.reshape(b, h * w, self.heads, hd).transpose(1, 2)
            k = k.reshape(b, tokens.shape[1], self.heads, hd).transpose(1, 2)
            v = v.reshape(b, tokens.shape[1], self.heads, hd).transpose(1, 2)
            att = F.scaled_dot_product_attention(q, k, v)
            att = att.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)
            return x + self.gate * self.out(att)

    class VProbe2(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            self.dino_proj = nn.Linear(384, 128)
            self.dino_norm = nn.LayerNorm(128)
            self.cam_embed = nn.Parameter(torch.zeros(4, 1, 128))
            nn.init.normal_(self.cam_embed, std=0.02)
            self.channel_proj = nn.Linear(384, 16)
            self.e1 = block(in_ch, base)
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

        def bottleneck_tokens(self, dino):
            # dino: B,4,POOL_H,POOL_W,384 -> B,960,128 with camera embedding
            b = dino.shape[0]
            t = self.dino_norm(self.dino_proj(dino.float()))
            t = t.reshape(b, 4, TOK_PER_CAM, 128) + self.cam_embed[None]
            return t.reshape(b, 4 * TOK_PER_CAM, 128)

        def forward(self, x, dino):
            if self.mode == "weak_channel":
                b = dino.shape[0]
                t = self.channel_proj(dino.float().mean(dim=1))
                t = t.permute(0, 3, 1, 2)
                t = F.interpolate(t, size=x.shape[2:], mode="bilinear",
                                  align_corners=False)
                x = torch.cat([x, t.to(x.dtype)], 1)
                tokens = None
            else:
                tokens = self.bottleneck_tokens(dino)
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            if tokens is not None:
                e2 = self.inject2(e2, tokens)
            e3 = self.e3(self.pool(e2))
            if tokens is not None:
                e3 = self.inject3(e3, tokens)
            e4 = self.e4(self.pool(e3))
            if tokens is not None:
                e4 = self.inject4(e4, tokens)
            d3 = self.d3(torch.cat([self.up3(e4), e3], 1))
            if tokens is not None:
                d3 = self.injectd3(d3, tokens)
            d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
            if tokens is not None:
                d2 = self.injectd2(d2, tokens)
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
            return {"residual": residual, "gen": gen, "gauss_rgb": gauss_rgb,
                    "opacity_logit": gauss[:, 3:4], "scale": scale,
                    "planner": planner}

    return VProbe2().cuda()


def flip_tokens(tok):
    # tok (4,POOL_H,POOL_W,384) order front,left,right,rear.
    # Horizontal flip: swap left/right, flip each camera grid width.
    order = [0, 2, 1, 3]
    return tok[order][:, :, ::-1, :]


def batch_tensors(torch, batch, feats, mode, flips, dino_override=None,
                  dino_zero=None, temporal_zero=None, camera_perm=None):
    xs, ys, ws, masks, lods, plans, plan_valid, dinos = [], [], [], [], [], [], [], []
    xkey = "x_weak" if mode.startswith("weak") else "x_strong"
    for i, s in enumerate(batch):
        x = s[xkey].copy()
        y, w = s["y"].copy(), s["weight"].copy()
        mask, lod, plan = s["mask"].copy(), s["lod"].copy(), s["plan"].copy()
        src = dino_override[i] if dino_override is not None else s
        tok = feats[src["pid"]].astype(np.float32).copy()
        if camera_perm is not None:
            tok = tok[camera_perm]
        if flips[i]:
            x, y, w = x[:, :, ::-1], y[:, :, ::-1], w[:, ::-1]
            mask, lod = mask[:, ::-1], lod[:, ::-1]
            plan = plan.copy()
            plan[1] = -plan[1]
            tok = flip_tokens(tok)
        if temporal_zero is not None and temporal_zero[i] and x.shape[0] == 15:
            x[6:9] = 0
            x[14] = 0
        if dino_zero is not None and dino_zero[i]:
            tok[:] = 0
        xs.append(np.ascontiguousarray(x))
        ys.append(np.ascontiguousarray(y))
        ws.append(np.ascontiguousarray(w))
        masks.append(np.ascontiguousarray(mask))
        lods.append(np.ascontiguousarray(lod))
        plans.append(plan)
        plan_valid.append(s["plan_valid"])
        dinos.append(np.ascontiguousarray(tok))
    dev = "cuda"
    return {
        "x": torch.as_tensor(np.stack(xs), device=dev),
        "y": torch.as_tensor(np.stack(ys), device=dev),
        "w": torch.as_tensor(np.stack(ws), device=dev)[:, None],
        "mask": torch.as_tensor(np.stack(masks), device=dev)[:, None],
        "lod": torch.as_tensor(np.stack(lods), device=dev)[:, None],
        "plan": torch.as_tensor(np.stack(plans), device=dev),
        "plan_valid": torch.as_tensor(np.array(plan_valid), device=dev),
        "dino": torch.as_tensor(np.stack(dinos), device=dev),
    }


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


def train_arm(torch, mode, train, feats, hard_map, schedule, steps):
    torch.manual_seed(0)
    model = build_model(torch, mode)
    print(mode, "params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if step % 100 == 1:
            guard()
        idx, flips, dino_zero, temporal_zero = schedule[step - 1]
        batch = [train[i] for i in idx]
        if mode == "weak_channel":
            dino_zero = np.zeros(8, bool)
        bt = batch_tensors(torch, batch, feats, mode, flips,
                           dino_zero=dino_zero, temporal_zero=temporal_zero)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(bt["x"], bt["dino"])
        loss, parts = loss_fn(torch, out, bt)
        contrast = torch.zeros((), device="cuda")
        gap = torch.zeros((), device="cuda")
        if mode != "weak_channel":
            hard_batch = [hard_map[s["pid"]] for s in batch]
            bt_h = batch_tensors(torch, batch, feats, mode, flips,
                                 dino_override=hard_batch,
                                 temporal_zero=temporal_zero)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_h = model(bt_h["x"], bt_h["dino"])
            l1_h = (bt["w"] * (out_h["residual"] - bt["y"]).abs()).mean()
            gap = l1_h - parts["final_l1"]
            contrast = torch.relu(0.02 - gap) * 2.0
            loss = loss + contrast
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "l1": round(float(parts["final_l1"].detach()), 5),
                   "contrast": round(float(contrast.detach()), 5),
                   "gap": round(float(gap.detach()), 5),
                   "planner": round(float(parts["planner"].detach()), 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print(mode, row, flush=True)
    gates = {}
    if mode != "weak_channel":
        gates = {k: round(float(v.detach()), 5) for k, v in
                 [("inject2", model.inject2.gate),
                  ("inject3", model.inject3.gate),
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
        out["hole_psnr"] = 10 * math.log10(255 ** 2 / max(float((d ** 2).mean()), 1e-9))
    return out


def predict(torch, model, mode, samples, feats, override_map=None,
            zero_dino=False, camera_perm=None):
    preds = {}
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(samples), 8):
            batch = samples[i:i + 8]
            flips = np.zeros(len(batch), bool)
            override = None
            if override_map is not None:
                override = [override_map[s["pid"]] for s in batch]
            bt = batch_tensors(
                torch, batch, feats, mode, flips, dino_override=override,
                dino_zero=np.ones(len(batch), bool) if zero_dino else None,
                camera_perm=camera_perm)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt["x"], bt["dino"])
            resid = out["residual"].float().cpu().numpy()
            for s, r in zip(batch, resid):
                r768 = cv2.resize(np.moveaxis(r, 0, -1), (768, 432),
                                  interpolation=cv2.INTER_LINEAR)
                raw = np.clip(s["base"].astype(np.float32) + r768 * 127.5,
                              0, 255)
                mask = cv2.dilate(s["hole"].astype(np.uint8),
                                  np.ones((9, 9), np.uint8)) > 0
                dm = cv2.distanceTransform(mask.astype(np.uint8),
                                           cv2.DIST_L2, 5)
                alpha = np.clip(dm / 48.0, 0, 1) * 0.30
                comp = np.clip(np.round(s["base"].astype(np.float32)
                                        + alpha[..., None] *
                                        (raw - s["base"].astype(np.float32))),
                               0, 255).astype(np.uint8)
                preds[s["pid"]] = comp
    return preds, (time.time() - t0) / max(len(samples), 1)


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
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "media"), exist_ok=True)
    free, total = wait_vram_start()
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0), flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    cache_pids = {f[:-4] for f in os.listdir(CACHE) if f.endswith(".npz")}
    train_pids = sorted(p for p in cache_pids if p.startswith("o2best_"))
    eval15_pids = [f"{r}_frame_{i:06d}" for r, i in EVAL15]
    disp_pids = [f"{r}_frame_{i:06d}" for r, i in DISP]
    print("train/eval15/disp", len(train_pids), len(eval15_pids),
          len(disp_pids), flush=True)
    train = [load_sample(p, cache_pids) for p in train_pids]
    eval15 = [load_sample(p, cache_pids) for p in eval15_pids]
    disp = [load_sample(p, cache_pids) for p in disp_pids]
    feats, dino_sec = precompute_dino(torch, train + eval15 + disp)
    hard_map = {}
    for s in train:
        cands = [t for t in train if t["run"] == s["run"]
                 and abs(t["idx"] - s["idx"]) > 60]
        hard_map[s["pid"]] = min(cands, key=lambda t: abs(
            t["hole_ratio"] - s["hole_ratio"]))

    def eval_hard(samples):
        out = {}
        for s in samples:
            cands = [t for t in samples if t["pid"] != s["pid"]]
            out[s["pid"]] = min(cands, key=lambda t: abs(
                t["hole_ratio"] - s["hole_ratio"]))
        return out

    # One shared schedule for every arm: same batches/flips/dropout masks.
    rng_sample = np.random.default_rng(0)
    rng_aug = np.random.default_rng(100)
    probs = np.array([s["sample_w"] for s in train], np.float64)
    probs = probs / probs.sum()
    schedule = []
    for _ in range(args.steps):
        idx = rng_sample.choice(len(train), size=8, p=probs)
        flips = rng_aug.random(8) < 0.5
        dino_zero = rng_aug.random(8) < 0.15
        temporal_zero = rng_aug.random(8) < 0.15
        schedule.append((idx, flips, dino_zero, temporal_zero))

    models, hists, gates, train_sec = {}, {}, {}, {}
    for mode in ("weak_channel", "weak_fusion", "strong_fusion"):
        models[mode], hists[mode], gates[mode], train_sec[mode] = train_arm(
            torch, mode, train, feats, hard_map, schedule, args.steps)

    pred_sets, infer_sec = {}, {}
    for name, samples in (("eval15", eval15), ("disp50", disp)):
        hard = eval_hard(samples)
        pred_sets[name] = {
            "input": {s["pid"]: s["base"].copy() for s in samples},
        }
        for mode in ("weak_channel", "weak_fusion", "strong_fusion"):
            preds, sec = predict(torch, models[mode], mode, samples, feats)
            pred_sets[name][mode] = preds
            infer_sec[f"{name}_{mode}"] = round(sec, 4)
            if mode != "weak_channel":
                pred_sets[name][mode + "_remove"], _ = predict(
                    torch, models[mode], mode, samples, feats, zero_dino=True)
                pred_sets[name][mode + "_shuffle"], _ = predict(
                    torch, models[mode], mode, samples, feats,
                    override_map=hard)
                pred_sets[name][mode + "_camera_shuffle"], _ = predict(
                    torch, models[mode], mode, samples, feats,
                    camera_perm=[1, 3, 0, 2])

    # Ego composite after GPU prediction (geo module hides CUDA on import).
    sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from geo_depth_o_boundary_color import apply_ego
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    summary = {
        "probe": "V ORV follow-up probe2: fisheye-4 DINO direct fusion, "
                 "weak vs strong geometry (not official ORV)",
        "official_orv": {
            "repo_commit": "a095acc079761e771eb2a5e9b0bb97f270590852",
            "code_models_paper": "coming soon; repo hosts project page only",
        },
        "conditions": {
            "server": "sub2",
            "vram_free_start_mib": free,
            "vram_total_mib": total,
            "steps_per_arm": args.steps,
            "batch": 8,
            "train_frames": len(train),
            "dino_source": "original fisheye front/left/right/rear 1920x1080, "
                           "resized 728x406 for DINOv2 ViT-S/14, pooled "
                           "per camera to 12x20 tokens (960 total)",
            "weak_geometry": "mask+hole+lod+dist+prev_hole (5ch 384x216), "
                             "no base/g/prev RGB, no edge",
            "strong_geometry": "base+g+prev RGB + mask+hole+lod+edge+dist+"
                               "prev_hole (15ch 384x216)",
            "semantic_input": False,
            "supervision_render": "768x432 cache continuity; 1920 scores are "
                                  "upscaled-GT diagnostic only",
            "composite": "feather48_a30 + Model3 ego",
            "heads": ["generation residual",
                      "Gaussian-proxy opacity/scale/color",
                      "planner displacement"],
            "input_use": ["hard-negative contrastive margin0.02 weight2.0",
                          "cross-attention e2/e3/e4/d3/d2 gate init0.5",
                          "DINO bottleneck 960x128 + camera embedding",
                          "DINO dropout0.15", "temporal dropout0.15",
                          "long-tail oversampling",
                          "hole/edge/near weighted loss"],
            "dino_precompute_sec": round(dino_sec, 1),
            "train_sec": {k: round(v, 1) for k, v in train_sec.items()},
            "infer_sec_per_frame_model_only": infer_sec,
        },
        "hist": hists, "gates": gates, "arms": {},
    }
    final_imgs = {}
    for set_name, samples in (("eval15", eval15), ("disp50", disp)):
        summary["arms"][set_name] = {}
        final_imgs[set_name] = {}
        for arm, preds in pred_sets[set_name].items():
            rows, rows1920, imgs = [], [], {}
            for s in samples:
                final = apply_ego(preds[s["pid"]])
                imgs[s["pid"]] = final
                rows.append(metrics(final, s["gt"], s["hole"]))
                f1920 = cv2.resize(final, (1920, 1080),
                                   interpolation=cv2.INTER_LINEAR)
                g1920 = cv2.resize(s["gt"], (1920, 1080),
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
                    np.abs(samples[i + 1]["gt"].astype(float)
                           - samples[i]["gt"].astype(float)).mean()
                    for i in range(len(samples) - 1)])
                motion = np.mean([
                    np.abs(imgs[samples[i + 1]["pid"]].astype(float)
                           - imgs[samples[i]["pid"]].astype(float)).mean()
                    for i in range(len(samples) - 1)])
                agg["background_motion_ratio"] = round(
                    float(motion / gt_motion), 4)
            summary["arms"][set_name][arm] = agg
            final_imgs[set_name][arm] = imgs
            print(set_name, arm, agg, flush=True)

    rep = [eval15[i] for i in (0, 3, 6, 9, 12, 14)]
    arms_media = ["input", "weak_channel", "weak_fusion",
                  "weak_fusion_remove", "weak_fusion_shuffle",
                  "strong_fusion"]
    rows_img = []
    for s in rep:
        cells = [label(cv2.resize(s["gt"], (256, 144)), "GT " + s["pid"])]
        for arm in arms_media:
            cells.append(label(cv2.resize(
                final_imgs["eval15"][arm][s["pid"]], (256, 144)), arm))
        rows_img.append(np.concatenate(cells, axis=1))
    contact = np.concatenate(rows_img, axis=0)
    Image.fromarray(contact).save(
        os.path.join(OUT, "media", "contact_v_probe2.jpg"), quality=90)
    for arm in ("weak_channel", "weak_fusion", "strong_fusion",
                "weak_fusion_shuffle"):
        frames_dir = os.path.join(OUT, "media", f"frames_{arm}")
        os.makedirs(frames_dir, exist_ok=True)
        for i, s in enumerate(disp):
            gt = cv2.resize(s["gt"], (512, 288))
            pr = cv2.resize(final_imgs["disp50"][arm][s["pid"]], (512, 288))
            frame = np.concatenate([label(gt, "GT"), label(pr, arm)], axis=1)
            Image.fromarray(frame).save(os.path.join(frames_dir, f"{i:03d}.png"))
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
