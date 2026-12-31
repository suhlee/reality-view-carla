#!/usr/bin/env python3
"""E parallel-encoder + Spatial Adapter experiment (B LoRA+ControlNet frozen, adapter only) (main, 2026-12-31).

Architecture (not sequential condition addition):
  raw branch       : original fisheye DINOv2 tokens + original fisheye RGB CNN
  geometry branch  : projected BEV RGB VAE latent + masks + BEV feature/height/range
  temporal branch  : previous-frame DINO tokens + relative ego pose
  diagnostic branch: semantic / simulated-LiDAR / waypoint BEV encoders
All branch tokens enter one Spatial Adapter.  Its spatial queries produce
multi-scale UNet residuals and its 96 context queries are appended to the
SDXL text context, so conditioning is injected in early/mid/late
cross-attention layers as well as down/mid residual paths.

Generation 768x432 is tried first.  The runner records a measured
OOM/collapse/infeasible failure and only then falls back to 512x288.
Supervision/render are therefore 768 (or labelled 512 fallback), not 1920:
the main 8GB limit is recorded rather than silently relabelled.
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
PREP = "/mnt/data/c-cam1920-depth1920-prep"
DATASET = os.path.join(ROOT, "b-depth1920-dataset")
DATA1920 = "/mnt/data/c-depth1920-data"
EXTRA = "/mnt/data/ce-slw-20261230/extra_slw.f16"
OUT = "/mnt/data/e-parallel-20261231"
CACHE = "/mnt/data/c-parallel-20261231/cache"
CAMERAS = ["front", "rear", "left", "right"]
GROUPS = ["raw", "geometry", "temporal", "diagnostic"]
EVAL15 = ("town15_clear_frame_000010,town15_clear_frame_000082,"
          "town15_clear_frame_000124,town15_clear_frame_000163,"
          "town15_clear_frame_000205,town15_clear_frame_000247,"
          "town10_rain_frame_000010,town10_rain_frame_000037,"
          "town10_rain_frame_000064,town10_rain_frame_000094,"
          "town10_rain_frame_000121,town10_rain_frame_000154,"
          "town10_clear_frame_000010,town12_clear_frame_000034,"
          "town12_cloudy_frame_000199").split(",")
DISP50 = [f"town10_disp_frame_{i:06d}" for i in range(30, 80)]


def load_pairs():
    manifest = json.load(open(os.path.join(DATASET, "manifest.json")))["pairs"]
    prep = json.load(open(os.path.join(PREP, "prep_meta.json")))
    assert [p["id"] for p in manifest] == [p["id"] for p in prep["pairs"]]
    return manifest, prep


def prev_indices(pairs):
    out = []
    for i, p in enumerate(pairs):
        prev = -1
        if i > 0:
            q = pairs[i - 1]
            if (q["run"] == p["run"] and
                    0 < p["source_frame_index"] - q["source_frame_index"] <= 12):
                prev = i - 1
        out.append(prev)
    return np.array(out, dtype=np.int64)


def prep_cache():
    os.makedirs(CACHE, exist_ok=True)
    pairs, _ = load_pairs()
    n = len(pairs)
    rgb_path = os.path.join(CACHE, "rgb320.npy")
    pose_path = os.path.join(CACHE, "pose.npy")
    if not os.path.exists(rgb_path) or not os.path.exists(pose_path):
        print(f"prep rgb/pose n={n}", flush=True)
        rgb = np.lib.format.open_memmap(rgb_path, mode="w+", dtype=np.uint8,
                                        shape=(n, 4, 180, 320, 3))
        pose = np.zeros((n, 4), np.float32)  # x, y, yaw deg, speed m/s
        for i, p in enumerate(pairs):
            frame = f"frame_{p['source_frame_index']:06d}"
            for ci, cam in enumerate(CAMERAS):
                im = Image.open(os.path.join(DATA1920, p["run"], frame,
                                             cam + ".png")).convert("RGB")
                if im.size != (1920, 1080):
                    im = im.resize((1920, 1080), Image.LANCZOS)
                rgb[i, ci] = np.asarray(im.resize((320, 180), Image.BILINEAR))
            meta = json.load(open(os.path.join(DATA1920, p["run"], frame,
                                               "meta.json")))
            loc, rot, vel = (meta["ego_location"], meta["ego_rotation"],
                             meta["ego_velocity"])
            pose[i] = [loc["x"], loc["y"], rot["yaw"],
                       math.sqrt(vel["x"] ** 2 + vel["y"] ** 2)]
            if (i + 1) % 50 == 0:
                print(f"prep rgb {i+1}/{n}", flush=True)
        rgb.flush(); np.save(pose_path, pose)
    # VAE latents for GT and projected BEV RGB at both generation sizes.
    needed = [os.path.join(CACHE, f"{kind}_latent{w}.pt")
              for kind in ("gt", "bev") for w in (768, 512)]
    if all(os.path.exists(x) for x in needed):
        print("prep cache already done", flush=True)
        return
    import torch
    from diffusers import AutoencoderKL
    import c_reverify
    vae = AutoencoderKL.from_pretrained(c_reverify.MODEL, subfolder="vae",
                                        torch_dtype=torch.float32,
                                        variant="fp16").cuda().eval()
    for kind in ("gt", "bev"):
        for w in (768, 512):
            path = os.path.join(CACHE, f"{kind}_latent{w}.pt")
            if os.path.exists(path):
                continue
            h = w * 9 // 16
            lats = []
            with torch.no_grad():
                for s in range(0, n, 4):
                    batch = []
                    for p in pairs[s:s + 4]:
                        im = Image.open(os.path.join(DATASET, p[kind])) \
                            .convert("RGB").resize((w, h), Image.LANCZOS)
                        batch.append(np.asarray(im))
                    x = torch.from_numpy(np.stack(batch)).cuda() \
                        .permute(0, 3, 1, 2).float() / 127.5 - 1.0
                    lat = vae.encode(x).latent_dist.mean \
                        * vae.config.scaling_factor
                    assert torch.isfinite(lat).all()
                    lats.append(lat.half().cpu())
                    if s % 100 == 0:
                        print(f"prep vae {kind}{w} {s}/{n}", flush=True)
            torch.save(torch.cat(lats), path)
            print("saved", path, tuple(torch.cat(lats).shape), flush=True)
    del vae
    torch.cuda.empty_cache()


class Data:
    def __init__(self, width):
        self.width = width
        self.pairs, self.prep = load_pairs()
        self.n = len(self.pairs)
        self.mean = np.array(self.prep["feat_mean"], np.float32)
        self.std = np.array(self.prep["feat_std"], np.float32)
        self.prev = prev_indices(self.pairs)
        self.raw = np.memmap(os.path.join(PREP, "raw_patch_feat.f16"),
                             dtype=np.float16, mode="r",
                             shape=(self.n, 4, 2160, 384))
        self.grid_depth = np.memmap(os.path.join(PREP, "grid_depth.f16"),
                                    dtype=np.float16, mode="r",
                                    shape=(self.n, 4, 2160))
        self.bev_feat = np.memmap(os.path.join(PREP, "bev_feat.f16"),
                                  dtype=np.float16, mode="r",
                                  shape=(self.n, 120, 120, 64))
        self.bev_weight = np.memmap(os.path.join(PREP, "bev_weight.f16"),
                                    dtype=np.float16, mode="r",
                                    shape=(self.n, 120, 120))
        self.bev_extra = np.memmap(os.path.join(PREP, "bev_extra.f16"),
                                   dtype=np.float16, mode="r",
                                   shape=(self.n, 120, 120, 3))
        self.canny = np.memmap(os.path.join(PREP, "canny.u8"),
                               dtype=np.uint8, mode="r",
                               shape=(self.n, 432, 768))
        self.extra = np.memmap(EXTRA, dtype=np.float16, mode="r",
                               shape=(self.n, 120, 120, 8))
        self.rgb = np.load(os.path.join(CACHE, "rgb320.npy"), mmap_mode="r")
        self.pose = np.load(os.path.join(CACHE, "pose.npy"))
        import torch
        self.gt_lat = torch.load(os.path.join(CACHE, f"gt_latent{width}.pt"))
        self.bev_lat = torch.load(os.path.join(CACHE, f"bev_latent{width}.pt"))
        self.text = torch.load(os.path.join(ROOT, "c-cam1920-cache/text_emb.pt"))

    def rel_pose(self, idx):
        prev = int(self.prev[idx])
        if prev < 0:
            return np.zeros(5, np.float32)
        cur, old = self.pose[idx], self.pose[prev]
        dxy = cur[:2] - old[:2]
        yaw = math.radians(float(cur[2]))
        # CARLA x forward / y right in ego frame approximation.
        fwd = math.cos(yaw) * dxy[0] + math.sin(yaw) * dxy[1]
        right = -math.sin(yaw) * dxy[0] + math.cos(yaw) * dxy[1]
        dyaw = (float(cur[2] - old[2]) + 180) % 360 - 180
        dt = self.pairs[idx]["source_frame_index"] - \
            self.pairs[prev]["source_frame_index"]
        return np.array([fwd / 5, right / 5, dyaw / 30, dt / 12, 1],
                        np.float32)

    def sample(self, sources):
        """sources: group -> source pair index. Returns numpy branch inputs."""
        import torch
        import torch.nn.functional as F
        raw_i, geo_i = sources["raw"], sources["geometry"]
        tmp_i, dia_i = sources["temporal"], sources["diagnostic"]
        prev = int(self.prev[tmp_i])
        prev_i = prev if prev >= 0 else tmp_i
        feat = (np.asarray(self.bev_feat[geo_i], np.float32) - self.mean) / \
            np.maximum(self.std, 1e-6)
        extra = np.asarray(self.bev_extra[geo_i], np.float32)
        height = (np.clip(extra[:, :, 0], -0.5, 6.0) - 0.5) / 2.0
        logrange = extra[:, :, 1] - math.log(5.0)
        weight = np.clip(np.asarray(self.bev_weight[geo_i], np.float32), 0, 1)
        geo_map = np.concatenate(
            [feat, height[..., None], logrange[..., None], weight[..., None]],
            axis=-1).transpose(2, 0, 1)  # 67x120x120
        canny = torch.from_numpy(np.asarray(self.canny[geo_i], np.float32)
                                 / 255.0)[None, None]
        lat_h, lat_w = self.width * 9 // 128, self.width // 8
        canny = F.interpolate(canny, size=(lat_h, lat_w), mode="area")[0].numpy()
        masks = np.concatenate([
            np.asarray(Image.fromarray((weight * 255).astype(np.uint8))
                       .resize((lat_w, lat_h)), np.float32)[None] / 255.0,
            np.asarray(Image.fromarray(
                (np.clip(height, -1, 3) * 42 + 127).astype(np.uint8))
                .resize((lat_w, lat_h)), np.float32)[None] / 255.0,
            canny], axis=0)
        return {
            "dino": np.asarray(self.raw[raw_i], np.float16),
            "depth": np.asarray(self.grid_depth[raw_i], np.float16),
            "rgb": np.asarray(self.rgb[raw_i]).transpose(0, 3, 1, 2),
            "bev_lat": self.bev_lat[geo_i].numpy(),
            "geo_masks": masks.astype(np.float32),
            "geo_map": geo_map.astype(np.float16),
            "prev_dino": np.asarray(self.raw[prev_i], np.float16),
            "rel_pose": self.rel_pose(tmp_i),
            "diag": np.asarray(self.extra[dia_i], np.float32).transpose(2, 0, 1),
        }


def build_adapter(width):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from c_cond_encoder import residual_shapes_for
    D = 256
    lat_h, lat_w = width * 9 // 128, width // 8
    shapes, mid_shape = residual_shapes_for(lat_h, lat_w)

    def conv_block(cin, cout, stride=1):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
            nn.GroupNorm(8, cout), nn.SiLU())

    class CrossBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.nq = nn.LayerNorm(D); self.nk = nn.LayerNorm(D)
            self.attn = nn.MultiheadAttention(D, 4, batch_first=True)
            self.nf = nn.LayerNorm(D)
            self.ff = nn.Sequential(nn.Linear(D, D * 2), nn.SiLU(),
                                    nn.Linear(D * 2, D))
        def forward(self, q, kv):
            a, _ = self.attn(self.nq(q), self.nk(kv), self.nk(kv),
                             need_weights=False)
            q = q + a
            return q + self.ff(self.nf(q))

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.dino_proj = nn.Linear(384, D)
            self.depth_proj = nn.Sequential(nn.Linear(2, D), nn.SiLU(),
                                            nn.Linear(D, D))
            self.prev_proj = nn.Linear(384, D)
            self.pose_proj = nn.Sequential(nn.Linear(5, D), nn.SiLU(),
                                           nn.Linear(D, D))
            self.rgb_cnn = nn.Sequential(
                conv_block(3, 32, 2), conv_block(32, 64, 2),
                conv_block(64, 128, 2), conv_block(128, D, 2))
            self.geo_lat = nn.Sequential(conv_block(7, 128, 2),
                                         conv_block(128, D, 1))
            self.geo_map = nn.Sequential(conv_block(67, 128, 3),
                                         conv_block(128, D, 2))
            self.diag_sem = nn.Sequential(conv_block(5, 128, 3),
                                          conv_block(128, D, 2))
            self.diag_lid = nn.Sequential(conv_block(2, 128, 3),
                                          conv_block(128, D, 2))
            self.diag_way = nn.Sequential(conv_block(1, 128, 3),
                                          conv_block(128, D, 2))
            self.cam_emb = nn.Embedding(4, D)
            self.group_emb = nn.Embedding(4, D)
            self.sub_emb = nn.Embedding(8, D)
            self.dino_pos = nn.Parameter(torch.randn(20 * 27, D) * 0.02)
            self.cnn_pos = nn.Parameter(torch.randn(12 * 20, D) * 0.02)
            self.prev_pos = nn.Parameter(torch.randn(10 * 14, D) * 0.02)
            self.geo_lat_pos = nn.Parameter(torch.randn(27 * 48, D) * 0.02)
            self.map_pos = nn.Parameter(torch.randn(20 * 20, D) * 0.02)
            self.null = nn.Parameter(torch.randn(4, D) * 0.02)
            self.spatial_q = nn.Parameter(torch.randn(48 * 27, D) * 0.02)
            self.spatial_pos = nn.Parameter(torch.randn(48 * 27, D) * 0.02)
            self.context_q = nn.Parameter(torch.randn(96, D) * 0.02)
            self.blocks = nn.ModuleList([CrossBlock(), CrossBlock()])
            self.context_blocks = nn.ModuleList([CrossBlock()])
            self.context_proj = nn.Linear(D, 2048)
            nn.init.normal_(self.context_proj.weight, std=0.01)
            nn.init.zeros_(self.context_proj.bias)
            self.base0 = nn.Conv2d(D, 320, 3, padding=1)
            self.base1a = nn.Conv2d(D, 320, 3, padding=1)
            self.base1b = nn.Conv2d(D, 640, 3, padding=1)
            self.base2a = nn.Conv2d(D, 640, 3, padding=1)
            self.base2b = nn.Conv2d(D, 1280, 3, padding=1)
            self.heads = nn.ModuleList()
            for c, h, w in shapes:
                m = nn.Conv2d(c, c, 1)
                nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)
                self.heads.append(m)
            self.head_mid = nn.Conv2d(1280, 1280, 1)
            nn.init.normal_(self.head_mid.weight, std=0.01)
            nn.init.zeros_(self.head_mid.bias)

        def _tokens(self, x, group, sub, pos=None, cam=False):
            # x: (N,C,H,W) or (1,N,D)
            if x.dim() == 4:
                n = x.shape[0]
                t = x.flatten(2).transpose(1, 2)  # N,HW,D
                if cam:
                    t = t + self.cam_emb.weight[:n, None, :]
                    t = t.reshape(1, -1, D)
                else:
                    t = t.reshape(1, -1, D)
            else:
                t = x
            if pos is not None:
                p = pos
                if p.shape[0] != t.shape[1]:
                    # tile per-camera positions or interpolate a 2D grid
                    if t.shape[1] % p.shape[0] == 0:
                        p = p.repeat(t.shape[1] // p.shape[0], 1)
                    else:
                        side = int(math.sqrt(p.shape[0]))
                        if side * side == p.shape[0]:
                            p = F.interpolate(
                                p.reshape(1, side, side, D).permute(0, 3, 1, 2),
                                size=(20, 20), mode="bilinear",
                                align_corners=False).permute(0, 2, 3, 1) \
                                .reshape(-1, D)
                t = t + p[None].to(t.dtype)
            return t + self.group_emb.weight[group] + self.sub_emb.weight[sub]

        def branch_tokens(self, s, dropped):
            groups = {}
            if "raw" in dropped:
                groups["raw"] = self.null[0][None, None]
            else:
                dino = s["dino"].float().reshape(4, 40, 54, 384) \
                    .permute(0, 3, 1, 2)
                dino = F.avg_pool2d(dino, 2)  # 4,384,20,27
                depth = s["depth"].float().reshape(4, 1, 40, 54)
                valid = ((depth > 0.3) & (depth < 60)).float()
                logd = torch.log(torch.clamp(depth, 0.3, 60)) / 4.0
                depth_feat = torch.cat([
                    F.avg_pool2d(logd * valid, 2),
                    F.avg_pool2d(valid, 2)], dim=1)  # 4,2,20,27
                dino_tok = self.dino_proj(
                    dino.permute(0, 2, 3, 1).reshape(4, -1, 384)) + \
                    self.depth_proj(depth_feat.permute(0, 2, 3, 1)
                                    .reshape(4, -1, 2)) + \
                    self.cam_emb.weight[:, None, :] + self.dino_pos[None]
                dino_tok = dino_tok.reshape(1, -1, D) + \
                    self.group_emb.weight[0] + self.sub_emb.weight[0]
                rgb = s["rgb"].float() / 127.5 - 1.0
                cnn = self.rgb_cnn(rgb)  # 4,D,12,20
                cnn_tok = cnn.flatten(2).transpose(1, 2) + \
                    self.cam_emb.weight[:, None, :] + self.cnn_pos[None]
                cnn_tok = cnn_tok.reshape(1, -1, D) + \
                    self.group_emb.weight[0] + self.sub_emb.weight[1]
                groups["raw"] = torch.cat([dino_tok, cnn_tok], dim=1)
            if "geometry" in dropped:
                groups["geometry"] = self.null[1][None, None]
            else:
                gl = self.geo_lat(torch.cat([s["bev_lat"].float(),
                                             s["geo_masks"].float()], dim=0)
                                  [None])[0]
                gl_tok = self._tokens(gl[None], 1, 2, self.geo_lat_pos)
                gm = self.geo_map(s["geo_map"].float()[None])[0]
                gm_tok = self._tokens(gm[None], 1, 3, self.map_pos)
                groups["geometry"] = torch.cat([gl_tok, gm_tok], dim=1)
            if "temporal" in dropped:
                groups["temporal"] = self.null[2][None, None]
            else:
                prev = s["prev_dino"].float().reshape(4, 40, 54, 384) \
                    .permute(0, 3, 1, 2)
                prev = F.interpolate(F.avg_pool2d(prev, (4, 4)),
                                     size=(10, 14), mode="bilinear",
                                     align_corners=False)
                tok = self.prev_proj(
                    prev.permute(0, 2, 3, 1).reshape(4, -1, 384)) + \
                    self.cam_emb.weight[:, None, :] + self.prev_pos[None] + \
                    self.pose_proj(s["rel_pose"].float())[None, None, :]
                groups["temporal"] = tok.reshape(1, -1, D) + \
                    self.group_emb.weight[2] + self.sub_emb.weight[4]
            if "diagnostic" in dropped:
                groups["diagnostic"] = self.null[3][None, None]
            else:
                diag = s["diag"].float()
                sem = self._tokens(self.diag_sem(diag[:5][None])[0][None],
                                   3, 5, self.map_pos)
                lid = self._tokens(self.diag_lid(diag[5:7][None])[0][None],
                                   3, 6, self.map_pos)
                way = self._tokens(self.diag_way(diag[7:8][None])[0][None],
                                   3, 7, self.map_pos)
                groups["diagnostic"] = torch.cat([sem, lid, way], dim=1)
            return groups

        def forward(self, s, dropped=(), scale=1.0):
            groups = self.branch_tokens(s, set(dropped))
            kv = torch.cat([groups[g] for g in GROUPS], dim=1)
            q = (self.spatial_q + self.spatial_pos)[None]
            for block in self.blocks:
                q = block(q, kv)
            cq = self.context_q[None]
            for block in self.context_blocks:
                cq = block(cq, kv)
            context = self.context_proj(cq) * scale
            fmap = q.reshape(1, 27, 48, D).permute(0, 3, 1, 2)
            def resized(conv, shape):
                x = F.interpolate(fmap, size=shape, mode="bilinear",
                                  align_corners=False)
                return conv(x)
            bases = [resized(self.base0, shapes[0][1:]),
                     resized(self.base1a, shapes[3][1:]),
                     resized(self.base1b, shapes[4][1:]),
                     resized(self.base2a, shapes[6][1:]),
                     resized(self.base2b, shapes[7][1:])]
            down = [self.heads[0](bases[0]), self.heads[1](bases[0]),
                    self.heads[2](bases[0]), self.heads[3](bases[1]),
                    self.heads[4](bases[2]), self.heads[5](bases[2]),
                    self.heads[6](bases[3]), self.heads[7](bases[4]),
                    self.heads[8](bases[4])]
            mid = self.head_mid(bases[4])
            if scale != 1.0:
                down = [d * scale for d in down]; mid = mid * scale
            return down, mid, context, {g: int(groups[g].shape[1])
                                        for g in GROUPS}
    return Adapter()


def to_cuda_sample(sample):
    import torch
    return {k: torch.from_numpy(np.ascontiguousarray(v)).cuda()
            for k, v in sample.items()}


def load_unet(train=True):
    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    import c_reverify
    from sdxl_lora_train import LORA_ALPHA, LORA_RANK, LORA_TARGETS
    unet = UNet2DConditionModel.from_pretrained(
        c_reverify.MODEL, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    for p in unet.parameters():
        p.requires_grad_(False)
    unet = get_peft_model(unet, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS))
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(os.path.join(ROOT, "e-depth1920-b-train/lora-final/adapter_model.safetensors"))
    set_peft_model_state_dict(unet, sd)
    for p in unet.parameters():
        p.requires_grad_(False)
    if train:
        unet.enable_gradient_checkpointing(); unet.train()
    else:
        unet.eval()
    return unet


CN_SCALE = 0.6
ENC_SCALE = 0.3

def load_controlnet():
    import torch
    from diffusers import ControlNetModel
    from accelerate import cpu_offload
    cn = ControlNetModel.from_pretrained(os.path.join(ROOT, "controlnet-canny-sdxl-1.0"), torch_dtype=torch.float16, variant="fp16").eval()
    for p in cn.parameters():
        p.requires_grad_(False)
    cpu_offload(cn, execution_device="cuda")
    return cn

def canny_tensor(data, idx, width):
    import torch
    im = Image.fromarray(np.asarray(data.canny[idx])).convert("RGB").resize((width, width * 9 // 16), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1)[None].cuda().half()

def cn_residuals(controlnet, noisy, t, emb, pooled, width, canny):
    import torch
    from sdxl_lora_train import _time_ids
    with torch.no_grad():
        down, mid = controlnet(noisy, torch.tensor([t], device="cuda"), encoder_hidden_states=emb.cuda(), controlnet_cond=canny, conditioning_scale=1.0, added_cond_kwargs={"text_embeds": pooled.cuda(), "time_ids": _time_ids((width, width * 9 // 16), "cuda", torch.float16)}, return_dict=False)
    return [d.detach() for d in down], mid.detach()

def unet_forward(unet, noisy, t, emb, pooled, width, down, mid, context, cn_down=None, cn_mid=None):
    import torch
    from sdxl_lora_train import _time_ids
    ctx = torch.cat([emb.cuda(), context.to(emb.dtype)], dim=1)
    return unet(noisy, torch.tensor([t], device="cuda"),
                encoder_hidden_states=ctx,
                added_cond_kwargs={
                    "text_embeds": pooled.cuda(),
                    "time_ids": _time_ids((width, width * 9 // 16), "cuda",
                                          torch.float16)},
                down_block_additional_residuals=[(c * CN_SCALE + d).half() for c, d in zip(cn_down, down)] if cn_down is not None else [d.half() for d in down],
                mid_block_additional_residual=(cn_mid * CN_SCALE + mid).half() if cn_mid is not None else mid.half()).sample


_F_MASK_CACHE = {}
def f_masks(data, idx, width):
    """hole latent mask + lane/canny position-loss weight from F cache."""
    key = (idx, width)
    if key in _F_MASK_CACHE:
        return _F_MASK_CACHE[key]
    import torch
    import torch.nn.functional as F
    import f_list_experiment as FL
    try:
        fr = FL.load_frame(data.pairs[idx]["id"])
    except FileNotFoundError:
        lat_h, lat_w = width * 9 // 128, width // 8
        canny = torch.from_numpy(np.asarray(data.canny[idx], np.float32) / 255.0)[None, None]
        canny_lat = F.interpolate(canny, size=(lat_h, lat_w), mode="area")[0, 0].numpy()
        out = (np.ones((lat_h, lat_w), np.float32), (1.0 + 9.0 * canny_lat).astype(np.float32))
        _F_MASK_CACHE[key] = out
        return out
    lat_h, lat_w = width * 9 // 128, width // 8
    hole = torch.from_numpy(fr["hole"].astype(np.float32))[None, None]
    hole_lat = F.interpolate(hole, size=(lat_h, lat_w), mode="area")[0, 0].numpy()
    lane = ((fr["sem_tag"] == 24) & fr["sem_valid"]).astype(np.float32)
    lane_lat = F.max_pool2d(torch.from_numpy(lane)[None, None],
                            (432 // lat_h, 768 // lat_w))[0, 0].numpy()
    canny = torch.from_numpy(np.asarray(data.canny[idx], np.float32) / 255.0)[None, None]
    canny_lat = F.interpolate(canny, size=(lat_h, lat_w), mode="area")[0, 0].numpy()
    pos_w = (1.0 + 18.0 * lane_lat + 9.0 * canny_lat).astype(np.float32)
    _F_MASK_CACHE[key] = (hole_lat, pos_w)
    return hole_lat, pos_w

def gate_hole(down, mid, hole_lat):
    """Adapter residuals act only in unobserved (hole) areas."""
    import torch
    import torch.nn.functional as F
    h = torch.from_numpy(np.ascontiguousarray(hole_lat)).cuda()[None, None]
    down = [d * F.interpolate(h, size=d.shape[-2:], mode="bilinear", align_corners=False).to(d.dtype) for d in down]
    mid = mid * F.interpolate(h, size=mid.shape[-2:], mode="bilinear", align_corners=False).to(mid.dtype)
    return down, mid

def hard_negative(data, idx, rng, train_only=True):
    p = data.pairs[idx]
    cand = [i for i, q in enumerate(data.pairs)
            if i != idx and q["map"] == p["map"] and
            q["weather"] == p["weather"] and
            (q["split"] == "train" if train_only else True)]
    if not cand:
        cand = [i for i, q in enumerate(data.pairs)
                if i != idx and (q["split"] == "train" if train_only else True)]
    return int(cand[rng.integers(len(cand))])


def train(args):
    import torch
    from diffusers import DDPMScheduler
    import c_reverify
    from sdxl_lora_train import lr_factor
    t0 = time.time(); torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    data = Data(args.width)
    train_idx = [i for i, p in enumerate(data.pairs) if p["split"] == "train"]
    unet = load_unet(True)
    controlnet = load_controlnet()
    adapter = build_adapter(args.width).cuda().float(); adapter.train()
    lora = []
    apar = list(adapter.parameters())
    print(f"E parallel width={args.width} adapter_params="
          f"{sum(p.numel() for p in apar)} lora_params="
          f"{sum(p.numel() for p in lora)} train_pairs={len(train_idx)}",
          flush=True)
    opt = torch.optim.AdamW(apar, lr=5e-4, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    scheduler = DDPMScheduler.from_pretrained(c_reverify.MODEL,
                                              subfolder="scheduler")
    alphas = scheduler.alphas_cumprod.cuda()
    rng = np.random.default_rng(0)
    gen = torch.Generator("cuda").manual_seed(0)
    order = []
    while len(order) < args.steps:
        order += list(rng.permutation(train_idx))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    corr, shuf, gaps, hinges = [], [], [], []
    branch_counts = {g: 0 for g in GROUPS}
    token_counts = None
    for step in range(args.steps):
        idx = int(order[step])
        branch = GROUPS[step % len(GROUPS)]
        branch_counts[branch] += 1
        dropped = {g for g in GROUPS
                   if g != branch and rng.random() < args.branch_dropout}
        sources = {g: idx for g in GROUPS}
        neg = hard_negative(data, idx, rng, True)
        shuf_sources = dict(sources); shuf_sources[branch] = neg
        prompt = data.pairs[idx]["prompt"]
        emb, pooled = data.text[prompt]
        t = int(rng.integers(0, 1000))
        noise = torch.randn(data.gt_lat.shape[1:], generator=gen, device="cuda")
        ac = alphas[t]
        noisy = (ac.sqrt() * data.gt_lat[idx].cuda().float() +
                 (1 - ac).sqrt() * noise)[None].half()
        for g in opt.param_groups:
            g["lr"] = 5e-4 * lr_factor(step, args.steps, 100)
        cn_down, cn_mid = cn_residuals(controlnet, noisy, t, emb, pooled, args.width, canny_tensor(data, idx, args.width))
        hole_lat, pos_w_np = f_masks(data, idx, args.width)
        import torch as _t
        pos_w = _t.from_numpy(np.ascontiguousarray(pos_w_np)).cuda()
        # Shuffled-branch loss is detached: it sets the hinge target without
        # retaining a second UNet graph on the 8GB main GPU.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            s_shuf = to_cuda_sample(data.sample(shuf_sources))
            down, mid, context, _ = adapter(s_shuf, dropped, scale=ENC_SCALE)
            down, mid = gate_hole(down, mid, hole_lat)
            pred_s = unet_forward(unet, noisy, t, emb, pooled, args.width,
                                  down, mid, context, cn_down, cn_mid)
            err_s = (pred_s.float() - noise[None].float()) ** 2
            loss_s = (err_s * pos_w[None, None]).sum() / (4 * pos_w.sum())
            del s_shuf, down, mid, context, pred_s
        torch.cuda.empty_cache()
        with torch.autocast("cuda", dtype=torch.float16):
            s = to_cuda_sample(data.sample(sources))
            down, mid, context, token_counts = adapter(s, dropped, scale=ENC_SCALE)
            down, mid = gate_hole(down, mid, hole_lat)
            pred = unet_forward(unet, noisy, t, emb, pooled, args.width,
                                down, mid, context, cn_down, cn_mid)
            err_c = (pred.float() - noise[None].float()) ** 2
            loss_c = (err_c * pos_w[None, None]).sum() / (4 * pos_w.sum())
        gap = loss_s - loss_c
        hinge = torch.relu(0.03 - gap)
        loss = loss_c + 2.0 * hinge
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(apar, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        corr.append(loss_c.item()); shuf.append(loss_s.item())
        gaps.append(gap.item()); hinges.append(float(hinge.item() > 0))
        log_f.write(json.dumps({
            "step": step, "idx": idx, "branch": branch,
            "dropped": sorted(dropped), "correct_mse": round(corr[-1], 5),
            "shuffled_mse": round(shuf[-1], 5), "gap": round(gaps[-1], 5)}) + "\n")
        if step % 50 == 0 or step == args.steps - 1:
            print(f"step {step}/{args.steps} branch={branch} "
                  f"corr100 {np.mean(corr[-100:]):.4f} "
                  f"gap100 {np.mean(gaps[-100:]):.4f} "
                  f"hinge100 {np.mean(hinges[-100:]):.2f} "
                  f"{time.time()-t0:.0f}s peak "
                  f"{torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True); log_f.flush()
        del s, down, mid, context, pred, loss, loss_c
    # B LoRA frozen: not re-saved
    torch.save(adapter.state_dict(), os.path.join(args.out, "adapter.pt"))
    log_f.close()
    summary = {
        "arm": "e_parallel_spatial_adapter_b_lora_controlnet_frozen", "width": args.width,
        "height": args.width * 9 // 16, "steps": args.steps,
        "train_pairs": len(train_idx), "branch_dropout": args.branch_dropout,
        "contrastive": "one branch per step, hard-negative shuffled branch, "
                       "detached shuffled loss, margin 0.03 weight 2.0, lane/canny position-weighted MSE (1+18*lane+9*canny), hole-gated adapter residuals, observed-fixed composite at eval",
        "branch_counts": branch_counts, "token_counts": token_counts,
        "adapter_params": sum(p.numel() for p in apar),
        "lora_params": sum(p.numel() for p in lora),
        "correct_mse_first100": round(float(np.mean(corr[:100])), 4),
        "correct_mse_last100": round(float(np.mean(corr[-100:])), 4),
        "shuffled_mse_last100": round(float(np.mean(shuf[-100:])), 4),
        "gap_last100": round(float(np.mean(gaps[-100:])), 4),
        "hinge_active_last100": round(float(np.mean(hinges[-100:])), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2),
        "supervision_render": f"{args.width}x{args.width*9//16} "
                              "(main 8GB labelled limit, not 1920)",
        "diagnostic_inputs": "semantic/simulated-LiDAR/waypoint branch is "
                             "diagnostic, not mainline adoption evidence",
    }
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def evaluate(args):
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import c_reverify
    from sdxl_lora_train import NEGATIVE, _time_ids, image_metrics
    t0 = time.time()
    data = Data(args.width)
    by_id = {p["id"]: i for i, p in enumerate(data.pairs)}
    ids = EVAL15 if args.pair_set == "eval15" else DISP50
    if args.limit:
        ids = ids[:args.limit]
    unet = load_unet(False); unet = unet.half().eval()
    controlnet = load_controlnet()
    adapter = build_adapter(args.width).cuda().float().eval()
    adapter.load_state_dict(torch.load(os.path.join(args.train_out,
                                                    "adapter.pt")))
    scheduler = EulerDiscreteScheduler.from_pretrained(
        c_reverify.MODEL, subfolder="scheduler")
    rng = np.random.default_rng(12345)
    lat_h, lat_w = args.width * 9 // 128, args.width // 8
    latents_out, infer_s = {}, {}
    with torch.no_grad():
        for pid in ids:
            start = time.time(); idx = by_id[pid]
            sources = {g: idx for g in GROUPS}; dropped = ()
            if args.mode.startswith("remove_"):
                dropped = (args.mode.removeprefix("remove_"),)
            elif args.mode.startswith("shuffle_"):
                branch = args.mode.removeprefix("shuffle_")
                sources[branch] = hard_negative(data, idx, rng, False)
            elif args.mode != "fusion":
                raise ValueError(args.mode)
            with torch.autocast("cuda", dtype=torch.float16):
                s = to_cuda_sample(data.sample(sources))
                down, mid, context, _ = adapter(s, dropped, scale=ENC_SCALE)
                hole_lat, _pw = f_masks(data, idx, args.width)
                down, mid = gate_hole(down, mid, hole_lat)
            emb_p, pooled_p = data.text[data.pairs[idx]["prompt"]]
            emb_n, pooled_n = data.text[NEGATIVE]
            emb = torch.cat([emb_n, emb_p]).cuda()
            ctx = torch.cat([emb, context.half().repeat(2, 1, 1)], dim=1)
            pooled = torch.cat([pooled_n, pooled_p]).cuda()
            tids = _time_ids((args.width, args.width * 9 // 16), "cuda",
                             torch.float16).repeat(2, 1)
            scheduler.set_timesteps(20, device="cuda")
            gen = torch.Generator("cuda").manual_seed(args.seed)
            lat = torch.randn((1, 4, lat_h, lat_w), generator=gen,
                              device="cuda", dtype=torch.float16) * \
                scheduler.init_noise_sigma
            canny = canny_tensor(data, idx, args.width)
            for t in scheduler.timesteps:
                inp = scheduler.scale_model_input(torch.cat([lat, lat]), t)
                with torch.no_grad():
                    cn_down, cn_mid = controlnet(inp, t, encoder_hidden_states=emb, controlnet_cond=torch.cat([canny, canny]), conditioning_scale=1.0, added_cond_kwargs={"text_embeds": pooled, "time_ids": tids}, return_dict=False)
                pred = unet(inp, t, encoder_hidden_states=ctx,
                            added_cond_kwargs={"text_embeds": pooled,
                                               "time_ids": tids},
                            down_block_additional_residuals=
                            [c * CN_SCALE + torch.cat([d.half(), d.half()]) for c, d in zip(cn_down, down)],
                            mid_block_additional_residual=
                            cn_mid * CN_SCALE + torch.cat([mid.half(), mid.half()])).sample
                pred_n, pred_p = pred.chunk(2)
                pred = pred_n + 3.0 * (pred_p - pred_n)
                lat = scheduler.step(pred, t, lat).prev_sample
            latents_out[pid] = lat.cpu()
            infer_s[pid] = round(time.time() - start, 2)
            del s, down, mid, context
            torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(c_reverify.MODEL, subfolder="vae",
                                        torch_dtype=torch.float32,
                                        variant="fp16").eval()
    os.makedirs(args.out, exist_ok=True)
    rows, imgs, gts = [], {}, {}
    with torch.no_grad():
        for pid in ids:
            idx = by_id[pid]; p = data.pairs[idx]
            lat = latents_out[pid].float() / vae.config.scaling_factor
            img = vae.decode(lat).sample[0]
            img = ((img.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0) \
                .numpy().astype(np.uint8)
            gt = np.asarray(Image.open(os.path.join(DATASET, p["gt"]))
                            .convert("RGB").resize((768, 432)))
            bev = np.asarray(Image.open(os.path.join(DATASET, p["bev"]))
                             .convert("RGB").resize((768, 432)))
            img768 = np.asarray(Image.fromarray(img).resize((768, 432))).astype(np.float32)
            import f_list_experiment as FL
            try:
                fr = FL.load_frame(pid)
                alpha = np.clip(fr["alpha"].astype(np.float32), 0, 1)[..., None]
                img768 = np.clip(alpha * fr["inp"].astype(np.float32) + (1 - alpha) * img768, 0, 255).astype(np.uint8)
            except FileNotFoundError:
                img768 = np.clip(img768, 0, 255).astype(np.uint8)
            Image.fromarray(img).save(os.path.join(args.out, pid + "_after.png"))
            Image.fromarray(gt).save(os.path.join(args.out, pid + "_gt.png"))
            imgs[pid], gts[pid] = img768, gt
            rows.append({"id": pid, "split": p["split"], "map": p["map"],
                         "weather": p["weather"],
                         "after": {**image_metrics(img768, gt, bev),
                                   "infer_s": infer_s[pid],
                                   "image_std": round(float(img.std()), 2)}})
    def mean(k):
        return round(float(np.mean([r["after"][k] for r in rows])), 4)
    motion = None
    if len(ids) > 1:
        dm = np.mean([np.abs(imgs[ids[i]].astype(float) -
                             imgs[ids[i-1]].astype(float)).mean()
                      for i in range(1, len(ids))])
        gm = np.mean([np.abs(gts[ids[i]].astype(float) -
                             gts[ids[i-1]].astype(float)).mean()
                      for i in range(1, len(ids))])
        motion = round(float(dm / gm), 4) if gm else None
    summary = {"mode": args.mode, "width": args.width, "seed": args.seed,
               "n": len(rows), "ssim": mean("ssim_gt"),
               "psnr": round(float(np.mean([r["after"]["psnr_gt"]
                                            for r in rows])), 2),
               "edge_f1": mean("edge_f1_gt"),
               "hist_corr": mean("hist_corr_gt"),
               "background_motion_ratio": motion,
               "elapsed_s": round(time.time() - t0, 1)}
    json.dump({"summary": summary, "pairs": rows},
              open(os.path.join(args.out, "metrics.json"), "w"),
              ensure_ascii=False, indent=2)
    print(args.out, json.dumps(summary), flush=True)
    return summary


def media(args):
    from PIL import ImageDraw
    os.makedirs(args.outdir, exist_ok=True)
    cells = []
    for pid in EVAL15[:6]:
        gt = Image.open(os.path.join(args.eval_dir, pid + "_gt.png")) \
            .convert("RGB").resize((512, 288))
        im = Image.open(os.path.join(args.eval_dir, pid + "_after.png")) \
            .convert("RGB").resize((512, 288))
        cell = Image.new("RGB", (1024, 312), "white")
        cell.paste(gt, (0, 24)); cell.paste(im, (512, 24))
        d = ImageDraw.Draw(cell)
        d.text((8, 4), f"GT {pid}", fill="black")
        d.text((520, 4), "E parallel Spatial Adapter", fill="black")
        cells.append(cell)
    sheet = Image.new("RGB", (1024, 312 * len(cells)), "white")
    for i, cell in enumerate(cells):
        sheet.paste(cell, (0, i * 312))
    contact = os.path.join(args.outdir, "contact_e_parallel.jpg")
    sheet.save(contact, quality=90)
    frames = os.path.join(args.outdir, "frames")
    os.makedirs(frames, exist_ok=True)
    for i, pid in enumerate(DISP50):
        gt = Image.open(os.path.join(args.disp_dir, pid + "_gt.png")) \
            .convert("RGB").resize((512, 288))
        im = Image.open(os.path.join(args.disp_dir, pid + "_after.png")) \
            .convert("RGB").resize((512, 288))
        frame = Image.new("RGB", (1024, 288))
        frame.paste(gt, (0, 0)); frame.paste(im, (512, 0))
        frame.save(os.path.join(frames, f"{i:03d}.png"))
    video = os.path.join(args.outdir, "gt_vs_e_parallel.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", video],
                   check=True, capture_output=True, text=True)
    print(contact, video, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    tr = sub.add_parser("train")
    tr.add_argument("--width", type=int, choices=[768, 512], required=True)
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--branch-dropout", type=float, default=0.25)
    tr.add_argument("--out", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--width", type=int, choices=[768, 512], required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-set", choices=["eval15", "disp50"], default="eval15")
    ev.add_argument("--mode", default="fusion")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--limit", type=int, default=0)
    md = sub.add_parser("media")
    md.add_argument("--eval-dir", required=True)
    md.add_argument("--disp-dir", required=True)
    md.add_argument("--outdir", required=True)
    args = ap.parse_args()
    if args.cmd == "prep":
        prep_cache()
    elif args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(args)
    else:
        media(args)


if __name__ == "__main__":
    main()
