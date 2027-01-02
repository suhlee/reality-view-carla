"""O2 semantic adapter-channel re-experiment (sub2, 2027-01-02, Lee 09:01): semantic_completed+uncertainty dense FiLM forced channel (learned spatial resampler to 27x48 output token grid, separate from geometry dense), injection RMS/hidden RMS cap sweep, semantic position-mean centering token-collapse fix, adapter-output cosine re-measure. Based on O3 copy. Original O3 doc: O3 unobserved-separation probe (sub2, 2027-01-02): O2 FLUX residual, observed fixed copy, hole+boundary only generation, no harmonic/feather, no prev hint (O2 prev harmful), hole loss x9, geometry dense residual, raw local/register, pose/time, semantic diagnostic only (instance/actor-box BLOCKED), layer ON/OFF, branch remove/far-shuffle, gate 0.6888 (Q15 0.6866+0.01 approx), hole L1/gap primary. Reduced probe: rgb_weight 1.0 single axis, 768x432 cache not native1920, 500 steps/arm. Based on o2_rerun.py copy with audited patches."""
#!/usr/bin/env python3
"""O2 prev-screen reinsertion + FLUX parallel raw+geometry+pose (sub2).

Lee 2027-01-01: previous generated screen ego-motion warped (ECC affine
estimated from prev/curr base renders; identity fallback when ECC
correlation is low, logged) + noise sigma 0.3/0.5 into the generator
start/hint ONLY (inpaint init image inside repair mask; observed region
fixed to base), never through the adapter, no temporal branch. Adapter
branches: raw + geometry (diagnostic passing combo) + separate pose
branch (cam pose yaw sin/cos + plan, global tokens). Prev training
source: frozen previous O2 FLUX parallel fusion generated screens
(self-generated distribution), GT prev only as oracle diagnostic arm.
Controls: prev remove/far-shuffle/nowarp/noise-only, raw/geometry/pose/
all remove+far-shuffle, layer injection ON/OFF. 768x432 cache, not
native 1920.

--- original O2 FLUX parallel docstring follows ---
O2 FLUX parallel-encoder + Spatial Adapter (sub2, run after V probe3).

Lee instruction 2026-12-31: O2 FLUX must use the same parallel-encoder
principle as V probe3 instead of adding inputs sequentially to a strong
geometry/base screen. Multiple modality encoders run in parallel and a
Spatial Adapter cross-attention repeatedly injects their tokens into the
generator; no branch is the generator stem and no branch receives another
branch's input (DINO does not receive everything).

Branches (parallel, token dim 128, structure copied from V probe3
build_model(torch, use_diag=True).branch_tokens so this file is
self-contained on sub2; only the branch encoders are kept, the V UNet
generator/heads are not):
  rgb        original fisheye RGB: frozen DINOv2 tokens (cached dino_tok)
             + shared CNN on 256x144 fisheye RGB        -> 448 tokens
  depth_geom fisheye depth CNN + geometry/mask latent CNN
             (mask/hole/lod/dist/prev_hole; no base/g RGB shortcut)
                                                          -> 736 tokens
  temporal   prev_hole + hole change + blurred base change CNN
                                                          -> 288 tokens
  diag       diagnostic camera-semantic embedding+CNN (camera semantic is
             a diagnostic added input, not a real-car input; map /
             instance / actor-box are not in this cache, not included)
                                                          -> 448 tokens
Branch tokens carry camera-pose, grid-xy, modality and (temporal) time
embeddings, exactly as in V probe3. Total 1920 tokens.

Generator: FLUX.1 schnell (unsloth/FLUX.1-schnell mirror, hash-verified
against black-forest-labs/FLUX.1-schnell on 2026-12-29) via
FluxInpaintPipeline, frozen. Existing O2 recipe unchanged at inference:
base_pre 768x432, repair mask = hole dilate9, strength 0.3, steps 4,
guidance 0, seed 0 per frame, feather48_a30 composite + Model3 ego.

Spatial Adapter: one cross-attention module per injection site, hooked
into FLUX double blocks early/mid/late and single blocks early/mid/late
(6 sites). Query = image tokens of that block, key/value = projected
branch tokens. Adapter output projection is zero-initialised, so at
initialisation the model is exactly the frozen FLUX (no-adapter arm is
therefore also the step-0 model). Only branch encoders + adapter train.

Training: flow-matching velocity loss. The noisy latent is built from a
mask composite latent (inside repair mask: base_pre latent, outside: GT
latent), matching what FluxInpaintPipeline actually feeds the transformer
at strength 0.3 (latent blending keeps outside-mask latents from the
noised base). Target velocity = noise - GT latent. Sigma is sampled
70% in [0.03, 0.55] (inference regime) and 30% in [0.55, 0.98] (learning
signal). Loss is mask-weighted per packed token (w = 1 + 3*mask_frac).
GT/base latents are cached (VAE mode, fp16 memmap); prompt embeddings
are cached per weather and the text encoders are then deleted to save
VRAM. Branch dropout p=0.15 per branch (learned null tokens).

Controls (input-use evidence only if fusion > remove AND > shuffle):
  eval15: input, flux_no_adapter, fusion, all_remove, all_shuffle,
          per-branch remove and shuffle (rgb/depth_geom/temporal/diag)
  disp50: fusion, all_remove, all_shuffle (+ input baseline, motion ratio)
Shuffle = hard-negative scene (same run, frame gap > 60, closest hole
ratio) branch tokens, same rule as V probe3.

Server rules: start only when VRAM free >= 30% of total; pause while
free < 6 GiB (guard). Additional safety: FLUX weights alone are ~24 GiB
bf16, so loading also waits for --min-free-gb (default 36 GiB) free;
the 30% rule is a minimum, never a reason to squeeze into other users'
memory. Other users' jobs are never touched.

Data: V probe3 pcache on sub2 (read-only here), pids order
train o2best 600 + eval15 15 + disp50 50, verified against DONE.json.
Outputs: summary.json, report.md (report material), contact sheet,
GT|result videos (H.264 1024x288 yuv420p 10fps faststart), per-arm
final PNGs, adapter checkpoint. Supervision/render 768x432 cache
continuity, same as V probe3 / O2.
"""
import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------- paths
PCACHE_DEFAULT = ("/mnt/hdd/suhlee/v-orv-probe-20261231/"
                  "probe3_parallel/pcache")
OUT_DEFAULT = "/mnt/hdd/suhlee/o2-prev-reinsert-20270101/out"
PREV_CKPT_DEFAULT = ("/mnt/hdd/suhlee/o2-flux-parallel-raw-geometry-20270101/out/adapter_final.pt")
FLUX_ROOT = "/mnt/hdd/suhlee/c-flux-sd3-20261229"
MODEL_ID = "unsloth/FLUX.1-schnell"
os.environ.setdefault("SSL_CERT_FILE",
                      os.path.join(FLUX_ROOT, "ca-bundle-lge.pem"))
os.environ.setdefault("REQUESTS_CA_BUNDLE",
                      os.path.join(FLUX_ROOT, "ca-bundle-lge.pem"))
os.environ.setdefault("HF_HOME", os.path.join(FLUX_ROOT, "hf-cache"))
for _p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
           os.path.expanduser("~/carla-work")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ------------------------------------------------------------- constants
W, H = 384, 216                 # weak/temporal/y cache size (V probe3)
IMG_W, IMG_H = 768, 432         # base_pre / GT / render size
POOL_W, POOL_H = 14, 8          # DINO token grid per camera
TOK_CAM = POOL_W * POOL_H       # 112
BRANCHES = ["raw", "geometry", "pose", "register", "time", "semantic"]
RGB_WEIGHT = 0.25  # X channel restriction axis: 0 / 0.25(low) / 1.0(existing)
GEOM_WEIGHT = 2.0  # geometry dense strong (post-projection, LayerNorm-proof)
SEM_RMS_CAP = 0.15   # semantic dense FiLM injection RMS/hidden RMS cap (sweep axis)
GEOM_RMS_CAP = 0.15  # geometry dense FiLM cap
ATTN_RMS_CAP = 0.15  # cross-attention injection cap
SEM_DENSE_WEIGHT = 1.0
DIAG_BLOCKED = "semantic-only diagnostic branch enabled (Lee 2027-01-02, camera semantic cache aligned on sub2); instance/actor-box BLOCKED: aligned cache absent (no READY_3DIAG_ALIGNED), no partial/substitute data"
TOKEN_COUNTS = {"raw": 4 * TOK_CAM, "geometry": 4 * TOK_CAM + 288, "pose": 16, "register": 8, "time": 288, "semantic": 4 * TOK_CAM}
PARTS_MODE = "none"  # none|register|condsep|both
LAYER_MODE = "on"    # on=per-layer hooks, off=context tokens only
COMPOSITE_MODE = "feather"  # feather48_a30 | no_feather (hole-only, gen 100%)
EVAL15 = [("town15_clear", 10), ("town15_clear", 82), ("town15_clear", 124),
          ("town15_clear", 163), ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34), ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]

# pcache arrays: name -> (shape tail, dtype); identical to V probe3 ARRAYS
ARRAYS = {
    "weak": ((5, H, W), np.float16),
    "temporal": ((5, H, W), np.float16),
    "y": ((3, H, W), np.float16),
    "weight": ((H, W), np.float16),
    "mask": ((H, W), np.float16),
    "lod": ((H, W), np.float16),
    "base": ((IMG_H, IMG_W, 3), np.uint8),
    "gt": ((IMG_H, IMG_W, 3), np.uint8),
    "hole": ((IMG_H, IMG_W), np.bool_),
    "rgb_small": ((4, 144, 256, 3), np.uint8),
    "dino_img": ((4, 406, 728, 3), np.uint8),
    "depth_small": ((4, 144, 256), np.float16),
    "sem_idx": ((4, 72, 128), np.uint8),
    "cam_pose": ((4, 5), np.float32),
    "plan": ((2,), np.float32),
    "meta_num": ((4,), np.float32),  # plan_valid, sample_w, hole_ratio, idx
}


# ------------------------------------------------------------ VRAM rules
def vram_free_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total",
             "--format=csv,noheader"], text=True, stderr=subprocess.STDOUT)
        free, total = [int(x) for x in re.findall(r"\d+", out)[:2]]
        return free, total
    except Exception as e:
        import torch
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"VRAM nvidia-smi failed ({e!r}); using torch.cuda.mem_get_info", flush=True)
        return int(free_b // (1024 * 1024)), int(total_b // (1024 * 1024))


def wait_vram_start(min_free_gb=0.0, max_wait=3600):
    """30% start rule; optionally also wait for an absolute free floor."""
    t0 = time.time()
    while True:
        free, total = vram_free_mib()
        ok = free >= 0.30 * total and free >= min_free_gb * 1024
        print(f"VRAM free={free} total={total} frac={free/total:.3f} "
              f"need_frac=0.300 need_gb={min_free_gb} ok={ok}", flush=True)
        if ok:
            return free, total
        if time.time() - t0 > max_wait:
            raise SystemExit("VRAM start rule not met within timeout "
                             f"(free={free}MiB total={total}MiB)")
        time.sleep(60)


def guard(max_wait=1800):
    """Pause our work while free VRAM < 6 GiB; never touch others' jobs."""
    waited = 0
    while vram_free_mib()[0] < 6144:
        print("GUARD_WAIT free<6144MiB", waited, flush=True)
        time.sleep(60)
        waited += 60
        if waited > max_wait:
            raise SystemExit("GUARD_STOP timeout (free VRAM stayed <6GiB)")


# ----------------------------------------------------------------- cache
def parse_pid(pid):
    m = re.match(r"(.+)_frame_(\d+)$", pid)
    return m.group(1), int(m.group(2))


def load_pcache(pcache):
    """Open V probe3 pcache read-only and verify pid order/counts."""
    with open(os.path.join(pcache, "DONE.json")) as f:
        pids = json.load(f)["pids"]
    eval_pids = [f"{r}_frame_{i:06d}" for r, i in EVAL15]
    disp_pids = [f"{r}_frame_{i:06d}" for r, i in DISP]
    n = len(pids)
    if n != 665:
        raise SystemExit(f"pcache pids={n}, expected 665 "
                         "(600 train + 15 eval15 + 50 disp50)")
    train_pids, tail_eval, tail_disp = pids[:600], pids[600:615], pids[615:]
    if not all(p.startswith("o2best_") for p in train_pids):
        raise SystemExit("pcache train pids are not all o2best_*")
    if tail_eval != eval_pids or tail_disp != disp_pids:
        raise SystemExit("pcache eval15/disp50 tail does not match the "
                         f"expected order: eval={tail_eval} disp={tail_disp}")
    mm = {}
    for name, (tail, dtype) in ARRAYS.items():
        mm[name] = np.lib.format.open_memmap(
            os.path.join(pcache, name + ".npy"), mode="r",
            dtype=dtype, shape=(n,) + tail)
    dino_tok = np.lib.format.open_memmap(
        os.path.join(pcache, "dino_tok.npy"), mode="r", dtype=np.float16,
        shape=(n, 4, POOL_H, POOL_W, 384))
    idx = {"train": list(range(600)), "eval15": list(range(600, 615)),
           "disp50": list(range(615, 665))}
    return pids, mm, dino_tok, idx


def batch_tensors(torch, mm, dino_tok, idxs, src_idxs=None):
    """Branch inputs for idxs; src_idxs swaps branch inputs (shuffle).

    No flip augmentation: flipping would also have to flip the FLUX
    latents, and the VAE is not flip-equivariant, so training uses the
    cache orientation only (documented difference from V probe3).
    """
    rows = []
    for j, i in enumerate(idxs):
        src = int(src_idxs[j]) if src_idxs is not None else int(i)
        rows.append({
            "weak": np.asarray(mm["weak"][src], np.float32),
            "base_small": np.moveaxis(cv2.resize(np.asarray(mm["base"][src]), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1.0, -1, 0),
            "dino": np.asarray(dino_tok[src], np.float32),
            "rgb": np.asarray(mm["rgb_small"][src]),
            "depth": np.asarray(mm["depth_small"][src], np.float32),
            "cam_pose": np.asarray(mm["cam_pose"][src], np.float32),
            "plan": np.asarray(mm["plan"][src], np.float32),
            "temporal": np.asarray(mm["temporal"][src], np.float32),
            "sem": np.asarray(mm["sem_idx"][src]),
        })
    out = {k: torch.as_tensor(np.stack([r[k] for r in rows]), device="cuda")
           for k in rows[0]}
    cp = out["cam_pose"].float().clone()
    yaw_d = cp[:, :, 3] * 3.141592653589793
    out["cam_pose6"] = torch.cat([cp[:, :, :3], torch.sin(yaw_d)[..., None], torch.cos(yaw_d)[..., None], cp[:, :, 4:5]], dim=-1)
    out["yaw_d_rad"] = yaw_d
    return out


def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def prompt_for(pid):
    if "rain" in pid:
        w = "rainy day, wet road"
    elif "cloudy" in pid:
        w = "cloudy day"
    elif "sunset" in pid:
        w = "sunset"
    else:
        w = "clear sunny day"
    return ("third person view of a car driving on a city street, seen "
            f"from behind and above, photorealistic, {w}")


def weather_key(pid):
    for k in ("rain", "cloudy", "sunset"):
        if k in pid:
            return k
    return "clear"


# ------------------------------------------------------- branch encoders
def build_branch_model(torch):
    """Parallel branch encoders; branch_tokens identical in structure,
    shapes and embeddings to V probe3 build_model(use_diag=True)."""
    nn = torch.nn
    F = torch.nn.functional

    def down_cnn(in_ch, chans=(32, 64, 128)):
        layers, c = [], in_ch
        for oc in chans:
            layers += [nn.Conv2d(c, oc, 3, stride=2, padding=1),
                       nn.GroupNorm(8, oc), nn.SiLU(),
                       nn.Conv2d(oc, oc, 3, padding=1),
                       nn.GroupNorm(8, oc), nn.SiLU()]
            c = oc
        return nn.Sequential(*layers)

    class BranchEncoders(nn.Module):
        def __init__(self):
            super().__init__()
            self.branches = list(BRANCHES)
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
            self.geom_cnn = down_cnn(8, (32, 64, 128))
            self.geom_proj = nn.Conv2d(128, 128, 1)
            # Geometry diagnostic passing combo (sub1, 2027-01-01):
            # base RGB included in geom input (weak 5ch + base_small 3ch)
            # + xy embedding + LayerNorm + token centering
            # + far-scene InfoNCE 0.5 only; no aux reconstruction loss.
            self.geom_norm = nn.LayerNorm(128)
            self.geom_global = nn.Linear(128, 128)
            # Position / modality / null embeddings
            self.cam_pose_mlp = nn.Sequential(
                nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, 128))
            self.modality = nn.Parameter(torch.zeros(6, 1, 128))
            nn.init.normal_(self.modality, std=0.02)
            self.null_tok = nn.Parameter(torch.zeros(6, 1, 128))
            nn.init.normal_(self.null_tok, std=0.02)
            self.time_embed = nn.Parameter(torch.zeros(1, 1, 128))
            nn.init.normal_(self.time_embed, std=0.02)
            xy = []
            for yy in range(POOL_H):
                for xx in range(POOL_W):
                    xy.append([xx / max(POOL_W - 1, 1) * 2 - 1,
                               yy / max(POOL_H - 1, 1) * 2 - 1])
            self.register_buffer("xy_cam",
                                 torch.tensor(xy, dtype=torch.float32))
            xy2 = []
            for yy in range(12):
                for xx in range(24):
                    xy2.append([xx / 23 * 2 - 1, yy / 11 * 2 - 1])
            self.register_buffer("xy_map",
                                 torch.tensor(xy2, dtype=torch.float32))
            # xy for every geometry token (4 cameras x cam grid + map grid),
            # re-added after LayerNorm+centering (diagnostic combo order).
            self.register_buffer(
                "xy_geom_all",
                torch.cat([self.xy_cam.repeat(4, 1), self.xy_map], dim=0))
            self.xy_mlp = nn.Sequential(nn.Linear(2, 128), nn.SiLU(),
                                        nn.Linear(128, 128))
            self.ray_mlp = nn.Sequential(nn.Linear(3, 128), nn.SiLU(),
                                         nn.Linear(128, 128))
            # Pose branch (separate channel, Lee 2027-01-01 10:39):
            # ego/camera pose global tokens only; no RGB/geometry/prev.
            self.pose_mlp = nn.Sequential(
                nn.Linear(4 * 6 + 2, 128), nn.SiLU(), nn.Linear(128, 128))
            self.pose_query = nn.Parameter(torch.zeros(1, 16, 128))
            nn.init.normal_(self.pose_query, std=0.02)
            self.pose_norm = nn.LayerNorm(128)
            self.raw_norm = nn.LayerNorm(128)
            # Register tokens: 2 learned queries per camera, content-
            # dependent cross-attention over that camera's raw tokens
            # (camera x time synchronisation register, DriveWeave part).
            self.register_query = nn.Parameter(torch.zeros(4, 2, 128))
            nn.init.normal_(self.register_query, std=0.02)
            self.register_norm = nn.LayerNorm(128)
            # Time branch (X): frame register is register branch above;
            # flow proxy from temporal cache (prev_hole/hole-change/
            # base-change channels) -> dense map tokens.
            self.time_cnn = down_cnn(5, (32, 64, 128))
            self.time_proj = nn.Conv2d(128, 128, 1)
            self.time_norm = nn.LayerNorm(128)
            self.film_norm = nn.LayerNorm(128)
            # Semantic branch (Lee 2027-01-02): camera semantic
            # semantic_completed + uncertainty, dedicated encoder.
            # Instance/actor-box remain BLOCKED (no aligned cache).
            self.sem_embed = nn.Embedding(64, 128)
            nn.init.normal_(self.sem_embed.weight, std=0.02)
            self.sem_cnn = nn.Sequential(
                nn.Conv2d(129, 128, 3, padding=1), nn.GroupNorm(8, 128),
                nn.SiLU(), nn.Conv2d(128, 128, 3, padding=1),
                nn.GroupNorm(8, 128), nn.SiLU())
            self.sem_norm = nn.LayerNorm(128)
            # Semantic token-collapse fix (measured 2027-01-02):
            # semantic content cosine correct-vs-far was 0.988-0.990
            # (common layout dominates; xy scaling does not fix it).
            # Per-position dataset-mean centering (64 train scenes,
            # estimated in pretrain diagnostics, frozen buffer) then
            # LayerNorm -> centering -> xy gave cosine 0.583.
            self.sem_norm2 = nn.LayerNorm(128)
            self.register_buffer("sem_pos_mean",
                                 torch.zeros(1, 4 * TOK_CAM, 128))
            self.register_buffer("sem_pos_mean_ready",
                                 torch.zeros(1))
            self.sem_film_norm = nn.LayerNorm(128)
            self.sem_global = nn.Linear(128, 128)
            # Dense semantic resampler: learned queries on the
            # 27x48 FLUX image-token grid (768x432/16) cross-attend
            # camera semantic tokens. This is a learned spatial
            # resampler to the output token grid, NOT a geometric
            # projection (pcache has no output-view semantic cache
            # or fisheye intrinsics); labelled as such everywhere.
            self.sem_dense_query = nn.Parameter(
                torch.zeros(1, 27 * 48, 128))
            nn.init.normal_(self.sem_dense_query, std=0.02)
            xyd = []
            for yy in range(27):
                for xx in range(48):
                    xyd.append([xx / 47 * 2 - 1, yy / 26 * 2 - 1])
            self.register_buffer("xy_dense",
                                 torch.tensor(xyd, dtype=torch.float32))
            self.sem_dense_q = nn.Linear(128, 128)
            self.sem_dense_k = nn.Linear(128, 128)
            self.sem_dense_v = nn.Linear(128, 128)
            self.sem_dense_out = nn.Linear(128, 128)
            # Dense-map collapse fix (measured 2027-01-02): uniform
            # resampler attention at init (entropy 6.104/6.105) made
            # dense cosine 0.9999. Diagnostics scale q/k x10
            # (entropy 2.62, cosine 0.805) then subtract dense
            # position-mean from 64 scenes (cosine ~0.42).
            self.sem_dense_norm2 = nn.LayerNorm(128)
            self.register_buffer("sem_dense_pos_mean",
                                 torch.zeros(1, 27 * 48, 128))
            self.register_buffer("sem_dense_pos_mean_ready",
                                 torch.zeros(1))

        def cam_embed(self, bt, modality_idx):
            pose = self.cam_pose_mlp(bt["cam_pose6"].float())[:, :, None, :]
            xy = self.xy_mlp(self.xy_cam)[None, None]
            xyv = self.xy_cam
            az = bt["yaw_d_rad"].float()[:, :, None] + xyv[None, None, :, 0] * 1.6580627893946132
            pitch = bt["cam_pose6"][:, :, 5].float() * 0.7853981633974483
            el = pitch[:, :, None] - xyv[None, None, :, 1] * 0.9250245035569946
            ray = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], dim=-1)
            e = pose + xy + self.ray_mlp(ray) + self.modality[modality_idx] + self.time_embed
            return e.reshape(bt["dino"].shape[0], 4 * TOK_CAM, 128)

        def cam_tokens(self, feat, bt, modality_idx, content_only=False):
            b = feat.shape[0]
            t = feat.permute(0, 1, 3, 4, 2).reshape(b, 4 * TOK_CAM, 128)
            if content_only:
                return t
            return t + self.cam_embed(bt, modality_idx)

        def map_tokens(self, feat, modality_idx, temporal=False,
                       content_only=False):
            f = F.adaptive_avg_pool2d(feat, (12, 24))
            t = f.flatten(2).transpose(1, 2)
            if content_only:
                return t
            t = t + self.xy_mlp(self.xy_map)[None] \
                + self.modality[modality_idx] + self.time_embed
            return t

        def _geom_map_feat(self, bt):
            # weak (mask/hole/lod/dist/prev_hole) + base_small RGB:
            # base RGB is included, per the geometry diagnostic combo.
            return self.geom_proj(self.geom_cnn(torch.cat(
                [bt["weak"].float(), bt["base_small"].float()], dim=1)))

        def geometry_global(self, bt):
            # Global geometry embedding for far-scene InfoNCE. Computed
            # from the geometry CNN feature (before token centering,
            # which would zero the token mean), mirroring W probe.
            feat = self._geom_map_feat(bt)
            return F.normalize(
                self.geom_global(feat.mean(dim=(2, 3))), dim=-1)

        def _sem_cam_feat(self, bt):
            """semantic_completed + uncertainty -> B,4,128,8,14."""
            import torch.nn.functional as F
            b = bt["sem"].shape[0]
            sem = bt["sem"].long().clamp(0, 63)  # B,4,72,128
            known = (sem > 0).float()
            emb = self.sem_embed(sem)
            emb = emb.permute(0, 1, 4, 2, 3).reshape(b * 4, 128, 72, 128)
            kn = known.reshape(b * 4, 1, 72, 128)
            def _blur(x):
                return F.avg_pool2d(
                    F.pad(x, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
            completed = _blur(emb * kn) / _blur(kn).clamp_min(1e-4)
            emb_c = emb * kn + completed * (1 - kn)
            unc = 1.0 - _blur(kn)
            sem_f = self.sem_cnn(torch.cat([emb_c, unc], dim=1))
            sem_f = F.adaptive_avg_pool2d(sem_f, (POOL_H, POOL_W))
            return sem_f.reshape(b, 4, 128, POOL_H, POOL_W)

        def semantic_content_pre(self, bt):
            """Centered LayerNorm semantic content, before pos-mean."""
            sem_f = self._sem_cam_feat(bt)
            sem_tok = self.cam_tokens(sem_f, bt, 5, content_only=True)
            sem_tok = self.sem_norm(sem_tok)
            return sem_tok - sem_tok.mean(dim=1, keepdim=True)

        def semantic_content(self, bt):
            """Pos-mean centred semantic content (collapse fix)."""
            c = self.semantic_content_pre(bt)
            if float(self.sem_pos_mean_ready) > 0.5:
                c = self.sem_norm2(c - self.sem_pos_mean)
                c = c - c.mean(dim=1, keepdim=True)
            return c

        def semantic_dense(self, bt):
            """Dense semantic map B,1296,128 on output token grid.

            Learned spatial resampler (queries carry output-grid xy)
            over pos-mean-centred camera semantic tokens (keys carry
            camera xy/pose). Separate from geometry dense; position
            is preserved through query xy + per-token FiLM injection,
            not through cross-attention token pooling alone.
            """
            import torch.nn.functional as F
            c = self.semantic_content(bt)
            keys = c + 0.1 * self.cam_embed(bt, 5)
            q = self.sem_dense_query + self.xy_mlp(self.xy_dense)[None]
            att = F.scaled_dot_product_attention(
                self.sem_dense_q(q), self.sem_dense_k(keys),
                self.sem_dense_v(keys))
            dense = self.sem_film_norm(self.sem_dense_out(att) + 0.1 * q)
            if float(self.sem_dense_pos_mean_ready) > 0.5:
                dense = self.sem_dense_norm2(
                    dense - self.sem_dense_pos_mean)
            return dense

        def semantic_global(self, bt):
            """Global semantic embedding for far-scene InfoNCE."""
            import torch.nn.functional as F
            sem = bt["sem"].long().clamp(0, 63)
            known = (sem > 0).float()
            emb = self.sem_embed(sem)  # B,4,72,128,128
            w = known[..., None]
            pooled = (emb * w).sum(dim=(1, 2, 3)) / w.sum(
                dim=(1, 2, 3)).clamp_min(1.0)
            return F.normalize(self.sem_global(pooled), dim=-1)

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
            raw_tok = self.cam_tokens(dino + rgb_f, bt, 0,
                                      content_only=True)
            raw_tok = self.raw_norm(raw_tok)
            raw_tok = raw_tok - raw_tok.mean(dim=1, keepdim=True)
            raw_tok = raw_tok + self.xy_mlp(
                self.xy_cam.repeat(4, 1))[None] \
                + 0.1 * self.cam_embed(bt, 0)
            out["raw"] = raw_tok
            # Depth + geometry
            dep = bt["depth"].float().reshape(b * 4, 1, 144, 256)
            dep_f = self.depth_proj(self.depth_cnn(dep))
            dep_f = F.adaptive_avg_pool2d(dep_f, (POOL_H, POOL_W))
            dep_f = dep_f.reshape(b, 4, 128, POOL_H, POOL_W)
            geom_f = self._geom_map_feat(bt)
            geom_tok = torch.cat([
                self.cam_tokens(dep_f, bt, 1, content_only=True),
                self.map_tokens(geom_f, 1, content_only=True)], dim=1)
            # Diagnostic combo: content LayerNorm -> centering -> xy,
            # scene-independent embeddings scaled 0.1 (token-collapse fix).
            geom_tok = self.geom_norm(geom_tok)
            geom_tok = geom_tok - geom_tok.mean(dim=1, keepdim=True)
            geom_tok = geom_tok + self.xy_mlp(self.xy_geom_all)[None] \
                + 0.1 * (self.modality[1] + self.time_embed)
            out["geometry"] = geom_tok
            # Pose: cam_pose6 (pos + yaw sin/cos + pitch) x4 + plan.
            pose_in = torch.cat(
                [bt["cam_pose6"].float().reshape(b, -1),
                 bt["plan"].float()], dim=1)
            pose_tok = self.pose_query + self.pose_mlp(pose_in)[:, None, :]
            pose_tok = self.pose_norm(pose_tok)
            pose_tok = pose_tok - pose_tok.mean(dim=1, keepdim=True)
            out["pose"] = pose_tok + 0.1 * (self.modality[2]
                                            + self.time_embed)
            # Register: per-camera learned queries attend raw tokens.
            raw_cam = out["raw"].reshape(b, 4, TOK_CAM, 128)
            q = self.register_query[None].expand(b, 4, 2, 128)
            att = torch.softmax(
                q @ raw_cam.transpose(-1, -2) / (128 ** 0.5), dim=-1)
            reg = (att @ raw_cam).reshape(b, 8, 128)
            reg = self.register_norm(reg)
            reg = reg - reg.mean(dim=1, keepdim=True)
            out["register"] = reg + 0.1 * (self.modality[3]
                                           + self.time_embed)
            # Time/flow tokens: content LayerNorm -> centering -> xy
            tf = self.time_proj(self.time_cnn(bt["temporal"].float()))
            tt = self.map_tokens(tf, 4, content_only=True)
            tt = self.time_norm(tt)
            tt = tt - tt.mean(dim=1, keepdim=True)
            out["time"] = tt + self.xy_mlp(self.xy_map)[None] \
                + 0.1 * (self.modality[4] + self.time_embed)
            # Semantic: semantic_completed + uncertainty, dedicated
            # encoder, pos-mean centering collapse fix (see init).
            out["semantic"] = self.semantic_content(bt) + self.xy_mlp(
                self.xy_cam.repeat(4, 1))[None] \
                + 0.1 * (self.modality[5] + self.time_embed)
            return out

        def geometry_dense(self, bt):
            """Dense geometry map aligned to FLUX image-token grid.
            geom_cnn output is 27x48 for 384x216 weak input, exactly
            the 768x432/16 image token grid (row-major). No spatial
            centering (Q15 dense-FiLM centering lowered score)."""
            feat = self._geom_map_feat(bt)  # B,128,27,48
            t = feat.flatten(2).transpose(1, 2)  # B,1296,128
            return self.film_norm(t)

    return BranchEncoders().cuda()


# -------------------------------------------------------- spatial adapter
class AdapterState:
    """Mutable slot the block hooks read; set before every FLUX forward."""

    def __init__(self):
        self.tokens = None      # projected branch tokens B,1920,512
        self.txt_len = None     # text token count in single blocks
        self.img_len = None     # image token count (1296 for 768x432)
        self.enabled = False
        self.film = None        # dense geometry tokens B,1296,128
        self.sem_film = None    # dense semantic tokens B,1296,128


def build_adapter(torch, flux_dim, inner=1024, tok_dim=512, heads=8):
    nn = torch.nn
    F = torch.nn.functional

    class CrossInject(nn.Module):
        """Cross-attention: FLUX image tokens query branch tokens."""

        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(flux_dim)
            self.q = nn.Linear(flux_dim, inner)
            self.k = nn.Linear(tok_dim, inner)
            self.v = nn.Linear(tok_dim, inner)
            self.out = nn.Linear(inner, flux_dim)
            nn.init.zeros_(self.out.weight)   # step 0 == frozen FLUX
            nn.init.zeros_(self.out.bias)
            self.gate = nn.Parameter(torch.tensor(0.5))
            self.heads = heads

        def forward(self, x, tokens):
            # x B,img_len,flux_dim (bf16 from FLUX); adapter runs fp32
            dtype = x.dtype
            xf = self.norm(x.float())
            b, n, _ = xf.shape
            hd = inner // self.heads
            q = self.q(xf).reshape(b, n, self.heads, hd).transpose(1, 2)
            k = self.k(tokens).reshape(
                b, tokens.shape[1], self.heads, hd).transpose(1, 2)
            v = self.v(tokens).reshape(
                b, tokens.shape[1], self.heads, hd).transpose(1, 2)
            # attention entropy diagnostic (sampled, detached)
            with torch.no_grad():
                probs = torch.softmax(q.float() @ k.float().transpose(-1, -2) / (hd ** 0.5), dim=-1)
                self.last_attn_entropy = float((-(probs.clamp_min(1e-9).log() * probs).sum(-1)).mean())
            att = F.scaled_dot_product_attention(q, k, v)
            att = att.transpose(1, 2).reshape(b, n, inner)
            delta = self.gate * self.out(att)
            # RMS cap scale must be a no-grad constant: out is
            # zero-initialised, so delta == 0 at step 0 and the
            # derivative of sqrt(mean(delta^2)) at 0 is NaN, which
            # poisoned every adapter/branch parameter on the first
            # backward (2027-01-01 txtlen resume: step25 loss NaN).
            # Same fix W probe used (no-grad float scale).
            with torch.no_grad():
                d_rms = delta.float().pow(2).mean(
                    dim=(1, 2), keepdim=True).sqrt()
                x_rms = x.float().pow(2).mean(
                    dim=(1, 2), keepdim=True).sqrt()
                self.last_rms_ratio = float(
                    (d_rms / (x_rms + 1e-6)).mean())
                scale = (ATTN_RMS_CAP * x_rms / (d_rms + 1e-6)).clamp(max=1.0)
                self.last_rms_ratio_post = float(
                    (d_rms * scale / (x_rms + 1e-6)).mean())
            return (delta * scale).to(dtype)

    class SpatialAdapter(nn.Module):
        def __init__(self, n_sites):
            super().__init__()
            self.tok_proj = nn.Linear(128, tok_dim)
            self.tok_norm = nn.LayerNorm(tok_dim)
            self.ctx_proj = nn.Linear(tok_dim, 4096)
            nn.init.normal_(self.ctx_proj.weight, std=0.02)
            nn.init.zeros_(self.ctx_proj.bias)
            self.sites = nn.ModuleList(
                [CrossInject() for _ in range(n_sites)])
            # Dense geometry FiLM (X, lessons G2): per-image-token
            # scale/shift from aligned geometry map; zero-init so
            # step 0 == frozen FLUX. Applied at middle sites only.
            self.film = nn.Linear(128, 2 * flux_dim)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
            # Dense semantic FiLM: SEPARATE head from geometry film,
            # zero-init, own RMS cap (sweep axis), middle sites.
            self.sem_film = nn.Linear(128, 2 * flux_dim)
            nn.init.zeros_(self.sem_film.weight)
            nn.init.zeros_(self.sem_film.bias)
            self.last_sem_rms_ratio_by_site = {}
            self.last_sem_rms_ratio_post_by_site = {}

        def _film_delta(self, hid, film_tok, head, cap_value):
            dtype = hid.dtype
            ss = head(film_tok.float())
            scale, shift = ss.chunk(2, dim=-1)
            delta = shift + torch.tanh(scale) * 0.1 * hid.float()
            with torch.no_grad():
                d_rms = delta.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                x_rms = hid.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                ratio = float((d_rms / (x_rms + 1e-6)).mean())
                cap = (cap_value * x_rms / (d_rms + 1e-6)).clamp(max=1.0)
                ratio_post = float((d_rms * cap / (x_rms + 1e-6)).mean())
            return (delta * cap).to(dtype), ratio, ratio_post

        def film_delta(self, hid, film_tok):
            delta, ratio, ratio_post = self._film_delta(
                hid, film_tok, self.film, GEOM_RMS_CAP)
            self.last_film_rms_ratio = ratio
            self.last_film_rms_ratio_post = ratio_post
            return delta

        def sem_film_delta(self, hid, sem_tok, site_idx):
            delta, ratio, ratio_post = self._film_delta(
                hid, sem_tok, self.sem_film, SEM_RMS_CAP)
            self.last_sem_rms_ratio_by_site[site_idx] = ratio
            self.last_sem_rms_ratio_post_by_site[site_idx] = ratio_post
            self.last_sem_film_rms_ratio = ratio
            self.last_sem_film_rms_ratio_post = ratio_post
            return delta

        def project(self, tokens128):
            return self.tok_norm(self.tok_proj(tokens128.float()))

    return SpatialAdapter


def pick_sites(n_blocks):
    """Early/mid/late block indices for a stack of n_blocks."""
    idx = sorted({max(0, int(round(f * (n_blocks - 1))))
                  for f in (0.10, 0.50, 0.85)})
    return idx


def install_hooks(transformer, adapter, state):
    """Hook adapter into double blocks early/mid/late + single ditto.

    Double block output is (encoder_hidden_states, hidden_states).
    diffusers FluxSingleTransformerBlock likewise returns
    (encoder_hidden_states, hidden_states): the text part (txt_len
    tokens) first and the image part (img_len tokens) second, already
    split. Only the image part is modified. A bare concatenated
    [text; image] tensor is also handled for robustness.
    Returns (handles, site_info).
    """
    import torch
    double_idx = pick_sites(len(transformer.transformer_blocks))
    single_idx = pick_sites(len(transformer.single_transformer_blocks))
    site_info = {"double_blocks": double_idx, "single_blocks": single_idx,
                 "n_double": len(transformer.transformer_blocks),
                 "n_single": len(transformer.single_transformer_blocks)}
    handles = []
    site_no = 0

    def check_img(hid):
        if state.img_len is not None and hid.shape[1] != state.img_len:
            raise RuntimeError(
                f"adapter hook image tokens {hid.shape[1]} != expected "
                f"{state.img_len}; image size or txt_len mismatch")

    for bi in double_idx:
        site = adapter.sites[site_no]
        site_no += 1

        def double_hook(module, inputs, output, site=site, site_idx=site_no - 1):
            if not state.enabled or state.tokens is None:
                return output
            if isinstance(output, (tuple, list)):
                enc, hid = output[0], output[1]
                check_img(hid)
                new = (enc, hid + site(hid, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens) + (adapter.film_delta(hid, state.film) if (state.film is not None and site_idx in (1, 4)) else 0) + (adapter.sem_film_delta(hid, state.sem_film, site_idx) if (state.sem_film is not None and site_idx in (1, 4)) else 0))
                return type(output)(new) if isinstance(output, list) else new
            hid = output
            check_img(hid)
            return hid + site(hid, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens) + (adapter.film_delta(hid, state.film) if (state.film is not None and site_idx in (1, 4)) else 0) + (adapter.sem_film_delta(hid, state.sem_film, site_idx) if (state.sem_film is not None and site_idx in (1, 4)) else 0)

        handles.append(transformer.transformer_blocks[bi]
                       .register_forward_hook(double_hook))
    for bi in single_idx:
        site = adapter.sites[site_no]
        site_no += 1

        def single_hook(module, inputs, output, site=site, site_idx=site_no - 1):
            if not state.enabled or state.tokens is None:
                return output
            txt = state.txt_len
            if isinstance(output, (tuple, list)):
                # diffusers FluxSingleTransformerBlock returns
                # (encoder_hidden_states, hidden_states): text tokens
                # (txt_len, e.g. 256) first, image tokens (img_len,
                # e.g. 1296) second. The 2027-01-01 resume picked the
                # FIRST 3D tensor and died with "seq 256 <= txt 256";
                # pick the image tensor by length instead: exact
                # img_len first, then a concatenated txt+img tensor,
                # then the last 3D tensor that is not text-only.
                cands = [(k, v) for k, v in enumerate(output)
                         if torch.is_tensor(v) and v.dim() == 3]
                if not cands:
                    return output
                hid_idx, hid = None, None
                for k, v in cands:
                    if state.img_len is not None \
                            and v.shape[1] == state.img_len:
                        hid_idx, hid = k, v
                        break
                if hid is None and txt is not None \
                        and state.img_len is not None:
                    for k, v in cands:
                        if v.shape[1] == txt + state.img_len:
                            hid_idx, hid = k, v
                            break
                if hid is None:
                    for k, v in reversed(cands):
                        if txt is None or v.shape[1] != txt:
                            hid_idx, hid = k, v
                            break
                if hid is None:
                    raise RuntimeError(
                        "adapter hook: single-block output has only "
                        f"text-length tensors {[v.shape[1] for _, v in cands]}"
                        f" (txt {txt}, img {state.img_len})")
            else:
                hid_idx, hid = None, output
            if state.img_len is not None and hid.shape[1] == state.img_len:
                # already split: this tensor is image tokens only
                img = hid
                check_img(img)
                new_hid = img + site(img, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens) + (adapter.film_delta(img, state.film) if (state.film is not None and site_idx in (1, 4)) else 0) + (adapter.sem_film_delta(img, state.sem_film, site_idx) if (state.sem_film is not None and site_idx in (1, 4)) else 0)
            else:
                # concatenated [text; image] tensor
                if txt is None or hid.shape[1] <= txt:
                    raise RuntimeError(
                        "adapter hook: txt_len not set or "
                        f"seq {hid.shape[1]} <= txt {txt}")
                img = hid[:, txt:]
                check_img(img)
                new_hid = torch.cat([hid[:, :txt],
                                     img + site(img, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens) + (adapter.film_delta(img, state.film) if (state.film is not None and site_idx in (1, 4)) else 0) + (adapter.sem_film_delta(img, state.sem_film, site_idx) if (state.sem_film is not None and site_idx in (1, 4)) else 0)],
                                    dim=1)
            if hid_idx is None:
                return new_hid
            new = list(output)
            new[hid_idx] = new_hid
            return type(output)(new) if isinstance(output, list) else tuple(new)

        handles.append(transformer.single_transformer_blocks[bi]
                       .register_forward_hook(single_hook))
    assert site_no == len(adapter.sites), (site_no, len(adapter.sites))
    return handles, site_info


def assemble_tokens(branch_model, adapter, bt, drop=(), override=None,
                    drop_mask=None):
    """Branch tokens -> projected adapter tokens.

    drop: branch names replaced by learned null tokens (remove control).
    override: dict branch -> tokens from another scene (shuffle control).
    drop_mask: dict branch -> bool tensor B (training branch dropout).
    """
    import torch
    toks = branch_model.branch_tokens(bt)
    parts = []
    for bi, name in enumerate(BRANCHES):
        t = toks[name]
        if name == "register" and PARTS_MODE not in ("register", "both"):
            t = branch_model.null_tok[bi].expand_as(t)
        if override is not None and name in override:
            t = override[name]
        if name in drop:
            t = branch_model.null_tok[bi].expand_as(t)
        elif drop_mask is not None and name in drop_mask:
            null = branch_model.null_tok[bi].expand_as(t)
            m = drop_mask[name].float().view(-1, 1, 1)
            t = t * (1 - m) + null * m
        parts.append(t)
    # X channel restriction applied AFTER projection+LayerNorm,
    # otherwise LayerNorm would renormalise the scale away.
    weights = {"raw": RGB_WEIGHT, "register": RGB_WEIGHT,
               "geometry": GEOM_WEIGHT, "pose": 1.0, "time": 1.0,
               "semantic": 1.0}
    proj = [adapter.project(p) * weights[name]
            for p, name in zip(parts, BRANCHES)]
    return torch.cat(proj, dim=1)


def assemble_sites(branch_model, adapter, bt, drop=(), override=None,
                   drop_mask=None, sem_dense_mode="on"):
    """Full projected tokens + per-site token lists.

    Condition-separated injection (WanDrive part): geometry structured
    control only at middle sites (double-mid=1, single-mid=4);
    raw/pose/register at all sites. Without condsep every site gets
    all tokens (existing O2 behaviour).
    """
    # sem_dense_mode: on = token+dense, off = token only (dense
    # zeroed), only = dense only (semantic tokens nulled).
    drop_tokens = tuple(drop) + (("semantic",)
        if sem_dense_mode == "only" and "semantic" not in drop else ())
    full = assemble_tokens(branch_model, adapter, bt, drop=drop_tokens,
                           override=override, drop_mask=drop_mask)
    # Dense geometry FiLM tokens; geometry remove/drop closes it,
    # geometry shuffle is handled by caller via film_override.
    film = branch_model.geometry_dense(bt) * GEOM_WEIGHT
    if "geometry" in drop:
        film = film * 0.0
    elif drop_mask is not None and "geometry" in drop_mask:
        film = film * (1 - drop_mask["geometry"].float().view(-1, 1, 1))
    # Dense semantic FiLM tokens (separate head/cap); semantic
    # remove/drop closes it, shuffle handled by caller override.
    sem_film = branch_model.semantic_dense(bt) * SEM_DENSE_WEIGHT
    if sem_dense_mode == "off" or "semantic" in drop:
        sem_film = sem_film * 0.0
    elif drop_mask is not None and "semantic" in drop_mask:
        sem_film = sem_film * (1 - drop_mask["semantic"].float().view(-1, 1, 1))
    if PARTS_MODE not in ("condsep", "both"):
        return full, [full] * 6, film, sem_film
    bounds, pos = {}, 0
    for name in BRANCHES:
        bounds[name] = (pos, pos + TOKEN_COUNTS[name])
        pos += TOKEN_COUNTS[name]
    import torch
    sites = []
    for si in range(6):
        names = BRANCHES if si in (1, 4) else \
            [n for n in BRANCHES if n != "geometry"]
        sites.append(torch.cat(
            [full[:, bounds[n][0]:bounds[n][1]] for n in names], dim=1))
    return full, sites, film, sem_film


def ctx_tokens(adapter, full):
    """Layer-OFF condition: pooled adapter tokens as context tokens."""
    import torch
    pooled = torch.nn.functional.adaptive_avg_pool1d(
        full.float().transpose(1, 2), 16).transpose(1, 2)
    return adapter.ctx_proj(pooled).to(torch.bfloat16)


# ------------------------------------------------------------- FLUX side
def pack_latents(lat):
    """B,16,54,96 -> B,1296,64 (diffusers _pack_latents order)."""
    b, c, h, w = lat.shape
    lat = lat.view(b, c, h // 2, 2, w // 2, 2)
    lat = lat.permute(0, 2, 4, 1, 3, 5)
    return lat.reshape(b, (h // 2) * (w // 2), c * 4)


def load_flux(torch, out_dir, grad_ckpt=True):
    """Load schnell, cache prompt embeds, delete text encoders.

    Prompt encoding runs once (4 weather prompts) while the transformer
    is still on CPU; text encoders are then deleted and only
    transformer + VAE occupy VRAM for training/inference.
    """
    from diffusers import FluxInpaintPipeline
    cache_path = os.path.join(out_dir, "prompt_embeds.pt")
    pipe = FluxInpaintPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    prompts = {k: prompt_for("x_" + k if k != "clear" else "x_clear")
               for k in ("clear", "rain", "cloudy", "sunset")}
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        embeds = blob["embeds"]
        print("prompt embed cache reuse", list(embeds), flush=True)
    else:
        # encode on GPU while the transformer is still on CPU, so peak
        # VRAM is text encoders only (~10 GiB), then delete them
        pipe.text_encoder.to("cuda")
        pipe.text_encoder_2.to("cuda")
        embeds = {}
        with torch.no_grad():
            for key, prompt in prompts.items():
                pe, pooled, txt_ids = pipe.encode_prompt(
                    prompt=prompt, prompt_2=prompt, device="cuda",
                    num_images_per_prompt=1, max_sequence_length=256)
                embeds[key] = {"prompt_embeds": pe.cpu(),
                               "pooled_prompt_embeds": pooled.cpu(),
                               "txt_ids": txt_ids.cpu()}
                print("prompt cached", key, tuple(pe.shape),
                      tuple(pooled.shape), flush=True)
        torch.save({"embeds": embeds, "prompts": prompts}, cache_path)
    # text encoders offload: delete, inference passes cached embeds
    for attr in ("text_encoder", "text_encoder_2", "tokenizer",
                 "tokenizer_2"):
        if hasattr(pipe, attr):
            setattr(pipe, attr, None)
    gc.collect()
    torch.cuda.empty_cache()
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    in_ch = pipe.transformer.config.in_channels
    if in_ch != 64:
        raise SystemExit(
            f"transformer in_channels={in_ch}, expected 64 for schnell; "
            "a Fill-style mask-channel model needs different training "
            "inputs and is out of scope for this script")
    for p in pipe.transformer.parameters():
        p.requires_grad_(False)
    for p in pipe.vae.parameters():
        p.requires_grad_(False)
    pipe.vae.eval()
    # train mode so gradient checkpointing is active; weights are frozen
    pipe.transformer.train()
    if grad_ckpt:
        try:
            pipe.transformer.enable_gradient_checkpointing()
            print("gradient checkpointing on", flush=True)
        except Exception as e:  # noqa: BLE001 - log and continue
            print("gradient checkpointing failed:", repr(e), flush=True)
    for key in embeds:
        for name in embeds[key]:
            embeds[key][name] = embeds[key][name].to("cuda")
    img_h, img_w = IMG_H // 16, IMG_W // 16     # packed token grid 27x48
    yy, xx = torch.meshgrid(torch.arange(img_h), torch.arange(img_w),
                            indexing="ij")
    img_ids = torch.stack([torch.zeros_like(yy), yy, xx], dim=-1)
    img_ids = img_ids.reshape(-1, 3).float().cuda()
    info = {"in_channels": in_ch,
            "guidance_embeds": bool(
                getattr(pipe.transformer.config, "guidance_embeds", False)),
            "flux_dim": pipe.transformer.config.num_attention_heads
            * pipe.transformer.config.attention_head_dim,
            "prompts": prompts}
    print("FLUX loaded", info, "img_tokens", img_ids.shape[0], flush=True)
    return pipe, embeds, img_ids, info


def build_latent_cache(torch, pipe, mm, pids, out_dir):
    """GT + base_pre VAE latents (mode, scaled), fp16 memmap cache."""
    n = len(pids)
    lat_h, lat_w = IMG_H // 8, IMG_W // 8       # 54x96
    shape = (n, 16, lat_h, lat_w)
    paths = {k: os.path.join(out_dir, f"latent_{k}.npy")
             for k in ("gt", "base")}
    marker = os.path.join(out_dir, "LATENT_DONE.json")
    if os.path.exists(marker) and all(os.path.exists(p)
                                      for p in paths.values()):
        with open(marker) as f:
            if json.load(f).get("pids") == pids:
                print("latent cache reuse", flush=True)
                return {k: np.lib.format.open_memmap(
                    p, mode="r", dtype=np.float16, shape=shape)
                    for k, p in paths.items()}, 0.0
    outs = {k: np.lib.format.open_memmap(p, mode="w+", dtype=np.float16,
                                         shape=shape)
            for k, p in paths.items()}
    scale = pipe.vae.config.scaling_factor
    shift = getattr(pipe.vae.config, "shift_factor", 0.0)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, 8):
            if s % 160 == 0:
                guard()
            for key, arr in (("gt", mm["gt"]), ("base", mm["base"])):
                x = np.asarray(arr[s:s + 8])
                x = torch.from_numpy(np.ascontiguousarray(x)).cuda()
                x = x.permute(0, 3, 1, 2).float() / 127.5 - 1.0
                lat = pipe.vae.encode(
                    x.to(torch.bfloat16)).latent_dist.mode().float()
                lat = (lat - shift) * scale
                outs[key][s:s + 8] = lat.cpu().half().numpy()
            if s % 160 == 0:
                print(f"latent cache {min(s + 8, n)}/{n} "
                      f"sec={time.time() - t0:.1f}", flush=True)
    for o in outs.values():
        o.flush()
    with open(marker, "w") as f:
        json.dump({"pids": pids, "scaling_factor": scale,
                   "shift_factor": shift}, f)
    print(f"latent cache done sec={time.time() - t0:.1f}", flush=True)
    return outs, time.time() - t0


def hard_negative_map(mm, pids, idxs, pool):
    """Same rule as V probe3: same run, frame gap > 60 (train pool) or
    any other frame (eval pool), closest hole ratio."""
    runs = [parse_pid(p)[0] for p in pids]
    frames = np.asarray(mm["meta_num"][:, 3], np.float64)
    hole_ratio = np.asarray(mm["meta_num"][:, 2], np.float64)
    out = {}
    for i in idxs:
        cands = [j for j in pool if j != i and runs[j] == runs[i]
                 and abs(frames[j] - frames[i]) > 60]
        if not cands:
            cands = [j for j in pool if j != i]
        out[i] = min(cands, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))
    return out


# ------------------------------------------------- prev-screen reinsertion
def prev_map(pids):
    """Previous cached index in same run with smaller frame, else -1."""
    parsed = [parse_pid(x) for x in pids]
    out = []
    for i, (run, fr) in enumerate(parsed):
        cands = [j for j, (r, f) in enumerate(parsed)
                 if r == run and f < fr]
        out.append(max(cands, key=lambda j: parsed[j][1]) if cands else -1)
    return out


def ecc_warp(prev_img, prev_base, curr_base):
    """Ego-motion warp prev_img toward curr viewpoint.

    Affine estimated by ECC registration of base renders (prev->curr);
    identity fallback when correlation < 0.6 or warp is implausible.
    Returns (warped uint8, stats dict). WARP_INVERSE_MAP verified on
    disp50 base pairs (observed MAE 9.18 -> 7.93) 2027-01-01.
    """
    stats = {"cc": None, "ok": False, "dx": 0.0, "dy": 0.0, "scale": 1.0}
    try:
        a = cv2.resize(cv2.cvtColor(np.asarray(prev_base),
                                     cv2.COLOR_RGB2GRAY),
                       (384, 216)).astype(np.float32) / 255.0
        b = cv2.resize(cv2.cvtColor(np.asarray(curr_base),
                                     cv2.COLOR_RGB2GRAY),
                       (384, 216)).astype(np.float32) / 255.0
        w = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-6)
        cc, w = cv2.findTransformECC(b, a, w, cv2.MOTION_AFFINE, crit,
                                     None, 5)
        stats.update(cc=float(cc), dx=float(w[0, 2] * 2),
                     dy=float(w[1, 2] * 2), scale=float(w[0, 0]))
        if (cc < 0.6 or not (0.90 <= w[0, 0] <= 1.10)
                or not (0.90 <= w[1, 1] <= 1.10)
                or abs(w[0, 2]) > 30 or abs(w[1, 2]) > 20
                or abs(w[0, 1]) > 0.05 or abs(w[1, 0]) > 0.05):
            return np.asarray(prev_img).copy(), stats
        wf = w.copy()
        wf[0, 2] *= 2
        wf[1, 2] *= 2
        warped = cv2.warpAffine(
            np.asarray(prev_img), wf, (IMG_W, IMG_H),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE)
        stats["ok"] = True
        return warped, stats
    except Exception as e:  # noqa: BLE001 - logged fallback
        stats["error"] = repr(e)
        return np.asarray(prev_img).copy(), stats


def build_prev_caches(torch, pipe, embeds, branch_model, adapter, state,
                      mm, dino_tok, pids, idx, hard_train, apply_ego,
                      out_dir):
    """Frozen prev-O2 fusion screens for all frames + warped-prev cache.

    prev_gen.npy: feather-composited generated screen (no ego) per frame
    from the previous O2 checkpoint (self-generated distribution).
    warped_prev.npy: prev_gen[prev_idx] ECC-warped to current frame
    (base[i] when no prev). latent_prevwarp.npy: VAE latents thereof.
    """
    n = len(pids)
    prev_idx = prev_map(pids)
    gen_path = os.path.join(out_dir, "prev_gen.npy")
    warp_path = os.path.join(out_dir, "warped_prev.npy")
    lat_path = os.path.join(out_dir, "latent_prevwarp.npy")
    lat_raw_path = os.path.join(out_dir, "latent_prevgen.npy")
    marker = os.path.join(out_dir, "PREV_CACHE_DONE.json")
    shape = (n, IMG_H, IMG_W, 3)
    if os.path.exists(marker) and all(os.path.exists(x) for x in
                                      (gen_path, warp_path, lat_path,
                                       lat_raw_path)):
        with open(marker) as f:
            info = json.load(f)
        if info.get("pids") == pids:
            print("prev cache reuse", info.get("warp_ok_frac"), flush=True)
            return (np.lib.format.open_memmap(gen_path, mode="r",
                                              dtype=np.uint8, shape=shape),
                    np.lib.format.open_memmap(warp_path, mode="r",
                                              dtype=np.uint8, shape=shape),
                    np.lib.format.open_memmap(
                        lat_path, mode="r", dtype=np.float16,
                        shape=(n, 16, IMG_H // 8, IMG_W // 8)),
                    np.lib.format.open_memmap(
                        lat_raw_path, mode="r", dtype=np.float16,
                        shape=(n, 16, IMG_H // 8, IMG_W // 8)),
                    prev_idx, info)
    prev_gen = np.lib.format.open_memmap(gen_path, mode="w+",
                                         dtype=np.uint8, shape=shape)
    print("prev-gen cache: generating", n, "frozen prev-O2 fusion screens",
          flush=True)
    pipe.transformer.eval()
    try:
        pipe.transformer.disable_gradient_checkpointing()
    except Exception:
        pass
    finals, raws, sec = generate_arm(
        torch, pipe, embeds, branch_model, adapter, state, mm, dino_tok,
        pids, list(range(n)), hard_train, apply_ego, "prevgen_cache")
    for i in range(n):
        base = np.asarray(mm["base"][i])
        mask = repair_mask(np.asarray(mm["hole"][i]))
        prev_gen[i] = composite_feather48_a30(base, raws[i], mask)
    prev_gen.flush()
    print("prev-gen cache done sec/frame", sec, flush=True)
    warped = np.lib.format.open_memmap(warp_path, mode="w+",
                                       dtype=np.uint8, shape=shape)
    warp_stats = []
    for i in range(n):
        src = prev_idx[i]
        if src < 0:
            warped[i] = np.asarray(mm["base"][i])
            warp_stats.append({"cc": None, "ok": False, "no_prev": True})
        else:
            w_img, st = ecc_warp(np.asarray(prev_gen[src]),
                                 np.asarray(mm["base"][src]),
                                 np.asarray(mm["base"][i]))
            warped[i] = w_img
            st["gap"] = parse_pid(pids[i])[1] - parse_pid(pids[src])[1]
            warp_stats.append(st)
    warped.flush()
    ok = [x for x in warp_stats if x.get("ok")]
    info = {"pids": pids,
            "prev_available": {k: int(sum(prev_idx[i] >= 0 for i in v))
                               for k, v in idx.items()},
            "warp_ok": len(ok), "warp_total_with_prev":
                int(sum(1 for x in warp_stats if not x.get("no_prev"))),
            "warp_ok_frac": round(len(ok) / max(
                1, sum(1 for x in warp_stats if not x.get("no_prev"))), 4),
            "warp_dx_mean": round(float(np.mean([x["dx"] for x in ok])), 3)
                if ok else None,
            "warp_dy_mean": round(float(np.mean([x["dy"] for x in ok])), 3)
                if ok else None,
            "warp_scale_mean": round(float(np.mean(
                [x["scale"] for x in ok])), 4) if ok else None,
            "source": "frozen previous O2 FLUX parallel fusion screens "
                      "(self-generated distribution), feather composite, "
                      "no ego; ECC affine warp from base renders, "
                      "identity fallback cc<0.6"}
    print("PREV_WARP_STATS", json.dumps(
        {k: v for k, v in info.items() if k != "pids"}), flush=True)
    # VAE latents of warped prev
    lat = np.lib.format.open_memmap(
        lat_path, mode="w+", dtype=np.float16,
        shape=(n, 16, IMG_H // 8, IMG_W // 8))
    scale = pipe.vae.config.scaling_factor
    shift = getattr(pipe.vae.config, "shift_factor", 0.0)
    with torch.no_grad():
        for s0 in range(0, n, 8):
            x = torch.from_numpy(np.ascontiguousarray(
                np.asarray(warped[s0:s0 + 8]))).cuda()
            x = x.permute(0, 3, 1, 2).float() / 127.5 - 1.0
            z = pipe.vae.encode(x.to(torch.bfloat16)).latent_dist.mode()
            lat[s0:s0 + 8] = ((z.float() - shift) * scale).cpu().half().numpy()
    lat.flush()
    lat_raw = np.lib.format.open_memmap(
        lat_raw_path, mode="w+", dtype=np.float16,
        shape=(n, 16, IMG_H // 8, IMG_W // 8))
    with torch.no_grad():
        for s0 in range(0, n, 8):
            x = torch.from_numpy(np.ascontiguousarray(
                np.asarray(prev_gen[s0:s0 + 8]))).cuda()
            x = x.permute(0, 3, 1, 2).float() / 127.5 - 1.0
            z = pipe.vae.encode(x.to(torch.bfloat16)).latent_dist.mode()
            lat_raw[s0:s0 + 8] = ((z.float() - shift) * scale).cpu().half().numpy()
    lat_raw.flush()
    with open(marker, "w") as f:
        json.dump(info, f)
    pipe.transformer.train()
    try:
        pipe.transformer.enable_gradient_checkpointing()
    except Exception:
        pass
    return prev_gen, warped, lat, lat_raw, prev_idx, info



def save_checkpoint(torch, path, branch_model, adapter, step, hist, args):
    torch.save({"branch": branch_model.state_dict(),
                "adapter": adapter.state_dict(), "step": step,
                "hist": hist, "branches": BRANCHES,
                "args": {k: getattr(args, k) for k in
                         ("steps", "accum", "lr_branch", "lr_adapter",
                          "dropout", "seed")}}, path)
    print("checkpoint", path, "step", step, flush=True)


def pretrain_diagnostics(torch, branch_model, adapter, mm, dino_tok, pids, train_idx):
    """Adapter delivery diagnostics: correct vs far-shuffle cosine per branch,
    branch gradient norm, attention entropy placeholder, 8-scene overfit probe."""
    import torch.nn.functional as F
    branch_model.train(); adapter.train()
    idxs = train_idx[:8]
    hard = hard_negative_map(mm, pids, idxs, train_idx)
    bt = batch_tensors(torch, mm, dino_tok, idxs)
    bt_far = batch_tensors(torch, mm, dino_tok, idxs, src_idxs=[hard[i] for i in idxs])
    # X geometry-token strengthening: target cosine <=0.95.
    # Remediation (lessons G4/V2): strengthen base-RGB channels of
    # geometry CNN first conv x2 per attempt (max 3), re-measure.
    # >=0.99 after remediation = main training banned (caller abort).
    attempts = []
    for att in range(4):
        t0_ = branch_model.branch_tokens(bt)["geometry"].float()
        t1_ = branch_model.branch_tokens(bt_far)["geometry"].float()
        cos_g = float(F.cosine_similarity(t0_, t1_, dim=-1).mean().detach())
        attempts.append({"attempt": att, "cosine_geometry": cos_g,
                         "base_rgb_channel_scale_cum": float(2 ** att)})
        print("GEOM_COSINE_ATTEMPT", attempts[-1], flush=True)
        if cos_g <= 0.95 or att == 3:
            break
        with torch.no_grad():
            branch_model.geom_cnn[0].weight[:, 5:8] *= 2.0
    # Semantic collapse remediation: position-mean centering.
    sem_attempts = []
    with torch.no_grad():
        def _sem_cos():
            a = branch_model.branch_tokens(bt)["semantic"].float()
            b = branch_model.branch_tokens(bt_far)["semantic"].float()
            return float(F.cosine_similarity(a, b, dim=-1).mean())
        sem_attempts.append({"attempt": 0, "cosine_semantic": _sem_cos(),
                             "fix": "none"})
        if float(branch_model.sem_pos_mean_ready) < 0.5:
            contents = []
            for s0 in range(0, 64, 8):
                b64 = batch_tensors(torch, mm, dino_tok,
                                    train_idx[s0:s0 + 8])
                contents.append(
                    branch_model.semantic_content_pre(b64).float())
            branch_model.sem_pos_mean.copy_(
                torch.cat(contents, 0).mean(0, keepdim=True))
            branch_model.sem_pos_mean_ready.fill_(1.0)
            sem_attempts.append({
                "attempt": 1, "cosine_semantic": _sem_cos(),
                "fix": "position-mean centering from 64 train scenes "
                       "+ LayerNorm->centering->xy"})
        print("SEM_COSINE_ATTEMPTS", sem_attempts, flush=True)
    # Dense-map collapse remediation: sharpen resampler attention,
    # then dense position-mean centering.
    sem_dense_attempts = []
    with torch.no_grad():
        def _dense_cos():
            a = branch_model.semantic_dense(bt).float()
            b = branch_model.semantic_dense(bt_far).float()
            return float(F.cosine_similarity(a, b, dim=-1).mean())
        sem_dense_attempts.append(
            {"attempt": 0, "cosine_semantic_dense": _dense_cos(),
             "fix": "none"})
        if sem_dense_attempts[-1]["cosine_semantic_dense"] > 0.95:
            branch_model.sem_dense_q.weight.mul_(10.0)
            branch_model.sem_dense_k.weight.mul_(10.0)
            sem_dense_attempts.append(
                {"attempt": 1, "cosine_semantic_dense": _dense_cos(),
                 "fix": "resampler q/k weight x10 (attention sharpening)"})
        if float(branch_model.sem_dense_pos_mean_ready) < 0.5:
            ds = []
            for s0 in range(0, 64, 8):
                b64 = batch_tensors(torch, mm, dino_tok,
                                    train_idx[s0:s0 + 8])
                ds.append(branch_model.semantic_dense(b64).float())
            branch_model.sem_dense_pos_mean.copy_(
                torch.cat(ds, 0).mean(0, keepdim=True))
            branch_model.sem_dense_pos_mean_ready.fill_(1.0)
            sem_dense_attempts.append(
                {"attempt": 2, "cosine_semantic_dense": _dense_cos(),
                 "fix": "dense position-mean centering from 64 train "
                        "scenes + LayerNorm"})
        print("SEM_DENSE_COSINE_ATTEMPTS", sem_dense_attempts, flush=True)
    toks = branch_model.branch_tokens(bt)
    toks_far = branch_model.branch_tokens(bt_far)
    diag = {"geometry_cosine_attempts": attempts,
            "semantic_cosine_attempts": sem_attempts,
            "semantic_dense_cosine_attempts": sem_dense_attempts,
            "caps": {"sem_rms_cap": SEM_RMS_CAP,
                     "geom_rms_cap": GEOM_RMS_CAP,
                     "attn_rms_cap": ATTN_RMS_CAP,
                     "sem_dense_weight": SEM_DENSE_WEIGHT},
            "geometry_cosine_target_le_0.95": bool(attempts[-1]["cosine_geometry"] <= 0.95),
            "diagnostic_arm": DIAG_BLOCKED,
            "rgb_weight": RGB_WEIGHT, "geom_weight": GEOM_WEIGHT}
    for name in BRANCHES:
        # Per-token cosine: token-mean cosine is meaningless after
        # centering (content mean is zero by construction).
        a = toks[name].float(); b = toks_far[name].float()
        diag[f"cosine_{name}"] = float(F.cosine_similarity(a, b, dim=-1).mean().detach())
        diag[f"far_gap_{name}"] = float((a - b).abs().mean().detach())
    # Adapter-output cosine re-measure (projected tokens, correct
    # vs far-shuffle) + dense map cosine, separated by branch.
    with torch.no_grad():
        full = assemble_tokens(branch_model, adapter, bt).float()
        full_far = assemble_tokens(
            branch_model, adapter, bt,
            override={n: toks_far[n] for n in BRANCHES}).float()
        diag["adapter_output_cosine_all"] = float(
            F.cosine_similarity(full, full_far, dim=-1).mean())
        _pos = 0
        for _n in BRANCHES:
            _w = TOKEN_COUNTS[_n]
            diag[f"adapter_output_cosine_{_n}"] = float(
                F.cosine_similarity(full[:, _pos:_pos + _w],
                                    full_far[:, _pos:_pos + _w],
                                    dim=-1).mean())
            _pos += _w
        _d0 = branch_model.semantic_dense(bt).float()
        _d1 = branch_model.semantic_dense(bt_far).float()
        diag["cosine_semantic_dense"] = float(
            F.cosine_similarity(_d0, _d1, dim=-1).mean())
        diag["far_gap_semantic_dense"] = float((_d0 - _d1).abs().mean())
        _g0 = branch_model.geometry_dense(bt).float()
        _g1 = branch_model.geometry_dense(bt_far).float()
        diag["cosine_geometry_dense"] = float(
            F.cosine_similarity(_g0, _g1, dim=-1).mean())
        diag["far_gap_geometry_dense"] = float((_g0 - _g1).abs().mean())
    # branch gradient: loss on projected tokens
    for p_ in list(branch_model.parameters()) + list(adapter.parameters()):
        if p_.grad is not None: p_.grad = None
    loss = assemble_tokens(branch_model, adapter, bt).float().pow(2).mean()
    loss.backward()
    # gradient norm split is approximate: raw modules vs geometry modules by name
    raw_names = ("dino", "rgb"); geom_names = ("depth", "geom")
    def gnorm(keys):
        tot = 0.0
        for n, p_ in branch_model.named_parameters():
            if any(k in n for k in keys) and p_.grad is not None:
                tot += float(p_.grad.float().pow(2).sum())
        return tot ** 0.5
    diag["grad_raw"] = gnorm(raw_names); diag["grad_geometry"] = gnorm(geom_names); diag["grad_register"] = gnorm(("register",)); diag["grad_pose"] = gnorm(("pose",)); diag["grad_time"] = gnorm(("time",)); diag["grad_semantic"] = gnorm(("sem_",))
    diag["grad_ratio_geometry_over_raw"] = (diag["grad_geometry"] / diag["grad_raw"]) if diag["grad_raw"] > 0 else None
    diag["grad_note"] = "rgb_weight=0 arm: raw/register gradient 0 by design (channel closed), not a collapse"
    diag["grad_ratio_semantic_over_geometry"] = (
        diag["grad_semantic"] / diag["grad_geometry"]
        if diag["grad_geometry"] > 0 else None)
    diag["grad_ratio_semantic_over_raw"] = (
        diag["grad_semantic"] / diag["grad_raw"]
        if diag["grad_raw"] > 0 else None)
    diag["attention_entropy"] = None  # filled during first FLUX forward via site.last_attn_entropy
    # 8-scene overfit probe: fit token mean to scene id one-hot-ish target for 30 steps (adapter proj only, cheap)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
    target = torch.eye(len(idxs), device="cuda").repeat_interleave(64, dim=1)[:, :512]
    losses = []
    for _ in range(30):
        opt.zero_grad()
        z = assemble_tokens(branch_model, adapter, bt).float().mean(dim=1)
        l = F.mse_loss(z, target)
        l.backward(); opt.step(); losses.append(float(l.detach()))
    diag["overfit8_loss_first"] = losses[0]; diag["overfit8_loss_last"] = losses[-1]
    diag["overfit8_reduction_frac"] = float((losses[0] - losses[-1]) / max(losses[0], 1e-9))
    # attention entropy proxy (token self-attention, pretrain);
    # true site entropy+normalised value logged during training.
    with torch.no_grad():
        z = assemble_tokens(branch_model, adapter, bt).float()
        pr = torch.softmax(z @ z.transpose(-1, -2) / (z.shape[-1] ** 0.5), dim=-1)
        ent = float((-(pr.clamp_min(1e-9).log() * pr).sum(-1)).mean())
        diag["attention_entropy_proxy"] = ent
        diag["attention_entropy_proxy_normalised"] = ent / float(np.log(z.shape[1]))
    diag["pose_cosine_note"] = ("pose rig near-constant across scenes; "
        "cosine ~1 by construction, excluded from >=0.99 abort, "
        "recorded only; content branches raw/geometry/register/time/"
        "semantic are gated")
    diag["gate_checks"] = {
        "cosine_le_0.95": {n: bool(diag.get(f"cosine_{n}", 9) <= 0.95)
                           for n in ("raw", "geometry", "register",
                                     "time", "semantic")},
        "cosine_ge_0.99_ban": {n: bool(diag.get(f"cosine_{n}", 0) >= 0.99)
                               for n in ("raw", "geometry", "register",
                                         "time", "semantic")},
        "entropy_norm_le_0.95": bool(
            diag.get("attention_entropy_proxy_normalised", 9) <= 0.95),
        "overfit8_reduction_ge_0.30": bool(
            diag.get("overfit8_reduction_frac", 0) >= 0.30),
        "far_gap_ge_0.005": {n: bool(diag.get(f"far_gap_{n}", 0) >= 0.005)
                             for n in BRANCHES},
        "grad_ratio_geometry_over_raw_0.2_5": bool(
            diag.get("grad_ratio_geometry_over_raw") is not None
            and 0.2 <= diag["grad_ratio_geometry_over_raw"] <= 5.0),
        "grad_ratio_semantic_over_geometry_0.2_5": bool(
            diag.get("grad_ratio_semantic_over_geometry") is not None
            and 0.2 <= diag["grad_ratio_semantic_over_geometry"] <= 5.0),
        "cosine_semantic_dense_le_0.95": bool(
            diag.get("cosine_semantic_dense", 9) <= 0.95),
        "adapter_output_cosine_semantic_le_0.95": bool(
            diag.get("adapter_output_cosine_semantic", 9) <= 0.95),
        "grad_note": "gradient ratios from token-MSE diagnostic loss, "
                     "not training loss; recorded gate, only "
                     "cosine>=0.99 bans main training",
    }
    print("PRETRAIN_DIAGNOSTICS", json.dumps(diag), flush=True)
    return diag


def train(torch, pipe, embeds, img_ids, flux_info, branch_model, adapter,
          state, mm, dino_tok, latents, pids, train_idx, args, out_dir,
          start_step=0, hist=None, prev_latents=None, prev_raw_latents=None,
          prev_idx=None,
          hard_train=None):
    hist = hist or []
    rng = np.random.default_rng(args.seed + start_step)
    torch.manual_seed(args.seed + start_step)
    probs = np.asarray(mm["meta_num"][train_idx, 1], np.float64)
    probs = probs / probs.sum()
    opt = torch.optim.AdamW([
        {"params": branch_model.parameters(), "lr": args.lr_branch},
        {"params": adapter.parameters(), "lr": args.lr_adapter}],
        weight_decay=1e-4)
    total = args.steps

    def lr_at(step):
        warm = min(1.0, step / 50.0)
        cos = 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
        return warm * (0.1 + 0.9 * cos)

    base_lrs = [args.lr_branch, args.lr_adapter]
    t0 = time.time()
    agg = {"loss": 0.0, "loss_unweighted": 0.0, "sigma": 0.0, "n": 0}
    for step in range(start_step + 1, total + 1):
        if step % 10 == 1:
            guard()
        for group, base_lr in zip(opt.param_groups, base_lrs):
            group["lr"] = base_lr * lr_at(step)
        opt.zero_grad()
        for _ in range(args.accum):
            pos = int(rng.choice(len(train_idx), p=probs))
            i = train_idx[pos]
            bt = batch_tensors(torch, mm, dino_tok, [i])
            drop_mask = {name: torch.as_tensor(
                [rng.random() < args.dropout], device="cuda")
                for name in BRANCHES}
            tokens, site_tokens, film_tok, sem_film_tok = assemble_sites(
                branch_model, adapter, bt, drop_mask=drop_mask)
            gt_lat = torch.from_numpy(
                np.asarray(latents["gt"][i], np.float32)).cuda()[None]
            base_lat = torch.from_numpy(
                np.asarray(latents["base"][i], np.float32)).cuda()[None]
            mask = repair_mask(np.asarray(mm["hole"][i]))
            mask_lat = cv2.resize(mask.astype(np.float32), (IMG_W // 8,
                                  IMG_H // 8), interpolation=cv2.INTER_AREA)
            mask_lat = torch.from_numpy(mask_lat).cuda()[None, None]
            # Prev-screen hint inside repair mask only (generator start,
            # never adapter): 70% warped prev-gen, 10% prev remove
            # (base), 10% far-shuffle prev, 10% nowarp prev.
            # Observed region fixed to GT latent.
            # O3 unobserved separation: NO prev-screen hint in training.
            # Hole+boundary init = base geometry render only; FLUX residual
            # generation fills hole+boundary, observed fixed to GT latent.
            hint_lat = base_lat
            comp_lat = mask_lat * hint_lat + (1 - mask_lat) * gt_lat
            # sigma axis 0.3 / 0.5 with jitter (eval arms at exactly
            # 0.3 and 0.5); prev hint is noised at this sigma.
            sigma = float((0.3 if rng.random() < 0.5 else 0.5)
                          + rng.uniform(-0.05, 0.05))
            noise = torch.randn_like(gt_lat)
            x_t = (1 - sigma) * comp_lat + sigma * noise
            target = noise - gt_lat
            packed = pack_latents(x_t).to(torch.bfloat16)
            packed.requires_grad_(True)  # grad-checkpointing entry
            emb = embeds[weather_key(pids[i])]
            state.tokens = site_tokens if LAYER_MODE == "on" else None
            state.film = film_tok if LAYER_MODE == "on" else None
            state.sem_film = sem_film_tok if LAYER_MODE == "on" else None
            state.txt_len = emb["prompt_embeds"].shape[1]
            state.img_len = packed.shape[1]
            state.enabled = LAYER_MODE == "on"
            enc_hid = emb["prompt_embeds"]
            txt_ids = emb["txt_ids"].reshape(-1, 3)
            if LAYER_MODE == "off":
                enc_hid = torch.cat([enc_hid, ctx_tokens(adapter, tokens)],
                                    dim=1)
                txt_ids = torch.cat(
                    [txt_ids, torch.zeros(16, 3, device="cuda",
                                          dtype=txt_ids.dtype)], dim=0)
            kwargs = {}
            if flux_info["guidance_embeds"]:
                kwargs["guidance"] = torch.zeros(
                    1, device="cuda", dtype=torch.bfloat16)
            # NOTE: state stays enabled until after backward, because
            # gradient-checkpointing recompute during backward must see
            # the same adapter tokens as the forward pass.
            pred = pipe.transformer(
                hidden_states=packed,
                timestep=torch.tensor([sigma], device="cuda",
                                      dtype=torch.bfloat16),
                pooled_projections=emb["pooled_prompt_embeds"],
                encoder_hidden_states=enc_hid,
                txt_ids=txt_ids,
                img_ids=img_ids, return_dict=False, **kwargs)[0]
            err = (pred.float() - pack_latents(target)) ** 2
            per_token = err.mean(dim=2)                 # B,1296
            mask_tok = cv2.resize(mask.astype(np.float32),
                                  (IMG_W // 16, IMG_H // 16),
                                  interpolation=cv2.INTER_AREA)
            w_tok = torch.from_numpy(
                (1.0 + 9.0 * mask_tok).reshape(1, -1)).cuda()
            loss = (w_tok * per_token).sum() / w_tok.sum()
            # Geometry diagnostic combo: far-scene InfoNCE 0.5 only,
            # no geometry aux reconstruction loss. Diverse 8-scene batch
            # so negatives are far scenes, not adjacent frames.
            div_idx = [int(train_idx[k]) for k in
                       rng.choice(len(train_idx), size=8, replace=False)]
            # lightweight: geometry_global needs only weak + base_small
            bt_div = {
                "weak": torch.as_tensor(np.stack(
                    [np.asarray(mm["weak"][k], np.float32)
                     for k in div_idx]), device="cuda"),
                "base_small": torch.as_tensor(np.stack([
                    np.moveaxis(cv2.resize(
                        np.asarray(mm["base"][k]), (W, H),
                        interpolation=cv2.INTER_AREA).astype(np.float32)
                        / 127.5 - 1.0, -1, 0) for k in div_idx]),
                    device="cuda"),
                "sem": torch.as_tensor(np.stack(
                    [np.asarray(mm["sem_idx"][k]) for k in div_idx]),
                    device="cuda"),
            }
            emb_g = branch_model.geometry_global(bt_div)
            logits = emb_g @ emb_g.T / 0.1
            labels = torch.arange(emb_g.shape[0], device="cuda")
            loss_infonce = torch.nn.functional.cross_entropy(logits, labels)
            # Semantic far-scene InfoNCE 0.5 (collapse prevention,
            # same weight as geometry; labelled, not aux recon).
            emb_s = branch_model.semantic_global(bt_div)
            loss_infonce_sem = torch.nn.functional.cross_entropy(
                emb_s @ emb_s.T / 0.1, labels)
            total_loss = loss + 0.5 * loss_infonce + 0.5 * loss_infonce_sem
            (total_loss / args.accum).backward()
            state.enabled = False
            state.tokens = None
            state.film = None
            state.sem_film = None
            agg["loss"] += float(loss.detach()) / args.accum
            agg["infonce"] = agg.get("infonce", 0.0) + float(loss_infonce.detach()) / args.accum
            agg["infonce_sem"] = agg.get("infonce_sem", 0.0) + float(loss_infonce_sem.detach()) / args.accum
            agg["loss_unweighted"] += float(per_token.mean().detach()) \
                / args.accum
            agg["sigma"] += sigma / args.accum
            agg["n"] += 1
            del bt, tokens, packed, pred, loss, bt_div, total_loss
        torch.nn.utils.clip_grad_norm_(
            list(branch_model.parameters()) + list(adapter.parameters()),
            1.0)
        opt.step()
        if step % 25 == 0 or step == total:
            n = max(agg["n"] // args.accum, 1)
            row = {"step": step, "loss": round(agg["loss"] / n, 5),
                   "loss_unweighted": round(
                       agg["loss_unweighted"] / n, 5),
                   "sigma_mean": round(agg["sigma"] / n, 3),
                   "infonce_mean": round(agg.get("infonce", 0.0) / n, 5),
                   "lr_branch": opt.param_groups[0]["lr"],
                   "rms_ratio_sites": [round(float(getattr(site, "last_rms_ratio", 0.0)), 5) for site in adapter.sites],
                   "attn_entropy_sites": [round(float(getattr(site, "last_attn_entropy", 0.0)), 4) for site in adapter.sites],
                   "attn_entropy_normalised_sites": [round(float(getattr(site, "last_attn_entropy", 0.0)) / float(np.log(sum(TOKEN_COUNTS.values()))), 4) for site in adapter.sites],
                   "film_rms_ratio": round(float(getattr(adapter, "last_film_rms_ratio", 0.0)), 5),
                   "film_rms_ratio_post": round(float(getattr(adapter, "last_film_rms_ratio_post", 0.0)), 5),
                   "sem_film_rms_ratio_e1": round(float(adapter.last_sem_rms_ratio_by_site.get(1, 0.0)), 5),
                   "sem_film_rms_ratio_e2": round(float(adapter.last_sem_rms_ratio_by_site.get(4, 0.0)), 5),
                   "sem_film_rms_ratio_post_e1": round(float(adapter.last_sem_rms_ratio_post_by_site.get(1, 0.0)), 5),
                   "sem_film_rms_ratio_post_e2": round(float(adapter.last_sem_rms_ratio_post_by_site.get(4, 0.0)), 5),
                   "sem_rms_cap": SEM_RMS_CAP,
                   "infonce_sem_mean": round(agg.get("infonce_sem", 0.0) / n, 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print("train", row, flush=True)
            agg = {"loss": 0.0, "loss_unweighted": 0.0, "sigma": 0.0,
                   "infonce": 0.0, "n": 0}
        if step % args.save_every == 0 or step == total:
            save_checkpoint(torch, os.path.join(
                out_dir, f"adapter_step{step:04d}.pt"),
                branch_model, adapter, step, hist, args)
    save_checkpoint(torch, os.path.join(out_dir, "adapter_final.pt"),
                    branch_model, adapter, total, hist, args)
    return hist, time.time() - t0


# --------------------------------------------------------------- metrics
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
                         ((mu_a ** 2 + mu_b ** 2 + c1)
                          * (var_a + var_b + c2))))


def edge_f1(gen, gt, tol=2):
    eg = cv2.Canny(cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY), 100, 200) > 0
    et = cv2.Canny(cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY), 100, 200) > 0
    if eg.sum() == 0 or et.sum() == 0:
        return 0.0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    prec = float((eg & (cv2.dilate(et.astype(np.uint8), k) > 0)).sum()
                 / eg.sum())
    rec = float((et & (cv2.dilate(eg.astype(np.uint8), k) > 0)).sum()
                / et.sum())
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def ssim_map(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = box_blur(a), box_blur(b)
    var_a = np.maximum(box_blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(box_blur(b * b) - mu_b ** 2, 0)
    cov = box_blur(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)
            / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)))


def metrics(final, gt, hole):
    mse = float(np.mean((final.astype(np.float64)
                         - gt.astype(np.float64)) ** 2))
    out = {"ssim": ssim_gray(final.mean(-1), gt.mean(-1)),
           "psnr": 10 * math.log10(255 ** 2 / max(mse, 1e-9)),
           "edge_f1": edge_f1(final, gt)}
    smap = ssim_map(final.mean(-1), gt.mean(-1))
    if hole.any():
        out["hole_ssim"] = float(smap[hole].mean())
        dil = cv2.dilate(hole.astype(np.uint8),
                         np.ones((15, 15), np.uint8)) > 0
        ero = cv2.erode(hole.astype(np.uint8),
                        np.ones((15, 15), np.uint8)) > 0
        band = dil & ~ero
        out["boundary_ssim"] = float(smap[band].mean()) if band.any() else 0.0
        d = final[hole].astype(np.float64) - gt[hole].astype(np.float64)
        out["hole_mae"] = float(np.abs(d).mean())
        out["hole_psnr"] = 10 * math.log10(
            255 ** 2 / max(float((d ** 2).mean()), 1e-9))
    return out


def aggregate(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in rows[0]}


def load_apply_ego():
    try:
        from geo_depth_o_boundary_color import apply_ego
        return apply_ego, True
    except Exception as e:  # noqa: BLE001 - flagged in summary/report
        print("WARNING apply_ego import failed, ego composite skipped:",
              repr(e), flush=True)
        return (lambda img: img), False


def composite_hole_only(base, cand, mask):
    # No feather/harmonic shortcut: observed fixed copy outside repair
    # mask, generated candidate 100% inside hole+boundary mask.
    out = base.copy()
    out[mask] = cand[mask]
    return out


def composite_screen(base, cand, mask):
    if COMPOSITE_MODE == "no_feather":
        return composite_hole_only(base, cand, mask)
    return composite_feather48_a30(base, cand, mask)


def composite_feather48_a30(base, cand, mask):
    dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(dm / 48.0, 0, 1) * 0.30
    comp = base.astype(np.float32) + alpha[..., None] * (
        cand.astype(np.float32) - base.astype(np.float32))
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ eval
def generate_arm(torch, pipe, embeds, branch_model, adapter, state, mm,
                 dino_tok, pids, idxs, hard_map, apply_ego, arm,
                 drop=(), shuffle=(), use_adapter=True, save_dir=None,
                 prev_mode="none", sigma=0.3, sequential=False,
                 prev_gen=None, warped_prev=None, prev_idx=None,
                 sem_dense_mode="on"):
    """One arm over idxs; prev hint only in inpaint init image.

    prev_mode: none/remove (base init), warp, nowarp, shuffle
    (far-scene warped prev), noise (noise-only init in mask),
    gt_oracle (warped GT prev, diagnostic only), seg8 (sequential
    own screen from 8 frames ago, warped). sequential: own previous
    generated screen (no ego) is the prev source (disp50).
    Observed region: init = base outside mask; feather+ego after.
    """
    finals, raws = {}, {}
    own_screens = []  # (idx, screen_noego) in generation order
    t0 = time.time()
    branch_model.eval()
    adapter.eval()
    with torch.no_grad():
        for n, i in enumerate(idxs):
            if n % 5 == 0:
                guard()
            base = np.asarray(mm["base"][i])
            hole = np.asarray(mm["hole"][i])
            mask = repair_mask(hole)
            init = base.copy()
            if prev_mode not in ("none", "remove"):
                prev_img = None
                if prev_mode == "noise":
                    rng_n = np.random.default_rng(12345 + i)
                    prev_img = np.clip(rng_n.normal(
                        127.5, 64, base.shape), 0, 255).astype(np.uint8)
                elif prev_mode == "shuffle":
                    prev_img = np.asarray(warped_prev[hard_map[i]])
                elif prev_mode == "gt_oracle":
                    src = prev_idx[i] if prev_idx is not None else -1
                    if src >= 0:
                        prev_img, _ = ecc_warp(
                            np.asarray(mm["gt"][src]),
                            np.asarray(mm["base"][src]), base)
                elif sequential and own_screens:
                    back = 8 if prev_mode == "seg8" else 1
                    if len(own_screens) >= back:
                        src_i, src_screen = own_screens[-back]
                        if prev_mode == "nowarp":
                            prev_img = src_screen
                        else:
                            prev_img, _ = ecc_warp(
                                src_screen,
                                np.asarray(mm["base"][src_i]), base)
                elif prev_mode == "warp" and warped_prev is not None:
                    if prev_idx is None or prev_idx[i] >= 0:
                        prev_img = np.asarray(warped_prev[i])
                elif prev_mode == "nowarp" and prev_gen is not None \
                        and prev_idx is not None and prev_idx[i] >= 0:
                    prev_img = np.asarray(prev_gen[prev_idx[i]])
                if prev_img is not None:
                    init[mask] = prev_img[mask]
            if use_adapter:
                bt = batch_tensors(torch, mm, dino_tok, [i])
                override = None
                if shuffle:
                    bt_h = batch_tensors(torch, mm, dino_tok, [i],
                                         src_idxs=[hard_map[i]])
                    toks_h = branch_model.branch_tokens(bt_h)
                    override = {name: toks_h[name] for name in shuffle}
                full_tok, site_tokens, film_tok, sem_film_tok = assemble_sites(
                    branch_model, adapter, bt, drop=drop,
                    override=override, sem_dense_mode=sem_dense_mode)
                if "geometry" in shuffle:
                    film_tok = branch_model.geometry_dense(bt_h) * GEOM_WEIGHT
                if "semantic" in shuffle and sem_dense_mode != "off":
                    sem_film_tok = branch_model.semantic_dense(bt_h) * SEM_DENSE_WEIGHT
                state.tokens = site_tokens if LAYER_MODE == "on" else None
                state.film = film_tok if LAYER_MODE == "on" else None
                state.sem_film = sem_film_tok if LAYER_MODE == "on" else None
                emb = embeds[weather_key(pids[i])]
                state.txt_len = emb["prompt_embeds"].shape[1]
                state.img_len = (IMG_H // 16) * (IMG_W // 16)
                state.enabled = LAYER_MODE == "on"
                prompt_embeds = emb["prompt_embeds"]
                if LAYER_MODE == "off":
                    prompt_embeds = torch.cat(
                        [prompt_embeds, ctx_tokens(adapter, full_tok)],
                        dim=1)
            else:
                emb = embeds[weather_key(pids[i])]
                state.enabled = False
                state.tokens = None
                state.film = None
                state.sem_film = None
                prompt_embeds = emb["prompt_embeds"]
            try:
                gen = pipe(
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=emb["pooled_prompt_embeds"],
                    image=Image.fromarray(init),
                    mask_image=Image.fromarray(
                        (mask * 255).astype(np.uint8)),
                    height=IMG_H, width=IMG_W,
                    num_inference_steps=4, guidance_scale=0.0,
                    max_sequence_length=288, strength=float(sigma),
                    generator=torch.Generator("cuda").manual_seed(0),
                ).images[0]
            finally:
                state.enabled = False
                state.tokens = None
                state.film = None
                state.sem_film = None
            cand = np.asarray(gen.resize((IMG_W, IMG_H)))
            screen = composite_screen(base, cand, mask)
            own_screens.append((i, screen))
            final = apply_ego(screen)
            finals[i] = final
            raws[i] = cand
            if save_dir:
                Image.fromarray(final).save(os.path.join(
                    save_dir, f"{pids[i]}_{arm}.png"))
            if n % 10 == 0:
                print(f"eval {arm} {n + 1}/{len(idxs)} "
                      f"sec={time.time() - t0:.1f}", flush=True)
    return finals, raws, (time.time() - t0) / max(len(idxs), 1)


def label(img, text):
    pil = Image.fromarray(img.copy())
    dr = ImageDraw.Draw(pil)
    dr.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    dr.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def make_media(mm, pids, idx, final_imgs, media_dir):
    rep = [idx["eval15"][k] for k in (0, 3, 6, 9, 12, 14)]
    arms_media = ["input", "prev_none", "prev_warp_s03",
                  "all_remove", "all_shuffle"]
    rows = []
    for i in rep:
        cells = [label(cv2.resize(np.asarray(mm["gt"][i]), (256, 144)),
                       "GT " + pids[i])]
        for arm in arms_media:
            cells.append(label(cv2.resize(
                final_imgs["eval15"][arm][i], (256, 144)), arm))
        rows.append(np.concatenate(cells, axis=1))
    contact = os.path.join(media_dir, "contact_o2_prev_reinsert.jpg")
    Image.fromarray(np.concatenate(rows, axis=0)).save(contact, quality=90)
    videos = []
    for arm in ("prev_none", "all_remove", "all_shuffle"):
        frames_dir = os.path.join(media_dir, f"frames_{arm}")
        os.makedirs(frames_dir, exist_ok=True)
        for k, i in enumerate(idx["disp50"]):
            gt = cv2.resize(np.asarray(mm["gt"][i]), (512, 288))
            pr = cv2.resize(final_imgs["disp50"][arm][i], (512, 288))
            frame = np.concatenate([label(gt, "GT"), label(pr, arm)],
                                   axis=1)
            Image.fromarray(frame).save(
                os.path.join(frames_dir, f"{k:03d}.png"))
        video = os.path.join(media_dir, f"gt_vs_{arm}.mp4")
        subprocess.run(
            ["/usr/bin/ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", video],
            check=True, capture_output=True)
        videos.append(video)
    return contact, videos


# ---------------------------------------------------------------- report
def write_report(path, summary):
    arms = summary["arms"]
    lines = []
    lines.append("# O2 이전 생성 화면 재투입 결과 재료 (raw+geometry+pose)\n")
    lines.append("## 쉬운 설명\n")
    lines.append(
        "- 병렬 인코더: 어안 RGB, 깊이·기하, 시간, 진단용 카메라 "
        "semantic을 각각 따로 읽는 4개 branch가 동시에 동작한다. "
        "어느 branch도 다른 branch 입력을 받지 않는다.\n"
        "- Spatial Adapter: branch 토큰을 FLUX 내부 블록 6곳"
        "(double early/mid/late + single early/mid/late)에 "
        "cross-attention으로 반복 주입하는 작은 학습 모듈이다. "
        "FLUX 본체는 frozen(학습 안 함)이다.\n"
        "- remove 대조군: branch 토큰을 학습된 빈 토큰으로 교체. "
        "shuffle 대조군: 다른 장면의 branch 토큰으로 교체. "
        "fusion이 둘 다 이겨야 그 입력을 실제로 쓴다는 증거다.\n"
        "- diag branch의 camera semantic은 실차 입력이 아닌 진단용 "
        "추가 입력이다. map/instance/actor-box는 캐시에 없어 포함하지 "
        "않았다.\n")
    lines.append("## 조건\n")
    for k, v in summary["conditions"].items():
        lines.append(f"- {k}: {v}\n")
    for set_name in ("eval15", "disp50"):
        lines.append(f"\n## {set_name} 지표 (768x432, feather48_a30 + ego)\n")
        lines.append("| arm | SSIM | PSNR | edge F1 | hole PSNR |"
                     " motion ratio |\n|---|---|---|---|---|---|\n")
        for arm, agg in arms[set_name].items():
            lines.append(
                f"| {arm} | {agg.get('ssim')} | {agg.get('psnr')} | "
                f"{agg.get('edge_f1')} | {agg.get('hole_psnr')} | "
                f"{agg.get('background_motion_ratio', '-')} |\n")
    lines.append("\n## 대조군 차이 (eval15 SSIM, fusion - 대조군)\n")
    for k, v in summary["control_deltas_eval15"].items():
        lines.append(f"- {k}: {v:+.4f}\n")
    lines.append("\n## 게이트 점검 (기존 O2 게이트)\n")
    for k, v in summary["gate_check"].items():
        lines.append(f"- {k}: {v}\n")
    lines.append(
        "\n## 해석 시 주의\n"
        "- 점수 이득이 흐림(blur)으로 산 것인지 edge F1과 영상의 "
        "배경 움직임(motion ratio)을 같이 봐야 한다.\n"
        "- strength 0.3 + feather48_a30 합성은 생성본을 30%까지만 "
        "섞으므로, adapter 효과가 점수에 작게 나타날 수 있다. "
        "raw 생성본은 fusion arm PNG와 별도로 저장했다.\n"
        "- 학습 sigma 분포는 추론 구간(낮은 sigma)에 70%를 둔 "
        "설계 선택이다. 균일 sigma와의 비교는 별도 팔이 필요하다.\n")
    lines.append("\n## 파일\n")
    for f in summary["files"]:
        lines.append(f"- {f}\n")
    with open(path, "w") as fh:
        fh.writelines(lines)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcache", default=PCACHE_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--steps", type=int, default=1000,
                    help="optimizer steps (microbatch 1 x accum)")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr-branch", type=float, default=2e-4)
    ap.add_argument("--lr-adapter", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.25,
                    help="per-branch dropout probability")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--min-free-gb", type=float, default=36.0,
                    help="extra absolute free-VRAM floor before loading "
                         "FLUX (30%% rule still applies first)")
    ap.add_argument("--max-wait-sec", type=int, default=3600)
    ap.add_argument("--resume", default=None,
                    help="checkpoint .pt to resume/continue from")
    ap.add_argument("--parts", default="none",
                    choices=["none", "register", "condsep", "both"])
    ap.add_argument("--layer", default="on", choices=["on", "off"])
    ap.add_argument("--composite", default="feather",
                    choices=["feather", "no_feather"],
                    help="no_feather: hole+boundary gen 100%, observed fixed")
    ap.add_argument("--rgb-weight", type=float, default=0.25,
                    help="X RGB channel weight axis: 0 / 0.25 low / 1.0 existing")
    ap.add_argument("--geom-weight", type=float, default=2.0)
    ap.add_argument("--sem-rms-cap", type=float, default=0.15,
                    help="semantic dense FiLM injection RMS/hidden cap")
    ap.add_argument("--geom-rms-cap", type=float, default=0.15)
    ap.add_argument("--attn-rms-cap", type=float, default=0.15)
    ap.add_argument("--sem-dense-weight", type=float, default=1.0)
    ap.add_argument("--smoke-sem-dense", action="store_true",
                    help="branch/adapter/diagnostics smoke, no FLUX")
    ap.add_argument("--init-from", default=None,
                    help="previous O2 checkpoint for partial init "
                         "(raw/geometry/adapter; pose new)")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training (requires --resume)")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="verify cache + print plan, no GPU/torch")
    args = ap.parse_args()
    global PARTS_MODE, LAYER_MODE, RGB_WEIGHT, GEOM_WEIGHT, COMPOSITE_MODE
    global SEM_RMS_CAP, GEOM_RMS_CAP, ATTN_RMS_CAP, SEM_DENSE_WEIGHT
    PARTS_MODE, LAYER_MODE = args.parts, args.layer
    RGB_WEIGHT, GEOM_WEIGHT = args.rgb_weight, args.geom_weight
    COMPOSITE_MODE = args.composite
    SEM_RMS_CAP, GEOM_RMS_CAP = args.sem_rms_cap, args.geom_rms_cap
    ATTN_RMS_CAP, SEM_DENSE_WEIGHT = args.attn_rms_cap, args.sem_dense_weight
    print("O2_SEM_DENSE semantic dense FiLM channel re-experiment", COMPOSITE_MODE, "parts", PARTS_MODE, "layer", LAYER_MODE,
          "rgb_weight", RGB_WEIGHT, "geom_weight", GEOM_WEIGHT,
          "sem_rms_cap", SEM_RMS_CAP, "geom_rms_cap", GEOM_RMS_CAP,
          "attn_rms_cap", ATTN_RMS_CAP,
          "branches", BRANCHES, "diag", DIAG_BLOCKED, flush=True)
    print("SEM_DENSE_DESIGN semantic_completed+uncertainty dense FiLM "
          "separate head from geometry, learned spatial resampler to "
          "27x48 output token grid (not geometric projection, no "
          "output-view semantic cache/intrinsics in pcache), middle "
          "sites e1/e2, RMS cap sweep, pos-mean centering collapse "
          "fix, adapter-output cosine, sem_dense_off/only/remove/"
          "far-shuffle counterfactual separation", flush=True)
    print("LESSONS_CHECKPOINT G1 token-collapse diag gate cos>=0.99 ban, geom<=0.95 target; "
          "G2 adapter-not-read dense FiLM+raw-eval; G3 feather dilution raw/hole/boundary metrics; "
          "G4 geom zero-init base-RGB channel check; G5 entropy normalised log; "
          "G6/G7 diag 3-cache BLOCKED no partial; G8 CARLA driver not used; "
          "fusion>remove AND >far-shuffle only evidence; prev generator-start only; "
          "observed fixed hole+boundary only; ego separate; layer ON/OFF both; 768 cache not native1920",
          flush=True)

    pids, mm, dino_tok, idx = load_pcache(args.pcache)
    print("pcache ok train/eval15/disp50",
          len(idx["train"]), len(idx["eval15"]), len(idx["disp50"]),
          "first train", pids[0], "first eval", pids[600], flush=True)
    if args.dry_run:
        print("DRY RUN plan: branches", BRANCHES, "tokens", TOKEN_COUNTS,
              "total", sum(TOKEN_COUNTS.values()),
              "steps", args.steps, "accum", args.accum,
              "dropout", args.dropout, "out", args.out, flush=True)
        return
    if args.smoke_sem_dense:
        import torch
        torch.manual_seed(args.seed)
        branch_model = build_branch_model(torch)
        adapter = build_adapter(torch, 3072)(6).cuda()
        diag = pretrain_diagnostics(torch, branch_model, adapter, mm,
                                    dino_tok, pids, idx["train"])
        bt = batch_tensors(torch, mm, dino_tok, idx["train"][:2])
        with torch.no_grad():
            dense = branch_model.semantic_dense(bt)
            hid = torch.randn(2, 1296, 3072, device="cuda",
                              dtype=torch.bfloat16)
            delta = adapter.sem_film_delta(hid, dense, 1)
            full, sites, film, sem_film = assemble_sites(
                branch_model, adapter, bt)
        print("SMOKE_OK dense", tuple(dense.shape),
              "finite", bool(torch.isfinite(dense).all()),
              "delta", tuple(delta.shape),
              "sem_film", tuple(sem_film.shape),
              "cosine_semantic", diag.get("cosine_semantic"),
              "cosine_semantic_dense", diag.get("cosine_semantic_dense"),
              "adapter_output_cosine_semantic",
              diag.get("adapter_output_cosine_semantic"),
              "gate_checks", json.dumps(diag.get("gate_checks")),
              flush=True)
        return
    if args.eval_only and not args.resume:
        raise SystemExit("--eval-only requires --resume <checkpoint>")

    os.makedirs(args.out, exist_ok=True)
    media_dir = os.path.join(args.out, "media")
    finals_dir = os.path.join(args.out, "finals")
    os.makedirs(media_dir, exist_ok=True)
    os.makedirs(finals_dir, exist_ok=True)

    free, total = wait_vram_start(min_free_gb=args.min_free_gb,
                                  max_wait=args.max_wait_sec)
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0), flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pipe, embeds, img_ids, flux_info = load_flux(
        torch, args.out, grad_ckpt=not args.no_grad_ckpt)
    latents, latent_sec = build_latent_cache(torch, pipe, mm, pids,
                                             args.out)

    branch_model = build_branch_model(torch)
    # count injection sites before building the adapter
    n_sites = len(pick_sites(len(pipe.transformer.transformer_blocks))) \
        + len(pick_sites(len(pipe.transformer.single_transformer_blocks)))
    adapter_cls = build_adapter(torch, flux_info["flux_dim"])
    adapter = adapter_cls(n_sites).cuda()
    state = AdapterState()
    handles, site_info = install_hooks(pipe.transformer, adapter, state)
    n_branch = sum(p.numel() for p in branch_model.parameters())
    n_adapter = sum(p.numel() for p in adapter.parameters())
    print("params branch", n_branch, "adapter", n_adapter,
          "sites", site_info, flush=True)

    start_step, hist = 0, []
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cuda",
                          weights_only=False)
        branch_model.load_state_dict(ckpt["branch"])
        adapter.load_state_dict(ckpt["adapter"])
        start_step = int(ckpt.get("step", 0))
        hist = ckpt.get("hist", [])
        print("resumed", args.resume, "step", start_step, flush=True)

    if not args.resume and args.init_from and os.path.exists(args.init_from):
        ckpt = torch.load(args.init_from, map_location="cuda",
                          weights_only=False)
        msd = branch_model.state_dict()
        for k, v in ckpt["branch"].items():
            if k in msd and msd[k].shape == v.shape:
                msd[k] = v
            elif k in ("modality", "null_tok") and k in msd:
                msd[k][:v.shape[0]] = v  # raw/geometry rows; pose new
        branch_model.load_state_dict(msd)
        adapter.load_state_dict(ckpt["adapter"])
        print("partial init from prev O2", args.init_from,
              "step", ckpt.get("step"), flush=True)
    apply_ego0, ego_ok0 = load_apply_ego()
    hard_train = hard_negative_map(mm, pids, idx["train"], idx["train"])
    (prev_gen, warped_prev, prev_latents, prev_raw_latents,
     prev_idx, prev_info) = build_prev_caches(
        torch, pipe, embeds, branch_model, adapter, state, mm, dino_tok,
        pids, idx, hard_train, apply_ego0, args.out)
    diagnostics = pretrain_diagnostics(torch, branch_model, adapter, mm, dino_tok, pids, idx["train"]) if not args.eval_only else {}
    bad = [n for n in ("raw", "geometry", "register", "time",
                       "semantic")
           if diagnostics.get(f"cosine_{n}", 0) >= 0.99]
    if bad:
        with open(os.path.join(args.out, "diagnostics_abort.json"), "w") as f:
            json.dump({"parts": PARTS_MODE, "layer": LAYER_MODE,
                       "diagnostics": diagnostics, "bad": bad}, f, indent=2)
        print("DIAGNOSTIC_GATE_ABORT cosine>=0.99", bad, flush=True)
        return
    train_sec = 0.0
    if not args.eval_only:
        if start_step >= args.steps:
            print("start_step >= steps, training skipped", flush=True)
        else:
            hist, train_sec = train(
                torch, pipe, embeds, img_ids, flux_info, branch_model,
                adapter, state, mm, dino_tok, latents, pids, idx["train"],
                args, args.out, start_step=start_step, hist=hist,
                prev_latents=prev_latents,
                prev_raw_latents=prev_raw_latents, prev_idx=prev_idx,
                hard_train=hard_train)
    if args.skip_eval:
        print("SKIP_EVAL done", flush=True)
        return

    # inference: no gradient checkpointing, eval mode
    pipe.transformer.eval()
    try:
        pipe.transformer.disable_gradient_checkpointing()
    except Exception as e:  # noqa: BLE001
        print("disable gradient checkpointing failed:", repr(e),
              flush=True)
    apply_ego, ego_ok = load_apply_ego()
    hard_eval = hard_negative_map(mm, pids, idx["eval15"], idx["eval15"])
    hard_disp = hard_negative_map(mm, pids, idx["disp50"], idx["disp50"])

    # Main arm prev_warp_s03 (layer ON). prev_none = prev remove /
    # previous-O2-equivalent baseline (same recipe, base init).
    # Layer injection ON/OFF both, sigma 0.3/0.5 axis, prev controls,
    # branch remove/far-shuffle. disp50 sequential own prev + seg8.
    common = dict(prev_gen=prev_gen, warped_prev=warped_prev,
                  prev_idx=prev_idx)
    eval_arms = [
        ("prev_none", dict(prev_mode="none", sigma=0.3, **common)),
        ("prev_warp_no_adapter", dict(prev_mode="warp", sigma=0.3,
                                      use_adapter=False, **common)),
        ("prev_warp_s03", dict(prev_mode="warp", sigma=0.3, **common)),
        ("all_remove", dict(prev_mode="none", sigma=0.3,
                            drop=tuple(BRANCHES), **common)),
        ("all_shuffle", dict(prev_mode="none", sigma=0.3,
                             shuffle=tuple(BRANCHES), **common)),
        ("remove_register", dict(prev_mode="none", sigma=0.3,
                                 drop=("register",), **common)),
        ("shuffle_register", dict(prev_mode="none", sigma=0.3,
                                  shuffle=("register",), **common)),
        ("remove_geometry", dict(prev_mode="none", sigma=0.3,
                                 drop=("geometry",), **common)),
        ("shuffle_geometry", dict(prev_mode="none", sigma=0.3,
                                  shuffle=("geometry",), **common)),
        ("prev_shuffle", dict(prev_mode="shuffle", sigma=0.3, **common)),
        ("remove_raw", dict(prev_mode="none", sigma=0.3, drop=("raw",), **common)),
        ("shuffle_raw", dict(prev_mode="none", sigma=0.3, shuffle=("raw",), **common)),
        ("remove_pose", dict(prev_mode="none", sigma=0.3, drop=("pose",), **common)),
        ("shuffle_pose", dict(prev_mode="none", sigma=0.3, shuffle=("pose",), **common)),
        ("remove_time", dict(prev_mode="none", sigma=0.3, drop=("time",), **common)),
        ("shuffle_time", dict(prev_mode="none", sigma=0.3, shuffle=("time",), **common)),
        ("remove_semantic", dict(prev_mode="none", sigma=0.3, drop=("semantic",), **common)),
        ("shuffle_semantic", dict(prev_mode="none", sigma=0.3, shuffle=("semantic",), **common)),
        ("sem_dense_off", dict(prev_mode="none", sigma=0.3, sem_dense_mode="off", **common)),
        ("sem_dense_only", dict(prev_mode="none", sigma=0.3, sem_dense_mode="only", **common)),
    ]
    disp_arms = [
        ("prev_none", dict(prev_mode="none", sigma=0.3, **common)),
        ("all_remove", dict(prev_mode="none", sigma=0.3, 
                            drop=tuple(BRANCHES), **common)),
        ("all_shuffle", dict(prev_mode="none", sigma=0.3, 
                             shuffle=tuple(BRANCHES), **common)),
    ]
    final_imgs = {"eval15": {}, "disp50": {}}
    raw_imgs = {"eval15": {}, "disp50": {}}
    infer_sec = {}
    for set_name, arms, hard in (("eval15", eval_arms, hard_eval),
                                 ("disp50", disp_arms, hard_disp)):
        idxs = idx[set_name]
        final_imgs[set_name]["input"] = {
            i: apply_ego(np.asarray(mm["base"][i]).copy()) for i in idxs}
        for arm, kw in arms:
            guard()
            finals, raws, sec = generate_arm(
                torch, pipe, embeds, branch_model, adapter, state, mm,
                dino_tok, pids, idxs, hard, apply_ego, arm,
                save_dir=finals_dir, **kw)
            final_imgs[set_name][arm] = finals
            raw_imgs[set_name][arm] = {i: apply_ego(raws[i].copy()) for i in idxs}
            infer_sec[f"{set_name}_{arm}"] = round(sec, 3)
            if arm == "prev_none":
                raw_dir = os.path.join(args.out, "raw_cand")
                os.makedirs(raw_dir, exist_ok=True)
                for i in idxs:
                    Image.fromarray(raws[i]).save(os.path.join(
                        raw_dir, f"{pids[i]}_{set_name}_prev_none_raw.png"))
    for h in handles:
        h.remove()

    summary = {
        "parts_mode": PARTS_MODE, "layer_mode": LAYER_MODE,
        "probe": "O2 semantic adapter-channel re-experiment (Lee 2027-01-02 09:01): semantic_completed+uncertainty dense FiLM forced channel separate from geometry dense, injection RMS cap sweep, pos-mean centering collapse fix, no prev hint, hole loss 1+9, no-feather hole-only, gate 0.6888, reduced 768x432 not native1920; based on O3 copy",
        "conditions": {
            "server": "sub2",
            "vram_free_start_mib": free, "vram_total_mib": total,
            "vram_rule": "start free>=30% total and >=min_free_gb; "
                         "guard pause free<6GiB",
            "min_free_gb": args.min_free_gb,
            "model": MODEL_ID + " (mirror, hash-verified 2026-12-29)",
            "flux_frozen": True,
            "inference_recipe": "768x432 cache (not native 1920), repair "
                                "mask hole dilate9, init inside mask = "
                                "ECC ego-warped prev generated screen, "
                                "observed = base fixed, strength=sigma "
                                "0.3/0.5, steps4, guidance0, seed0/frame, "
                                "feather48_a30 + Model3 ego separate",
            "prev_reinsertion": "prev only generator start/hint (inpaint "
                                "init), never adapter, no temporal branch; "
                                "train prev = frozen prev-O2 fusion screens "
                                "(self-generated), 70% warp/10% remove/10% "
                                "far-shuffle/10% nowarp, sigma 0.3/0.5 jitter; "
                                "eval15 prev = cached prev frame screen "
                                "(gap labelled), disp50 sequential own prev, "
                                "seg8 = own screen 8 frames ago; GT prev "
                                "oracle diagnostic only",
            "prev_cache_info": {k: v for k, v in prev_info.items()
                                if k != "pids"},
            "prev_o2_baseline_reused": "prev O2 FLUX parallel eval15 fusion "
                                       "0.6855 input 0.6788, disp50 fusion "
                                       "0.6892 input 0.6891 (2027-01-01); "
                                       "prev_none arm rerun here",
            "ego_applied": ego_ok,
            "branches": {
                "raw": "fisheye DINOv2 cached tokens + shared CNN 256x144 RGB; patch xy/camera ray/ego cam pose yaw sin-cos/time/modality",
                "geometry": "fisheye depth CNN + output-aligned geometry/base RGB CNN (mask/hole/lod/dist/prev_hole + base render); patch xy/camera ray/ego cam pose yaw sin-cos/time/modality",
                "pose": "separate pose branch: cam_pose6 x4 (pos+yaw sin/cos+pitch) + plan -> 16 global tokens, modality/time; pose remove/far-shuffle controls",
            },
            "pretrain_diagnostics": diagnostics,
            "sem_dense_design": "semantic_completed+uncertainty dedicated encoder -> pos-mean centred tokens -> learned spatial resampler (output-grid xy queries) -> 27x48 dense map -> separate sem_film FiLM head at middle sites e1/e2; NOT geometric projection (no output-view semantic cache/intrinsics in pcache); geometry dense separate head/cap; layer OFF = ctx tokens only, dense FiLM inactive (control)",
            "caps": {"sem_rms_cap": SEM_RMS_CAP,
                     "geom_rms_cap": GEOM_RMS_CAP,
                     "attn_rms_cap": ATTN_RMS_CAP,
                     "sem_dense_weight": SEM_DENSE_WEIGHT},
            "references": "O2 sem no_feather fusion(prev_warp) 0.6224 prev_none 0.6584 hole 24.328; O3 ON prev_none 0.6596 hole 22.1321 OFF 0.6487; X2 best rgblow_on 0.6600 hole 21.898 (2027-01-02)",
            "adapter_delivery": "raw+geometry+pose+register+time+semantic separate channels; prev never adapter and no prev hint in train/main eval; branch dropout 0.25 closes token+dense per branch; remove/far-shuffle/counterfactual + sem_dense_off/only separation; injection RMS/hidden RMS pre/post cap logged per site (attn, geometry film, semantic film e1/e2); layer ON=hooks+dense FiLM, OFF=ctx tokens only",
            "geometry_diagnostic_combo": "base RGB included (weak+base_small) + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5 only; no geometry aux reconstruction loss (sub1 diagnostic 2027-01-01, Lee resume order 09:41 KST); hook tuple-output fix for single blocks",
            "token_counts": TOKEN_COUNTS,
            "adapter": "Spatial Adapter cross-attention, double "
                       "early/mid/late + single early/mid/late hooks, "
                       "zero-init output, gate init 0.5",
            "sites": site_info,
            "params_branch": n_branch, "params_adapter": n_adapter,
            "training": "flow-matching velocity, mask-composite latent "
                        "(prev hint inside mask / GT outside observed), "
                        "target noise-GT, sigma 0.3/0.5 jitter, mask "
                        "token weight 1+3*frac, branch dropout 0.25, "
                        "partial init from prev O2 checkpoint (pose new), "
                        "GT/base/prev latent caches, text encoders deleted",
            "steps": args.steps, "accum": args.accum,
            "lr_branch": args.lr_branch, "lr_adapter": args.lr_adapter,
            "dropout": args.dropout, "seed": args.seed,
            "train_frames": len(idx["train"]),
            "latent_cache_sec": round(latent_sec, 1),
            "train_sec": round(train_sec, 1),
            "infer_sec_per_frame": infer_sec,
            "pcache": args.pcache,
            "supervision_render": "768x432 cache continuity, not native 1920",
        },
        "hist": hist,
        "gates": [round(float(s.gate.detach()), 4)
                  for s in adapter.sites],
        "arms": {},
    }
    for set_name in ("eval15", "disp50"):
        idxs = idx[set_name]
        summary["arms"][set_name] = {}
        for arm, imgs in final_imgs[set_name].items():
            rows = [metrics(imgs[i], np.asarray(mm["gt"][i]),
                            np.asarray(mm["hole"][i])) for i in idxs]
            agg = aggregate(rows)
            if set_name == "disp50":
                gt_motion = np.mean([
                    np.abs(np.asarray(mm["gt"][idxs[k + 1]]).astype(float)
                           - np.asarray(mm["gt"][idxs[k]]).astype(float)
                           ).mean() for k in range(len(idxs) - 1)])
                motion = np.mean([
                    np.abs(imgs[idxs[k + 1]].astype(float)
                           - imgs[idxs[k]].astype(float)).mean()
                    for k in range(len(idxs) - 1)])
                agg["background_motion_ratio"] = round(
                    float(motion / gt_motion), 4)
            summary["arms"][set_name][arm] = agg
            print(set_name, arm, agg, flush=True)

    # Raw generation evaluation (pre-feather, ego separate): feather
    # composite must not be the only basis for input-use evidence.
    summary["raw_arms"] = {}
    for set_name in ("eval15", "disp50"):
        idxs = idx[set_name]
        summary["raw_arms"][set_name] = {}
        for arm, imgs in raw_imgs[set_name].items():
            rows = [metrics(imgs[i], np.asarray(mm["gt"][i]),
                            np.asarray(mm["hole"][i])) for i in idxs]
            summary["raw_arms"][set_name][arm] = aggregate(rows)
            print("RAW", set_name, arm, summary["raw_arms"][set_name][arm], flush=True)
    summary["x_design"] = {
        "rgb_weight": RGB_WEIGHT, "geom_weight": GEOM_WEIGHT,
        "rgb_axis": "0 closed / 0.25 low local+register / 1.0 existing; dedicated fisheye RGB encoder kept, channel restricted post-projection",
        "geometry": "dense strong: depth+output-aligned geometry tokens x2 + dense FiLM scale/shift at middle sites (27x48 aligned), condsep geometry middle sites only",
        "pose": "global pose tokens", "time": "frame register (per-camera) + temporal/flow-proxy branch",
        "diagnostic_arm": DIAG_BLOCKED,
        "prev": "O3: no prev hint in training/main eval (prev_warp diagnostic control only); hole init=base geometry render, hole loss weight 1+9*mask_frac",
        "composite": COMPOSITE_MODE + ": observed fixed, hole+boundary " + ("gen100% no-feather/no-harmonic, hole L1/gap judgement" if COMPOSITE_MODE=="no_feather" else "feather48_a30") + ", ego Model3 separate; raw pre-composite metrics in raw_arms",
        "layer_mode": LAYER_MODE, "parts_mode": PARTS_MODE,
        "gate_eval15_ssim_target": 0.6888,
        "lessons_checkpoint": "G1-G8 checkpoint printed at start (LESSONS_CHECKPOINT) and in runner log",
    }
    ev = summary["arms"]["eval15"]
    main_arm = "prev_none"
    summary["control_deltas_eval15"] = {
        f"{main_arm}-{k}": round(ev[main_arm]["ssim"] - ev[k]["ssim"], 4)
        for k in ev if k != main_arm}
    disp = summary["arms"]["disp50"]
    summary["control_deltas_disp50"] = {
        f"{main_arm}-{k}": round(disp[main_arm]["ssim"]
                                 - disp[k]["ssim"], 4)
        for k in disp if k != main_arm}
    summary["gate_check"] = {
        "gate_eval15_ssim_target_0.6888_note": "Q15 representative 0.6866 + 0.01 approx = 0.6888 (task-specified); no-feather hole-only generation expected below feather scores, hole L1/gap primary",
        "eval15_main_ssim_ge_0.6888": bool(ev[main_arm]["ssim"] >= 0.6888),
        "eval15_delta_ssim_vs_input_ge_0.01": bool(ev[main_arm]["ssim"] - ev["input"]["ssim"] >= 0.01),
        "eval15_edge_retention_vs_input_ge_0.80": bool(ev[main_arm]["edge_f1"] >= 0.80 * ev["input"]["edge_f1"]),
        "disp50_ssim_not_below_input": bool(disp[main_arm]["ssim"] >= disp["input"]["ssim"]),
        "fusion_beats_all_remove_and_all_shuffle_eval15": bool(ev[main_arm]["ssim"] > ev["all_remove"]["ssim"] and ev[main_arm]["ssim"] > ev["all_shuffle"]["ssim"]),
        "hole_mae_main": ev[main_arm]["hole_mae"],
        "hole_mae_input": ev["input"]["hole_mae"],
        "hole_mae_all_remove": ev["all_remove"]["hole_mae"],
        "hole_mae_all_shuffle": ev["all_shuffle"]["hole_mae"],
        "hole_gap_remove_minus_main": round(ev["all_remove"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "hole_gap_shuffle_minus_main": round(ev["all_shuffle"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "prev_warp_diagnostic_ssim": ev["prev_warp_s03"]["ssim"],
        "o2_no_feather_reference": "O2 rgbexist ON sem no_feather fusion(prev_warp) 0.6224, prev_none 0.6584, hole_mae 24.328 (2027-01-02)",
        "sem_rms_cap": SEM_RMS_CAP,
        "hole_mae_remove_semantic": ev["remove_semantic"]["hole_mae"],
        "hole_mae_shuffle_semantic": ev["shuffle_semantic"]["hole_mae"],
        "hole_mae_sem_dense_off": ev["sem_dense_off"]["hole_mae"],
        "hole_mae_sem_dense_only": ev["sem_dense_only"]["hole_mae"],
        "sem_gap_remove_minus_main_hole": round(ev["remove_semantic"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "sem_gap_shuffle_minus_main_hole": round(ev["shuffle_semantic"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "sem_dense_contrib_ssim_main_minus_dense_off": round(ev[main_arm]["ssim"] - ev["sem_dense_off"]["ssim"], 4),
        "sem_dense_contrib_hole_dense_off_minus_main": round(ev["sem_dense_off"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "fusion_beats_semantic_remove_and_shuffle_eval15": bool(ev[main_arm]["ssim"] > ev["remove_semantic"]["ssim"] and ev[main_arm]["ssim"] > ev["shuffle_semantic"]["ssim"]),
    }

    # Summary FIRST (O3 lesson: media failure must not lose summary),
    # media non-fatal with absolute ffmpeg path.
    summary["files"] = [
        args.resume or os.path.join(args.out, "adapter_final.pt"),
        os.path.join(args.out, "summary.json"),
        os.path.join(args.out, "report.md"),
        finals_dir, os.path.join(args.out, "raw_cand")]
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("SUMMARY_WRITTEN", os.path.join(args.out, "summary.json"),
          flush=True)
    try:
        contact, videos = make_media(mm, pids, idx, final_imgs, media_dir)
        summary["files"] = [contact] + videos + summary["files"]
        summary["media_error"] = None
    except Exception as e:  # noqa: BLE001 - non-fatal by design
        summary["media_error"] = repr(e)
        print("MEDIA_NONFATAL_ERROR", repr(e), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    try:
        write_report(os.path.join(args.out, "report.md"), summary)
    except Exception as e:  # noqa: BLE001
        print("REPORT_NONFATAL_ERROR", repr(e), flush=True)
    print("DONE", json.dumps(summary["arms"], indent=2), flush=True)
    print("DELTAS", summary["control_deltas_eval15"], flush=True)
    print("GATE", summary["gate_check"], flush=True)


if __name__ == "__main__":
    main()
