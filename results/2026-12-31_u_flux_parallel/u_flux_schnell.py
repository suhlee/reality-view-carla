#!/usr/bin/env python3
"""U안 FLUX.1 schnell 어댑터 상한 실험 (서브1, Lee 2026-12-31 14:27).

U안 = 인코더 특징 조건으로 후방8m·상방5m 화면을 직접 생성.
SD1.5+LCM 탐침 v2(전용 0.5975/0.5126, 셔플 하락 거의 없음, 블러로
산 점수) 다음 승인 순서인 FLUX schnell 어댑터 상한 검증이다.

조건: stage d memmap 캐시 재사용 (아틀라스1536 +-15m, 264프레임).
  base9   어안4 RGB+깊이 지면 투영 아틀라스(조화채움 RGB, 관측,
          log개수, 비, 자차, 좌표x/y)  <- 본선 입력에서 유도
  sem10   카메라 시맨틱 BEV (진단)
  map13   지도/웨이포인트 래스터 (진단)
  instance6 인스턴스 BEV (진단)
  box7    액터 박스 래스터 (진단, 마지막 분리 판단 대상)
아틀라스 범위 실험이 아니다. 아틀라스는 조건 특징 평면으로만 쓰고,
생성 대상은 목표 화면(512x288 학습, 768x432 평가)이다. 기하 화면
img2img 초기화가 아니라 순수 노이즈에서 4스텝(schnell) 직접 생성.

입력 사용 설계 (v2 실패 반영):
  - hard negative 대조 손실: 같은 노이즈/잠재에 다른 프레임 조건
    (또는 공간 이동 조건)을 넣은 쌍을 같은 배치에 함께 넣어,
    정답 조건 손실이 셔플 조건보다 margin 이상 낮아야 한다.
  - 초기·중간층 반복 주입: FLUX 이중 블록 0/6/12/18 + 단일 블록
    0/12/24/37, 총 8곳에 조건 토큰 잔차 주입 (한 곳만 X).
  - 인코더 dropout/bottleneck: 그룹별 dropout 0.15, 융합 병목
    128채널 + dropout 0.1, 주입 스케일 상한 0.5(tanh)로 덮어쓰기 방지.
  - 목표 선명화: GT 경계 가중 토큰 손실 + x0 L1 보조 손실.
  - long-tail 가중 샘플링: 비/흐림 런, 차량 점유 높은 프레임 가중.
전용 인코더 원칙: 그룹별 CNN 인코더 뒤 융합. 채널 추가는 대조군.
제거/셔플 대조군: 그룹별 제거/셔플 + 전체 제거/셔플 (표시50).

게이트: 대표15 ΔSSIM>=+0.01 (기준 F2 대조군 0.6230), 엣지 유지
>=80% (F2 엣지 0.2071/0.1600 대비), 커버리지>=0.85, 사진 확인.
FLUX schnell Apache-2.0 (unsloth 미러, 해시 검증 기록 있음).
VRAM: 시작 free>=30% 확인, 실행 중 free<6GB면 자기 중단.
RAM: 조건 캐시는 uint8 memmap(384), 큰 캐시를 RAM에 올리지 않는다.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw
import cv2

ROOT = "/mnt/data/suhlee/u-flux-20261231"
OUT = os.path.join(ROOT, "out")
CACHE = os.path.join(ROOT, "cache")
HF = "/mnt/data/suhlee/g2-flux-20261230/hf-cache"
os.environ.setdefault("HF_HOME", HF)
os.environ.setdefault("SSL_CERT_FILE",
                      "/mnt/data/suhlee/g2-flux-20261230/ca-bundle-lge.pem")
os.environ.setdefault("REQUESTS_CA_BUNDLE",
                      "/mnt/data/suhlee/g2-flux-20261230/ca-bundle-lge.pem")
TCODE = "/mnt/data/suhlee/t-3d-space-20261230/code"
TOUT = "/mnt/data/suhlee/t-3d-space-20261230/out_fusion_bcd"
PREP = "/mnt/data/suhlee/t-3d-space-20261230/out_cam_sem_diag_a1536_r1920"
TRAIN_DATA = "/mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920"
EVAL_DATA = "/mnt/data/suhlee/g-plan-20261227/b-depth-data-1080"
for p in (TCODE, os.path.expanduser("~/carla-work"),
          "/mnt/data/suhlee/g-plan-20261227/code"):
    sys.path.insert(0, p)

GROUPS = {"base": (0, 9), "sem": (9, 19), "map": (19, 32),
          "instance": (32, 38), "box": (38, 45)}
SIGNED_GLOBAL = {7, 8, 30, 31, 42, 43}  # base x/y, map x/y, box hx/hy
COND_RES = 384
GEN_W, GEN_H = 512, 288
TOK_H, TOK_W = GEN_H // 16, GEN_W // 16  # 18 x 32 packed tokens
EVAL15 = [("town15_clear", 10), ("town15_clear", 82),
          ("town15_clear", 124), ("town15_clear", 163),
          ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121),
          ("town10_rain", 154), ("town10_clear", 10),
          ("town12_clear", 34), ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
HOLDOUT_RUNS = {"more_town12_clear_s350", "row30_town10_rain_b"}
PROMPT = ("third person view of a car driving on a city street, seen "
          "from behind and above, photorealistic, sharp lane markings")
DOUBLE_SITES = [0, 6, 12, 18]
SINGLE_SITES = [0, 12, 24, 37]


def pid_of(run, idx):
    return f"{run}_frame_{idx:06d}"


def down4_u8(arr):
    """1536x1536xC uint8 -> 384x384xC uint8 (4x4 block mean)."""
    h, w, c = arr.shape
    a = arr.reshape(h // 4, 4, w // 4, 4, c).astype(np.float32)
    return np.rint(a.mean(axis=(1, 3))).astype(np.uint8)


# ------------------------------------------------------------------ prep
def prep():
    os.makedirs(CACHE, exist_ok=True)
    meta_path = os.path.join(CACHE, "meta.json")
    if os.path.isfile(meta_path):
        print("prep cache exists", flush=True)
        return json.load(open(meta_path))
    done = json.load(open(os.path.join(
        TOUT, "memmap_stage_d", "done.json")))
    train_pids = done["pids"]
    eval_pids = [pid_of(r, i) for r, i in EVAL15 + DISP]
    n_tr, n_ev = len(train_pids), len(eval_pids)
    print("train", n_tr, "eval", n_ev, flush=True)
    cond_tr = np.memmap(os.path.join(CACHE, "cond_train_u8.dat"),
                        dtype=np.uint8, mode="w+",
                        shape=(n_tr, COND_RES, COND_RES, 45))
    cond_ev = np.memmap(os.path.join(CACHE, "cond_eval_u8.dat"),
                        dtype=np.uint8, mode="w+",
                        shape=(n_ev, COND_RES, COND_RES, 45))
    gt_tr = np.memmap(os.path.join(CACHE, "gt_train_u8.dat"),
                      dtype=np.uint8, mode="w+",
                      shape=(n_tr, GEN_H, GEN_W, 3))
    gt_ev = np.memmap(os.path.join(CACHE, "gt_eval_u8.dat"),
                      dtype=np.uint8, mode="w+",
                      shape=(n_ev, 432, 768, 3))
    # --- train from stage d memmap (read-only; shuffle arm untouched)
    mm = os.path.join(TOUT, "memmap_stage_d")
    base_u8 = np.memmap(os.path.join(mm, "base_u8.dat"), dtype=np.uint8,
                        mode="r", shape=(n_tr, 1536, 1536, 16))
    base_f16 = np.memmap(os.path.join(mm, "base_f16.dat"),
                         dtype=np.float16, mode="r",
                         shape=(n_tr, 1536, 1536, 3))
    extras = {g: np.memmap(os.path.join(mm, f"extra_{g}.dat"),
                           dtype=np.uint8, mode="r",
                           shape=(n_tr, 1536, 1536, GROUPS[g][1] -
                                  GROUPS[g][0]))
              for g in ("map", "instance", "box")}
    weights, obs_frac = [], []
    for i, pid in enumerate(train_pids):
        x = np.zeros((1536, 1536, 19), np.float32)
        u8_idx = [0, 1, 2, 3, 5, 6] + list(range(9, 19))
        x[..., u8_idx] = np.asarray(base_u8[i]).astype(np.float32) / 255
        x[..., [4, 7, 8]] = np.asarray(base_f16[i]).astype(np.float32)
        # encode signed base x/y to 0..1 for uint8 cache
        x[..., 7] = x[..., 7] * 0.5 + 0.5
        x[..., 8] = x[..., 8] * 0.5 + 0.5
        parts = [np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)]
        for g in ("map", "instance", "box"):
            parts.append(np.asarray(extras[g][i]))
        full = np.concatenate(parts, -1)
        assert full.shape == (1536, 1536, 45), full.shape
        cond_tr[i] = down4_u8(full)
        run, idx = pid.rsplit("_frame_", 1)
        gt = Image.open(os.path.join(
            TRAIN_DATA, run, f"frame_{idx}", "gt.png")).convert("RGB")
        gt_tr[i] = np.asarray(gt.resize((GEN_W, GEN_H), Image.LANCZOS))
        veh = float((np.asarray(extras["box"][i])[..., 0] > 127).mean())
        w = 1.0
        if "rain" in run:
            w *= 2.0
        elif "cloudy" in run:
            w *= 1.5
        elif "sunset" in run:
            w *= 1.5
        w *= 1.0 + min(veh * 40.0, 1.0)  # vehicle-dense long tail
        weights.append(round(w, 3))
        obs_frac.append(round(float(x[..., 3].mean()), 4))
        if i % 32 == 0:
            cond_tr.flush(); gt_tr.flush()
            print("prep train", i, pid, flush=True)
    cond_tr.flush(); gt_tr.flush()
    # --- eval condition from existing prep/channel files
    import t_cam_sem_diag as C
    for i, (run, idx) in enumerate(EVAL15 + DISP):
        pid = pid_of(run, idx)
        d = dict(np.load(os.path.join(PREP, "eval_prep1920",
                                      pid + ".npz")))
        x9, _harm = C.make_input_res(d["col_a"], d["obs_a"], d["cnt_a"],
                                     bool(d["rain"]))
        x9 = x9.copy()
        x9[..., 7] = x9[..., 7] * 0.5 + 0.5
        x9[..., 8] = x9[..., 8] * 0.5 + 0.5
        parts = [np.rint(np.clip(x9, 0, 1) * 255).astype(np.uint8),
                 np.load(os.path.join(PREP, "channels",
                                      pid + ".npz"))["chans"]]
        for g in ("map", "instance", "box"):
            parts.append(np.load(os.path.join(
                TOUT, f"{g}_channels", pid + ".npz"))["chans"])
        full = np.concatenate(parts, -1)
        assert full.shape == (1536, 1536, 45), (pid, full.shape)
        cond_ev[i] = down4_u8(full)
        gt = Image.open(os.path.join(
            EVAL_DATA, run, f"frame_{idx:06d}", "gt.png")).convert("RGB")
        gt_ev[i] = np.asarray(gt.resize((768, 432), Image.LANCZOS))
        if i % 16 == 0:
            print("prep eval", i, pid, flush=True)
    cond_ev.flush(); gt_ev.flush()
    meta = {"train_pids": train_pids, "eval_pids": eval_pids,
            "weights": weights, "train_obs_frac": obs_frac,
            "cond_res": COND_RES,
            "groups": {k: list(v) for k, v in GROUPS.items()},
            "source": "stage d memmap (train) + eval_prep1920/channels "
                      "(eval); read-only reuse"}
    json.dump(meta, open(meta_path, "w"), ensure_ascii=False, indent=1)
    print("PREP_DONE", n_tr, n_ev, flush=True)
    return meta


def load_cache():
    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    n_tr, n_ev = len(meta["train_pids"]), len(meta["eval_pids"])
    cond_tr = np.memmap(os.path.join(CACHE, "cond_train_u8.dat"),
                        dtype=np.uint8, mode="r",
                        shape=(n_tr, COND_RES, COND_RES, 45))
    cond_ev = np.memmap(os.path.join(CACHE, "cond_eval_u8.dat"),
                        dtype=np.uint8, mode="r",
                        shape=(n_ev, COND_RES, COND_RES, 45))
    gt_tr = np.memmap(os.path.join(CACHE, "gt_train_u8.dat"),
                      dtype=np.uint8, mode="r",
                      shape=(n_tr, GEN_H, GEN_W, 3))
    gt_ev = np.memmap(os.path.join(CACHE, "gt_eval_u8.dat"),
                      dtype=np.uint8, mode="r", shape=(n_ev, 432, 768, 3))
    return meta, cond_tr, cond_ev, gt_tr, gt_ev


def cond_tensor(torch, arr_u8_batch):
    """(B,384,384,45) uint8 -> (B,45,384,384) float32 cuda, decoded."""
    x = torch.as_tensor(np.ascontiguousarray(
        np.asarray(arr_u8_batch).transpose(0, 3, 1, 2)),
        device="cuda", dtype=torch.float32) / 255.0
    for ch in SIGNED_GLOBAL:
        x[:, ch] = x[:, ch] * 2.0 - 1.0
    return x


# ------------------------------------------------------------------ model
def build_adapter(torch, mode):
    nn = torch.nn

    class Enc(nn.Module):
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
            return self.net(x)  # 96 x 48 x 48

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            if mode == "dedicated":
                self.enc = nn.ModuleDict({
                    g: Enc(b - a) for g, (a, b) in GROUPS.items()})
                fuse_in = 96 * len(GROUPS)
            elif mode == "channel_add":
                self.enc = nn.ModuleDict({"all": Enc(45, width=64)})
                fuse_in = 192
            else:
                raise ValueError(mode)
            self.fuse = nn.Sequential(
                nn.Conv2d(fuse_in, 128, 1), nn.GroupNorm(8, 128),
                nn.SiLU(),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.GroupNorm(8, 128), nn.SiLU())
            self.drop = nn.Dropout2d(0.1)
            sites = [f"d{i}" for i in DOUBLE_SITES] + \
                    [f"s{i}" for i in SINGLE_SITES]
            self.proj = nn.ModuleDict({
                s: nn.Linear(128, 3072) for s in sites})
            for p in self.proj.values():
                nn.init.normal_(p.weight, std=0.01)
                nn.init.zeros_(p.bias)
            # bounded learnable scale: 0.5*tanh(raw), init ~0.1
            self.raw_scale = nn.Parameter(
                torch.full((len(sites),), 0.2027))
            self.sites = sites

        def forward(self, x, group_drop=None):
            # x: (B,45,384,384); group_drop: dict g->(B,1,1,1) keep mask
            if self.mode == "channel_add":
                if group_drop:
                    x = x.clone()
                    for g, keep in group_drop.items():
                        a, b = GROUPS[g]
                        x[:, a:b] = x[:, a:b] * keep
                feat = self.enc["all"](x)
            else:
                parts = []
                for g, (a, b) in GROUPS.items():
                    gx = x[:, a:b]
                    if group_drop and g in group_drop:
                        gx = gx * group_drop[g]
                    parts.append(self.enc[g](gx))
                feat = torch.cat(parts, 1)
            fused = self.drop(self.fuse(feat))  # B,128,48,48 bottleneck
            tok = nn.functional.adaptive_avg_pool2d(
                fused, (TOK_H, TOK_W))  # B,128,18,32
            tok = tok.flatten(2).transpose(1, 2)  # B,576,128
            scales = 0.5 * torch.tanh(self.raw_scale)
            return {s: scales[i] * self.proj[s](tok)
                    for i, s in enumerate(self.sites)}

    return Adapter().cuda()


class Injector:
    """Residual condition-token injection at 8 FLUX block sites."""

    def __init__(self, transformer):
        self.feats = None
        self.rms = {}
        self.handles = []
        for i in DOUBLE_SITES:
            self.handles.append(
                transformer.transformer_blocks[i]
                .register_forward_hook(self._make(f"d{i}", double=True)))
        for i in SINGLE_SITES:
            self.handles.append(
                transformer.single_transformer_blocks[i]
                .register_forward_hook(self._make(f"s{i}", double=False)))

    def _make(self, name, double):
        def hook(module, inputs, output):
            if not self.feats or name not in self.feats:
                return output
            feat = self.feats[name]
            if double:
                enc, hid = output[0], output[1]
                self.rms[name] = float(
                    feat.detach().float().pow(2).mean().sqrt())
                return (enc, hid + feat.to(hid.dtype)) + tuple(output[2:])
            self.rms[name] = float(
                feat.detach().float().pow(2).mean().sqrt())
            if isinstance(output, tuple) and len(output) >= 2:
                # diffusers FluxSingleTransformerBlock returns
                # (encoder_hidden_states, hidden_states)
                enc, hid = output[0], output[1]
                return (enc, hid + feat.to(hid.dtype)) + \
                    tuple(output[2:])
            hid = output[0] if isinstance(output, tuple) else output
            n_img = feat.shape[1]
            img = hid[:, -n_img:] + feat.to(hid.dtype)
            import torch as _t
            hid2 = _t.cat([hid[:, :-n_img], img], 1)
            if isinstance(output, tuple):
                return (hid2,) + tuple(output[1:])
            return hid2
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def load_pipe(torch):
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for mod in (pipe.transformer, pipe.vae, pipe.text_encoder,
                pipe.text_encoder_2):
        for p in mod.parameters():
            p.requires_grad_(False)
    return pipe


_EMB_CACHE = {}


def prompt_embeds(torch, pipe):
    if "emb" not in _EMB_CACHE:
        with torch.no_grad():
            emb, pooled, _ids = pipe.encode_prompt(
                prompt=PROMPT, prompt_2=PROMPT, device="cuda",
                num_images_per_prompt=1, max_sequence_length=128)
        _EMB_CACHE["emb"] = emb
        _EMB_CACHE["pooled"] = pooled
        # free text encoders (~10GB) for training headroom; prompt fixed
        pipe.text_encoder = None
        pipe.text_encoder_2 = None
        torch.cuda.empty_cache()
    return _EMB_CACHE["emb"], _EMB_CACHE["pooled"]


def sigmas_for(torch, pipe, steps=4):
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift
    sched = pipe.scheduler
    mu = calculate_shift(TOK_H * TOK_W, sched.config.base_image_seq_len,
                         sched.config.max_image_seq_len,
                         sched.config.base_shift,
                         sched.config.max_shift)
    sig = np.linspace(1.0, 1.0 / steps, steps)
    sched.set_timesteps(sigmas=sig, mu=mu, device="cuda")
    sigmas = [float(s) for s in sched.sigmas]
    if sigmas and sigmas[-1] == 0.0:
        sigmas = sigmas[:-1]
    return sigmas, [float(t) for t in sched.timesteps]


def pack(torch, lat):
    b, c, h, w = lat.shape
    lat = lat.view(b, c, h // 2, 2, w // 2, 2)
    lat = lat.permute(0, 2, 4, 1, 3, 5)
    return lat.reshape(b, (h // 2) * (w // 2), c * 4)


def unpack(torch, packed):
    b = packed.shape[0]
    lat = packed.view(b, TOK_H, TOK_W, 16, 2, 2)
    lat = lat.permute(0, 3, 1, 4, 2, 5)
    return lat.reshape(b, 16, TOK_H * 2, TOK_W * 2)


def img_ids(torch, batch):
    ids = torch.zeros(TOK_H, TOK_W, 3, device="cuda")
    ids[..., 1] = torch.arange(TOK_H, device="cuda")[:, None]
    ids[..., 2] = torch.arange(TOK_W, device="cuda")[None, :]
    return ids.reshape(1, TOK_H * TOK_W, 3).expand(batch, -1, -1)


def transformer_fwd(torch, pipe, packed, sigma, emb, pooled, batch):
    t = torch.full((batch,), sigma, device="cuda",
                   dtype=torch.bfloat16)
    txt_ids = torch.zeros(batch, emb.shape[1], 3, device="cuda")
    out = pipe.transformer(
        hidden_states=packed, encoder_hidden_states=emb,
        pooled_projections=pooled, timestep=t,
        img_ids=img_ids(torch, batch), txt_ids=txt_ids,
        guidance=None, return_dict=False)[0]
    return out


def encode_gt_latents(torch, pipe, gt_u8):
    lats = []
    for i in range(0, len(gt_u8), 8):
        arr = np.asarray(gt_u8[i:i + 8]).astype(np.float32) / 127.5 - 1
        x = torch.as_tensor(arr.transpose(0, 3, 1, 2),
                            device="cuda").to(torch.bfloat16)
        with torch.no_grad():
            lat = pipe.vae.encode(x).latent_dist.mode()
        lat = (lat - pipe.vae.config.shift_factor) * \
            pipe.vae.config.scaling_factor
        lats.append(pack(torch, lat.float()).half().cpu())
    return torch.cat(lats, 0)  # (N,576,64) fp16 cpu


def decode_packed(torch, pipe, packed):
    lat = unpack(torch, packed.float())
    lat = lat / pipe.vae.config.scaling_factor + \
        pipe.vae.config.shift_factor
    with torch.no_grad():
        img = pipe.vae.decode(lat.to(torch.bfloat16)).sample
    img = (img.float().clamp(-1, 1) + 1) * 127.5
    return img.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)


def edge_weights(gt_u8_batch):
    """GT boundary weight per token (B,576) in [1,3]."""
    ws = []
    for img in np.asarray(gt_u8_batch):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        small = cv2.resize(mag, (TOK_W, TOK_H),
                           interpolation=cv2.INTER_AREA)
        small = small / (np.percentile(small, 95) + 1e-6)
        ws.append((1.0 + 2.0 * np.clip(small, 0, 1)).reshape(-1))
    return np.stack(ws).astype(np.float32)


def vram_guard(torch):
    free, total = torch.cuda.mem_get_info()
    if free < 6144 * 1024 * 1024:
        raise RuntimeError(f"VRAM guard free {free//2**20}MiB <6GB")
    return free // 2**20, total // 2**20


# ------------------------------------------------------------------ train
def train(torch, pipe, arm, steps, pairs=4, lr=2e-4, seed=0,
          resume_path="", grad_ckpt=False):
    meta, cond_tr, _ce, gt_tr, _ge = load_cache()
    pids = meta["train_pids"]
    train_idx = [i for i, p in enumerate(pids)
                 if p.rsplit("_frame_", 1)[0] not in HOLDOUT_RUNS]
    hold_idx = [i for i, p in enumerate(pids)
                if p.rsplit("_frame_", 1)[0] in HOLDOUT_RUNS]
    weights = np.array([meta["weights"][i] for i in train_idx],
                       np.float64)
    weights /= weights.sum()
    print(arm, "train frames", len(train_idx), "holdout", len(hold_idx),
          flush=True)
    gt_lat = encode_gt_latents(torch, pipe, gt_tr)
    emb, pooled = prompt_embeds(torch, pipe)
    sigmas, timesteps = sigmas_for(torch, pipe, 4)
    print("sigmas", sigmas, "timesteps", timesteps, flush=True)
    adapter = build_adapter(torch, arm)
    if resume_path:
        ck = torch.load(resume_path, map_location="cuda")
        adapter.load_state_dict(ck["adapter"])
        print(arm, "resumed from", resume_path, "ckpt step",
              ck.get("steps"), flush=True)
    if grad_ckpt:
        pipe.transformer.enable_gradient_checkpointing()
        print(arm, "gradient checkpointing on", flush=True)
    npar = sum(p.numel() for p in adapter.parameters())
    print(arm, "adapter params", npar, flush=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    inj = Injector(pipe.transformer)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hist, t0 = [], time.time()
    for step in range(1, steps + 1):
        idx = [train_idx[i] for i in
               rng.choice(len(train_idx), size=pairs, p=weights)]
        # hard negative: different frame (roll) or spatial shift
        neg_idx = idx[1:] + idx[:1]
        cond = cond_tensor(torch, cond_tr[idx])
        cond_neg = cond_tensor(torch, cond_tr[neg_idx])
        if step % 3 == 0:  # same scene, wrong position
            cond_neg = torch.roll(cond, shifts=(96, 96), dims=(2, 3))
        drop = {}
        for g in GROUPS:
            keep = (rng.random((pairs, 1, 1, 1)) >= 0.15)
            drop[g] = torch.as_tensor(keep.astype(np.float32),
                                      device="cuda")
        x0 = gt_lat[idx].cuda().float()
        noise = torch.randn_like(x0)
        # sigma: mostly inference schedule, some uniform
        if rng.random() < 0.8:
            sigma = float(rng.choice(sigmas))
        else:
            sigma = float(rng.uniform(0.25, 1.0))
        xt = (1 - sigma) * x0 + sigma * noise
        target_v = noise - x0
        ew = torch.as_tensor(edge_weights(gt_tr[idx]), device="cuda")
        # one batch: correct pairs + hard-negative pairs, same xt/noise
        xt2 = torch.cat([xt, xt], 0)
        emb2 = emb.repeat(2 * pairs, 1, 1)
        pooled2 = pooled.repeat(2 * pairs, 1)
        feats_c = adapter(cond, group_drop=drop)
        feats_n = adapter(cond_neg)
        feats = {s: torch.cat([feats_c[s], feats_n[s]], 0)
                 for s in feats_c}
        inj.feats = feats
        pred = transformer_fwd(torch, pipe, xt2.to(torch.bfloat16),
                               sigma, emb2, pooled2, 2 * pairs).float()
        inj.feats = None
        per = ((pred - target_v.repeat(2, 1, 1)) ** 2).mean(-1)
        per = (per * ew.repeat(2, 1)).sum(1) / ew.sum(1).repeat(2)
        loss_c, loss_n = per[:pairs], per[pairs:]
        x0_hat = xt - sigma * pred[:pairs]
        loss_x0 = ((x0_hat - x0).abs().mean(-1) * ew).sum(1) / ew.sum(1)
        margin = 0.02
        loss_contrast = torch.relu(margin - (loss_n - loss_c)).mean()
        loss = loss_c.mean() + 0.5 * loss_x0.mean() + \
            1.0 * loss_contrast
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == steps:
            free, _tot = vram_guard(torch)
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
            os.makedirs(OUT, exist_ok=True)
            torch.save({"adapter": adapter.state_dict(), "arm": arm,
                        "steps": step, "pairs": pairs, "lr": lr,
                        "params": npar, "hist": hist},
                       os.path.join(OUT, f"{arm}_ckpt.pt"))
    inj.close()
    os.makedirs(OUT, exist_ok=True)
    torch.save({"adapter": adapter.state_dict(), "arm": arm,
                "steps": steps, "pairs": pairs, "lr": lr,
                "params": npar, "hist": hist},
               os.path.join(OUT, f"{arm}.pt"))
    return adapter, {"steps": steps, "pairs": pairs, "lr": lr,
                     "params": npar, "hist": hist,
                     "train_sec": round(time.time() - t0, 1),
                     "sigmas": sigmas}


# ------------------------------------------------------------------ eval
def ssim_gray(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    def blur(x):
        return cv2.blur(x, (11, 11))
    mu_a, mu_b = blur(a), blur(b)
    var_a = np.maximum(blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(blur(b * b) - mu_b ** 2, 0)
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean((2 * mu_a * mu_b + c1) * (2 * cov + c2) /
                         ((mu_a ** 2 + mu_b ** 2 + c1) *
                          (var_a + var_b + c2))))


def edge_f1(gen, gt, tol=2):
    def edges(img):
        return cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY),
                         100, 200) > 0
    eg, et = edges(gen), edges(gt)
    if eg.sum() == 0 or et.sum() == 0:
        return 0.0, 0.0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    et_d = cv2.dilate(et.astype(np.uint8), k) > 0
    eg_d = cv2.dilate(eg.astype(np.uint8), k) > 0
    prec = float((eg & et_d).sum() / eg.sum())
    rec = float((et & eg_d).sum() / et.sum())
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return f1, float(eg.mean() / max(et.mean(), 1e-9))


def metrics(img, gt):
    mse = float(np.mean((img.astype(np.float64) -
                         gt.astype(np.float64)) ** 2))
    f1, dens = edge_f1(img, gt)
    return {"ssim": round(ssim_gray(img.mean(-1), gt.mean(-1)), 4),
            "psnr": round(10 * math.log10(255.0 ** 2 /
                                          max(mse, 1e-9)), 3),
            "edge_f1": round(f1, 4),
            "edge_density_ratio": round(dens, 4)}


def generate(torch, pipe, adapter, cond_idx_list, cond_arr,
             zero_groups=(), shuffle_groups=(), batch=5, steps=4):
    """Pure-noise 4-step generation. Same seed noise per eval index."""
    from geo_ego_separated import composite_ego_opaque
    emb, pooled = prompt_embeds(torch, pipe)
    sigmas, _ts = sigmas_for(torch, pipe, steps)
    inj = Injector(pipe.transformer) if adapter is not None else None
    imgs = []
    n_all = len(cond_arr)
    for s in range(0, len(cond_idx_list), batch):
        idxs = cond_idx_list[s:s + batch]
        cond = cond_tensor(torch, cond_arr[idxs])
        for g in zero_groups:
            a, b = GROUPS[g]
            cond[:, a:b] = 0
        for g in shuffle_groups:
            a, b = GROUPS[g]
            other = [(i + 25) % n_all for i in idxs]
            cond[:, a:b] = cond_tensor(torch, cond_arr[other])[:, a:b]
        noises = []
        for i in idxs:
            g = torch.Generator("cuda").manual_seed(1000 + i)
            noises.append(torch.randn(1, TOK_H * TOK_W, 64,
                                      device="cuda", generator=g))
        x = torch.cat(noises, 0)
        with torch.no_grad():
            feats = adapter(cond) if adapter is not None else None
            for k, sigma in enumerate(sigmas):
                sigma_next = sigmas[k + 1] if k + 1 < len(sigmas) else 0.0
                if inj is not None:
                    inj.feats = feats
                v = transformer_fwd(
                    torch, pipe, x.to(torch.bfloat16), sigma,
                    emb.repeat(len(idxs), 1, 1),
                    pooled.repeat(len(idxs), 1), len(idxs)).float()
                if inj is not None:
                    inj.feats = None
                x = x + (sigma_next - sigma) * v
        raw = decode_packed(torch, pipe, x)
        for img in raw:
            up = np.asarray(Image.fromarray(img).resize(
                (768, 432), Image.LANCZOS))
            imgs.append(composite_ego_opaque(up))
        vram_guard(torch)
    if inj is not None:
        inj.close()
    return imgs


def summarize(imgs, gts):
    rows = [metrics(im, gt) for im, gt in zip(imgs, gts)]
    agg = {k: round(float(np.mean([r[k] for r in rows])), 4)
           for k in rows[0]}
    arr = np.stack(imgs).astype(np.float32)
    agg["color_std"] = round(float(arr.std(axis=(1, 2)).mean()), 2)
    if len(imgs) > 1:
        agg["frame_diff"] = round(float(
            np.abs(np.diff(arr, axis=0)).mean()), 3)
    return agg, rows


def bg_motion(imgs, gts):
    if len(imgs) < 2:
        return None
    d_pred = np.abs(np.diff(np.stack(imgs).astype(np.float32),
                            axis=0)).mean()
    d_gt = np.abs(np.diff(np.stack(gts).astype(np.float32),
                          axis=0)).mean()
    return {"pred_frame_diff": round(float(d_pred), 3),
            "gt_frame_diff": round(float(d_gt), 3),
            "ratio": round(float(d_pred / max(d_gt, 1e-9)), 4)}


def media(name, eval_imgs, eval_gts, disp_imgs, disp_gts):
    os.makedirs(os.path.join(OUT, "media"), exist_ok=True)
    rows = []
    for gt, im in zip(eval_gts, eval_imgs):
        g = np.asarray(Image.fromarray(gt).resize((256, 144)))
        p = np.asarray(Image.fromarray(im).resize((256, 144)))
        rows.append(np.concatenate([g, p], 1))
    sheet = np.concatenate(rows, 0)
    contact = os.path.join(OUT, "media", f"contact_{name}.jpg")
    Image.fromarray(sheet).save(contact, quality=90)
    frames_dir = os.path.join(OUT, "media", f"frames_{name}")
    os.makedirs(frames_dir, exist_ok=True)
    for n, (gt, im) in enumerate(zip(disp_gts, disp_imgs)):
        g = np.asarray(Image.fromarray(gt).resize((512, 288)))
        p = np.asarray(Image.fromarray(im).resize((512, 288)))
        both = np.concatenate([g, p], 1)
        d = ImageDraw.Draw(Image.fromarray(both))
        both_img = Image.fromarray(both)
        d = ImageDraw.Draw(both_img)
        d.rectangle([0, 0, 90, 20], fill=(0, 0, 0))
        d.text((4, 4), f"GT | {name} {n}", fill=(255, 255, 0))
        both_img.save(os.path.join(frames_dir, f"{n:03d}.png"))
    video = os.path.join(OUT, "media", f"gt_vs_{name}.mp4")
    ffmpeg = os.path.expanduser("~/carla-work/venv-sub/bin/ffmpeg")
    subprocess.run([ffmpeg, "-y", "-framerate", "10", "-i",
                    os.path.join(frames_dir, "%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    sha = {}
    for path in (contact, video):
        sha[os.path.basename(path)] = hashlib.sha256(
            open(path, "rb").read()).hexdigest()
    return contact, video, sha


def evaluate_arm(torch, pipe, arm, adapter, controls=False):
    meta, _ct, cond_ev, _gt, gt_ev = load_cache()
    eval_idx = list(range(15))
    disp_idx = list(range(15, 65))
    eval_gts = [np.asarray(gt_ev[i]) for i in eval_idx]
    disp_gts = [np.asarray(gt_ev[i]) for i in disp_idx]
    t0 = time.time()
    eval_imgs = generate(torch, pipe, adapter, eval_idx, cond_ev)
    disp_imgs = generate(torch, pipe, adapter, disp_idx, cond_ev)
    ea, er = summarize(eval_imgs, eval_gts)
    da, dr = summarize(disp_imgs, disp_gts)
    contact, video, sha = media(arm, eval_imgs, eval_gts,
                                disp_imgs, disp_gts)
    result = {"eval15": ea, "disp50": da,
              "disp50_bg_motion": bg_motion(disp_imgs, disp_gts),
              "eval_rows": er, "disp_rows": dr,
              "contact": contact, "video": video, "sha256": sha,
              "eval_sec": round(time.time() - t0, 1)}
    print("EVAL", arm, ea, da, result["disp50_bg_motion"], flush=True)
    if controls:
        ctrl = {}
        for g in list(GROUPS) + ["all"]:
            zg = list(GROUPS) if g == "all" else [g]
            imgs = generate(torch, pipe, adapter, disp_idx, cond_ev,
                            zero_groups=zg)
            a, _r = summarize(imgs, disp_gts)
            ctrl[f"remove_{g}"] = a
            print("CONTROL", arm, f"remove_{g}", a["ssim"], flush=True)
            imgs = generate(torch, pipe, adapter, disp_idx, cond_ev,
                            shuffle_groups=zg)
            a, _r = summarize(imgs, disp_gts)
            ctrl[f"shuffle_{g}"] = a
            print("CONTROL", arm, f"shuffle_{g}", a["ssim"], flush=True)
        result["controls_disp50"] = ctrl
    return result


def save_summary(summary):
    os.makedirs(OUT, exist_ok=True)
    json.dump(summary, open(os.path.join(OUT, "summary_flux.json"), "w"),
              ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prep", "smoke", "train",
                                        "eval", "zero", "all"),
                    default="all")
    ap.add_argument("--arm", choices=("dedicated", "channel_add"),
                    default="dedicated")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()
    if args.stage == "prep":
        prep(); return
    prep()
    import torch
    free, total = vram_guard(torch)
    print(f"VRAM free {free}MiB / {total}MiB "
          f"({100*free/total:.0f}%)", flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule: free <30%")
    summary_path = os.path.join(OUT, "summary_flux.json")
    summary = json.load(open(summary_path)) \
        if os.path.isfile(summary_path) else {
            "definition": "U FLUX.1 schnell adapter ceiling, sub1",
            "condition": "stage d memmap atlas1536 groups base9/sem10/"
                         "map13/instance6/box7 downsampled 384; "
                         "diagnostic CARLA inputs except base",
            "generation": "pure noise 4-step 512x288 -> 768x432, "
                          "ego composite, seed noise per frame",
            "injection": f"double {DOUBLE_SITES} + single "
                         f"{SINGLE_SITES} residual token injection",
            "gate": {"baseline_f2_eval15": 0.6230,
                     "baseline_f2_disp50": 0.5883,
                     "delta_ssim": 0.01, "edge_retention": 0.80,
                     "f2_edge_eval15": 0.2071, "f2_edge_disp50": 0.1600,
                     "coverage": 0.85},
            "arms": {}}
    pipe = load_pipe(torch)
    print("pipe loaded, double blocks",
          len(pipe.transformer.transformer_blocks), "single",
          len(pipe.transformer.single_transformer_blocks), flush=True)
    if args.stage == "smoke":
        adapter, info = train(torch, pipe, args.arm, steps=3,
                              pairs=args.pairs, lr=args.lr)
        # remove smoke checkpoint so it is not mistaken for trained arm
        os.remove(os.path.join(OUT, f"{args.arm}.pt"))
        print("SMOKE_OK", info["hist"], flush=True)
        return
    if args.stage in ("train", "all"):
        adapter, info = train(torch, pipe, args.arm, steps=args.steps,
                              pairs=args.pairs, lr=args.lr,
                              resume_path=args.resume_from,
                              grad_ckpt=args.grad_ckpt)
        info["resume_from"] = args.resume_from
        info["grad_ckpt"] = args.grad_ckpt
        prev = summary["arms"].setdefault(args.arm, {}).get("train")
        if prev:
            info["prev_train"] = prev
        summary["arms"][args.arm]["train"] = info
        save_summary(summary)
    else:
        adapter = build_adapter(torch, args.arm)
        ckpt = torch.load(os.path.join(OUT, f"{args.arm}.pt"),
                          map_location="cuda")
        adapter.load_state_dict(ckpt["adapter"])
        adapter.eval()
    if args.stage in ("eval", "all"):
        res = evaluate_arm(torch, pipe, args.arm, adapter,
                           controls=(args.arm == "dedicated"))
        summary["arms"].setdefault(args.arm, {}).update(res)
        save_summary(summary)
    if args.stage == "zero":
        res = evaluate_arm(torch, pipe, "zero_adapter", None,
                           controls=False)
        summary["arms"]["zero_adapter"] = res
        save_summary(summary)
    print("DONE u-flux", args.stage, args.arm, flush=True)


if __name__ == "__main__":
    main()
