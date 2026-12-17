#!/usr/bin/env python3
"""B안 SDXL 시점 변환 LoRA 실제 학습 + 평가 (2026-12-16).

설계: SDXL U-Net(fp16 약 5.2GB)과 ControlNet(fp16 약 2.8GB)은
RTX 3070 Ti 8GiB에 동시 상주가 안 된다. 그래서 학습을 두 단계로 나눈다.

1. cache: 텍스트 임베딩, GT latent(VAE), 그리고 (쌍, timestep, noise)
   조합마다 ControlNet 잔차(down_block_res_samples + mid_block_res_sample)를
   미리 계산해 디스크에 저장한다. 잔차는 noisy latent/timestep/텍스트/canny의
   결정적 함수라, 미리 계산해도 학습 수식은 동시 상주 학습과 동일하다.
   대가: noise/timestep 조합이 쌍당 K개로 유한하다(무한 재샘플링 아님).
   K개 구간으로 timestep을 층화(stratified)해 전 구간을 덮는다.
2. train: U-Net만 GPU에 올리고 캐시된 잔차를 주입하며 LoRA만 학습한다.
   gradient checkpointing, LoRA 파라미터만 fp32, autocast fp16 forward.

eval: sequential CPU offload 추론으로 학습 전(adapter 비활성)/후를
같은 seed/스텝으로 비교하고 SSIM/PSNR/엣지 F1/히스토그램 상관을 잰다.

조건은 BEV IPM 합성의 canny 엣지, 목표는 GT 관전 시점(뒤 8m/높이 5m).
CARLA와 동시 실행 금지 (순차 실행 원칙).
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image

TRAIN_RES = (512, 288)    # 학습 해상도 (가로, 세로)
INFER_RES = (768, 432)    # 평가 추론 해상도
LORA_RANK = 16
LORA_ALPHA = 16
# attention + conv: 시점 변환은 공간 재배열이라 conv LoRA도 포함한다
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out",
                "conv1", "conv2", "conv_shortcut", "conv_in", "conv_out"]
NEGATIVE = "blurry, distorted, deformed car, extra wheels, text, watermark"
COND_SCALE = 1.0          # 학습 캐시(ControlNet 잔차 사전 계산)용 scale.
# 기존 canny LoRA는 이 값으로 학습됐다. 바꾸면 재학습이 필요하다.
# B안 기본값(2026-12-17 확정): canny 조건 + 평가/추론 cond-scale 0.6.
# 같은 7쌍·seed 0·20스텝 스윕에서 전체 SSIM 0.3:0.411/0.45:0.414/
# 0.6:0.416/1.0:0.389/1.4:0.363으로 0.6이 내부 최적점이었다
# (results/2026-12-17_b_cond_low_sweep/). 색 조건 LoRA는 미채택.
EVAL_COND_SCALE = 0.6
B_PATH_DEFAULTS = {"condition": "canny", "eval_cond_scale": EVAL_COND_SCALE}


# ---------- 순수 함수 (단위 테스트 대상) ----------

def stratified_timesteps(k, rng, total=1000):
    """[0,total)을 k개 구간으로 나눠 구간마다 timestep 1개씩 뽑는다."""
    if k <= 0:
        raise ValueError("k must be positive")
    edges = [round(i * total / k) for i in range(k + 1)]
    return [int(rng.integers(edges[i], edges[i + 1])) for i in range(k)]


def lr_factor(step, total_steps, warmup=50, min_ratio=0.1):
    """warmup 후 cosine 감쇠 배율 (0..1)."""
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total_steps - warmup, 1)
    t = min(max(t, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * t))
    return min_ratio + (1.0 - min_ratio) * cos


def _box_blur(x, win=7):
    """2D 배열 box blur (경계 reflect). SSIM용."""
    pad = win // 2
    xp = np.pad(x, pad, mode="reflect")
    c = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = x.shape
    out = (c[win:win + h, win:win + w] - c[0:h, win:win + w]
           - c[win:win + h, 0:w] + c[0:h, 0:w])
    return out / (win * win)


def ssim_gray(a, b):
    """그레이스케일 SSIM (box window 근사). a,b: float 배열 0..255."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = _box_blur(a), _box_blur(b)
    var_a = np.maximum(_box_blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(_box_blur(b * b) - mu_b ** 2, 0)
    cov = _box_blur(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(255.0 ** 2 / mse)


def hist_corr(a, b, bins=32):
    """RGB 채널별 히스토그램 상관의 평균."""
    corrs = []
    for ch in range(3):
        ha, _ = np.histogram(a[..., ch], bins=bins, range=(0, 255))
        hb, _ = np.histogram(b[..., ch], bins=bins, range=(0, 255))
        ha, hb = ha.astype(np.float64), hb.astype(np.float64)
        if ha.std() == 0 or hb.std() == 0:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(ha, hb)[0, 1]))
    return float(np.mean(corrs))


def edge_f1(gen_rgb, gt_rgb, tol=2):
    """canny 엣지 F1 (tol px 이내 매칭 허용, dilation 근사). cv2 필요."""
    import cv2
    def edges(img):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return cv2.Canny(gray, 100, 200) > 0
    eg, et = edges(gen_rgb), edges(gt_rgb)
    if eg.sum() == 0 or et.sum() == 0:
        return 0.0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    et_d = cv2.dilate(et.astype(np.uint8), k) > 0
    eg_d = cv2.dilate(eg.astype(np.uint8), k) > 0
    prec = float((eg & et_d).sum() / eg.sum())
    rec = float((et & eg_d).sum() / et.sum())
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def image_metrics(gen, gt, bev):
    """생성물 vs GT 지표 + BEV 유사도(시점 프록시). uint8 RGB 배열."""
    def gray(x):
        return x.mean(axis=-1)
    return {
        "ssim_gt": round(ssim_gray(gray(gen), gray(gt)), 4),
        "psnr_gt": round(psnr(gen, gt), 2),
        "edge_f1_gt": round(edge_f1(gen, gt), 4),
        "hist_corr_gt": round(hist_corr(gen, gt), 4),
        "ssim_bev": round(ssim_gray(gray(gen), gray(bev)), 4),
    }


def select_eval_pairs(pairs, n_town15=3, n_rain=3, n_train=1):
    """대표 쌍을 결정적으로 고른다: 그룹 내 id 정렬 후 균등 간격."""
    def pick(group, n):
        group = sorted(group, key=lambda p: p["id"])
        if n <= 0 or not group:
            return []
        if n == 1:
            return [group[len(group) // 2]]
        idx = [round(i * (len(group) - 1) / (n - 1)) for i in range(n)]
        return [group[i] for i in idx]
    town15 = [p for p in pairs if p["split"] == "eval"
              and p["map"] == "Town15"]
    rain = [p for p in pairs if p["split"] == "eval"
            and p["weather"] == "MidRainyNoon"]
    train = [p for p in pairs if p["split"] == "train"]
    return (pick(town15, n_town15) + pick(rain, n_rain)
            + pick(train, n_train))


def quantize_levels(arr, levels=4):
    """uint8 배열을 채널별 levels 단계(0..255 균등)로 양자화한다."""
    if levels < 2:
        raise ValueError("levels must be >= 2")
    step = 255.0 / (levels - 1)
    q = np.round(arr.astype(np.float32) / step) * step
    return np.clip(q, 0, 255).astype(np.uint8)


def median_blur_rgb(rgb, ksize=5):
    """RGB uint8 median blur. cv2가 있으면 쓰고 없으면 numpy 근사.

    경계 처리만 다를 뿐(cv2 reflect101 vs numpy reflect) 내부 값은
    동일하다. 단위 테스트는 cv2 없는 환경에서도 돈다.
    """
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("ksize must be odd")
    if ksize == 1:
        return rgb.copy()
    try:
        import cv2
        return cv2.medianBlur(rgb, ksize)
    except ImportError:
        pad = ksize // 2
        xp = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        win = np.lib.stride_tricks.sliding_window_view(
            xp, (ksize, ksize), axis=(0, 1))
        return np.median(win, axis=(-1, -2)).astype(np.uint8)


def make_color_condition(bev_rgb, canny_rgb, median_ksize=5, levels=4):
    """색 조건 이미지: BEV RGB median blur + 채널별 양자화 후
    canny 엣지(어느 채널이든 >0)를 흰색으로 오버레이한다.

    canny만으로는 차량/도로/건물 구분과 색 정체성이 없다는 가설의
    조건 종류 비교용(2026-12-17). 입력/출력 모두 uint8 HxWx3.
    """
    if bev_rgb.shape != canny_rgb.shape or bev_rgb.ndim != 3:
        raise ValueError("shape mismatch")
    base = quantize_levels(median_blur_rgb(bev_rgb, median_ksize), levels)
    edge = np.any(canny_rgb > 0, axis=-1)
    base[edge] = 255
    return base


def residual_shapes(res=TRAIN_RES):
    """SDXL U-Net down/mid 잔차 shape 목록 (latent 해상도 기준).

    실제 ControlNet 출력으로 확인한 형태다: 블록마다 resnet 2개 +
    downsample 1개(마지막 블록은 resnet 2개), 채널 320/640/1280.
    """
    w, h = res[0] // 8, res[1] // 8
    shapes = ([(320, h, w)] * 3 + [(320, h // 2, w // 2)]
              + [(640, h // 2, w // 2)] * 2 + [(640, h // 4, w // 4)]
              + [(1280, h // 4, w // 4)] * 2)
    return shapes, (1280, h // 4, w // 4)


# ---------- 공통 ----------

def _load_manifest(dataset):
    with open(os.path.join(dataset, "manifest.json")) as f:
        return json.load(f)["pairs"]


def _time_ids(res, device, dtype):
    import torch
    return torch.tensor([[res[1], res[0], 0, 0, res[1], res[0]]],
                        device=device, dtype=dtype)


def _encode_prompts(model, prompts, device="cuda"):
    """프롬프트별 (text_emb, pooled) 임베딩. SDXL 이중 텍스트 인코더."""
    import torch
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, \
        CLIPTokenizer
    tok1 = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
    tok2 = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer_2")
    enc1 = CLIPTextModel.from_pretrained(
        model, subfolder="text_encoder", torch_dtype=torch.float16,
        variant="fp16").to(device).eval()
    enc2 = CLIPTextModelWithProjection.from_pretrained(
        model, subfolder="text_encoder_2", torch_dtype=torch.float16,
        variant="fp16").to(device).eval()
    out = {}
    with torch.no_grad():
        for prompt in prompts:
            ids1 = tok1(prompt, padding="max_length",
                        max_length=tok1.model_max_length, truncation=True,
                        return_tensors="pt").input_ids.to(device)
            ids2 = tok2(prompt, padding="max_length",
                        max_length=tok2.model_max_length, truncation=True,
                        return_tensors="pt").input_ids.to(device)
            h1 = enc1(ids1, output_hidden_states=True).hidden_states[-2]
            o2 = enc2(ids2, output_hidden_states=True)
            h2 = o2.hidden_states[-2]
            emb = torch.cat([h1, h2], dim=-1).cpu()
            pooled = o2.text_embeds.cpu()
            out[prompt] = (emb, pooled)
    del enc1, enc2
    torch.cuda.empty_cache()
    return out


# ---------- cache ----------

def cmd_cache(args):
    import torch
    from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    pairs = [p for p in _load_manifest(args.dataset)
             if p["split"] == "train"]
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    os.makedirs(args.out, exist_ok=True)
    prompts = sorted({p["prompt"] for p in pairs})
    print(f"train pairs={len(pairs)} prompts={len(prompts)} "
          f"combos/pair={args.combos}", flush=True)

    text_emb = _encode_prompts(args.model, prompts)
    torch.save(text_emb, os.path.join(args.out, "text_emb.pt"))
    print(f"text emb done {time.time()-t_start:.1f}s", flush=True)

    # VAE latent (GT). SDXL VAE는 fp16에서 overflow로 NaN이 나므로
    # (벤치에서 확인) fp32로 인코딩한다. 추론 파이프라인도 VAE를
    # upcast한다(force_upcast).
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    latents = []
    with torch.no_grad():
        for i in range(0, len(pairs), 8):
            imgs = []
            for p in pairs[i:i + 8]:
                img = Image.open(os.path.join(args.dataset, p["gt"])) \
                    .convert("RGB").resize(TRAIN_RES, Image.LANCZOS)
                arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            batch = torch.stack(imgs).cuda()
            lat = vae.encode(batch).latent_dist.mean \
                * vae.config.scaling_factor
            assert torch.isfinite(lat).all(), "VAE latent NaN/Inf"
            latents.append(lat.half().cpu())
    latents = torch.cat(latents)
    torch.save(latents, os.path.join(args.out, "latents.pt"))
    del vae
    torch.cuda.empty_cache()
    print(f"latents {tuple(latents.shape)} {time.time()-t_start:.1f}s",
          flush=True)

    # ControlNet 잔차 사전 계산
    scheduler = DDPMScheduler.from_pretrained(args.model,
                                             subfolder="scheduler")
    alphas = scheduler.alphas_cumprod  # CPU float32
    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16,
        variant="fp16").cuda().eval()
    for p_ in controlnet.parameters():
        p_.requires_grad_(False)

    rng = np.random.default_rng(args.seed)
    examples = []
    for idx, p in enumerate(pairs):
        for t in stratified_timesteps(args.combos, rng):
            examples.append({"pair_idx": idx, "t": t})
    print(f"examples={len(examples)}", flush=True)

    canny_cache = {}

    def canny_tensor(pair_idx):
        if pair_idx not in canny_cache:
            img = Image.open(os.path.join(
                args.dataset, pairs[pair_idx]["canny"])) \
                .convert("RGB").resize(TRAIN_RES, Image.LANCZOS)
            arr = np.asarray(img).astype(np.float32) / 255.0
            canny_cache[pair_idx] = torch.from_numpy(arr).permute(2, 0, 1)
        return canny_cache[pair_idx]

    gen = torch.Generator().manual_seed(args.seed)
    t_cn = time.time()
    with torch.no_grad():
        for s in range(0, len(examples), args.batch):
            chunk = examples[s:s + args.batch]
            noises, noisy, conds, embs, pooleds, tids, ts = \
                [], [], [], [], [], [], []
            for ex in chunk:
                noise = torch.randn(latents.shape[1:], generator=gen)
                ac = alphas[ex["t"]]
                noisy_lat = (ac.sqrt() * latents[ex["pair_idx"]].float()
                             + (1 - ac).sqrt() * noise)
                noises.append(noise.half())
                noisy.append(noisy_lat.half())
                conds.append(canny_tensor(ex["pair_idx"]).half())
                emb, pooled = text_emb[pairs[ex["pair_idx"]]["prompt"]]
                embs.append(emb[0])
                pooleds.append(pooled[0])
                tids.append(_time_ids(TRAIN_RES, "cpu", torch.float16)[0])
                ts.append(ex["t"])
            down, mid = controlnet(
                torch.stack(noisy).cuda(),
                torch.tensor(ts, device="cuda"),
                encoder_hidden_states=torch.stack(embs).cuda(),
                controlnet_cond=torch.stack(conds).cuda(),
                conditioning_scale=COND_SCALE,
                added_cond_kwargs={
                    "text_embeds": torch.stack(pooleds).cuda(),
                    "time_ids": torch.stack(tids).cuda()},
                return_dict=False)
            assert all(torch.isfinite(d).all() for d in down) \
                and torch.isfinite(mid).all(), "ControlNet residual NaN/Inf"
            down = [d.cpu() for d in down]
            mid = mid.cpu()
            for j, ex in enumerate(chunk):
                # clone 필수: 배치 텐서의 view를 그대로 저장하면
                # torch.save가 전체 storage(배치 전체)를 저장한다
                torch.save(
                    {"pair_idx": ex["pair_idx"], "t": ex["t"],
                     "noise": noises[j].clone(),
                     "down": [d[j].clone() for d in down],
                     "mid": mid[j].clone()},
                    os.path.join(args.out, f"ex_{s+j:06d}.pt"))
            if (s // args.batch) % 20 == 0:
                el = time.time() - t_cn
                print(f"cache {s+len(chunk)}/{len(examples)} "
                      f"{el:.1f}s ({el/max(s+len(chunk),1):.2f}s/ex)",
                      flush=True)
    meta = {"pairs": [{"id": p["id"], "prompt": p["prompt"]}
                      for p in pairs],
            "combos": args.combos, "res": TRAIN_RES,
            "cond_scale": COND_SCALE, "seed": args.seed,
            "n_examples": len(examples),
            "cache_s": round(time.time() - t_start, 1),
            "peak_vram_mib": round(
                torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("n_examples", "cache_s", "peak_vram_mib")}))
    return meta


# ---------- train ----------

def _make_lora_unet(model, rank=LORA_RANK, alpha=LORA_ALPHA):
    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    unet = UNet2DConditionModel.from_pretrained(
        model, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    for p_ in unet.parameters():
        p_.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=alpha,
                     target_modules=LORA_TARGETS)
    unet = get_peft_model(unet, cfg)
    # LoRA 파라미터만 fp32로 올려 Adam 안정성 확보 (forward는 autocast)
    for name, p_ in unet.named_parameters():
        if "lora_" in name:
            p_.data = p_.data.float()
            p_.requires_grad_(True)
    return unet


def cmd_train(args):
    import torch
    from diffusers import DDPMScheduler
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(args.cache, "meta.json")) as f:
        meta = json.load(f)
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    n_ex = meta["n_examples"]
    total_steps = args.max_steps or (n_ex * args.epochs // args.batch)
    print(f"examples={n_ex} batch={args.batch} total_steps={total_steps}",
          flush=True)

    unet = _make_lora_unet(args.model, args.rank, args.alpha)
    if args.checkpointing:
        unet.enable_gradient_checkpointing()
    trainable = [p_ for p_ in unet.parameters() if p_.requires_grad]
    n_train = sum(p_.numel() for p_ in trainable)
    print(f"trainable params={n_train} "
          f"({n_train/1e6:.1f}M) modules="
          f"{sum(1 for n,_ in unet.named_modules() if 'lora' in n.lower())}",
          flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0,
                            betas=(0.9, 0.999), eps=1e-8)
    scheduler = DDPMScheduler.from_pretrained(args.model,
                                              subfolder="scheduler")
    alphas = scheduler.alphas_cumprod.cuda()
    rng = np.random.default_rng(args.seed)
    order = []
    for _ in range(args.epochs):
        order += list(rng.permutation(n_ex))
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    log_f = open(log_path, "w")
    losses, step, ptr = [], 0, 0
    unet.train()
    while step < total_steps:
        idxs = order[ptr:ptr + args.batch]
        ptr += args.batch
        if len(idxs) < args.batch:
            break
        exs = [torch.load(os.path.join(args.cache, f"ex_{i:06d}.pt"))
               for i in idxs]
        noise = torch.stack([e["noise"] for e in exs]).cuda()
        lat = torch.stack([latents[e["pair_idx"]] for e in exs]).cuda()
        ts = torch.tensor([e["t"] for e in exs], device="cuda")
        ac = alphas[ts].view(-1, 1, 1, 1)
        noisy = (ac.sqrt() * lat.float()
                 + (1 - ac).sqrt() * noise.float()).half()
        embs = torch.stack(
            [text_emb[meta["pairs"][e["pair_idx"]]["prompt"]][0][0]
             for e in exs]).cuda()
        pooled = torch.stack(
            [text_emb[meta["pairs"][e["pair_idx"]]["prompt"]][1][0]
             for e in exs]).cuda()
        tids = _time_ids(TRAIN_RES, "cuda", torch.float16) \
            .repeat(args.batch, 1)
        down = [torch.stack([e["down"][k] for e in exs]).cuda()
                for k in range(len(exs[0]["down"]))]
        mid = torch.stack([e["mid"] for e in exs]).cuda()
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(step, total_steps, args.warmup)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, ts, encoder_hidden_states=embs,
                        added_cond_kwargs={"text_embeds": pooled,
                                           "time_ids": tids},
                        down_block_additional_residuals=down,
                        mid_block_additional_residual=mid).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        log_f.write(json.dumps(
            {"step": step, "loss": round(loss.item(), 5),
             "lr": opt.param_groups[0]["lr"],
             "elapsed_s": round(time.time() - t_start, 1)}) + "\n")
        if step % 20 == 0 or step == total_steps - 1:
            recent = losses[-20:]
            print(f"step {step}/{total_steps} loss {loss.item():.4f} "
                  f"avg20 {np.mean(recent):.4f} "
                  f"{time.time()-t_start:.0f}s "
                  f"peak {torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True)
            log_f.flush()
        step += 1
        if args.save_every and step % args.save_every == 0 \
                and step < total_steps:
            ck = os.path.join(args.out, f"checkpoint-{step}")
            unet.save_pretrained(ck)
            print(f"saved {ck}", flush=True)
    final = os.path.join(args.out, "lora-final")
    unet.save_pretrained(final)
    log_f.close()
    summary = {
        "steps": step, "batch": args.batch, "rank": args.rank,
        "alpha": args.alpha, "lr": args.lr, "warmup": args.warmup,
        "res": TRAIN_RES, "cond_scale": COND_SCALE,
        "checkpointing": args.checkpointing,
        "trainable_params": n_train,
        "loss_first20": round(float(np.mean(losses[:20])), 4),
        "loss_last20": round(float(np.mean(losses[-20:])), 4),
        "elapsed_s": round(time.time() - t_start, 1),
        "sec_per_step": round((time.time() - t_start) / max(step, 1), 2),
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2),
        "checkpoint": final}
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    return summary


# ---------- condcolor 데이터셋 ----------

def cmd_condcolor(args):
    """기존 데이터셋에서 색 조건 데이터셋을 만든다.

    bev/gt는 원본 디렉터리 symlink, canny 경로는 condcolor/ 아래
    새 조건 이미지로 교체한 manifest를 쓴다. 원본은 건드리지 않는다.
    """
    with open(os.path.join(args.dataset, "manifest.json")) as f:
        manifest = json.load(f)
    pairs = manifest["pairs"]
    src_abs = os.path.abspath(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    for split in sorted({p["split"] for p in pairs}):
        os.makedirs(os.path.join(args.out, split, "condcolor"),
                    exist_ok=True)
        for kind in ("bev", "gt"):
            link = os.path.join(args.out, split, kind)
            target = os.path.join(src_abs, split, kind)
            if os.path.islink(link):
                os.unlink(link)
            if not os.path.exists(link):
                os.symlink(target, link)
    for i, p in enumerate(pairs):
        bev = np.asarray(Image.open(
            os.path.join(args.dataset, p["bev"])).convert("RGB"))
        canny = np.asarray(Image.open(
            os.path.join(args.dataset, p["canny"])).convert("RGB"))
        cond = make_color_condition(bev, canny, args.median_ksize,
                                    args.levels)
        rel = os.path.join(p["split"], "condcolor",
                           os.path.basename(p["canny"]))
        Image.fromarray(cond).save(os.path.join(args.out, rel))
        p["canny"] = rel
        if i % 100 == 0:
            print(f"condcolor {i}/{len(pairs)}", flush=True)
    manifest["condition"] = {
        "kind": "bev_rgb_median_quantize_plus_canny_white_overlay",
        "median_ksize": args.median_ksize, "levels": args.levels,
        "source_dataset": os.path.basename(src_abs)}
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps({"pairs": len(pairs), "out": args.out}))
    return manifest


# ---------- eval ----------

def cmd_eval(args):
    import torch
    from diffusers import ControlNetModel, \
        StableDiffusionXLControlNetPipeline
    from peft import LoraConfig, get_peft_model, \
        set_peft_model_state_dict
    from safetensors.torch import load_file
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    pairs_all = _load_manifest(args.dataset)
    if args.pair_ids:
        want = args.pair_ids.split(",")
        by_id = {p["id"]: p for p in pairs_all}
        pairs = [by_id[i] for i in want]
    else:
        pairs = select_eval_pairs(pairs_all, args.n_town15, args.n_rain,
                                  args.n_train)
    os.makedirs(args.out, exist_ok=True)
    print("eval pairs:", [p["id"] for p in pairs], flush=True)

    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        args.model, controlnet=controlnet, torch_dtype=torch.float16,
        variant="fp16")
    if args.lora:
        cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha,
                         target_modules=LORA_TARGETS)
        pipe.unet = get_peft_model(pipe.unet, cfg)
        sd = load_file(os.path.join(args.lora, "adapter_model.safetensors"))
        set_peft_model_state_dict(pipe.unet, sd)
        pipe.unet = pipe.unet.half()
        print(f"lora loaded {args.lora}", flush=True)
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()

    def generate(pair, use_lora):
        canny = Image.open(os.path.join(args.dataset, pair["canny"])) \
            .convert("RGB").resize(INFER_RES)
        gen = torch.Generator("cuda").manual_seed(args.seed)
        kw = dict(prompt=pair["prompt"], negative_prompt=NEGATIVE,
                  image=canny, num_inference_steps=args.steps,
                  guidance_scale=7.0,
                  controlnet_conditioning_scale=args.cond_scale,
                  generator=gen, width=INFER_RES[0], height=INFER_RES[1])
        if args.lora and not use_lora:
            with pipe.unet.disable_adapter():
                return pipe(**kw).images[0]
        return pipe(**kw).images[0]

    results = []
    for pair in pairs:
        gt = Image.open(os.path.join(args.dataset, pair["gt"])) \
            .convert("RGB").resize(INFER_RES)
        bev = Image.open(os.path.join(args.dataset, pair["bev"])) \
            .convert("RGB").resize(INFER_RES)
        gt.save(os.path.join(args.out, f"{pair['id']}_gt.png"))
        bev.save(os.path.join(args.out, f"{pair['id']}_bev.png"))
        row = {"id": pair["id"], "split": pair["split"],
               "map": pair["map"], "weather": pair["weather"]}
        for tag, use_lora in (("before", False), ("after", True)):
            if tag == "after" and not args.lora:
                continue
            if tag == "before" and args.after_only:
                continue
            t0 = time.time()
            img = generate(pair, use_lora)
            img.save(os.path.join(args.out, f"{pair['id']}_{tag}.png"))
            row[tag] = image_metrics(np.asarray(img), np.asarray(gt),
                                     np.asarray(bev))
            row[tag]["infer_s"] = round(time.time() - t0, 1)
            print(pair["id"], tag, row[tag], flush=True)
        results.append(row)
    out = {"pairs": results, "steps": args.steps, "seed": args.seed,
           "cond_scale": args.cond_scale, "after_only": args.after_only,
           "lora": args.lora,
           "elapsed_s": round(time.time() - t_start, 1),
           "peak_vram_mib": round(
               torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({"elapsed_s": out["elapsed_s"],
                      "peak_vram_mib": out["peak_vram_mib"]}))
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--dataset", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--controlnet", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--combos", type=int, default=4)
    c.add_argument("--batch", type=int, default=4)
    c.add_argument("--max-pairs", type=int, default=0)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(fn=cmd_cache)
    t = sub.add_parser("train")
    t.add_argument("--cache", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--rank", type=int, default=LORA_RANK)
    t.add_argument("--alpha", type=int, default=LORA_ALPHA)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--batch", type=int, default=1)
    t.add_argument("--warmup", type=int, default=50)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--save-every", type=int, default=0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--checkpointing", action="store_true", default=True)
    t.add_argument("--no-checkpointing", dest="checkpointing",
                   action="store_false")
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--dataset", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--controlnet", required=True)
    e.add_argument("--lora", default="")
    e.add_argument("--out", required=True)
    e.add_argument("--pair-ids", default="")
    e.add_argument("--n-town15", type=int, default=3)
    e.add_argument("--n-rain", type=int, default=3)
    e.add_argument("--n-train", type=int, default=1)
    e.add_argument("--rank", type=int, default=LORA_RANK)
    e.add_argument("--alpha", type=int, default=LORA_ALPHA)
    e.add_argument("--steps", type=int, default=20)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--cond-scale", type=float, default=EVAL_COND_SCALE,
                   help="ControlNet conditioning scale "
                        "(기본 0.6, B안 확정 기본값)")
    e.add_argument("--after-only", action="store_true",
                   help="before(adapter 비활성) 생성을 건너뛴다")
    e.set_defaults(fn=cmd_eval)
    d = sub.add_parser("condcolor")
    d.add_argument("--dataset", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--median-ksize", type=int, default=5)
    d.add_argument("--levels", type=int, default=4)
    d.set_defaults(fn=cmd_condcolor)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
