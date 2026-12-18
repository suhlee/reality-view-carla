#!/usr/bin/env python3
"""C안: DINOv2 특징 BEV 숫자를 직접 받는 조건 인코더 학습 (2026-12-18).

배경: 색 조건(SSIM 0.377), A 특징을 RGB 그림으로 렌더링해 동결
canny ControlNet에 넣은 조건(0.371), 데이터 확대(0.376),
rank/학습률 조정 전부 옛 canny LoRA(0.416)를 못 넘었다. 실패
패턴은 조건 전달 방식이다. C안은 전달 방식을 바꾼다:

- 조건 입력: A안 특징 BEV(±15m, 0.25m, PCA64) 숫자 그대로
  + 관측 가중치 1채널 + canny 1채널(기하 가이드 유지) = 66채널.
  그림으로 렌더링하지 않는다.
- 조건 인코더: T2I-Adapter식 다중 스케일 conv 인코더를 새로
  학습한다. 출력은 SDXL U-Net down/mid 잔차와 같은 shape의
  잔차 목록이고, 헤드는 zero-conv 초기화라 학습 시작점은
  "조건 없음"이다.
- 생성기: SDXL U-Net 동결 + LoRA r16(옛 레시피와 동일)을
  조건 인코더와 함께 학습한다. 동결 ControlNet은 쓰지 않는다.
- 학습: train 451쌍, 3,608스텝(8 epoch), timestep/noise는
  스텝마다 새로 샘플링한다(잔차 캐시 26G 불필요, 디스크 절약).
  LoRA lr2e-4, 인코더 lr5e-4, warmup100, cosine.
- 평가: 같은 대표 7쌍 + 확대 15쌍, seed0, 20스텝, guidance7.
  cond-scale은 잔차 배율로 0.6/1.0을 비교한다.

단계:
1. prep (venv-da3): a-feat-cache의 뷰 기록으로 쌍별 특징 BEV를
   만들어 fp16 memmap으로 저장한다. canny 채널도 함께 저장.
2. cache (venv-sdxl): 텍스트 임베딩 + GT latent만 캐시(수 MB).
3. train (venv-sdxl): 조건 인코더 + LoRA 공동 학습.
4. eval (venv-sdxl): 수동 디노이징 루프로 잔차 주입 추론.

CARLA와 동시 실행 금지 (순차 실행 원칙).
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from sdxl_lora_train import (INFER_RES, LORA_ALPHA, LORA_RANK,
                             LORA_TARGETS, NEGATIVE, TRAIN_RES,
                             image_metrics, lr_factor,
                             select_eval_pairs)

FEAT_DIM = 64
COND_CHANNELS = FEAT_DIM + 2      # 특징64 + 가중치 + canny
# 조건 입력 해상도: 정사각 BEV를 기존 조건 이미지와 같은 방식으로
# 16:9로 늘려 latent(64x36)의 2배 해상도에서 시작한다.
COND_H, COND_W = 72, 128


# ---------- 순수 함수 (단위 테스트 대상) ----------

def residual_shapes_for(latent_h, latent_w):
    """latent 해상도 기준 U-Net down/mid 잔차 shape 목록."""
    h, w = latent_h, latent_w
    # U-Net downsample은 stride2 conv라 ceil 나눗셈 (54->27->14)
    h2, w2 = -(-h // 2), -(-w // 2)
    h4, w4 = -(-h2 // 2), -(-w2 // 2)
    shapes = ([(320, h, w)] * 3 + [(320, h2, w2)]
              + [(640, h2, w2)] * 2 + [(640, h4, w4)]
              + [(1280, h4, w4)] * 2)
    return shapes, (1280, h4, w4)


def normalize_feat(feat, mean, std):
    """특징 BEV 채널별 표준화 (train 쌍 통계 기준)."""
    return (feat - mean) / np.maximum(std, 1e-6)


# ---------- 조건 인코더 ----------

def build_encoder(in_ch=COND_CHANNELS):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        # 병목 블록: 8GiB에서 fp32 파라미터+Adam 상태를 감당하려면
        # 풀 3x3 블록(인코더 약 90M)은 OOM이라 1/4 병목을 쓴다.
        def __init__(self, ch):
            super().__init__()
            mid = ch // 4
            self.norm1 = nn.GroupNorm(8, ch)
            self.conv1 = nn.Conv2d(ch, mid, 1)
            self.norm2 = nn.GroupNorm(8, mid)
            self.conv2 = nn.Conv2d(mid, mid, 3, padding=1)
            self.norm3 = nn.GroupNorm(8, mid)
            self.conv3 = nn.Conv2d(mid, ch, 1)

        def forward(self, x):
            h = self.conv1(F.silu(self.norm1(x)))
            h = self.conv2(F.silu(self.norm2(h)))
            h = self.conv3(F.silu(self.norm3(h)))
            return x + h

    def zero_conv(ch):
        m = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
        return m

    class CondEncoder(nn.Module):
        """66채널 조건 -> U-Net 잔차 목록 (T2I-Adapter식)."""

        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(in_ch, 320, 3, stride=2, padding=1)
            self.s0 = nn.Sequential(ResBlock(320), ResBlock(320))
            self.down1 = nn.Conv2d(320, 640, 3, stride=2, padding=1)
            self.s1 = nn.Sequential(ResBlock(640), ResBlock(640))
            self.down2 = nn.Conv2d(640, 1280, 3, stride=2, padding=1)
            self.s2 = nn.Sequential(ResBlock(1280), ResBlock(1280))
            self.heads0 = nn.ModuleList([zero_conv(320)
                                         for _ in range(3)])
            self.head_d0 = zero_conv(320)
            self.heads1 = nn.ModuleList([zero_conv(640)
                                         for _ in range(2)])
            self.head_d1 = zero_conv(640)
            self.heads2 = nn.ModuleList([zero_conv(1280)
                                         for _ in range(2)])
            self.head_mid = zero_conv(1280)

        def forward(self, x, scale=1.0):
            # x: (B,66,72,128) -> s0 (B,320,36,64) = latent 해상도
            s0 = self.s0(self.stem(x))
            s1_in = self.down1(s0)          # (B,640,18,32)
            s1 = self.s1(s1_in)
            s2_in = self.down2(s1)          # (B,1280,9,16)
            s2 = self.s2(s2_in)
            down = [h(s0) for h in self.heads0]
            down.append(self.head_d0(
                F.avg_pool2d(s0, 2)))
            down += [h(s1) for h in self.heads1]
            down.append(self.head_d1(F.avg_pool2d(s1, 2)))
            down += [h(s2) for h in self.heads2]
            mid = self.head_mid(s2)
            if scale != 1.0:
                down = [d * scale for d in down]
                mid = mid * scale
            return down, mid

    return CondEncoder()


# ---------- prep: 특징 BEV memmap ----------

def cmd_prep(args):
    """a-feat-cache 뷰 기록 -> 쌍별 특징 BEV + canny 채널 저장."""
    from a_feature_cond import (WEIGHT_THRESH, load_records,
                                pca_basis_from_cov)
    from dinov2_lss import PCA_DIM, build_bev_modes
    t_start = time.time()
    with open(os.path.join(args.dataset, "manifest.json")) as f:
        pairs = json.load(f)["pairs"]
    basis = np.load(os.path.join(args.feat_cache, "pca64_basis.npz"))
    mean64, comps64, vals = pca_basis_from_cov(
        basis["cov"], basis["mean"], PCA_DIM)
    os.makedirs(args.out, exist_ok=True)
    n = len(pairs)
    feats = np.memmap(os.path.join(args.out, "bev_feat.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, 120, 120, FEAT_DIM))
    weights = np.memmap(os.path.join(args.out, "bev_weight.f16"),
                        dtype=np.float16, mode="w+", shape=(n, 120, 120))
    canny = np.memmap(os.path.join(args.out, "canny.u8"),
                      dtype=np.uint8, mode="w+", shape=(n, 432, 768))
    coverage = []
    for i, p in enumerate(pairs):
        records = load_records(os.path.join(
            args.feat_cache, f"{p['id']}.npz"))
        for r in records:
            r["feat64"] = ((r["feat"] - mean64) @ comps64.T).astype(
                np.float32)
        feat, weight = build_bev_modes(records)["da3_gauss"]
        feats[i] = feat.astype(np.float16)
        weights[i] = weight.astype(np.float16)
        coverage.append(float((weight > WEIGHT_THRESH).mean()))
        c = np.asarray(Image.open(os.path.join(
            args.dataset, p["canny"])).convert("L"))
        canny[i] = (c > 0).astype(np.uint8) * 255
        if (i + 1) % 100 == 0:
            print(f"prep {i+1}/{n} {time.time()-t_start:.0f}s",
                  flush=True)
    feats.flush(); weights.flush(); canny.flush()
    # 채널 표준화 통계: train 쌍 관측 셀 표본
    rng = np.random.default_rng(0)
    samples = []
    for i, p in enumerate(pairs):
        if p["split"] != "train":
            continue
        w = np.asarray(weights[i], dtype=np.float32)
        cells = np.asarray(feats[i], dtype=np.float32)[
            w > WEIGHT_THRESH]
        idx = rng.choice(len(cells), size=min(2000, len(cells)),
                         replace=False)
        samples.append(cells[idx])
    samples = np.concatenate(samples, axis=0)
    meta = {"pairs": [{"id": p["id"], "split": p["split"],
                       "prompt": p["prompt"]} for p in pairs],
            "feat_mean": samples.mean(axis=0).tolist(),
            "feat_std": samples.std(axis=0).tolist(),
            "coverage_mean": round(float(np.mean(coverage)), 4),
            "pca64_var_ratio": round(
                float(vals[:PCA_DIM].sum() / vals.sum()), 4),
            "elapsed_s": round(time.time() - t_start, 1)}
    with open(os.path.join(args.out, "prep_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("coverage_mean", "pca64_var_ratio",
                       "elapsed_s")}))
    return meta


def load_cond(prep_dir, idx, mean, std):
    """쌍 하나의 조건 텐서 재료 (numpy): (66,72,128) float32."""
    import torch
    import torch.nn.functional as F
    with open(os.path.join(prep_dir, "prep_meta.json")) as f:
        n = len(json.load(f)["pairs"])
    feats = np.memmap(os.path.join(prep_dir, "bev_feat.f16"),
                      dtype=np.float16, mode="r",
                      shape=(n, 120, 120, FEAT_DIM))
    weights = np.memmap(os.path.join(prep_dir, "bev_weight.f16"),
                        dtype=np.float16, mode="r", shape=(n, 120, 120))
    canny = np.memmap(os.path.join(prep_dir, "canny.u8"),
                      dtype=np.uint8, mode="r", shape=(n, 432, 768))
    feat = normalize_feat(np.asarray(feats[idx], dtype=np.float32),
                          mean, std)
    w = np.asarray(weights[idx], dtype=np.float32)
    w = np.clip(w, 0, 1)[..., None]
    x = np.concatenate([feat, w], axis=-1)          # 120x120x65
    x = torch.from_numpy(x).permute(2, 0, 1)[None]
    x = F.interpolate(x, size=(COND_H, COND_W), mode="bilinear",
                      align_corners=False)[0]
    c = torch.from_numpy(np.asarray(canny[idx], dtype=np.float32)
                         / 255.0)[None, None]
    c = F.interpolate(c, size=(COND_H, COND_W), mode="area")[0]
    return torch.cat([x, c], dim=0).numpy()


# ---------- cache: 텍스트 + latent만 ----------

def cmd_cache(args):
    import torch
    from diffusers import AutoencoderKL
    from sdxl_lora_train import _encode_prompts, _load_manifest
    t_start = time.time()
    pairs = _load_manifest(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    prompts = sorted({p["prompt"] for p in pairs} | {NEGATIVE})
    text_emb = _encode_prompts(args.model, prompts)
    torch.save(text_emb, os.path.join(args.out, "text_emb.pt"))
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
            lat = vae.encode(torch.stack(imgs).cuda()) \
                .latent_dist.mean * vae.config.scaling_factor
            assert torch.isfinite(lat).all()
            latents.append(lat.half().cpu())
    latents = torch.cat(latents)
    torch.save(latents, os.path.join(args.out, "latents.pt"))
    meta = {"pairs": [{"id": p["id"], "split": p["split"],
                       "prompt": p["prompt"]} for p in pairs],
            "elapsed_s": round(time.time() - t_start, 1)}
    with open(os.path.join(args.out, "cache_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({"latents": list(latents.shape),
                      "elapsed_s": meta["elapsed_s"]}))
    return meta


# ---------- train ----------

def cmd_train(args):
    import torch
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from sdxl_lora_train import _time_ids
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(args.prep, "prep_meta.json")) as f:
        prep_meta = json.load(f)
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    train_idx = [i for i, p in enumerate(prep_meta["pairs"])
                 if p["split"] == "train"]
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    # 조건 텐서 사전 로드 (451 x 66 x 72 x 128 fp16 약 0.55GB RAM)
    conds = {i: load_cond(args.prep, i, mean, std).astype(np.float16)
             for i in train_idx}
    print(f"train pairs={len(train_idx)} conds loaded "
          f"{time.time()-t_start:.0f}s", flush=True)

    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    for p_ in unet.parameters():
        p_.requires_grad_(False)
    unet = get_peft_model(unet, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS))
    for name, p_ in unet.named_parameters():
        if "lora_" in name:
            p_.data = p_.data.float()
            p_.requires_grad_(True)
    unet.enable_gradient_checkpointing()
    encoder = build_encoder().cuda().float()
    lora_params = [p_ for p_ in unet.parameters() if p_.requires_grad]
    enc_params = list(encoder.parameters())
    print(f"lora {sum(p.numel() for p in lora_params)/1e6:.1f}M "
          f"encoder {sum(p.numel() for p in enc_params)/1e6:.1f}M",
          flush=True)
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora},
        {"params": enc_params, "lr": args.lr_enc}],
        weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    scheduler = DDPMScheduler.from_pretrained(
        args.model, subfolder="scheduler")
    alphas = scheduler.alphas_cumprod.cuda()
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator("cuda").manual_seed(args.seed)
    total_steps = args.steps
    order = []
    while len(order) < total_steps:
        order += list(rng.permutation(train_idx))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    losses = []
    unet.train(); encoder.train()
    for step in range(total_steps):
        idx = int(order[step])
        prompt = prep_meta["pairs"][idx]["prompt"]
        emb, pooled = text_emb[prompt]
        t = int(rng.integers(0, 1000))
        noise = torch.randn(latents.shape[1:], generator=gen,
                            device="cuda")
        ac = alphas[t]
        noisy = (ac.sqrt() * latents[idx].cuda().float()
                 + (1 - ac).sqrt() * noise)[None].half()
        cond = torch.from_numpy(
            conds[idx].astype(np.float32))[None].cuda()
        for g, base in zip(opt.param_groups,
                           (args.lr_lora, args.lr_enc)):
            g["lr"] = base * lr_factor(step, total_steps, args.warmup)
        with torch.autocast("cuda", dtype=torch.float16):
            down, mid = encoder(cond)
            pred = unet(
                noisy, torch.tensor([t], device="cuda"),
                encoder_hidden_states=emb.cuda(),
                added_cond_kwargs={
                    "text_embeds": pooled.cuda(),
                    "time_ids": _time_ids(TRAIN_RES, "cuda",
                                          torch.float16)},
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid).sample
        loss = torch.nn.functional.mse_loss(pred.float(),
                                            noise[None].float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params + enc_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        log_f.write(json.dumps(
            {"step": step, "loss": round(loss.item(), 5),
             "elapsed_s": round(time.time() - t_start, 1)}) + "\n")
        if step % 100 == 0 or step == total_steps - 1:
            print(f"step {step}/{total_steps} loss {loss.item():.4f} "
                  f"avg100 {np.mean(losses[-100:]):.4f} "
                  f"{time.time()-t_start:.0f}s peak "
                  f"{torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True)
            log_f.flush()
    unet.save_pretrained(os.path.join(args.out, "lora-final"))
    torch.save(encoder.state_dict(),
               os.path.join(args.out, "cond_encoder.pt"))
    log_f.close()
    summary = {"steps": total_steps, "lr_lora": args.lr_lora,
               "lr_enc": args.lr_enc, "warmup": args.warmup,
               "train_pairs": len(train_idx),
               "encoder_params": sum(p.numel() for p in enc_params),
               "loss_first100": round(float(np.mean(losses[:100])), 4),
               "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "elapsed_s": round(time.time() - t_start, 1),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    return summary


# ---------- eval ----------

def cmd_eval(args):
    import torch
    from diffusers import (AutoencoderKL, EulerDiscreteScheduler,
                           UNet2DConditionModel)
    from peft import LoraConfig, get_peft_model, \
        set_peft_model_state_dict
    from safetensors.torch import load_file
    from sdxl_lora_train import _load_manifest, _time_ids
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    pairs_all = _load_manifest(args.dataset)
    if args.pair_ids:
        by_id = {p["id"]: p for p in pairs_all}
        pairs = [by_id[i] for i in args.pair_ids.split(",")]
    else:
        pairs = select_eval_pairs(pairs_all, args.n_town15,
                                  args.n_rain, args.n_train)
    with open(os.path.join(args.prep, "prep_meta.json")) as f:
        prep_meta = json.load(f)
    prep_idx = {p["id"]: i for i, p in enumerate(prep_meta["pairs"])}
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    os.makedirs(args.out, exist_ok=True)
    print("eval pairs:", [p["id"] for p in pairs], flush=True)

    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda().eval()
    unet = get_peft_model(unet, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS))
    sd = load_file(os.path.join(args.train_out, "lora-final",
                                "adapter_model.safetensors"))
    set_peft_model_state_dict(unet, sd)
    unet = unet.half().eval()
    encoder = build_encoder().cuda().float().eval()
    encoder.load_state_dict(torch.load(
        os.path.join(args.train_out, "cond_encoder.pt")))
    scheduler = EulerDiscreteScheduler.from_pretrained(
        args.model, subfolder="scheduler")
    # 추론 latent 96x54: 잔차 shape가 학습(64x36)과 다르므로
    # 인코더 출력을 latent 해상도에 맞게 보간한다.
    lat_h, lat_w = INFER_RES[1] // 8, INFER_RES[0] // 8
    shapes, mid_shape = residual_shapes_for(lat_h, lat_w)

    def resize_residuals(down, mid):
        import torch.nn.functional as F
        out = []
        for d, (c, h, w) in zip(down, shapes):
            out.append(F.interpolate(d.float(), size=(h, w),
                                     mode="bilinear",
                                     align_corners=False).half())
        mid = F.interpolate(mid.float(), size=mid_shape[1:],
                            mode="bilinear",
                            align_corners=False).half()
        return out, mid

    latents_out = {}
    with torch.no_grad():
        for pair in pairs:
            cond = torch.from_numpy(load_cond(
                args.prep, prep_idx[pair["id"]], mean, std)
                .astype(np.float32))[None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                down, mid = encoder(cond, scale=args.cond_scale)
            down, mid = resize_residuals(down, mid)
            emb_p, pooled_p = text_emb[pair["prompt"]]
            emb_n, pooled_n = text_emb[NEGATIVE]
            emb = torch.cat([emb_n, emb_p]).cuda()
            pooled = torch.cat([pooled_n, pooled_p]).cuda()
            tids = _time_ids(INFER_RES, "cuda", torch.float16) \
                .repeat(2, 1)
            scheduler.set_timesteps(args.steps, device="cuda")
            gen = torch.Generator("cuda").manual_seed(args.seed)
            lat = torch.randn((1, 4, lat_h, lat_w), generator=gen,
                              device="cuda", dtype=torch.float16) \
                * scheduler.init_noise_sigma
            for t in scheduler.timesteps:
                inp = scheduler.scale_model_input(
                    torch.cat([lat, lat]), t)
                down2 = [torch.cat([d, d]) for d in down]
                mid2 = torch.cat([mid, mid])
                pred = unet(
                    inp, t, encoder_hidden_states=emb,
                    added_cond_kwargs={"text_embeds": pooled,
                                       "time_ids": tids},
                    down_block_additional_residuals=down2,
                    mid_block_additional_residual=mid2).sample
                pred_n, pred_p = pred.chunk(2)
                pred = pred_n + args.guidance * (pred_p - pred_n)
                lat = scheduler.step(pred, t, lat).prev_sample
            latents_out[pair["id"]] = lat.cpu()
            print(pair["id"], "denoised",
                  f"{time.time()-t_start:.0f}s", flush=True)
    del unet, encoder
    torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    results = []
    with torch.no_grad():
        for pair in pairs:
            lat = latents_out[pair["id"]].cuda().float() \
                / vae.config.scaling_factor
            img = vae.decode(lat).sample[0]
            img = ((img.clamp(-1, 1) + 1) * 127.5) \
                .permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            gt = Image.open(os.path.join(args.dataset, pair["gt"])) \
                .convert("RGB").resize(INFER_RES)
            bev = Image.open(os.path.join(args.dataset, pair["bev"])) \
                .convert("RGB").resize(INFER_RES)
            Image.fromarray(img).save(os.path.join(
                args.out, f"{pair['id']}_after.png"))
            gt.save(os.path.join(args.out, f"{pair['id']}_gt.png"))
            bev.save(os.path.join(args.out, f"{pair['id']}_bev.png"))
            row = {"id": pair["id"], "split": pair["split"],
                   "map": pair["map"], "weather": pair["weather"],
                   "after": image_metrics(img, np.asarray(gt),
                                          np.asarray(bev))}
            print(pair["id"], row["after"], flush=True)
            results.append(row)
    out = {"pairs": results, "steps": args.steps, "seed": args.seed,
           "cond_scale": args.cond_scale, "guidance": args.guidance,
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
    pr = sub.add_parser("prep")
    pr.add_argument("--dataset", required=True)
    pr.add_argument("--feat-cache", required=True)
    pr.add_argument("--out", required=True)
    pr.set_defaults(fn=cmd_prep)
    ca = sub.add_parser("cache")
    ca.add_argument("--dataset", required=True)
    ca.add_argument("--model", required=True)
    ca.add_argument("--out", required=True)
    ca.set_defaults(fn=cmd_cache)
    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cache", required=True)
    tr.add_argument("--model", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=3608)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--prep", required=True)
    ev.add_argument("--cache", required=True)
    ev.add_argument("--model", required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", default="")
    ev.add_argument("--n-town15", type=int, default=3)
    ev.add_argument("--n-rain", type=int, default=3)
    ev.add_argument("--n-train", type=int, default=1)
    ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--cond-scale", type=float, default=1.0)
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
