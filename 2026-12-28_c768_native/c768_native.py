#!/usr/bin/env python3
"""(깊이센서) 메인 C안 768x432 네이티브 학습 (2026-12-28, Lee 지시).

질문: 512x288로 학습한 C안은 512 생성에서만 조건이 먹히고
768 평가에서는 조건 이득이 약 0이었다(재검증 로그). 768 네이티브로
학습하면 768 평가에서도 조건이 먹히고 엣지 뭉개짐 상한(약 0.285)을
넘는가.

단일 변수 원칙: 기존 C직접 레시피(303쌍, 2,424스텝, LoRA r16
lr2e-4 + 조건 인코더 lr5e-4, warmup100, zero-conv 헤드, 사전학습
없음, seed0 고정)에서 해상도에 묶인 것만 바꾼다.
- GT latent: 512x288 -> 768x432 (VAE 인코딩, cache768 단계)
- 조건 텐서: 72x128 -> 108x192 (BEV stretch, canny area 동일 방식)
  인코더 stem stride2 출력이 54x96 = 768 latent와 네이티브 일치.
  인코더 가중치 shape는 동일(전합성곱).
- time_ids: 768x432.
- 잔차 shape 정합: head_d1 avg_pool(27->13)만 U-Net 기대값 14와
  달라 bilinear로 맞춘다. 나머지 잔차는 네이티브 shape 그대로다.
  (512에서는 전부 짝수라 이 보정이 없었다.)

8GiB 대책: gradient checkpointing(기존), 배치1(기존), U-Net fp16 +
autocast(기존), LoRA/인코더만 학습(기존), 캐시 latent 사용,
VAE는 캐시/디코드 구간에만 GPU 상주, expandable_segments.
시맨틱 GT 없음, 깊이센서 조건만. 에고 Model3 자산 데이터 그대로.
"""
import argparse
import json
import os
import statistics as st
import time

import numpy as np
from PIL import Image

from c_cond_encoder import FEAT_DIM, build_encoder, normalize_feat, \
    residual_shapes_for
from c_depth_cond import BEV_N, COND_CHANNELS
from c_reverify import agg
from sdxl_lora_train import (INFER_RES, LORA_ALPHA, LORA_RANK,
                             LORA_TARGETS, NEGATIVE, image_metrics,
                             lr_factor)

HOME = os.path.expanduser("~/carla-work")
MODEL = os.path.join(HOME, "sdxl-base-1.0")
RES768 = (768, 432)
COND768 = (108, 192)   # (H, W)
COND512 = (72, 128)


def load_cond_h(prep_dir, idx, mean, std, n_pairs, cond_hw):
    """조건 텐서 (68,H,W). c_reverify.load_cond2 stretch와 동일하되
    출력 해상도만 인자화."""
    import torch
    import torch.nn.functional as F
    ch, cw = cond_hw
    feats = np.memmap(os.path.join(prep_dir, "bev_feat.f16"),
                      dtype=np.float16, mode="r",
                      shape=(n_pairs, BEV_N, BEV_N, FEAT_DIM))
    weights = np.memmap(os.path.join(prep_dir, "bev_weight.f16"),
                        dtype=np.float16, mode="r",
                        shape=(n_pairs, BEV_N, BEV_N))
    extra = np.memmap(os.path.join(prep_dir, "bev_extra.f16"),
                      dtype=np.float16, mode="r",
                      shape=(n_pairs, BEV_N, BEV_N, 3))
    canny = np.memmap(os.path.join(prep_dir, "canny.u8"),
                      dtype=np.uint8, mode="r", shape=(n_pairs, 432, 768))
    feat = normalize_feat(np.asarray(feats[idx], dtype=np.float32),
                          mean, std)
    w = np.clip(np.asarray(weights[idx], dtype=np.float32), 0, 1)
    ex = np.asarray(extra[idx], dtype=np.float32)
    height = (np.clip(ex[:, :, 0], -0.5, 6.0) - 0.5) / 2.0
    logrange = ex[:, :, 1] - np.log(5.0)
    x = np.concatenate([feat, height[..., None], logrange[..., None],
                        w[..., None]], axis=-1)
    x = torch.from_numpy(x).permute(2, 0, 1)[None]
    x = F.interpolate(x, size=(ch, cw), mode="bilinear",
                      align_corners=False)[0]
    c = torch.from_numpy(np.asarray(canny[idx], dtype=np.float32)
                         / 255.0)[None, None]
    c = F.interpolate(c, size=(ch, cw), mode="area")[0]
    return torch.cat([x, c], dim=0).numpy()


def fit_residuals(down, mid, lat_h, lat_w):
    """잔차를 U-Net 기대 shape에 맞춘다. 네이티브면 대부분 항등,
    head_d1(13->14)만 bilinear 보정."""
    import torch.nn.functional as F
    shapes, mid_shape = residual_shapes_for(lat_h, lat_w)
    out = []
    for d, (c, h, w) in zip(down, shapes):
        if d.shape[-2:] != (h, w):
            d = F.interpolate(d.float(), size=(h, w), mode="bilinear",
                              align_corners=False).to(d.dtype)
        out.append(d)
    if mid.shape[-2:] != mid_shape[1:]:
        mid = F.interpolate(mid.float(), size=mid_shape[1:],
                            mode="bilinear",
                            align_corners=False).to(mid.dtype)
    return out, mid


# ---------- cache768: GT 768 latent ----------

def cmd_cache768(args):
    import torch
    from diffusers import AutoencoderKL
    from sdxl_lora_train import _load_manifest
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    pairs = _load_manifest(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(
        MODEL, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    latents = []
    with torch.no_grad():
        for i in range(0, len(pairs), 4):
            imgs = []
            for p in pairs[i:i + 4]:
                img = Image.open(os.path.join(args.dataset, p["gt"])) \
                    .convert("RGB").resize(RES768, Image.LANCZOS)
                arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            batch = torch.stack(imgs).cuda()
            lat = vae.encode(batch).latent_dist.mean \
                * vae.config.scaling_factor
            assert torch.isfinite(lat).all()
            latents.append(lat.half().cpu())
            if (i // 4) % 25 == 0:
                print(f"cache768 {i + len(imgs)}/{len(pairs)} "
                      f"{time.time() - t0:.0f}s", flush=True)
    latents = torch.cat(latents)
    torch.save(latents, os.path.join(args.out, "latents768.pt"))
    meta = {"pairs": [{"id": p["id"], "split": p["split"],
                       "prompt": p["prompt"]} for p in pairs],
            "res": list(RES768), "latent_shape": list(latents.shape),
            "elapsed_s": round(time.time() - t0, 1),
            "peak_vram_mib": round(
                torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "cache768_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta), flush=True)


# ---------- train768 ----------

def cmd_train(args):
    import torch
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from sdxl_lora_train import _time_ids
    t_start = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(args.prep, "prep_meta.json")) as f:
        prep_meta = json.load(f)
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    train_idx = [i for i, p in enumerate(prep_meta["pairs"])
                 if p["split"] == "train"]
    n_pairs = len(prep_meta["pairs"])
    latents = torch.load(os.path.join(args.cache768, "latents768.pt"))
    with open(os.path.join(args.cache768, "cache768_meta.json")) as f:
        cache_pairs = json.load(f)["pairs"]
    assert [p["id"] for p in cache_pairs] == \
        [p["id"] for p in prep_meta["pairs"]]
    assert tuple(latents.shape[1:]) == (4, 54, 96), latents.shape
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    conds = {i: load_cond_h(args.prep, i, mean, std, n_pairs,
                            COND768).astype(np.float16)
             for i in train_idx}
    print(f"train768 pairs={len(train_idx)} cond={COND768} "
          f"latent={tuple(latents.shape)} seed={args.seed}",
          flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        MODEL, subfolder="unet", torch_dtype=torch.float16,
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
    encoder = build_encoder(in_ch=COND_CHANNELS).cuda().float()
    lora_params = [p_ for p_ in unet.parameters() if p_.requires_grad]
    enc_params = list(encoder.parameters())
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora},
        {"params": enc_params, "lr": args.lr_enc}],
        weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    scheduler = DDPMScheduler.from_pretrained(MODEL,
                                              subfolder="scheduler")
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
            down, mid = fit_residuals(down, mid, 54, 96)
            pred = unet(
                noisy, torch.tensor([t], device="cuda"),
                encoder_hidden_states=emb.cuda(),
                added_cond_kwargs={
                    "text_embeds": pooled.cuda(),
                    "time_ids": _time_ids(RES768, "cuda",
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
                  f"{time.time() - t_start:.0f}s peak "
                  f"{torch.cuda.max_memory_allocated() / 1024 ** 2:.0f}MiB",
                  flush=True)
            log_f.flush()
    if not args.smoke:
        unet.save_pretrained(os.path.join(args.out, "lora-final"))
        torch.save(encoder.state_dict(),
                   os.path.join(args.out, "cond_encoder.pt"))
    log_f.close()
    summary = {"steps": total_steps, "lr_lora": args.lr_lora,
               "lr_enc": args.lr_enc, "warmup": args.warmup,
               "seed": args.seed, "train_pairs": len(train_idx),
               "cond_channels": COND_CHANNELS,
               "train_res": list(RES768), "cond_hw": list(COND768),
               "loss_first100": round(float(np.mean(losses[:100])), 4),
               "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "elapsed_s": round(time.time() - t_start, 1),
               "s_per_step": round(
                   (time.time() - t_start) / total_steps, 3),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2),
               "smoke": bool(args.smoke)}
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)
    return summary


# ---------- eval768 (조건 해상도 인자화) ----------

class Evaluator768:
    def __init__(self, dataset, prep, cache, train_out):
        import torch
        from diffusers import EulerDiscreteScheduler, \
            UNet2DConditionModel
        from peft import LoraConfig, get_peft_model, \
            set_peft_model_state_dict
        from safetensors.torch import load_file
        from sdxl_lora_train import _load_manifest
        self.torch = torch
        self.pairs_all = _load_manifest(dataset)
        self.dataset = dataset
        with open(os.path.join(prep, "prep_meta.json")) as f:
            self.prep_meta = json.load(f)
        self.prep = prep
        self.prep_idx = {p["id"]: i
                         for i, p in enumerate(self.prep_meta["pairs"])}
        self.mean = np.array(self.prep_meta["feat_mean"],
                             dtype=np.float32)
        self.std = np.array(self.prep_meta["feat_std"],
                            dtype=np.float32)
        self.text_emb = torch.load(os.path.join(cache, "text_emb.pt"))
        self.unet = UNet2DConditionModel.from_pretrained(
            MODEL, subfolder="unet", torch_dtype=torch.float16,
            variant="fp16").cuda().eval()
        self.unet = get_peft_model(self.unet, LoraConfig(
            r=LORA_RANK, lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGETS))
        sd = load_file(os.path.join(train_out, "lora-final",
                                    "adapter_model.safetensors"))
        set_peft_model_state_dict(self.unet, sd)
        self.unet = self.unet.half().eval()
        self.encoder = build_encoder(in_ch=COND_CHANNELS) \
            .cuda().float().eval()
        self.encoder.load_state_dict(torch.load(
            os.path.join(train_out, "cond_encoder.pt")))
        self.scheduler = EulerDiscreteScheduler.from_pretrained(
            MODEL, subfolder="scheduler")
        self._vae = None

    def run(self, pair_ids, out, cond_scale=0.6, guidance=3.0, seed=0,
            cond_hw=COND768, steps=20, save_images=True):
        import torch
        from diffusers import AutoencoderKL
        from sdxl_lora_train import _time_ids
        t_start = time.time()
        torch.cuda.reset_peak_memory_stats()
        by_id = {p["id"]: p for p in self.pairs_all}
        pairs = [by_id[i] for i in pair_ids]
        os.makedirs(out, exist_ok=True)
        lat_h, lat_w = 54, 96
        latents_out, infer_s = {}, {}
        with torch.no_grad():
            for pair in pairs:
                t0 = time.time()
                cond = torch.from_numpy(load_cond_h(
                    self.prep, self.prep_idx[pair["id"]], self.mean,
                    self.std, len(self.prep_meta["pairs"]),
                    cond_hw).astype(np.float32))[None].cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    down, mid = self.encoder(cond, scale=cond_scale)
                down, mid = fit_residuals(down, mid, lat_h, lat_w)
                down = [d.half() for d in down]
                mid = mid.half()
                emb_p, pooled_p = self.text_emb[pair["prompt"]]
                emb_n, pooled_n = self.text_emb[NEGATIVE]
                emb = torch.cat([emb_n, emb_p]).cuda()
                pooled = torch.cat([pooled_n, pooled_p]).cuda()
                tids = _time_ids(RES768, "cuda",
                                 torch.float16).repeat(2, 1)
                self.scheduler.set_timesteps(steps, device="cuda")
                gen = torch.Generator("cuda").manual_seed(seed)
                lat = torch.randn((1, 4, lat_h, lat_w), generator=gen,
                                  device="cuda", dtype=torch.float16) \
                    * self.scheduler.init_noise_sigma
                for t in self.scheduler.timesteps:
                    inp = self.scheduler.scale_model_input(
                        torch.cat([lat, lat]), t)
                    down2 = [torch.cat([d, d]) for d in down]
                    mid2 = torch.cat([mid, mid])
                    pred = self.unet(
                        inp, t, encoder_hidden_states=emb,
                        added_cond_kwargs={"text_embeds": pooled,
                                           "time_ids": tids},
                        down_block_additional_residuals=down2,
                        mid_block_additional_residual=mid2).sample
                    pred_n, pred_p = pred.chunk(2)
                    pred = pred_n + guidance * (pred_p - pred_n)
                    lat = self.scheduler.step(pred, t, lat).prev_sample
                latents_out[pair["id"]] = lat.cpu()
                infer_s[pair["id"]] = round(time.time() - t0, 2)
        torch.cuda.empty_cache()
        if self._vae is None:
            self._vae = AutoencoderKL.from_pretrained(
                MODEL, subfolder="vae", torch_dtype=torch.float32,
                variant="fp16").eval()
        vae = self._vae.cuda()
        results = []
        with torch.no_grad():
            for pair in pairs:
                lat = latents_out[pair["id"]].cuda().float() \
                    / vae.config.scaling_factor
                img = vae.decode(lat).sample[0]
                img = ((img.clamp(-1, 1) + 1) * 127.5) \
                    .permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                gt = Image.open(os.path.join(self.dataset, pair["gt"])) \
                    .convert("RGB").resize(INFER_RES)
                bev = Image.open(os.path.join(self.dataset,
                                              pair["bev"])) \
                    .convert("RGB").resize(INFER_RES)
                if save_images:
                    Image.fromarray(img).save(os.path.join(
                        out, f"{pair['id']}_after.png"))
                    gt.save(os.path.join(out, f"{pair['id']}_gt.png"))
                    bev.save(os.path.join(out, f"{pair['id']}_bev.png"))
                row = {"id": pair["id"], "split": pair["split"],
                       "map": pair["map"], "weather": pair["weather"],
                       "depth_bev_coverage": pair.get(
                           "depth_bev_coverage"),
                       "after": {**image_metrics(
                           img, np.asarray(gt), np.asarray(bev)),
                           "infer_s": infer_s[pair["id"]]}}
                results.append(row)
        vae.to("cpu")
        torch.cuda.empty_cache()
        outj = {"pairs": results, "steps": steps, "seed": seed,
                "cond_scale": cond_scale, "guidance": guidance,
                "res": list(RES768), "cond_hw": list(cond_hw),
                "elapsed_s": round(time.time() - t_start, 1),
                "peak_vram_mib": round(
                    torch.cuda.max_memory_allocated() / 1024 ** 2)}
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(outj, f, ensure_ascii=False, indent=2)
        print(out, json.dumps(agg(outj)),
              "peak", outj["peak_vram_mib"], flush=True)
        return outj


def cmd_eval(args):
    ev = Evaluator768(args.dataset, args.prep, args.cache,
                      args.train_out)
    cond_hw = tuple(int(x) for x in args.cond_hw.split("x"))
    ev.run(args.pair_ids.split(","), args.out,
           cond_scale=args.cond_scale, guidance=args.guidance,
           seed=args.seed, cond_hw=cond_hw)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache768")
    c.add_argument("--dataset", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_cache768)
    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cache", required=True)
    tr.add_argument("--cache768", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--smoke", action="store_true")
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--prep", required=True)
    ev.add_argument("--cache", required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", required=True)
    ev.add_argument("--cond-scale", type=float, default=0.6)
    ev.add_argument("--guidance", type=float, default=3.0)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--cond-hw", default="108x192")
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
