#!/usr/bin/env python3
"""(깊이센서) E안(B+C) 조건 대조학습 (2026-12-30, 메인).

마스크 게이트 E안에서 한 변수만 바꾼다. 매 스텝 같은 noisy
latent/timestep/B 갈래 잔차/prompt에 올바른 C 조건과 다른 train
장면의 섞은 C 조건을 batch 2로 넣고, 올바른 조건의 노이즈 예측
MSE가 섞은 조건보다 margin 0.005 이상 낮아지도록 hinge 대조
손실(가중치 0.5)을 더한다. optimizer step은 2,424로 같지만
U-Net 표본 계산량은 스텝당 2개다.


구조: B안이 배치를 보장하고 C안 조건이 추가 정보로만 얹힌다.
- 갈래 B: 동결 사전학습 ControlNet canny(깊이 투영 BEV 윤곽선)
  잔차 + B안 깊이 팔 LoRA(b-depth-train-depth)까지 동결.
  평가 cond-scale 0.6 확정값 고정.
- 갈래 C: 조건 인코더 신규 학습. 입력 67채널 = DINOv2 특징64
  (센서 깊이 투영 BEV) + 높이 + log깊이 + 관측 커버리지.
  canny 채널은 B 갈래와 중복이라 제외, 시맨틱 입력 없음.
  zero-conv 헤드라 학습 시작점 = B안 그대로.
- 합산: U-Net down/mid 잔차 = 0.6*ControlNet + enc_scale*인코더
  (평가). 학습 때는 B안 캐시 규약대로 ControlNet 잔차 scale 1.0,
  인코더 scale 1.0으로 합산한다.
- LoRA를 동결하는 이유: 옛 하이브리드(2026-12-18)는 LoRA를
  공동 재학습해 인코더 끔(enc0)이 0.401로 B안 0.416보다 낮아져
  인코더 기여와 LoRA 재학습 분산이 섞였다. 이번에는 enc0가
  B안 재현 대조가 되도록 B LoRA를 그대로 쓴다. 신규 학습은
  인코더(20.5M)뿐이다.
- 데이터/예산: B/C안과 같은 train 303쌍, 2,424스텝
  (ControlNet 잔차 캐시 combos4=1,212예제 x 2 epoch, B안과 같은
  seed0 캐시 재생성), 인코더 lr5e-4(C안 동일), warmup100,
  512x288. 대표 15쌍 + 표시 50프레임도 B/C안과 동일.
- 평가 인코더 scale 팔: 0(끔=B 재현 대조)/0.15/0.3/0.6/1.0.
  주 팔(primary)은 enc0.3으로 사전 선언한다(옛 하이브리드 최적
  enc0.2의 최근접 격자). 게이트는 주 팔 기준 B안 0.428 대비
  ΔSSIM +0.01, 엣지 유지 80%. 다른 scale는 진단용이다.

CARLA와 동시 실행 금지.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from c_cond_encoder import build_encoder, residual_shapes_for
from c_depth_cond import load_cond as load_cond68
from hybrid_cond import add_residuals, parse_scale_pairs
from sdxl_lora_train import (INFER_RES, LORA_ALPHA, LORA_RANK,
                             LORA_TARGETS, NEGATIVE, TRAIN_RES,
                             image_metrics, lr_factor,
                             select_eval_pairs)

COND_CHANNELS = 67          # 특징64 + 높이 + log깊이 + 커버리지


def load_cond67(prep_dir, idx, mean, std, n_pairs):
    """C안 68채널 조건에서 canny(마지막 채널)를 뺀 67채널."""
    return load_cond68(prep_dir, idx, mean, std, n_pairs)[:67]


def gate_residuals(enc_down, enc_mid, cond):
    """C 갈래 잔차를 관측 커버리지 마스크로 공간 게이팅한다.

    cond 채널 66은 특징 BEV 관측 가중치(0~1)다. 관측되지 않은
    위치에서는 C 잔차를 0으로 만들어 B 갈래만 남기고, 관측 위치
    에서만 C 정보가 화면을 바꾸게 강제한다.
    """
    import torch.nn.functional as F
    mask = cond[:, 66:67].clamp(0, 1)
    down = [d * F.interpolate(mask, size=d.shape[-2:], mode="bilinear",
                              align_corners=False).to(d.dtype)
            for d in enc_down]
    mid = enc_mid * F.interpolate(mask, size=enc_mid.shape[-2:],
                                  mode="bilinear",
                                  align_corners=False).to(enc_mid.dtype)
    return down, mid


def _load_frozen_lora_unet(model, lora_dir):
    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig, get_peft_model, \
        set_peft_model_state_dict
    from safetensors.torch import load_file
    unet = UNet2DConditionModel.from_pretrained(
        model, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    unet = get_peft_model(unet, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS))
    sd = load_file(os.path.join(lora_dir, "adapter_model.safetensors"))
    set_peft_model_state_dict(unet, sd)
    for p_ in unet.parameters():
        p_.requires_grad_(False)
    return unet


# ---------- train: 인코더만 신규 학습 ----------

def cmd_train(args):
    import torch
    from diffusers import DDPMScheduler
    from sdxl_lora_train import _time_ids
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    with open(os.path.join(args.prep, "prep_meta.json")) as f:
        prep_meta = json.load(f)
    with open(os.path.join(args.cn_cache, "meta.json")) as f:
        cn_meta = json.load(f)
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    prep_idx = {p["id"]: i for i, p in enumerate(prep_meta["pairs"])}
    cache_to_prep = [prep_idx[p["id"]] for p in cn_meta["pairs"]]
    assert len(cache_to_prep) == 303, len(cache_to_prep)
    latents = torch.load(os.path.join(args.cn_cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cn_cache, "text_emb.pt"))
    conds = {i: load_cond67(args.prep, i, mean, std,
                            len(prep_meta["pairs"])).astype(np.float16)
             for i in cache_to_prep}
    print(f"train pairs={len(cache_to_prep)} "
          f"examples={cn_meta['n_examples']} conds loaded "
          f"{time.time()-t_start:.0f}s", flush=True)
    unet = _load_frozen_lora_unet(args.model, args.lora)
    unet.enable_gradient_checkpointing()
    encoder = build_encoder(in_ch=COND_CHANNELS).cuda().float()
    enc_params = list(encoder.parameters())
    print(f"encoder {sum(p.numel() for p in enc_params)/1e6:.1f}M "
          f"(LoRA frozen from {args.lora})", flush=True)
    opt = torch.optim.AdamW(enc_params, lr=args.lr_enc,
                            weight_decay=0.0, betas=(0.9, 0.999),
                            eps=1e-8)
    scheduler = DDPMScheduler.from_pretrained(
        args.model, subfolder="scheduler")
    alphas = scheduler.alphas_cumprod.cuda()
    rng = np.random.default_rng(args.seed)
    n_ex = cn_meta["n_examples"]
    total_steps = args.steps
    order = []
    while len(order) < total_steps:
        order += list(rng.permutation(n_ex))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    losses = []
    correct_losses = []
    shuffled_losses = []
    gaps = []
    hinge_active = []
    shuffle_rng = np.random.default_rng(args.seed + 10007)
    unet.train(); encoder.train()
    for step in range(total_steps):
        ex = torch.load(os.path.join(
            args.cn_cache, f"ex_{int(order[step]):06d}.pt"))
        pair_idx = ex["pair_idx"]
        prompt = cn_meta["pairs"][pair_idx]["prompt"]
        emb, pooled = text_emb[prompt]
        t = ex["t"]
        noise = ex["noise"].cuda().float()
        ac = alphas[t]
        noisy = (ac.sqrt() * latents[pair_idx].cuda().float()
                 + (1 - ac).sqrt() * noise)[None].half()
        shuffled_pair_idx = int(shuffle_rng.integers(len(cache_to_prep)))
        if shuffled_pair_idx == pair_idx:
            shuffled_pair_idx = (shuffled_pair_idx + 1) % len(cache_to_prep)
        cond = torch.from_numpy(np.stack([
            conds[cache_to_prep[pair_idx]].astype(np.float32),
            conds[cache_to_prep[shuffled_pair_idx]].astype(np.float32),
        ])).cuda()
        cn_down = [d.cuda()[None].repeat(2, 1, 1, 1)
                   for d in ex["down"]]
        cn_mid = ex["mid"].cuda()[None].repeat(2, 1, 1, 1)
        for g in opt.param_groups:
            g["lr"] = args.lr_enc * lr_factor(step, total_steps,
                                              args.warmup)
        with torch.autocast("cuda", dtype=torch.float16):
            enc_down, enc_mid = gate_residuals(*encoder(cond), cond)
            down, mid = add_residuals(cn_down, cn_mid,
                                      enc_down, enc_mid, 1.0, 1.0)
            pred = unet(
                noisy.repeat(2, 1, 1, 1),
                torch.tensor([t, t], device="cuda"),
                encoder_hidden_states=emb.cuda().repeat(2, 1, 1),
                added_cond_kwargs={
                    "text_embeds": pooled.cuda().repeat(2, 1),
                    "time_ids": _time_ids(TRAIN_RES, "cuda",
                                          torch.float16).repeat(2, 1)},
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid).sample
        per_sample_mse = ((pred.float() - noise[None].float()) ** 2).mean(
            dim=(1, 2, 3))
        correct_loss = per_sample_mse[0]
        shuffled_loss = per_sample_mse[1]
        gap = shuffled_loss - correct_loss
        hinge = torch.relu(args.contrastive_margin - gap)
        loss = correct_loss + args.contrastive_weight * hinge
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        correct_losses.append(correct_loss.item())
        shuffled_losses.append(shuffled_loss.item())
        gaps.append(gap.item())
        hinge_active.append(float(hinge.item() > 0))
        log_f.write(json.dumps(
            {"step": step, "loss": round(loss.item(), 5),
             "correct_mse": round(correct_loss.item(), 5),
             "shuffled_mse": round(shuffled_loss.item(), 5),
             "gap": round(gap.item(), 5),
             "hinge": round(hinge.item(), 5),
             "pair_idx": int(pair_idx),
             "shuffled_pair_idx": int(shuffled_pair_idx),
             "elapsed_s": round(time.time() - t_start, 1)}) + "\n")
        if step % 100 == 0 or step == total_steps - 1:
            print(f"step {step}/{total_steps} loss {loss.item():.4f} "
                  f"avg100 {np.mean(losses[-100:]):.4f} "
                  f"gap100 {np.mean(gaps[-100:]):.4f} "
                  f"hinge100 {np.mean(hinge_active[-100:]):.2f} "
                  f"{time.time()-t_start:.0f}s peak "
                  f"{torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True)
            log_f.flush()
    torch.save(encoder.state_dict(),
               os.path.join(args.out, "cond_encoder.pt"))
    log_f.close()
    summary = {"steps": total_steps, "lr_enc": args.lr_enc,
               "warmup": args.warmup, "train_pairs": len(cache_to_prep),
               "cond_channels": COND_CHANNELS,
               "lora_frozen_from": args.lora,
               "cn_scale_train": 1.0, "enc_scale_train": 1.0,
               "encoder_params": sum(p.numel() for p in enc_params),
               "loss_first100": round(float(np.mean(losses[:100])), 4),
               "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "contrastive_weight": args.contrastive_weight,
               "contrastive_margin": args.contrastive_margin,
               "correct_mse_first100": round(float(np.mean(correct_losses[:100])), 4),
               "correct_mse_last100": round(float(np.mean(correct_losses[-100:])), 4),
               "shuffled_mse_first100": round(float(np.mean(shuffled_losses[:100])), 4),
               "shuffled_mse_last100": round(float(np.mean(shuffled_losses[-100:])), 4),
               "gap_first100": round(float(np.mean(gaps[:100])), 4),
               "gap_last100": round(float(np.mean(gaps[-100:])), 4),
               "hinge_active_first100": round(float(np.mean(hinge_active[:100])), 4),
               "hinge_active_last100": round(float(np.mean(hinge_active[-100:])), 4),
               "unet_samples_per_step": 2,
               "elapsed_s": round(time.time() - t_start, 1),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    return summary


# ---------- eval: cn0.6 고정 x enc scale 팔 ----------

def cmd_eval(args):
    import torch
    import torch.nn.functional as F
    from diffusers import (AutoencoderKL, ControlNetModel,
                           EulerDiscreteScheduler)
    from sdxl_lora_train import _load_manifest, _time_ids
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    scale_pairs = parse_scale_pairs(args.scale_pairs)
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
    print("eval pairs:", [p["id"] for p in pairs], flush=True)
    print("scale pairs:", scale_pairs, flush=True)
    unet = _load_frozen_lora_unet(args.model, args.lora)
    unet = unet.half().eval()
    encoder = build_encoder(in_ch=COND_CHANNELS).cuda().float().eval()
    encoder.load_state_dict(torch.load(
        os.path.join(args.train_out, "cond_encoder.pt")))
    from accelerate import cpu_offload
    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16,
        variant="fp16").eval()
    for p_ in controlnet.parameters():
        p_.requires_grad_(False)
    scheduler = EulerDiscreteScheduler.from_pretrained(
        args.model, subfolder="scheduler")
    res = tuple(int(x) for x in args.res.split("x"))
    lat_h, lat_w = res[1] // 8, res[0] // 8
    shapes, mid_shape = residual_shapes_for(lat_h, lat_w)

    def resize_residuals(down, mid):
        out = [F.interpolate(d.float(), size=(h, w), mode="bilinear",
                             align_corners=False).half()
               for d, (c, h, w) in zip(down, shapes)]
        mid = F.interpolate(mid.float(), size=mid_shape[1:],
                            mode="bilinear",
                            align_corners=False).half()
        return out, mid

    static = {}
    with torch.no_grad():
        for pi, pair in enumerate(pairs):
            cond_pair = pairs[(pi + 1) % len(pairs)] if args.shuffle_cond else pair
            cond = torch.from_numpy(load_cond67(
                args.prep, prep_idx[cond_pair["id"]], mean, std,
                len(prep_meta["pairs"])).astype(np.float32))[None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                enc_down, enc_mid = gate_residuals(*encoder(cond), cond)
            enc_down, enc_mid = resize_residuals(enc_down, enc_mid)
            canny_img = Image.open(os.path.join(
                args.dataset, pair["canny"])).convert("RGB") \
                .resize(res, Image.LANCZOS)
            canny = torch.from_numpy(
                np.asarray(canny_img).astype(np.float32) / 255.0
            ).permute(2, 0, 1)[None].cuda().half()
            static[pair["id"]] = (enc_down, enc_mid, canny)
    encoder.cpu()
    torch.cuda.empty_cache()
    # 8GiB: UNet(5.2GiB)은 상주, ControlNet만 오프로드해 전송량을 줄인다.
    cpu_offload(controlnet, execution_device="cuda")
    print(f"static done {time.time()-t_start:.0f}s peak "
          f"{torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
          flush=True)

    latents_out, infer_s = {}, {}
    with torch.no_grad():
        for cn_scale, enc_scale in scale_pairs:
            for pair in pairs:
                t0 = time.time()
                enc_down, enc_mid, canny = static[pair["id"]]
                emb_p, pooled_p = text_emb[pair["prompt"]]
                emb_n, pooled_n = text_emb[NEGATIVE]
                emb = torch.cat([emb_n, emb_p]).cuda()
                pooled = torch.cat([pooled_n, pooled_p]).cuda()
                tids = _time_ids(res, "cuda", torch.float16) \
                    .repeat(2, 1)
                scheduler.set_timesteps(args.steps, device="cuda")
                gen = torch.Generator("cuda").manual_seed(args.seed)
                lat = torch.randn((1, 4, lat_h, lat_w), generator=gen,
                                  device="cuda", dtype=torch.float16) \
                    * scheduler.init_noise_sigma
                for t in scheduler.timesteps:
                    inp = scheduler.scale_model_input(
                        torch.cat([lat, lat]), t)
                    cn_down, cn_mid = controlnet(
                        inp, t,
                        encoder_hidden_states=emb,
                        controlnet_cond=torch.cat([canny, canny]),
                        conditioning_scale=1.0,
                        added_cond_kwargs={
                            "text_embeds": pooled,
                            "time_ids": tids},
                        return_dict=False)
                    enc2_down = [torch.cat([d, d]) for d in enc_down]
                    enc2_mid = torch.cat([enc_mid, enc_mid])
                    down, mid = add_residuals(
                        cn_down, cn_mid, enc2_down, enc2_mid,
                        cn_scale, enc_scale)
                    pred2 = unet(
                        inp, t, encoder_hidden_states=emb,
                        added_cond_kwargs={
                            "text_embeds": pooled,
                            "time_ids": tids},
                        down_block_additional_residuals=down,
                        mid_block_additional_residual=mid).sample
                    pred_n, pred_p = pred2.chunk(2)
                    pred = pred_n + args.guidance * (pred_p - pred_n)
                    lat = scheduler.step(pred, t, lat).prev_sample
                latents_out[(cn_scale, enc_scale, pair["id"])] = \
                    lat.cpu()
                infer_s[(cn_scale, enc_scale, pair["id"])] = \
                    round(time.time() - t0, 2)
                print(f"cn{cn_scale} enc{enc_scale} {pair['id']} "
                      f"denoised {time.time()-t_start:.0f}s peak "
                      f"{torch.cuda.max_memory_allocated()/1024**2:.0f}"
                      f"MiB", flush=True)
    del unet, encoder, controlnet, static
    torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    summaries = {}
    with torch.no_grad():
        for cn_scale, enc_scale in scale_pairs:
            out_dir = os.path.join(
                args.out, f"cn{cn_scale}-enc{enc_scale}")
            os.makedirs(out_dir, exist_ok=True)
            results = []
            for pair in pairs:
                lat = latents_out[(cn_scale, enc_scale,
                                   pair["id"])].cuda().float() \
                    / vae.config.scaling_factor
                img = vae.decode(lat).sample[0]
                img = ((img.clamp(-1, 1) + 1) * 127.5) \
                    .permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                gt = Image.open(os.path.join(args.dataset, pair["gt"])) \
                    .convert("RGB").resize(INFER_RES)
                bev = Image.open(os.path.join(
                    args.dataset, pair["bev"])) \
                    .convert("RGB").resize(INFER_RES)
                img768 = np.asarray(Image.fromarray(img).resize(INFER_RES))
                Image.fromarray(img768).save(os.path.join(
                    out_dir, f"{pair['id']}_after.png"))
                gt.save(os.path.join(out_dir, f"{pair['id']}_gt.png"))
                bev.save(os.path.join(out_dir, f"{pair['id']}_bev.png"))
                row = {"id": pair["id"], "split": pair["split"],
                       "map": pair["map"], "weather": pair["weather"],
                       "after": {**image_metrics(
                           img768, np.asarray(gt), np.asarray(bev)),
                           "infer_s": infer_s[(cn_scale, enc_scale,
                                               pair["id"])]}}
                print(f"cn{cn_scale} enc{enc_scale}", pair["id"],
                      row["after"], flush=True)
                results.append(row)
            agg = {}
            for key in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                        "hist_corr_gt", "infer_s"):
                agg[key] = round(float(np.mean(
                    [r["after"][key] for r in results])), 4)
            for name, sel in (
                    ("town15", [r for r in results
                                if r["map"].lower() == "town15"]),
                    ("rain", [r for r in results
                              if "rain" in r["weather"].lower()]),
                    ("train", [r for r in results
                               if r["split"] == "train"])):
                if sel:
                    agg[f"ssim_{name}"] = round(float(np.mean(
                        [r["after"]["ssim_gt"] for r in sel])), 4)
                    agg[f"n_{name}"] = len(sel)
            summaries[f"cn{cn_scale}-enc{enc_scale}"] = agg
            out = {"pairs": results, "steps": args.steps,
                   "seed": args.seed, "cn_scale": cn_scale,
                   "enc_scale": enc_scale, "guidance": args.guidance,
                   "res": list(res), "metric_res": list(INFER_RES),
                   "agg": agg,
                   "elapsed_s": round(time.time() - t_start, 1),
                   "peak_vram_mib": round(
                       torch.cuda.max_memory_allocated() / 1024 ** 2)}
            with open(os.path.join(out_dir, "metrics.json"), "w") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(summaries, ensure_ascii=False))
    return summaries


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cn-cache", required=True)
    tr.add_argument("--model", required=True)
    tr.add_argument("--lora", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--contrastive-weight", type=float, default=0.5)
    tr.add_argument("--contrastive-margin", type=float, default=0.005)
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--prep", required=True)
    ev.add_argument("--cache", required=True)
    ev.add_argument("--model", required=True)
    ev.add_argument("--controlnet", required=True)
    ev.add_argument("--lora", required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", default="")
    ev.add_argument("--n-town15", type=int, default=6)
    ev.add_argument("--n-rain", type=int, default=6)
    ev.add_argument("--n-train", type=int, default=3)
    ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--scale-pairs", default="0.6:0.3")
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.add_argument("--res", default="512x288")
    ev.add_argument("--shuffle-cond", action="store_true")
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
