#!/usr/bin/env python3
"""하이브리드: 동결 ControlNet 잔차 + C안 조건 인코더 잔차 (2026-12-18).

배경: 옛 canny LoRA SSIM 0.416 본선, C안(조건 인코더 단독) 0.404.
C안은 DINO 특징을 숫자로 직접 받는 인코더를 학습했지만 동결
ControlNet을 교체해 윤곽선 해석을 451쌍으로 처음부터 다시 배워야
했다. 하이브리드는 둘을 합산한다:

- 동결 ControlNet(canny) 잔차: 윤곽선 해석 유지. 학습 때는 기존
  ranklr 캐시(combos8, cond scale 1.0, 3,608예제)를 재사용한다.
- C안 조건 인코더 잔차: 66채널(특징64+가중치+canny) 숫자 입력,
  zero-conv 헤드라 학습 시작점은 옛 LoRA 학습과 동일하다.
- 생성기: SDXL U-Net 동결 + LoRA r16을 인코더와 공동 학습.
  C안과 다른 변수는 ControlNet 잔차 합산 하나뿐이다.

평가: 대표 7쌍 + 공통 13쌍, seed0, 20스텝, guidance7.
cn-scale(ControlNet 배율) x enc-scale(인코더 배율) 조합을 한
프로세스에서 스윕한다. U-Net+ControlNet 동시 상주가 8GiB 경계라
CFG는 batch1 순차로 돌린다.

CARLA와 동시 실행 금지 (순차 실행 원칙).
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from c_cond_encoder import build_encoder, load_cond, residual_shapes_for
from sdxl_lora_train import (INFER_RES, LORA_ALPHA, LORA_RANK,
                             LORA_TARGETS, NEGATIVE, TRAIN_RES,
                             image_metrics, lr_factor,
                             select_eval_pairs)


# ---------- 순수 함수 (단위 테스트 대상) ----------

def parse_scale_pairs(text):
    """'0.6:0.2,0.6:1.0' -> [(0.6, 0.2), (0.6, 1.0)]"""
    out = []
    for part in text.split(","):
        cn, enc = part.split(":")
        out.append((float(cn), float(enc)))
    return out


def add_residuals(cn_down, cn_mid, enc_down, enc_mid,
                  cn_scale=1.0, enc_scale=1.0):
    """ControlNet 잔차와 인코더 잔차의 가중 합산."""
    down = [c * cn_scale + e * enc_scale
            for c, e in zip(cn_down, enc_down)]
    mid = cn_mid * cn_scale + enc_mid * enc_scale
    return down, mid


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
    with open(os.path.join(args.cn_cache, "meta.json")) as f:
        cn_meta = json.load(f)
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    prep_idx = {p["id"]: i for i, p in enumerate(prep_meta["pairs"])}
    # 캐시 pair_idx(train 순서) -> prep 인덱스 매핑을 id로 확정
    cache_to_prep = [prep_idx[p["id"]] for p in cn_meta["pairs"]]
    assert len(cache_to_prep) == 451
    latents = torch.load(os.path.join(args.cn_cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cn_cache, "text_emb.pt"))
    conds = {i: load_cond(args.prep, i, mean, std).astype(np.float16)
             for i in cache_to_prep}
    print(f"train pairs={len(cache_to_prep)} "
          f"examples={cn_meta['n_examples']} conds loaded "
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
    n_ex = cn_meta["n_examples"]
    total_steps = args.steps or n_ex
    order = []
    while len(order) < total_steps:
        order += list(rng.permutation(n_ex))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    losses = []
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
        cond = torch.from_numpy(
            conds[cache_to_prep[pair_idx]].astype(np.float32)
        )[None].cuda()
        cn_down = [d.cuda()[None] for d in ex["down"]]
        cn_mid = ex["mid"].cuda()[None]
        for g, base in zip(opt.param_groups,
                           (args.lr_lora, args.lr_enc)):
            g["lr"] = base * lr_factor(step, total_steps, args.warmup)
        with torch.autocast("cuda", dtype=torch.float16):
            enc_down, enc_mid = encoder(cond)
            down, mid = add_residuals(
                cn_down, cn_mid, enc_down, enc_mid,
                args.cn_scale, args.enc_scale)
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
               "cn_scale_train": args.cn_scale,
               "enc_scale_train": args.enc_scale,
               "train_pairs": len(cache_to_prep),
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
    import torch.nn.functional as F
    from diffusers import (AutoencoderKL, ControlNetModel,
                           EulerDiscreteScheduler,
                           UNet2DConditionModel)
    from peft import LoraConfig, get_peft_model, \
        set_peft_model_state_dict
    from safetensors.torch import load_file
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
    # U-Net(4.8G)+ControlNet(2.4G) 동시 상주는 8GiB에서 OOM이라
    # accelerate 훅으로 forward 때만 교대 상주시킨다.
    from accelerate import cpu_offload
    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16,
        variant="fp16").eval()
    for p_ in controlnet.parameters():
        p_.requires_grad_(False)
    scheduler = EulerDiscreteScheduler.from_pretrained(
        args.model, subfolder="scheduler")
    lat_h, lat_w = INFER_RES[1] // 8, INFER_RES[0] // 8
    shapes, mid_shape = residual_shapes_for(lat_h, lat_w)

    def resize_residuals(down, mid):
        out = [F.interpolate(d.float(), size=(h, w), mode="bilinear",
                             align_corners=False).half()
               for d, (c, h, w) in zip(down, shapes)]
        mid = F.interpolate(mid.float(), size=mid_shape[1:],
                            mode="bilinear",
                            align_corners=False).half()
        return out, mid

    # 쌍별 정적 재료: 인코더 잔차, canny 조건, 텍스트
    static = {}
    with torch.no_grad():
        for pair in pairs:
            cond = torch.from_numpy(load_cond(
                args.prep, prep_idx[pair["id"]], mean, std)
                .astype(np.float32))[None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                enc_down, enc_mid = encoder(cond)
            enc_down, enc_mid = resize_residuals(enc_down, enc_mid)
            canny_img = Image.open(os.path.join(
                args.dataset, pair["canny"])).convert("RGB") \
                .resize(INFER_RES, Image.LANCZOS)
            canny = torch.from_numpy(
                np.asarray(canny_img).astype(np.float32) / 255.0
            ).permute(2, 0, 1)[None].cuda().half()
            static[pair["id"]] = (enc_down, enc_mid, canny)
    encoder.cpu()
    torch.cuda.empty_cache()
    cpu_offload(unet, execution_device="cuda")
    cpu_offload(controlnet, execution_device="cuda")
    print(f"static done {time.time()-t_start:.0f}s peak "
          f"{torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
          flush=True)

    latents_out = {}   # (cn, enc, pair_id) -> latent cpu
    with torch.no_grad():
        for cn_scale, enc_scale in scale_pairs:
            for pair in pairs:
                enc_down, enc_mid, canny = static[pair["id"]]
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
                Image.fromarray(img).save(os.path.join(
                    out_dir, f"{pair['id']}_after.png"))
                gt.save(os.path.join(out_dir, f"{pair['id']}_gt.png"))
                bev.save(os.path.join(out_dir, f"{pair['id']}_bev.png"))
                row = {"id": pair["id"], "split": pair["split"],
                       "map": pair["map"], "weather": pair["weather"],
                       "after": image_metrics(img, np.asarray(gt),
                                              np.asarray(bev))}
                print(f"cn{cn_scale} enc{enc_scale}", pair["id"],
                      row["after"], flush=True)
                results.append(row)
            agg = {}
            for key in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                        "hist_corr_gt"):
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
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=0)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--cn-scale", type=float, default=1.0)
    tr.add_argument("--enc-scale", type=float, default=1.0)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--prep", required=True)
    ev.add_argument("--cache", required=True)
    ev.add_argument("--model", required=True)
    ev.add_argument("--controlnet", required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", default="")
    ev.add_argument("--n-town15", type=int, default=3)
    ev.add_argument("--n-rain", type=int, default=3)
    ev.add_argument("--n-train", type=int, default=1)
    ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--scale-pairs", default="0.6:1.0")
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
