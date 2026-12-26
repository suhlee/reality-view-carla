#!/usr/bin/env python3
"""SDXL 전체 학습 (LoRA 아님) 서브2 깊이센서 조건 실험 2026-12-26.

두 팔, 같은 데이터(train 451쌍)/스텝/배치/평가:
- bfull: canny 조건. 사전학습 ControlNet 전체 + SDXL U-Net 전체 학습.
- cfull: DINO 특징 BEV 숫자(64) + 관측 가중치 + canny = 66채널을
  직접 받는 조건 인코더(풀 ResBlock, 8GiB에서 OOM이던 크기) +
  SDXL U-Net 전체 학습. 동결 ControlNet 미사용.

옛 비교: B안 LoRA SSIM 0.416/PSNR 14.91, C안 LoRA+병목 인코더
0.404/15.46 (대표 7쌍, seed0, 20스텝, guidance7, 768x432 추론).
학습 해상도 512x288은 옛 조건과 동일하게 유지한다(전체 학습 효과만 분리).
"""
import argparse, json, os, time
import numpy as np
from PIL import Image

from c_cond_encoder import residual_shapes_for
from c_depth_cond import load_cond, COND_CHANNELS  # 68채널 깊이 조건
from sdxl_lora_train import (INFER_RES, NEGATIVE, TRAIN_RES, image_metrics,
                             lr_factor, select_eval_pairs, _load_manifest,
                             _time_ids)

def build_full_encoder(in_ch=COND_CHANNELS):
    import torch.nn as nn
    import torch.nn.functional as F
    class ResBlock(nn.Module):
        # 풀 3x3 블록 (병목 아님). 옛 C안은 8GiB OOM으로 병목 20.6M 사용.
        def __init__(self, ch):
            super().__init__()
            self.norm1 = nn.GroupNorm(8, ch); self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
            self.norm2 = nn.GroupNorm(8, ch); self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        def forward(self, x):
            h = self.conv1(F.silu(self.norm1(x)))
            h = self.conv2(F.silu(self.norm2(h)))
            return x + h
    def zero_conv(ch):
        m = nn.Conv2d(ch, ch, 1); nn.init.zeros_(m.weight); nn.init.zeros_(m.bias); return m
    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(in_ch, 320, 3, stride=2, padding=1)
            self.s0 = nn.Sequential(ResBlock(320), ResBlock(320))
            self.down1 = nn.Conv2d(320, 640, 3, stride=2, padding=1)
            self.s1 = nn.Sequential(ResBlock(640), ResBlock(640))
            self.down2 = nn.Conv2d(640, 1280, 3, stride=2, padding=1)
            self.s2 = nn.Sequential(ResBlock(1280), ResBlock(1280))
            self.heads0 = nn.ModuleList([zero_conv(320) for _ in range(3)])
            self.head_d0 = zero_conv(320)
            self.heads1 = nn.ModuleList([zero_conv(640) for _ in range(2)])
            self.head_d1 = zero_conv(640)
            self.heads2 = nn.ModuleList([zero_conv(1280) for _ in range(2)])
            self.head_mid = zero_conv(1280)
        def forward(self, x, scale=1.0):
            s0 = self.s0(self.stem(x)); s1 = self.s1(self.down1(s0)); s2 = self.s2(self.down2(s1))
            down = [h(s0) for h in self.heads0]
            down.append(self.head_d0(F.avg_pool2d(s0, 2)))
            down += [h(s1) for h in self.heads1]
            down.append(self.head_d1(F.avg_pool2d(s1, 2)))
            down += [h(s2) for h in self.heads2]
            mid = self.head_mid(s2)
            if scale != 1.0:
                down = [d * scale for d in down]; mid = mid * scale
            return down, mid
    return Enc()

def load_canny(dataset, pair):
    import torch
    import torch.nn.functional as F
    c = Image.open(os.path.join(dataset, pair["canny"])).convert("RGB").resize(TRAIN_RES)
    arr = np.asarray(c).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)

def cmd_train(args):
    import torch
    from diffusers import ControlNetModel, DDPMScheduler, UNet2DConditionModel
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    prep_meta = json.load(open(os.path.join(args.prep, "prep_meta.json")))
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    pairs = _load_manifest(args.dataset)
    by_id = {p["id"]: p for p in pairs}
    train_idx = [i for i, p in enumerate(prep_meta["pairs"]) if p["split"] == "train"]
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    print(f"arm={args.arm} train={len(train_idx)} batch={args.batch} steps={args.steps}", flush=True)

    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", torch_dtype=torch.float16, variant="fp16").cuda().float()
    unet.requires_grad_(True)
    if args.grad_ckpt:
        unet.enable_gradient_checkpointing()
    cond_model = None; cond_params = []
    if args.arm == "cfull":
        conds = {i: load_cond(args.prep, i, mean, std).astype(np.float16) for i in train_idx}
        cond_model = build_full_encoder().cuda().float()
        cond_params = list(cond_model.parameters())
    else:
        conds = {i: load_canny(args.dataset, by_id[prep_meta["pairs"][i]["id"]]).half()
                 for i in train_idx}
        cond_model = ControlNetModel.from_pretrained(
            args.controlnet, torch_dtype=torch.float16, variant="fp16").cuda().float()
        cond_model.requires_grad_(True)
        if args.grad_ckpt:
            cond_model.enable_gradient_checkpointing()
        cond_params = list(cond_model.parameters())
    unet_params = list(unet.parameters())
    print(f"unet {sum(p.numel() for p in unet_params)/1e9:.2f}B cond "
          f"{sum(p.numel() for p in cond_params)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(
        [{"params": unet_params, "lr": args.lr_unet},
         {"params": cond_params, "lr": args.lr_cond}],
        weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8, fused=True)
    scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler")
    alphas = scheduler.alphas_cumprod.cuda()
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator("cuda").manual_seed(args.seed)
    order = []
    while len(order) < args.steps * args.batch:
        order += list(rng.permutation(train_idx))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    losses = []; unet.train(); cond_model.train()
    ckpts = set(int(x) for x in args.ckpts.split(",") if x)
    for step in range(args.steps):
        idxs = order[step * args.batch:(step + 1) * args.batch]
        embs, pooleds = [], []
        for i in idxs:
            e, p = text_emb[prep_meta["pairs"][i]["prompt"]]
            embs.append(e); pooleds.append(p)
        emb = torch.cat(embs).cuda(); pooled = torch.cat(pooleds).cuda()
        t = torch.from_numpy(rng.integers(0, 1000, size=args.batch)).cuda()
        noise = torch.randn((args.batch,) + latents.shape[1:], generator=gen, device="cuda")
        ac = alphas[t].view(-1, 1, 1, 1)
        lat = torch.stack([latents[i] for i in idxs]).cuda().float()
        noisy = (ac.sqrt() * lat + (1 - ac).sqrt() * noise)
        for g, base in zip(opt.param_groups, (args.lr_unet, args.lr_cond)):
            g["lr"] = base * lr_factor(step, args.steps, args.warmup)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.arm == "cfull":
                cond = torch.stack([torch.from_numpy(conds[i].astype(np.float32))
                                    for i in idxs]).cuda()
                down, mid = cond_model(cond)
            else:
                cond = torch.stack([conds[i] for i in idxs]).cuda().float()
                down, mid = cond_model(
                    noisy, t, encoder_hidden_states=emb, controlnet_cond=cond,
                    added_cond_kwargs={"text_embeds": pooled,
                                       "time_ids": _time_ids(TRAIN_RES, "cuda", torch.float32).repeat(args.batch, 1)},
                    conditioning_scale=1.0, return_dict=False)
            pred = unet(
                noisy, t, encoder_hidden_states=emb,
                added_cond_kwargs={"text_embeds": pooled,
                                   "time_ids": _time_ids(TRAIN_RES, "cuda", torch.float32).repeat(args.batch, 1)},
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet_params + cond_params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        log_f.write(json.dumps({"step": step, "loss": round(loss.item(), 5),
                                "elapsed_s": round(time.time() - t0, 1)}) + "\n")
        if step % 50 == 0 or step == args.steps - 1:
            print(f"step {step}/{args.steps} loss {loss.item():.4f} avg50 "
                  f"{np.mean(losses[-50:]):.4f} {time.time()-t0:.0f}s peak "
                  f"{torch.cuda.max_memory_allocated()/1024**3:.1f}GiB", flush=True)
            log_f.flush()
        if (step + 1) in ckpts:
            d = os.path.join(args.out, f"ckpt{step+1}")
            os.makedirs(d, exist_ok=True)
            unet.half().save_pretrained(os.path.join(d, "unet")); unet.float()
            torch.save({k: v.half().cpu() for k, v in cond_model.state_dict().items()},
                       os.path.join(d, "cond.pt"))
            print(f"saved {d} {time.time()-t0:.0f}s", flush=True)
    log_f.close()
    summary = {"arm": args.arm, "steps": args.steps, "batch": args.batch,
               "samples_seen": args.steps * args.batch,
               "epochs": round(args.steps * args.batch / len(train_idx), 2),
               "lr_unet": args.lr_unet, "lr_cond": args.lr_cond,
               "train_pairs": len(train_idx),
               "unet_params": sum(p.numel() for p in unet_params),
               "cond_params": sum(p.numel() for p in cond_params),
               "loss_first50": round(float(np.mean(losses[:50])), 4),
               "loss_last50": round(float(np.mean(losses[-50:])), 4),
               "elapsed_s": round(time.time() - t0, 1),
               "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)

def cmd_eval(args):
    import torch
    import torch.nn.functional as F
    from diffusers import (AutoencoderKL, ControlNetModel, EulerDiscreteScheduler,
                           UNet2DConditionModel)
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    pairs_all = _load_manifest(args.dataset)
    if args.pair_ids:
        want = [x for x in args.pair_ids.split(",") if x]
        by = {p["id"]: p for p in pairs_all}
        pairs = [by[i] for i in want]
    else:
        pairs = select_eval_pairs(pairs_all, args.n_town15, args.n_rain, args.n_train)
    prep_meta = json.load(open(os.path.join(args.prep, "prep_meta.json")))
    prep_idx = {p["id"]: i for i, p in enumerate(prep_meta["pairs"])}
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    os.makedirs(args.out, exist_ok=True)
    print("eval pairs:", [p["id"] for p in pairs], flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        os.path.join(args.ckpt, "unet"), torch_dtype=torch.float16).cuda().eval()
    if args.arm == "cfull":
        cond_model = build_full_encoder().cuda().float().eval()
        cond_model.load_state_dict(torch.load(os.path.join(args.ckpt, "cond.pt")))
    else:
        cond_model = ControlNetModel.from_pretrained(
            args.controlnet, torch_dtype=torch.float16, variant="fp16").cuda().eval()
        cond_model.load_state_dict({k: v.half() for k, v in
                                    torch.load(os.path.join(args.ckpt, "cond.pt")).items()})
    scheduler = EulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    lat_h, lat_w = INFER_RES[1] // 8, INFER_RES[0] // 8
    shapes, mid_shape = residual_shapes_for(lat_h, lat_w)
    def resize_res(down, mid):
        out = [F.interpolate(d.float(), size=(h, w), mode="bilinear",
                             align_corners=False).half()
               for d, (c, h, w) in zip(down, shapes)]
        return out, F.interpolate(mid.float(), size=mid_shape[1:], mode="bilinear",
                                  align_corners=False).half()
    latents_out = {}
    with torch.no_grad():
        for pair in pairs:
            emb_p, pooled_p = text_emb[pair["prompt"]]
            emb_n, pooled_n = text_emb[NEGATIVE]
            emb = torch.cat([emb_n, emb_p]).cuda().half()
            pooled = torch.cat([pooled_n, pooled_p]).cuda().half()
            tids = _time_ids(INFER_RES, "cuda", torch.float16).repeat(2, 1)
            scheduler.set_timesteps(args.steps, device="cuda")
            gen = torch.Generator("cuda").manual_seed(args.seed)
            lat = torch.randn((1, 4, lat_h, lat_w), generator=gen, device="cuda",
                              dtype=torch.float16) * scheduler.init_noise_sigma
            # cfull 잔차는 timestep 무관: 1회 계산. bfull ControlNet은 매 스텝.
            fixed = None
            if args.arm == "cfull":
                cond = torch.from_numpy(load_cond(args.prep, prep_idx[pair["id"]],
                                                  mean, std).astype(np.float32))[None].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    down, mid = cond_model(cond, scale=args.cond_scale)
                fixed = resize_res(down, mid)
                fixed = ([torch.cat([d, d]) for d in fixed[0]],
                         torch.cat([fixed[1], fixed[1]]))
            canny = None
            if args.arm == "bfull":
                c = Image.open(os.path.join(args.dataset, pair["canny"])).convert("RGB").resize(INFER_RES)
                canny = torch.from_numpy(np.asarray(c).astype(np.float32) / 255.0) \
                    .permute(2, 0, 1)[None].cuda().half().repeat(2, 1, 1, 1)
            for t in scheduler.timesteps:
                inp = scheduler.scale_model_input(torch.cat([lat, lat]), t)
                if args.arm == "cfull":
                    down2, mid2 = fixed
                else:
                    down2, mid2 = cond_model(
                        inp, t, encoder_hidden_states=emb, controlnet_cond=canny,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": tids},
                        conditioning_scale=args.cond_scale, return_dict=False)
                pred = unet(inp, t, encoder_hidden_states=emb,
                            added_cond_kwargs={"text_embeds": pooled, "time_ids": tids},
                            down_block_additional_residuals=down2,
                            mid_block_additional_residual=mid2).sample
                pred_n, pred_p = pred.chunk(2)
                pred = pred_n + args.guidance * (pred_p - pred_n)
                lat = scheduler.step(pred, t, lat).prev_sample
            latents_out[pair["id"]] = lat.cpu()
            print(pair["id"], f"{time.time()-t0:.0f}s", flush=True)
    del unet, cond_model; torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae",
                                        torch_dtype=torch.float32, variant="fp16").cuda().eval()
    results = []
    with torch.no_grad():
        for pair in pairs:
            lat = latents_out[pair["id"]].cuda().float() / vae.config.scaling_factor
            img = vae.decode(lat).sample[0]
            img = ((img.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            gt = Image.open(os.path.join(args.dataset, pair["gt"])).convert("RGB").resize(INFER_RES)
            bev = Image.open(os.path.join(args.dataset, pair["bev"])).convert("RGB").resize(INFER_RES)
            Image.fromarray(img).save(os.path.join(args.out, f"{pair['id']}_after.png"))
            gt.save(os.path.join(args.out, f"{pair['id']}_gt.png"))
            bev.save(os.path.join(args.out, f"{pair['id']}_bev.png"))
            row = {"id": pair["id"], "split": pair["split"], "map": pair["map"],
                   "weather": pair["weather"],
                   "after": {**image_metrics(img, np.asarray(gt), np.asarray(bev)),
                          "coverage": round(float((img.max(axis=-1) > 8).mean()), 4)}}
            print(pair["id"], row["after"], flush=True); results.append(row)
    def agg(rows):
        if not rows: return None
        return {k: round(float(np.mean([r["after"][k] for r in rows])), 4)
                for k in rows[0]["after"]}
    out = {"arm": args.arm, "ckpt": args.ckpt, "cond_scale": args.cond_scale,
           "steps": args.steps, "seed": args.seed, "guidance": args.guidance,
           "pairs": results, "mean_all": agg(results),
           "mean_town15": agg([r for r in results if r["map"] == "Town15"]),
           "mean_rain": agg([r for r in results if r["weather"] == "MidRainyNoon"]),
           "elapsed_s": round(time.time() - t0, 1),
           "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("mean_all", "mean_town15", "mean_rain",
                                           "elapsed_s", "peak_vram_gib")}), flush=True)

def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--arm", choices=["bfull", "cfull"], required=True)
    tr.add_argument("--dataset", default="lora-dataset"); tr.add_argument("--prep", default="c-cond-prep-20261218")
    tr.add_argument("--cache", default="c-cond-cache-20261218"); tr.add_argument("--model", default="sdxl-base-1.0")
    tr.add_argument("--controlnet", default="controlnet-canny-sdxl-1.0"); tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=1200); tr.add_argument("--batch", type=int, default=4)
    tr.add_argument("--lr-unet", type=float, default=1e-5); tr.add_argument("--lr-cond", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=50); tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--ckpts", default="400,800,1200"); tr.add_argument("--grad-ckpt", action="store_true")
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--arm", choices=["bfull", "cfull"], required=True)
    ev.add_argument("--dataset", default="lora-dataset"); ev.add_argument("--prep", default="c-cond-prep-20261218")
    ev.add_argument("--cache", default="c-cond-cache-20261218"); ev.add_argument("--model", default="sdxl-base-1.0")
    ev.add_argument("--controlnet", default="controlnet-canny-sdxl-1.0")
    ev.add_argument("--ckpt", required=True); ev.add_argument("--out", required=True)
    ev.add_argument("--n-town15", type=int, default=6); ev.add_argument("--n-rain", type=int, default=6)
    ev.add_argument("--n-train", type=int, default=3); ev.add_argument("--pair-ids", default=""); ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0); ev.add_argument("--cond-scale", type=float, default=0.6)
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args(); args.fn(args)

if __name__ == "__main__":
    main()
