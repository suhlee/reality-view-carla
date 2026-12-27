#!/usr/bin/env python3
"""(핀홀) B안 윤곽 조건 부품 비교: T2I-Adapter / ControlNet Union.
기존 ControlNet 팔은 sdxl_lora_train.py 그대로. 여기는 같은 캐시
형식(combos4, seed0, cond scale1.0 캐시)으로 잔차를 사전 계산하고,
같은 LoRA 학습(2epoch, lr2e-4)과 같은 평가(대표15/표시50,
cond0.6, seed0, 20스텝)를 수행한다."""
import argparse, json, os, time
import numpy as np
from PIL import Image
from sdxl_lora_train import (INFER_RES, LORA_TARGETS, NEGATIVE, TRAIN_RES,
                             _encode_prompts, _load_manifest, _make_lora_unet,
                             _time_ids, image_metrics, lr_factor,
                             select_eval_pairs, stratified_timesteps)

def load_component(kind, path):
    import torch
    if kind == "adapter":
        from diffusers import T2IAdapter
        m = T2IAdapter.from_pretrained(path, torch_dtype=torch.float16,
                                       variant="fp16")
    else:
        from diffusers import ControlNetUnionModel
        m = ControlNetUnionModel.from_pretrained(
            path, torch_dtype=torch.float16)
    return m.cuda().eval()

def residuals(kind, comp, noisy, ts, embs, pooled, tids, conds):
    import torch
    if kind == "adapter":
        down = comp(conds)
        mid = torch.zeros(noisy.shape[0], 1280, noisy.shape[2] // 4,
                          noisy.shape[3] // 4, device="cuda",
                          dtype=torch.float16)
        return list(down), mid
    down, mid = comp(noisy, ts, encoder_hidden_states=embs,
                     controlnet_cond=conds, conditioning_scale=1.0,
                     control_mode=[3] * noisy.shape[0],
                     added_cond_kwargs={"text_embeds": pooled,
                                        "time_ids": tids},
                     return_dict=False)
    return list(down), mid

def cmd_cache(args):
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    pairs = [p for p in _load_manifest(args.dataset) if p["split"] == "train"]
    os.makedirs(args.out, exist_ok=True)
    prompts = sorted({p["prompt"] for p in pairs})
    text_emb = _encode_prompts(args.model, prompts)
    torch.save(text_emb, os.path.join(args.out, "text_emb.pt"))
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae",
        torch_dtype=torch.float32, variant="fp16").cuda().eval()
    latents = []
    with torch.no_grad():
        for i in range(0, len(pairs), 8):
            imgs = []
            for p in pairs[i:i+8]:
                img = Image.open(os.path.join(args.dataset, p["gt"])) \
                    .convert("RGB").resize(TRAIN_RES, Image.LANCZOS)
                imgs.append(torch.from_numpy(
                    np.asarray(img).astype(np.float32) / 127.5 - 1.0
                ).permute(2, 0, 1))
            lat = vae.encode(torch.stack(imgs).cuda()) \
                .latent_dist.mean * vae.config.scaling_factor
            latents.append(lat.half().cpu())
    latents = torch.cat(latents)
    torch.save(latents, os.path.join(args.out, "latents.pt"))
    del vae; torch.cuda.empty_cache()
    scheduler = DDPMScheduler.from_pretrained(args.model,
                                              subfolder="scheduler")
    alphas = scheduler.alphas_cumprod
    comp = load_component(args.kind, args.component)
    for p_ in comp.parameters(): p_.requires_grad_(False)
    print(f"component {args.kind} params "
          f"{sum(p.numel() for p in comp.parameters())/1e6:.0f}M", flush=True)
    rng = np.random.default_rng(args.seed); examples = []
    for idx in range(len(pairs)):
        for t in stratified_timesteps(args.combos, rng):
            examples.append({"pair_idx": idx, "t": t})
    canny_cache = {}
    def canny_tensor(i):
        if i not in canny_cache:
            img = Image.open(os.path.join(args.dataset, pairs[i]["canny"])) \
                .convert("RGB").resize(TRAIN_RES, Image.LANCZOS)
            canny_cache[i] = torch.from_numpy(
                np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)
        return canny_cache[i]
    gen = torch.Generator().manual_seed(args.seed)
    with torch.no_grad():
        for s in range(0, len(examples), args.batch):
            chunk = examples[s:s+args.batch]
            noises, noisy, conds, embs, pooleds, tids, ts = [], [], [], [], [], [], []
            for ex in chunk:
                noise = torch.randn(latents.shape[1:], generator=gen)
                ac = alphas[ex["t"]]
                noisy.append((ac.sqrt() * latents[ex["pair_idx"]].float()
                              + (1-ac).sqrt() * noise).half())
                noises.append(noise.half())
                conds.append(canny_tensor(ex["pair_idx"]).half())
                emb, pooled = text_emb[pairs[ex["pair_idx"]]["prompt"]]
                embs.append(emb[0]); pooleds.append(pooled[0])
                tids.append(_time_ids(TRAIN_RES, "cpu", torch.float16)[0])
                ts.append(ex["t"])
            down, mid = residuals(args.kind, comp,
                torch.stack(noisy).cuda(), torch.tensor(ts, device="cuda"),
                torch.stack(embs).cuda(), torch.stack(pooleds).cuda(),
                torch.stack(tids).cuda(), torch.stack(conds).cuda())
            assert all(torch.isfinite(d).all() for d in down) \
                and torch.isfinite(mid).all()
            if s == 0:
                print("down shapes", [tuple(d.shape) for d in down],
                      "mid", tuple(mid.shape), flush=True)
            down = [d.cpu() for d in down]; mid = mid.cpu()
            for j, ex in enumerate(chunk):
                torch.save({"pair_idx": ex["pair_idx"], "t": ex["t"],
                            "noise": noises[j].clone(),
                            "down": [d[j].clone() for d in down],
                            "mid": mid[j].clone()},
                           os.path.join(args.out, f"ex_{s+j:06d}.pt"))
            if (s // args.batch) % 20 == 0:
                print(f"cache {s+len(chunk)}/{len(examples)} "
                      f"{time.time()-t0:.0f}s", flush=True)
    meta = {"pairs": [{"id": p["id"], "prompt": p["prompt"]} for p in pairs],
            "combos": args.combos, "res": TRAIN_RES, "cond_scale": 1.0,
            "seed": args.seed, "n_examples": len(examples),
            "kind": args.kind,
            "cache_s": round(time.time()-t0, 1),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated()/1024**2)}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("n_examples", "cache_s", "peak_vram_mib")}))

def cmd_train(args):
    import torch
    from diffusers import DDPMScheduler
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    meta = json.load(open(os.path.join(args.cache, "meta.json")))
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    n_ex = meta["n_examples"]
    total_steps = n_ex * args.epochs // args.batch
    print(f"examples={n_ex} batch={args.batch} steps={total_steps}",
          flush=True)
    unet = _make_lora_unet(args.model, 16, 16)
    unet.enable_gradient_checkpointing()
    trainable = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0,
                            betas=(0.9, 0.999), eps=1e-8)
    alphas = DDPMScheduler.from_pretrained(
        args.model, subfolder="scheduler").alphas_cumprod.cuda()
    rng = np.random.default_rng(args.seed); order = []
    for _ in range(args.epochs): order += list(rng.permutation(n_ex))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    losses, step, ptr = [], 0, 0; unet.train()
    while step < total_steps:
        idxs = order[ptr:ptr+args.batch]; ptr += args.batch
        if len(idxs) < args.batch: break
        exs = [torch.load(os.path.join(args.cache, f"ex_{i:06d}.pt"))
               for i in idxs]
        noise = torch.stack([e["noise"] for e in exs]).cuda()
        lat = torch.stack([latents[e["pair_idx"]] for e in exs]).cuda()
        ts = torch.tensor([e["t"] for e in exs], device="cuda")
        ac = alphas[ts].view(-1, 1, 1, 1)
        noisy = (ac.sqrt()*lat.float() + (1-ac).sqrt()*noise.float()).half()
        embs = torch.stack([text_emb[meta["pairs"][e["pair_idx"]]["prompt"]][0][0]
                            for e in exs]).cuda()
        pooled = torch.stack([text_emb[meta["pairs"][e["pair_idx"]]["prompt"]][1][0]
                              for e in exs]).cuda()
        tids = _time_ids(TRAIN_RES, "cuda", torch.float16).repeat(args.batch, 1)
        down = [torch.stack([e["down"][k] for e in exs]).cuda()
                for k in range(len(exs[0]["down"]))]
        mid = torch.stack([e["mid"] for e in exs]).cuda()
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(step, total_steps, args.warmup)
        with torch.autocast("cuda", dtype=torch.float16):
            if args.kind == "adapter":
                pred = unet(noisy, ts, encoder_hidden_states=embs,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": tids},
                    down_intrablock_additional_residuals=down).sample
            else:
                pred = unet(noisy, ts, encoder_hidden_states=embs,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": tids},
                    down_block_additional_residuals=down,
                    mid_block_additional_residual=mid).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        log_f.write(json.dumps({"step": step, "loss": round(loss.item(), 5),
            "elapsed_s": round(time.time()-t0, 1)}) + "\n")
        if step % 20 == 0 or step == total_steps-1:
            print(f"step {step}/{total_steps} loss {loss.item():.4f} "
                  f"avg20 {np.mean(losses[-20:]):.4f} {time.time()-t0:.0f}s "
                  f"peak {torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True); log_f.flush()
        step += 1
    unet.save_pretrained(os.path.join(args.out, "lora-final")); log_f.close()
    summary = {"steps": step, "batch": args.batch, "rank": 16, "alpha": 16,
               "lr": args.lr, "warmup": args.warmup, "res": TRAIN_RES,
               "kind": args.kind,
               "loss_first20": round(float(np.mean(losses[:20])), 4),
               "loss_last20": round(float(np.mean(losses[-20:])), 4),
               "elapsed_s": round(time.time()-t0, 1),
               "peak_vram_mib": round(torch.cuda.max_memory_allocated()/1024**2)}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"),
              indent=2)
    print(json.dumps(summary))

def cmd_eval(args):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    pairs_all = _load_manifest(args.dataset)
    if args.pair_ids:
        by_id = {p["id"]: p for p in pairs_all}
        pairs = [by_id[i] for i in args.pair_ids.split(",")]
    else:
        pairs = select_eval_pairs(pairs_all, 6, 6, 3)
    os.makedirs(args.out, exist_ok=True)
    print("eval pairs:", [p["id"] for p in pairs], flush=True)
    comp = load_component(args.kind, args.component)
    if args.kind == "adapter":
        from diffusers import StableDiffusionXLAdapterPipeline as Pipe
        pipe = Pipe.from_pretrained(args.model, adapter=comp,
            torch_dtype=torch.float16, variant="fp16")
    else:
        from diffusers import StableDiffusionXLControlNetUnionPipeline as Pipe
        pipe = Pipe.from_pretrained(args.model, controlnet=comp,
            torch_dtype=torch.float16, variant="fp16")
    cfg = LoraConfig(r=16, lora_alpha=16, target_modules=LORA_TARGETS)
    pipe.unet = get_peft_model(pipe.unet, cfg)
    sd = load_file(os.path.join(args.lora, "adapter_model.safetensors"))
    set_peft_model_state_dict(pipe.unet, sd)
    pipe.unet = pipe.unet.half()
    if args.kind == "union":
        # Sequential offload leaves Union transformer_layes params on meta:
        # MultiheadAttention calls F.multi_head_attention_forward directly,
        # so attn.out_proj (a submodule) is never called and its hook never
        # materializes it (RuntimeError: Tensor on device meta ... cuda:0).
        # Model offload OOMs on 8GiB (controlnet+unet co-resident).
        # Fix: sequential offload, then pin the tiny (320-dim) transformer
        # layers and the root task_embedding parameter on GPU with their
        # saved weights restored.
        from accelerate.hooks import remove_hook_from_module
        tl_state = {k: v.detach().cpu().clone() for k, v in
                    pipe.controlnet.transformer_layes.state_dict().items()}
        task_emb = pipe.controlnet.task_embedding.detach().cpu().clone()
        pipe.enable_sequential_cpu_offload()
        remove_hook_from_module(pipe.controlnet.transformer_layes,
                                recurse=True)
        pipe.controlnet.transformer_layes.load_state_dict(tl_state,
                                                         assign=True)
        pipe.controlnet.transformer_layes.to("cuda", torch.float16)
        pipe.controlnet.task_embedding = torch.nn.Parameter(
            task_emb.cuda().half(), requires_grad=False)
    else:
        pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()
    results = []
    for pair in pairs:
        gt = Image.open(os.path.join(args.dataset, pair["gt"])) \
            .convert("RGB").resize(INFER_RES)
        bev = Image.open(os.path.join(args.dataset, pair["bev"])) \
            .convert("RGB").resize(INFER_RES)
        canny = Image.open(os.path.join(args.dataset, pair["canny"])) \
            .convert("RGB").resize(INFER_RES)
        gt.save(os.path.join(args.out, f"{pair['id']}_gt.png"))
        bev.save(os.path.join(args.out, f"{pair['id']}_bev.png"))
        gen = torch.Generator("cuda").manual_seed(args.seed)
        kw = dict(prompt=pair["prompt"], negative_prompt=NEGATIVE,
                  num_inference_steps=20, guidance_scale=7.0,
                  generator=gen, width=INFER_RES[0], height=INFER_RES[1])
        t1 = time.time()
        if args.kind == "adapter":
            img = pipe(image=canny, adapter_conditioning_scale=args.cond_scale,
                       **kw).images[0]
        else:
            img = pipe(control_image=[canny], control_mode=[3],
                       controlnet_conditioning_scale=args.cond_scale,
                       **kw).images[0]
        img.save(os.path.join(args.out, f"{pair['id']}_after.png"))
        row = {"id": pair["id"], "split": pair["split"], "map": pair["map"],
               "weather": pair["weather"],
               "after": image_metrics(np.asarray(img), np.asarray(gt),
                                      np.asarray(bev))}
        row["after"]["infer_s"] = round(time.time()-t1, 1)
        print(pair["id"], row["after"], flush=True); results.append(row)
    out = {"pairs": results, "steps": 20, "seed": args.seed,
           "cond_scale": args.cond_scale, "kind": args.kind,
           "elapsed_s": round(time.time()-t0, 1),
           "peak_vram_mib": round(torch.cuda.max_memory_allocated()/1024**2)}
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"elapsed_s": out["elapsed_s"],
                      "peak_vram_mib": out["peak_vram_mib"]}))

def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("cache", cmd_cache), ("train", cmd_train),
                     ("eval", cmd_eval)):
        s = sub.add_parser(name); s.set_defaults(fn=fn)
        s.add_argument("--kind", choices=["adapter", "union"], required=True)
        s.add_argument("--model", required=True)
        if name == "cache":
            s.add_argument("--dataset", required=True)
            s.add_argument("--component", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--combos", type=int, default=4)
            s.add_argument("--batch", type=int, default=4)
            s.add_argument("--seed", type=int, default=0)
        elif name == "train":
            s.add_argument("--cache", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--batch", type=int, default=1)
            s.add_argument("--epochs", type=int, default=2)
            s.add_argument("--lr", type=float, default=2e-4)
            s.add_argument("--warmup", type=int, default=100)
            s.add_argument("--seed", type=int, default=0)
        else:
            s.add_argument("--dataset", required=True)
            s.add_argument("--component", required=True)
            s.add_argument("--lora", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--pair-ids", default="")
            s.add_argument("--cond-scale", type=float, default=0.6)
            s.add_argument("--seed", type=int, default=0)
    args = p.parse_args(); args.fn(args)

if __name__ == "__main__":
    main()
