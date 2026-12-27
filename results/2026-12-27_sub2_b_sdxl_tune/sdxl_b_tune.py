#!/usr/bin/env python3
"""서브2 B안(윤곽 조건 ControlNet) SDXL 전체학습 궁합 맞추기 2026-12-27.

B-full 기존 최고 ck800 cond0.3 SSIM 0.4207, 게이트 0.4383.
추가 옵션: --init-ckpt(이어학습), --freeze-unet/--freeze-cond,
--cond-scale-train(고정값 또는 rand:lo:hi), --cond-dropout(윤곽 0으로 지우는 확률).
C안 팔은 이 스크립트에 없다(Lee 확인 전 실행 금지).
부모 폴더 모듈 import 오류 수정: 스크립트 위치의 부모를 sys.path에 넣는다.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())
import numpy as np
from PIL import Image
from sdxl_lora_train import (INFER_RES, NEGATIVE, TRAIN_RES, image_metrics,
                             lr_factor, select_eval_pairs, _load_manifest,
                             _time_ids)

def load_canny(dataset, pair, res=TRAIN_RES):
    import torch
    c = Image.open(os.path.join(dataset, pair["canny"])).convert("RGB").resize(res)
    arr = np.asarray(c).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)

def cmd_train(args):
    import torch
    from diffusers import ControlNetModel, DDPMScheduler, UNet2DConditionModel
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    prep_meta = json.load(open(os.path.join(args.prep, "prep_meta.json")))
    pairs = _load_manifest(args.dataset)
    by_id = {p["id"]: p for p in pairs}
    train_idx = [i for i, p in enumerate(prep_meta["pairs"]) if p["split"] == "train"]
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    print(f"train={len(train_idx)} batch={args.batch} steps={args.steps} "
          f"init={args.init_ckpt} freeze_unet={args.freeze_unet} "
          f"freeze_cond={args.freeze_cond} cond_scale_train={args.cond_scale_train} "
          f"cond_dropout={args.cond_dropout}", flush=True)
    unet_src = os.path.join(args.init_ckpt, "unet") if args.init_ckpt else args.model
    unet_kw = {} if args.init_ckpt else {"subfolder": "unet", "variant": "fp16"}
    unet = UNet2DConditionModel.from_pretrained(
        unet_src, torch_dtype=torch.float16, **unet_kw).cuda().float()
    cond_model = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16, variant="fp16").cuda().float()
    if args.init_ckpt:
        cond_model.load_state_dict({k: v.float() for k, v in
            torch.load(os.path.join(args.init_ckpt, "cond.pt")).items()})
    unet.requires_grad_(not args.freeze_unet)
    cond_model.requires_grad_(not args.freeze_cond)
    if args.grad_ckpt:
        if not args.freeze_unet: unet.enable_gradient_checkpointing()
        if not args.freeze_cond: cond_model.enable_gradient_checkpointing()
    conds = {i: load_canny(args.dataset, by_id[prep_meta["pairs"][i]["id"]]).half()
             for i in train_idx}
    groups = []
    if not args.freeze_unet:
        groups.append({"params": list(unet.parameters()), "lr": args.lr_unet, "base": args.lr_unet})
    if not args.freeze_cond:
        groups.append({"params": list(cond_model.parameters()), "lr": args.lr_cond, "base": args.lr_cond})
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.999),
                            eps=1e-8, fused=True)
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
    tids = _time_ids(TRAIN_RES, "cuda", torch.float32)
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
        noisy = ac.sqrt() * lat + (1 - ac).sqrt() * noise
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr_factor(step, args.steps, args.warmup)
        if args.cond_scale_train.startswith("rand:"):
            _, lo, hi = args.cond_scale_train.split(":")
            cs = float(rng.uniform(float(lo), float(hi)))
        else:
            cs = float(args.cond_scale_train)
        cond = torch.stack([conds[i] for i in idxs]).cuda().float()
        if args.cond_dropout > 0:
            mask = torch.from_numpy(
                (rng.random(args.batch) >= args.cond_dropout).astype(np.float32)
            ).cuda().view(-1, 1, 1, 1)
            cond = cond * mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            down, mid = cond_model(
                noisy, t, encoder_hidden_states=emb, controlnet_cond=cond,
                added_cond_kwargs={"text_embeds": pooled,
                                   "time_ids": tids.repeat(args.batch, 1)},
                conditioning_scale=cs, return_dict=False)
            pred = unet(
                noisy, t, encoder_hidden_states=emb,
                added_cond_kwargs={"text_embeds": pooled,
                                   "time_ids": tids.repeat(args.batch, 1)},
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise)
        loss.backward()
        train_params = [p for g in groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        log_f.write(json.dumps({"step": step, "loss": round(loss.item(), 5),
                                "cond_scale": round(cs, 3),
                                "elapsed_s": round(time.time() - t0, 1)}) + "\n")
        if step % 100 == 0 or step == args.steps - 1:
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
    summary = {"steps": args.steps, "batch": args.batch,
               "epochs": round(args.steps * args.batch / len(train_idx), 2),
               "lr_unet": args.lr_unet, "lr_cond": args.lr_cond,
               "init_ckpt": args.init_ckpt, "freeze_unet": args.freeze_unet,
               "freeze_cond": args.freeze_cond,
               "cond_scale_train": args.cond_scale_train,
               "cond_dropout": args.cond_dropout, "seed": args.seed,
               "train_pairs": len(train_idx),
               "loss_first50": round(float(np.mean(losses[:50])), 4),
               "loss_last50": round(float(np.mean(losses[-50:])), 4),
               "elapsed_s": round(time.time() - t0, 1),
               "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)

def cmd_eval(args):
    import torch
    from diffusers import (AutoencoderKL, ControlNetModel, EulerDiscreteScheduler,
                           UNet2DConditionModel)
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    pairs_all = _load_manifest(args.dataset)
    if args.pair_ids:
        by = {p["id"]: p for p in pairs_all}
        pairs = [by[i] for i in args.pair_ids.split(",") if i]
    else:
        pairs = select_eval_pairs(pairs_all, args.n_town15, args.n_rain, args.n_train)
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    os.makedirs(args.out, exist_ok=True)
    print("eval pairs:", [p["id"] for p in pairs], flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        os.path.join(args.ckpt, "unet"), torch_dtype=torch.float16).cuda().eval()
    cond_model = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16, variant="fp16").cuda().eval()
    cond_model.load_state_dict({k: v.half() for k, v in
                                torch.load(os.path.join(args.ckpt, "cond.pt")).items()})
    scheduler = EulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    lat_h, lat_w = INFER_RES[1] // 8, INFER_RES[0] // 8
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
            c = Image.open(os.path.join(args.dataset, pair["canny"])).convert("RGB").resize(INFER_RES)
            canny = torch.from_numpy(np.asarray(c).astype(np.float32) / 255.0) \
                .permute(2, 0, 1)[None].cuda().half().repeat(2, 1, 1, 1)
            for t in scheduler.timesteps:
                inp = scheduler.scale_model_input(torch.cat([lat, lat]), t)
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
    out = {"ckpt": args.ckpt, "cond_scale": args.cond_scale, "steps": args.steps,
           "seed": args.seed, "guidance": args.guidance, "pairs": results,
           "mean_all": agg(results),
           "mean_town15": agg([r for r in results if r["map"] == "Town15"]),
           "mean_rain": agg([r for r in results if r["weather"] == "MidRainyNoon"]),
           "elapsed_s": round(time.time() - t0, 1),
           "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("mean_all", "elapsed_s", "peak_vram_gib")}), flush=True)

def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--dataset", default="b-depth-dataset-depth")
    tr.add_argument("--prep", default="c-direct-prep"); tr.add_argument("--cache", default="c-depth-cache")
    tr.add_argument("--model", default="sdxl-base-1.0")
    tr.add_argument("--controlnet", default="controlnet-canny-sdxl-1.0")
    tr.add_argument("--out", required=True); tr.add_argument("--init-ckpt", default="")
    tr.add_argument("--steps", type=int, default=1200); tr.add_argument("--batch", type=int, default=4)
    tr.add_argument("--lr-unet", type=float, default=1e-5); tr.add_argument("--lr-cond", type=float, default=2e-5)
    tr.add_argument("--warmup", type=int, default=50); tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--ckpts", default="400,800,1200"); tr.add_argument("--grad-ckpt", action="store_true")
    tr.add_argument("--freeze-unet", action="store_true"); tr.add_argument("--freeze-cond", action="store_true")
    tr.add_argument("--cond-scale-train", default="1.0"); tr.add_argument("--cond-dropout", type=float, default=0.0)
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", default="b-depth-dataset-depth")
    ev.add_argument("--cache", default="c-depth-cache"); ev.add_argument("--model", default="sdxl-base-1.0")
    ev.add_argument("--controlnet", default="controlnet-canny-sdxl-1.0")
    ev.add_argument("--ckpt", required=True); ev.add_argument("--out", required=True)
    ev.add_argument("--n-town15", type=int, default=6); ev.add_argument("--n-rain", type=int, default=6)
    ev.add_argument("--n-train", type=int, default=3); ev.add_argument("--pair-ids", default="")
    ev.add_argument("--steps", type=int, default=20); ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--cond-scale", type=float, default=0.3); ev.add_argument("--guidance", type=float, default=7.0)
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args(); args.fn(args)

if __name__ == "__main__":
    main()
