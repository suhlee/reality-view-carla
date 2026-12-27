#!/usr/bin/env python3
"""서브2 B안 보강 4종 (2026-12-27): 색 윤곽/깊이 윤곽/의미 윤곽/데이터 확장.

기준 레시피 = fresh-lowunet 전체학습(1600스텝 batch4 lr_unet5e-6
lr_cond2e-5 warmup50 seed0, cond_scale_train 1.0). 팔마다 단일 변수만 교체.
깊이센서 모드: 시맨틱 GT 입력 금지. 의미 윤곽은 DINO 특징 kmeans 의사라벨 경계.
체크포인트 선택: 학습 중 대표15 cond0.3 guidance2 평가로 best-so-far만 보관
(디스크 300GB 한도, 탈락 중간 체크포인트는 우리 생성물이라 삭제).
"""
import argparse, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())
import numpy as np
from PIL import Image
from sdxl_lora_train import (INFER_RES, NEGATIVE, TRAIN_RES, image_metrics,
                             lr_factor, make_color_condition,
                             select_eval_pairs, _encode_prompts, _time_ids)

BEV_N = 120

def load_spec(path):
    spec = json.load(open(path))
    base = os.path.dirname(os.path.abspath(path))
    for p in spec["pairs"]:
        for k in ("cond", "gt", "bev"):
            if p.get(k) and not os.path.isabs(p[k]):
                p[k] = os.path.normpath(os.path.join(base, p[k]))
    return spec

# ---------- prep-conds ----------
def edge_from_label(label, valid):
    e = np.zeros(label.shape, dtype=bool)
    d = (label[:, 1:] != label[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    e[:, 1:] |= d; e[:, :-1] |= d
    d = (label[1:] != label[:-1]) & valid[1:] & valid[:-1]
    e[1:] |= d; e[:-1] |= d
    return e

def dilate1(e):
    out = e.copy()
    out[1:] |= e[:-1]; out[:-1] |= e[1:]
    out[:, 1:] |= e[:, :-1]; out[:, :-1] |= e[:, 1:]
    return out

def save_edge(e, path):
    img = Image.fromarray((e * 255).astype(np.uint8)).convert("RGB")
    img.resize(INFER_RES, Image.NEAREST).save(path)

def cmd_prep_conds(args):
    t0 = time.time()
    manifest = json.load(open(os.path.join(args.dataset, "manifest.json")))
    pairs = manifest["pairs"]; n = len(pairs)
    rep15 = select_eval_pairs(pairs, 6, 6, 3)
    json.dump([p["id"] for p in rep15],
              open(os.path.join(args.out, "rep15_ids.json"), "w"))
    print("rep15", [p["id"] for p in rep15], flush=True)
    extra = np.memmap(os.path.join(args.prep, "bev_extra.f16"),
                      dtype=np.float16, mode="r", shape=(n, BEV_N, BEV_N, 3))
    feats = np.memmap(os.path.join(args.prep, "bev_feat.f16"),
                      dtype=np.float16, mode="r", shape=(n, BEV_N, BEV_N, 64))
    weight = np.memmap(os.path.join(args.prep, "bev_weight.f16"),
                       dtype=np.float16, mode="r", shape=(n, BEV_N, BEV_N))
    # DINO kmeans 의사라벨: train 쌍 관측 셀 표본으로 중심 학습 (GT 없음)
    rng = np.random.default_rng(0)
    samples = []
    for i, p in enumerate(pairs):
        if p["split"] != "train":
            continue
        w = np.asarray(weight[i], dtype=np.float32)
        f = np.asarray(feats[i], dtype=np.float32).reshape(-1, 64)
        idx = np.where(w.ravel() > 0.01)[0]
        if len(idx) > 800:
            idx = rng.choice(idx, 800, replace=False)
        samples.append(f[idx])
    X = np.concatenate(samples, axis=0)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xn = (X - mu) / sd
    print(f"kmeans sample {Xn.shape}", flush=True)
    K = args.kmeans_k
    centers = Xn[rng.choice(len(Xn), K, replace=False)].copy()
    for it in range(30):
        d = ((Xn[:, None, :] - centers[None]) ** 2).sum(axis=-1)
        lab = d.argmin(axis=1)
        new = centers.copy()
        for k in range(K):
            if (lab == k).any():
                new[k] = Xn[lab == k].mean(axis=0)
        shift = np.abs(new - centers).max(); centers = new
        print(f"kmeans iter {it} shift {shift:.5f} sizes "
              f"{np.bincount(lab, minlength=K).tolist()}", flush=True)
        if shift < 1e-4:
            break
    stats = {"color": [], "depth": [], "semantic": [], "canny": []}
    for arm in ("base", "color", "depth", "semantic"):
        os.makedirs(os.path.join(args.out, f"cond-{arm}"), exist_ok=True)
    spec_pairs = {arm: [] for arm in ("base", "color", "depth", "semantic")}
    for i, p in enumerate(pairs):
        bev = np.asarray(Image.open(os.path.join(args.dataset, p["bev"]))
                         .convert("RGB"))
        canny = np.asarray(Image.open(os.path.join(args.dataset, p["canny"]))
                           .convert("RGB"))
        stats["canny"].append(float((canny.max(axis=-1) > 0).mean()))
        color = make_color_condition(bev, canny)
        Image.fromarray(color).save(
            os.path.join(args.out, "cond-color", p["id"] + ".png"))
        stats["color"].append(float((color.max(axis=-1) >= 255).mean()))
        ex = np.asarray(extra[i], dtype=np.float32)
        height, logrng, seen = ex[..., 0], ex[..., 1], ex[..., 2] > 0.5
        e = np.zeros((BEV_N, BEV_N), dtype=bool)
        for a, b, sl_a, sl_b in (
                (height[:, 1:], height[:, :-1], (slice(None), slice(1, None)),
                 (slice(None), slice(None, -1))),
                (height[1:], height[:-1], (slice(1, None), slice(None)),
                 (slice(None, -1), slice(None)))):
            dh = np.abs(a - b)
            dl = np.abs(logrng[sl_a] - logrng[sl_b])
            both = seen[sl_a] & seen[sl_b]
            d = both & ((dh > 0.4) | (dl > 0.3))
            e[sl_a] |= d; e[sl_b] |= d
        e |= edge_from_label(seen.astype(np.int32),
                             np.ones_like(seen))  # 관측 경계(자차 주변 포함)
        e = dilate1(e)
        save_edge(e, os.path.join(args.out, "cond-depth", p["id"] + ".png"))
        stats["depth"].append(float(e.mean()))
        w = np.asarray(weight[i], dtype=np.float32)
        f = (np.asarray(feats[i], dtype=np.float32).reshape(-1, 64) - mu) / sd
        lab = np.empty(len(f), dtype=np.int32)
        for s in range(0, len(f), 4096):
            d = ((f[s:s + 4096, None, :] - centers[None]) ** 2).sum(axis=-1)
            lab[s:s + 4096] = d.argmin(axis=1)
        lab = lab.reshape(BEV_N, BEV_N)
        e2 = dilate1(edge_from_label(lab, w > 0.01))
        save_edge(e2, os.path.join(args.out, "cond-semantic", p["id"] + ".png"))
        stats["semantic"].append(float(e2.mean()))
        for arm in spec_pairs:
            cond = (os.path.join(os.path.abspath(args.dataset), p["canny"])
                    if arm == "base" else
                    os.path.join(os.path.abspath(args.out), f"cond-{arm}",
                                 p["id"] + ".png"))
            spec_pairs[arm].append({
                "id": p["id"], "split": p["split"], "map": p["map"],
                "weather": p["weather"], "run": p["run"],
                "prompt": p["prompt"], "cond": cond,
                "gt": os.path.join(os.path.abspath(args.dataset), p["gt"]),
                "bev": os.path.join(os.path.abspath(args.dataset), p["bev"])})
        if (i + 1) % 100 == 0:
            print(f"conds {i + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    for arm, ps in spec_pairs.items():
        json.dump({"pairs": ps, "arm": arm},
                  open(os.path.join(args.out, f"spec-{arm}.json"), "w"),
                  ensure_ascii=False)
    out = {k: {"edge_density_mean": round(float(np.mean(v)), 4)}
           for k, v in stats.items()}
    out["kmeans_k"] = K; out["kmeans_sample"] = int(len(Xn))
    out["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(args.out, "cond_stats.json"), "w"),
              indent=2)
    print(json.dumps(out), flush=True)

# ---------- prep-expand ----------
def cmd_prep_expand(args):
    import torch
    from diffusers import AutoencoderKL
    t0 = time.time()
    exp = json.load(open(os.path.join(args.expand_dataset, "manifest.json")))
    orig = json.load(open(os.path.join(args.dataset, "manifest.json")))
    rep15_ids = json.load(open(os.path.join(args.out, "rep15_ids.json")))
    disp_ids = [f"town10_disp_frame_{i:06d}" for i in range(30, 80)]
    # 균형 부분집합: (맵,날씨) 그룹마다 최대 cap, id 정렬 균등 간격
    groups = {}
    for p in exp["pairs"]:
        if p["split"] == "train":
            groups.setdefault((p["map"], p["weather"]), []).append(p)
    selected = []
    balance = {}
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda p: p["id"])
        if len(g) > args.cap:
            idx = [round(i * (len(g) - 1) / (args.cap - 1))
                   for i in range(args.cap)]
            g = [g[i] for i in sorted(set(idx))]
        balance[f"{key[0]}/{key[1]}"] = len(g)
        selected += g
    print("expand balance", balance, "total", len(selected), flush=True)
    by_id_orig = {p["id"]: (i, p) for i, p in enumerate(orig["pairs"])}
    spec_pairs, lat_src = [], []
    for p in selected:
        spec_pairs.append({
            "id": p["id"], "split": "train", "map": p["map"],
            "weather": p["weather"], "run": p["run"], "prompt": p["prompt"],
            "cond": os.path.join(os.path.abspath(args.expand_dataset),
                                 p["canny"]),
            "gt": os.path.join(os.path.abspath(args.expand_dataset), p["gt"]),
            "bev": os.path.join(os.path.abspath(args.expand_dataset),
                                p["bev"])})
        lat_src.append(("encode", spec_pairs[-1]["gt"]))
    for pid in rep15_ids + disp_ids:
        i, p = by_id_orig[pid]
        spec_pairs.append({
            "id": p["id"], "split": "eval", "map": p["map"],
            "weather": p["weather"], "run": p["run"], "prompt": p["prompt"],
            "cond": os.path.join(os.path.abspath(args.dataset), p["canny"]),
            "gt": os.path.join(os.path.abspath(args.dataset), p["gt"]),
            "bev": os.path.join(os.path.abspath(args.dataset), p["bev"])})
        lat_src.append(("cache", i))
    # 텍스트 임베딩: 기존 캐시 + 신규 프롬프트만 인코딩
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    prompts = sorted({p["prompt"] for p in spec_pairs} | {NEGATIVE})
    missing = [p for p in prompts if p not in text_emb]
    print("prompts", prompts, "missing", missing, flush=True)
    if missing:
        text_emb.update(_encode_prompts(args.model, missing))
    torch.save(text_emb, os.path.join(args.out, "expand-text.pt"))
    # latent: 학습쌍은 VAE 인코딩, 평가쌍은 기존 캐시 재사용
    cache_lat = torch.load(os.path.join(args.cache, "latents.pt"))
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    latents = [None] * len(spec_pairs)
    enc_idx = [i for i, (kind, _) in enumerate(lat_src) if kind == "encode"]
    with torch.no_grad():
        for s in range(0, len(enc_idx), 8):
            imgs = []
            for i in enc_idx[s:s + 8]:
                img = Image.open(lat_src[i][1]).convert("RGB") \
                    .resize(TRAIN_RES, Image.LANCZOS)
                arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            lat = vae.encode(torch.stack(imgs).cuda()).latent_dist.mean \
                * vae.config.scaling_factor
            assert torch.isfinite(lat).all()
            for j, i in enumerate(enc_idx[s:s + 8]):
                latents[i] = lat[j].half().cpu()
    del vae; torch.cuda.empty_cache()
    for i, (kind, v) in enumerate(lat_src):
        if kind == "cache":
            latents[i] = cache_lat[v]
    latents = torch.stack(latents)
    torch.save(latents, os.path.join(args.out, "expand-latents.pt"))
    json.dump({"pairs": spec_pairs, "arm": "expand", "balance": balance,
               "cap_per_group": args.cap},
              open(os.path.join(args.out, "spec-expand.json"), "w"),
              ensure_ascii=False)
    print(json.dumps({"train": len(selected), "balance": balance,
                      "latents": list(latents.shape),
                      "elapsed_s": round(time.time() - t0, 1)}), flush=True)

# ---------- 공통 평가 ----------
def eval_pairs(unet, cond_model, vae, scheduler, pairs, text_emb,
               cond_scale, guidance, seed, steps, out_dir, dtype):
    import torch
    os.makedirs(out_dir, exist_ok=True)
    lat_h, lat_w = INFER_RES[1] // 8, INFER_RES[0] // 8
    results = []
    with torch.no_grad():
        for pair in pairs:
            emb_p, pooled_p = text_emb[pair["prompt"]]
            emb_n, pooled_n = text_emb[NEGATIVE]
            emb = torch.cat([emb_n, emb_p]).cuda().to(dtype)
            pooled = torch.cat([pooled_n, pooled_p]).cuda().to(dtype)
            tids = _time_ids(INFER_RES, "cuda", dtype).repeat(2, 1)
            scheduler.set_timesteps(steps, device="cuda")
            gen = torch.Generator("cuda").manual_seed(seed)
            lat = torch.randn((1, 4, lat_h, lat_w), generator=gen,
                              device="cuda", dtype=dtype) \
                * scheduler.init_noise_sigma
            c = Image.open(pair["cond"]).convert("RGB").resize(INFER_RES)
            cond = torch.from_numpy(np.asarray(c).astype(np.float32) / 255.0) \
                .permute(2, 0, 1)[None].cuda().to(dtype).repeat(2, 1, 1, 1)
            for t in scheduler.timesteps:
                inp = scheduler.scale_model_input(torch.cat([lat, lat]), t)
                ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                       if dtype == torch.float32 else
                       torch.autocast("cuda", enabled=False))
                with ctx:
                    down, mid = cond_model(
                        inp, t, encoder_hidden_states=emb,
                        controlnet_cond=cond,
                        added_cond_kwargs={"text_embeds": pooled,
                                           "time_ids": tids},
                        conditioning_scale=cond_scale, return_dict=False)
                    pred = unet(
                        inp, t, encoder_hidden_states=emb,
                        added_cond_kwargs={"text_embeds": pooled,
                                           "time_ids": tids},
                        down_block_additional_residuals=down,
                        mid_block_additional_residual=mid).sample
                pred_n, pred_p = pred.chunk(2)
                pred = pred_n + guidance * (pred_p - pred_n)
                if dtype == torch.float16:
                    lat = scheduler.step(pred, t, lat).prev_sample
                else:
                    lat = scheduler.step(pred.float(), t, lat.float()) \
                        .prev_sample.to(dtype)
            img_lat = lat.float() / vae.config.scaling_factor
            img = vae.decode(img_lat).sample[0]
            img = ((img.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0) \
                .cpu().numpy().astype(np.uint8)
            gt = Image.open(pair["gt"]).convert("RGB").resize(INFER_RES)
            bev = Image.open(pair["bev"]).convert("RGB").resize(INFER_RES)
            Image.fromarray(img).save(
                os.path.join(out_dir, f"{pair['id']}_after.png"))
            gt.save(os.path.join(out_dir, f"{pair['id']}_gt.png"))
            bev.save(os.path.join(out_dir, f"{pair['id']}_bev.png"))
            cond_img = Image.open(pair["cond"]).convert("RGB").resize(INFER_RES)
            cond_img.save(os.path.join(out_dir, f"{pair['id']}_cond.png"))
            row = {"id": pair["id"], "split": pair["split"],
                   "map": pair["map"], "weather": pair["weather"],
                   "after": {**image_metrics(img, np.asarray(gt),
                                             np.asarray(bev)),
                             "coverage": round(
                                 float((img.max(axis=-1) > 8).mean()), 4)}}
            results.append(row)
    def agg(rows):
        if not rows:
            return None
        return {k: round(float(np.mean([r["after"][k] for r in rows])), 4)
                for k in rows[0]["after"]}
    return {"pairs": results, "mean_all": agg(results),
            "mean_town15": agg([r for r in results if r["map"] == "Town15"]),
            "mean_rain": agg([r for r in results
                              if r["weather"] == "MidRainyNoon"])}

# ---------- train ----------
def cmd_train(args):
    import torch
    from diffusers import (AutoencoderKL, ControlNetModel, DDPMScheduler,
                           EulerDiscreteScheduler, UNet2DConditionModel)
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    spec = load_spec(args.spec)
    pairs = spec["pairs"]
    train_idx = [i for i, p in enumerate(pairs) if p["split"] == "train"]
    rep15_ids = json.load(open(args.rep15))
    by_id = {p["id"]: p for p in pairs}
    rep15 = [by_id[i] for i in rep15_ids]
    latents = torch.load(args.latents)
    text_emb = torch.load(args.text_emb)
    print(f"arm={args.arm} train={len(train_idx)} steps={args.steps} "
          f"batch={args.batch} lr_unet={args.lr_unet} lr_cond={args.lr_cond} "
          f"seed={args.seed}", flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda().float()
    cond_model = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16, variant="fp16") \
        .cuda().float()
    conds = {}
    for i in train_idx:
        c = Image.open(pairs[i]["cond"]).convert("RGB").resize(TRAIN_RES)
        arr = np.asarray(c).astype(np.float32) / 255.0
        conds[i] = torch.from_numpy(arr).permute(2, 0, 1).half()
    groups = [{"params": list(unet.parameters()), "lr": args.lr_unet,
               "base": args.lr_unet},
              {"params": list(cond_model.parameters()), "lr": args.lr_cond,
               "base": args.lr_cond}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.999),
                            eps=1e-8, fused=True)
    scheduler = DDPMScheduler.from_pretrained(args.model,
                                              subfolder="scheduler")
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
    vae = None; eval_sched = None
    best = None  # (ssim, ckpt_step, dir)
    ckpt_scores = {}
    for step in range(args.steps):
        idxs = order[step * args.batch:(step + 1) * args.batch]
        embs, pooleds = [], []
        for i in idxs:
            e, p = text_emb[pairs[i]["prompt"]]
            embs.append(e); pooleds.append(p)
        emb = torch.cat(embs).cuda(); pooled = torch.cat(pooleds).cuda()
        t = torch.from_numpy(rng.integers(0, 1000, size=args.batch)).cuda()
        noise = torch.randn((args.batch,) + latents.shape[1:],
                            generator=gen, device="cuda")
        ac = alphas[t].view(-1, 1, 1, 1)
        lat = torch.stack([latents[i] for i in idxs]).cuda().float()
        noisy = ac.sqrt() * lat + (1 - ac).sqrt() * noise
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr_factor(step, args.steps, args.warmup)
        cond = torch.stack([conds[i] for i in idxs]).cuda().float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            down, mid = cond_model(
                noisy, t, encoder_hidden_states=emb, controlnet_cond=cond,
                added_cond_kwargs={"text_embeds": pooled,
                                   "time_ids": tids.repeat(args.batch, 1)},
                conditioning_scale=1.0, return_dict=False)
            pred = unet(
                noisy, t, encoder_hidden_states=emb,
                added_cond_kwargs={"text_embeds": pooled,
                                   "time_ids": tids.repeat(args.batch, 1)},
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in groups for p in g["params"]], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        log_f.write(json.dumps({"step": step, "loss": round(loss.item(), 5),
                                "elapsed_s": round(time.time() - t0, 1)})
                    + "\n")
        if step % 100 == 0 or step == args.steps - 1:
            print(f"step {step}/{args.steps} loss {loss.item():.4f} "
                  f"avg50 {np.mean(losses[-50:]):.4f} {time.time() - t0:.0f}s "
                  f"peak {torch.cuda.max_memory_allocated() / 1024**3:.1f}GiB",
                  flush=True)
            log_f.flush()
        if (step + 1) in ckpts:
            ck = step + 1
            d = os.path.join(args.out, f"ckpt{ck}")
            os.makedirs(d, exist_ok=True)
            unet.half().save_pretrained(os.path.join(d, "unet")); unet.float()
            torch.save({k: v.half().cpu()
                        for k, v in cond_model.state_dict().items()},
                       os.path.join(d, "cond.pt"))
            # 체크포인트 선택 평가 (대표15 cond0.3 guidance2)
            if vae is None:
                vae = AutoencoderKL.from_pretrained(
                    args.model, subfolder="vae", torch_dtype=torch.float32,
                    variant="fp16").cuda().eval()
                eval_sched = EulerDiscreteScheduler.from_pretrained(
                    args.model, subfolder="scheduler")
            unet.eval(); cond_model.eval()
            ev_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                  f"eval-{args.arm}-ck{ck}-g2")
            ev = eval_pairs(unet, cond_model, vae, eval_sched, rep15,
                            text_emb, 0.3, 2.0, 0, 20, ev_dir, torch.float32)
            ev.update({"arm": args.arm, "ckpt": ck, "cond_scale": 0.3,
                       "guidance": 2.0, "seed": 0, "in_train_eval": True})
            json.dump(ev, open(os.path.join(ev_dir, "metrics.json"), "w"),
                      ensure_ascii=False, indent=2)
            ssim = ev["mean_all"]["ssim_gt"]
            ckpt_scores[str(ck)] = ev["mean_all"]
            print(f"CKPT_EVAL {args.arm} ck{ck} ssim {ssim} "
                  f"{time.time() - t0:.0f}s", flush=True)
            if best is None or ssim > best[0]:
                if best is not None and os.path.isdir(best[2]):
                    shutil.rmtree(best[2])
                    print(f"pruned non-best {best[2]}", flush=True)
                best = (ssim, ck, d)
            else:
                shutil.rmtree(d)
                print(f"pruned non-best {d}", flush=True)
            unet.train(); cond_model.train()
    log_f.close()
    summary = {"arm": args.arm, "steps": args.steps, "batch": args.batch,
               "epochs": round(args.steps * args.batch / len(train_idx), 2),
               "lr_unet": args.lr_unet, "lr_cond": args.lr_cond,
               "seed": args.seed, "train_pairs": len(train_idx),
               "ckpt_scores_g2_cond0.3": ckpt_scores,
               "best_ckpt": best[1], "best_ssim_in_train": best[0],
               "loss_first50": round(float(np.mean(losses[:50])), 4),
               "loss_last50": round(float(np.mean(losses[-50:])), 4),
               "elapsed_s": round(time.time() - t0, 1),
               "peak_vram_gib": round(
                   torch.cuda.max_memory_allocated() / 1024**3, 2)}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    open(os.path.join(os.path.dirname(os.path.abspath(args.out)),
                      f"best-{args.arm}.txt"), "w") \
        .write(f"{best[1]} {best[0]}\n")
    print(json.dumps(summary), flush=True)

# ---------- eval (외부, fp16: 기준안 평가와 동일) ----------
def cmd_eval(args):
    import torch
    from diffusers import (AutoencoderKL, ControlNetModel,
                           EulerDiscreteScheduler, UNet2DConditionModel)
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    spec = load_spec(args.spec)
    by_id = {p["id"]: p for p in spec["pairs"]}
    if args.pair_ids:
        pairs = [by_id[i] for i in args.pair_ids.split(",") if i]
    else:
        ids = json.load(open(args.rep15))
        pairs = [by_id[i] for i in ids]
    text_emb = torch.load(args.text_emb)
    unet = UNet2DConditionModel.from_pretrained(
        os.path.join(args.ckpt, "unet"), torch_dtype=torch.float16) \
        .cuda().eval()
    cond_model = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16, variant="fp16") \
        .cuda().eval()
    cond_model.load_state_dict({k: v.half() for k, v in
                                torch.load(os.path.join(
                                    args.ckpt, "cond.pt")).items()})
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    scheduler = EulerDiscreteScheduler.from_pretrained(
        args.model, subfolder="scheduler")
    ev = eval_pairs(unet, cond_model, vae, scheduler, pairs, text_emb,
                    args.cond_scale, args.guidance, args.seed, args.steps,
                    args.out, torch.float16)
    ev.update({"ckpt": args.ckpt, "cond_scale": args.cond_scale,
               "guidance": args.guidance, "seed": args.seed,
               "steps": args.steps,
               "elapsed_s": round(time.time() - t0, 1),
               "peak_vram_gib": round(
                   torch.cuda.max_memory_allocated() / 1024**3, 2)})
    json.dump(ev, open(os.path.join(args.out, "metrics.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"mean_all": ev["mean_all"],
                      "elapsed_s": ev["elapsed_s"]}), flush=True)

def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd",
                                                         required=True)
    pc = sub.add_parser("prep-conds")
    pc.add_argument("--dataset", default="b-depth-dataset-depth")
    pc.add_argument("--prep", default="c-direct-prep")
    pc.add_argument("--out", required=True)
    pc.add_argument("--kmeans-k", type=int, default=8)
    pc.set_defaults(fn=cmd_prep_conds)
    pe = sub.add_parser("prep-expand")
    pe.add_argument("--dataset", default="b-depth-dataset-depth")
    pe.add_argument("--expand-dataset", required=True)
    pe.add_argument("--cache", default="c-depth-cache")
    pe.add_argument("--model", default="sdxl-base-1.0")
    pe.add_argument("--out", required=True)
    pe.add_argument("--cap", type=int, default=56)
    pe.set_defaults(fn=cmd_prep_expand)
    tr = sub.add_parser("train")
    tr.add_argument("--arm", required=True); tr.add_argument("--spec",
                                                            required=True)
    tr.add_argument("--latents", required=True)
    tr.add_argument("--text-emb", required=True)
    tr.add_argument("--rep15", required=True)
    tr.add_argument("--model", default="sdxl-base-1.0")
    tr.add_argument("--controlnet", default="controlnet-canny-sdxl-1.0")
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=1600)
    tr.add_argument("--batch", type=int, default=4)
    tr.add_argument("--lr-unet", type=float, default=5e-6)
    tr.add_argument("--lr-cond", type=float, default=2e-5)
    tr.add_argument("--warmup", type=int, default=50)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--ckpts", default="400,800,1200,1600")
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--spec", required=True)
    ev.add_argument("--text-emb", required=True)
    ev.add_argument("--rep15", default="")
    ev.add_argument("--pair-ids", default="")
    ev.add_argument("--model", default="sdxl-base-1.0")
    ev.add_argument("--controlnet", default="controlnet-canny-sdxl-1.0")
    ev.add_argument("--ckpt", required=True); ev.add_argument("--out",
                                                             required=True)
    ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--cond-scale", type=float, default=0.3)
    ev.add_argument("--guidance", type=float, default=2.0)
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args(); args.fn(args)

if __name__ == "__main__":
    main()
