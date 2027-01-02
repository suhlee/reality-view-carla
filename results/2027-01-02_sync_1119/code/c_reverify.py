#!/usr/bin/env python3
"""(깊이센서) 메인 C안 재검증 도구 (2026-12-27, Lee 지시).

기존 C직접(c_direct_cond.py/c_depth_cond.py) 레시피를 그대로 두고
감사 후보 궁합 변수만 하나씩 바꿀 수 있게 한 변형 도구다:
- eval: guidance / 평가 해상도 / cond-scale / seed / 주입 위치(s0만)
- train: head 초기화(zero/small) / BEV aspect(pad/stretch) / 주입 위치
  / 사전학습 초기값 / seed 고정(torch.manual_seed; 기존 학습은
  인코더·LoRA 초기화가 비고정이었다)
- pretrain: c_expand_pretrain.cmd_pretrain 복사 + 장치 버그 수정
  (CPU generator로 CUDA 텐서 normal_ -> cuda generator) + cond-mode
- sweep0: 단계0 무학습 진단. 모델 1회 로드로 guidance x cond x
  해상도 x seed 조합을 대표15에서 평가.
- media: 단계별 contact sheet + GT|결과 영상 재료.

조건 텐서/학습 루프/평가 루프는 c_depth_cond.py와 동일하게 유지하고
변수 지점만 인자화했다. 시맨틱 GT 없음, 깊이센서 조건만.
"""
import argparse
import json
import os
import statistics as st
import time

import numpy as np
from PIL import Image

from c_cond_encoder import (COND_H, COND_W, FEAT_DIM, build_encoder,
                            normalize_feat, residual_shapes_for)
from c_depth_cond import BEV_N, COND_CHANNELS
from sdxl_lora_train import (INFER_RES, LORA_ALPHA, LORA_RANK,
                             LORA_TARGETS, NEGATIVE, TRAIN_RES,
                             image_metrics, lr_factor)

HOME = os.path.expanduser("~/carla-work")
MODEL = os.path.join(HOME, "sdxl-base-1.0")
B_SSIM = 0.4283
B_EDGE = 0.3528
GATE_SSIM = B_SSIM + 0.01
GATE_EDGE = B_EDGE * 0.8


def load_cond2(prep_dir, idx, mean, std, n_pairs, mode="stretch"):
    """조건 텐서 (68,72,128). mode=pad면 BEV 67채널을 등방 축소
    (120->72) 후 가로 중앙 패딩으로 aspect 보존, canny는 기존대로
    화면 공간 72x128 area 리사이즈 유지(단일 변수)."""
    import torch
    import torch.nn.functional as F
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
                        w[..., None]], axis=-1)      # 120x120x67
    x = torch.from_numpy(x).permute(2, 0, 1)[None]
    if mode == "pad":
        x = F.interpolate(x, size=(COND_H, COND_H), mode="bilinear",
                          align_corners=False)
        pad = (COND_W - COND_H) // 2
        x = F.pad(x, (pad, COND_W - COND_H - pad, 0, 0))[0]
    else:
        x = F.interpolate(x, size=(COND_H, COND_W), mode="bilinear",
                          align_corners=False)[0]
    c = torch.from_numpy(np.asarray(canny[idx], dtype=np.float32)
                         / 255.0)[None, None]
    c = F.interpolate(c, size=(COND_H, COND_W), mode="area")[0]
    return torch.cat([x, c], dim=0).numpy()


def apply_inject(down, mid, inject):
    if inject == "s0":
        down = down[:3] + [d * 0 for d in down[3:]]
        mid = mid * 0
    return down, mid


def small_init_heads(encoder, seed):
    import torch
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for mod in (list(encoder.heads0) + [encoder.head_d0]
                    + list(encoder.heads1) + [encoder.head_d1]
                    + list(encoder.heads2) + [encoder.head_mid]):
            mod.weight.normal_(0, 0.01, generator=gen)
            mod.bias.zero_()


def agg(metrics):
    ps = metrics["pairs"]

    def mean(k, group=None):
        rows = [p for p in ps if group is None or group(p)]
        return round(st.mean(p["after"][k] for p in rows), 4) if rows else None

    groups = {
        "town15": lambda p: p["map"] == "Town15",
        "rain": lambda p: p["weather"] == "MidRainyNoon",
        "train3": lambda p: p["split"] == "train",
    }
    return {"n": len(ps), "ssim": mean("ssim_gt"), "psnr": mean("psnr_gt"),
            "edge_f1": mean("edge_f1_gt"),
            "hist_corr": mean("hist_corr_gt"),
            "groups_ssim": {g: mean("ssim_gt", f)
                            for g, f in groups.items()
                            if any(f(p) for p in ps)}}


# ---------- eval (모델 재사용 가능 코어) ----------

class Evaluator:
    def __init__(self, dataset, prep, cache, train_out):
        import torch
        from diffusers import EulerDiscreteScheduler, UNet2DConditionModel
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
        self.mean = np.array(self.prep_meta["feat_mean"], dtype=np.float32)
        self.std = np.array(self.prep_meta["feat_std"], dtype=np.float32)
        self.text_emb = torch.load(os.path.join(cache, "text_emb.pt"))
        self.unet = UNet2DConditionModel.from_pretrained(
            MODEL, subfolder="unet", torch_dtype=torch.float16,
            variant="fp16").to("cuda:0").eval()
        self.unet = get_peft_model(self.unet, LoraConfig(
            r=LORA_RANK, lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGETS))
        sd = load_file(os.path.join(train_out, "lora-final",
                                    "adapter_model.safetensors"))
        set_peft_model_state_dict(self.unet, sd)
        self.unet = self.unet.half().eval()
        self.encoder = build_encoder(in_ch=COND_CHANNELS).to("cuda:0").float().eval()
        self.encoder.load_state_dict(torch.load(
            os.path.join(train_out, "cond_encoder.pt")))
        self.scheduler = EulerDiscreteScheduler.from_pretrained(
            MODEL, subfolder="scheduler")
        self._vae = None

    def run(self, pair_ids, out, cond_scale=0.6, guidance=7.0, seed=0,
            res=INFER_RES, cond_mode="stretch", inject="all",
            steps=20, save_images=True):
        import torch
        import torch.nn.functional as F
        from diffusers import AutoencoderKL
        from sdxl_lora_train import _time_ids
        t_start = time.time()
        by_id = {p["id"]: p for p in self.pairs_all}
        pairs = [by_id[i] for i in pair_ids]
        os.makedirs(out, exist_ok=True)
        lat_h, lat_w = res[1] // 8, res[0] // 8
        shapes, mid_shape = residual_shapes_for(lat_h, lat_w)

        def resize_residuals(down, mid):
            o = []
            for d, (c, h, w) in zip(down, shapes):
                o.append(F.interpolate(d.float(), size=(h, w),
                                       mode="bilinear",
                                       align_corners=False).half())
            mid = F.interpolate(mid.float(), size=mid_shape[1:],
                                mode="bilinear",
                                align_corners=False).half()
            return o, mid

        latents_out, infer_s = {}, {}
        with torch.no_grad():
            for pair in pairs:
                t0 = time.time()
                cond = torch.from_numpy(load_cond2(
                    self.prep, self.prep_idx[pair["id"]], self.mean,
                    self.std, len(self.prep_meta["pairs"]),
                    cond_mode).astype(np.float32))[None].cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    down, mid = self.encoder(cond, scale=cond_scale)
                down, mid = apply_inject(down, mid, inject)
                down, mid = resize_residuals(down, mid)
                emb_p, pooled_p = self.text_emb[pair["prompt"]]
                emb_n, pooled_n = self.text_emb[NEGATIVE]
                emb = torch.cat([emb_n, emb_p]).cuda()
                pooled = torch.cat([pooled_n, pooled_p]).cuda()
                tids = _time_ids(res, "cuda", torch.float16).repeat(2, 1)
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
        # 8GiB: VAE를 상주시키면 다음 디노이징에서 OOM (단계0 실측).
        # 디코드 구간에만 GPU로 올리고 끝나면 CPU로 내린다.
        torch.cuda.empty_cache()
        if self._vae is None:
            self._vae = AutoencoderKL.from_pretrained(
                MODEL, subfolder="vae", torch_dtype=torch.float32,
                variant="fp16").eval()
        vae = self._vae.cpu()
        results = []
        with torch.no_grad():
            for pair in pairs:
                lat = latents_out[pair["id"]].cuda().float() \
                    / vae.config.scaling_factor
                img = vae.decode(lat.cpu()).sample[0]
                img = ((img.clamp(-1, 1) + 1) * 127.5) \
                    .permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                # GT/BEV는 항상 네이티브 768x432. 생성 해상도가 낮으면
                # 생성본만 업스케일해 비교한다. GT까지 축소 후 비교하면
                # 양쪽이 뭉개져 SSIM이 부풀려진다 (단계0 1차 실측 0.52).
                gt = Image.open(os.path.join(self.dataset, pair["gt"])) \
                    .convert("RGB").resize(INFER_RES)
                bev = Image.open(os.path.join(self.dataset, pair["bev"])) \
                    .convert("RGB").resize(INFER_RES)
                if save_images:
                    Image.fromarray(img).save(os.path.join(
                        out, f"{pair['id']}_after.png"))
                    gt.save(os.path.join(out, f"{pair['id']}_gt.png"))
                    bev.save(os.path.join(out, f"{pair['id']}_bev.png"))
                if res != INFER_RES:
                    img_m = np.asarray(Image.fromarray(img)
                                       .resize(INFER_RES))
                else:
                    img_m = img
                gt_m, bev_m = np.asarray(gt), np.asarray(bev)
                row = {"id": pair["id"], "split": pair["split"],
                       "map": pair["map"], "weather": pair["weather"],
                       "after": {**image_metrics(img_m, gt_m, bev_m),
                                 "infer_s": infer_s[pair["id"]]}}
                results.append(row)
        vae.to("cpu")
        torch.cuda.empty_cache()
        outj = {"pairs": results, "steps": steps, "seed": seed,
                "cond_scale": cond_scale, "guidance": guidance,
                "res": list(res), "cond_mode": cond_mode,
                "inject": inject,
                "elapsed_s": round(time.time() - t_start, 1)}
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(outj, f, ensure_ascii=False, indent=2)
        print(out, json.dumps(agg(outj)), flush=True)
        return outj


def cmd_eval(args):
    ev = Evaluator(args.dataset, args.prep, args.cache, args.train_out)
    res = tuple(int(x) for x in args.res.split("x"))
    ev.run(args.pair_ids.split(","), args.out, cond_scale=args.cond_scale,
           guidance=args.guidance, seed=args.seed, res=res,
           cond_mode=args.cond_mode, inject=args.inject)


def cmd_sweep0(args):
    """단계0: 기존 C직접 체크포인트 무학습 진단."""
    ev = Evaluator(args.dataset, args.prep, args.cache, args.train_out)
    ids = args.pair_ids.split(",")
    os.makedirs(args.out, exist_ok=True)
    rows = []
    plan = []
    for res in ((768, 432), (512, 288)):
        for g in (1.0, 1.5, 2.0, 3.0, 7.0):
            for cs in (0.0, 0.6):
                plan.append((res, g, cs, 0))
    # seed1 재현성: 768 전 guidance + 512 guidance 2/7
    for g in (1.0, 1.5, 2.0, 3.0, 7.0):
        for cs in (0.0, 0.6):
            plan.append(((768, 432), g, cs, 1))
    for g in (2.0, 7.0):
        for cs in (0.0, 0.6):
            plan.append(((512, 288), g, cs, 1))
    for res, g, cs, seed in plan:
        name = f"r{res[0]}_g{g}_c{cs}_s{seed}"
        odir = os.path.join(args.out, name)
        if os.path.exists(os.path.join(odir, "metrics.json")):
            with open(os.path.join(odir, "metrics.json")) as f:
                m = json.load(f)
            print("skip done", name, flush=True)
        else:
            m = ev.run(ids, odir, cond_scale=cs, guidance=g, seed=seed,
                       res=res, save_images=(seed == 0))
        a = agg(m)
        rows.append({"res": list(res), "guidance": g, "cond_scale": cs,
                     "seed": seed, **a})
        with open(os.path.join(args.out, "sweep0.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    # 요약: (res,guidance)별 cond 이득 seed 평균
    summ = []
    for res in ((768, 432), (512, 288)):
        for g in (1.0, 1.5, 2.0, 3.0, 7.0):
            c0 = [r for r in rows if r["res"] == list(res)
                  and r["guidance"] == g and r["cond_scale"] == 0.0]
            c6 = [r for r in rows if r["res"] == list(res)
                  and r["guidance"] == g and r["cond_scale"] == 0.6]
            if c0 and c6:
                s0 = st.mean(r["ssim"] for r in c0)
                s6 = st.mean(r["ssim"] for r in c6)
                summ.append({
                    "res": list(res), "guidance": g,
                    "ssim_cond0": round(s0, 4), "ssim_cond0.6": round(s6, 4),
                    "cond_gain": round(s6 - s0, 4),
                    "edge_cond0.6": round(
                        st.mean(r["edge_f1"] for r in c6), 4),
                    "seeds": sorted(set(r["seed"] for r in c6))})
    with open(os.path.join(args.out, "sweep0_summary.json"), "w") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1), flush=True)


# ---------- pretrain (장치 버그 수정 + cond-mode) ----------

def cmd_pretrain(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    t0 = time.time()
    torch.manual_seed(args.seed)
    with open(os.path.join(args.prep, "prep_meta.json")) as f:
        prep_meta = json.load(f)
    mean = np.array(prep_meta["feat_mean"], dtype=np.float32)
    std = np.array(prep_meta["feat_std"], dtype=np.float32)
    pairs = prep_meta["pairs"]
    n = len(pairs)
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    with open(os.path.join(args.cache, "cache_meta.json")) as f:
        cache_pairs = json.load(f)["pairs"]
    assert [p["id"] for p in cache_pairs] == [p["id"] for p in pairs]
    train_idx = [i for i, p in enumerate(pairs) if p["split"] == "train"]
    eval_idx = [i for i, p in enumerate(pairs) if p["split"] == "eval"]
    conds = {i: load_cond2(args.prep, i, mean, std, n, args.cond_mode)
             .astype(np.float16) for i in train_idx + eval_idx}
    print(f"pretrain train={len(train_idx)} eval={len(eval_idx)} "
          f"cond_mode={args.cond_mode}", flush=True)
    encoder = build_encoder(in_ch=COND_CHANNELS).to("cuda:0").float()
    aux0 = nn.Conv2d(320, 4, 1).cuda()
    aux1 = nn.Conv2d(640, 4, 1).cuda()
    aux2 = nn.Conv2d(1280, 4, 1).cuda()
    params = (list(encoder.parameters()) + list(aux0.parameters())
              + list(aux1.parameters()) + list(aux2.parameters()))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4,
                            betas=(0.9, 0.999))

    def predict(cond):
        s0 = encoder.s0(encoder.stem(cond))
        s1 = encoder.s1(encoder.down1(s0))
        s2 = encoder.s2(encoder.down2(s1))
        p0 = aux0(s0)
        p1 = F.interpolate(aux1(s1), size=p0.shape[-2:],
                           mode="bilinear", align_corners=False)
        p2 = F.interpolate(aux2(s2), size=p0.shape[-2:],
                           mode="bilinear", align_corners=False)
        return p0, p1, p2

    def eval_mse():
        encoder.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(eval_idx), args.batch):
                idx = eval_idx[i:i + args.batch]
                cond = torch.from_numpy(np.stack(
                    [conds[j].astype(np.float32) for j in idx])).cuda()
                tgt = latents[idx].cuda().float()
                p0, _, _ = predict(cond)
                tot += F.mse_loss(p0, tgt, reduction="sum").item()
                cnt += tgt.numel()
        encoder.train()
        return tot / cnt

    base_eval = eval_mse()
    print(f"eval latent MSE before {base_eval:.4f}", flush=True)
    rng = np.random.default_rng(args.seed)
    total_steps = args.steps
    order = []
    while len(order) < total_steps * args.batch:
        order += list(rng.permutation(train_idx))
    losses = []
    encoder.train()
    for step in range(total_steps):
        idx = [int(j) for j in
               order[step * args.batch:(step + 1) * args.batch]]
        cond = torch.from_numpy(np.stack(
            [conds[j].astype(np.float32) for j in idx])).cuda()
        tgt = latents[idx].cuda().float()
        flip = torch.rand(len(idx), device="cuda") < 0.5
        cond[flip] = cond[flip].flip(-1)
        tgt[flip] = tgt[flip].flip(-1)
        for b in range(len(idx)):
            if rng.random() < 0.3:
                h, w = cond.shape[-2], cond.shape[-1]
                mh, mw = int(h * rng.uniform(0.15, 0.4)), \
                    int(w * rng.uniform(0.15, 0.4))
                y = int(rng.integers(0, h - mh + 1))
                x = int(rng.integers(0, w - mw + 1))
                cond[b, :, y:y + mh, x:x + mw] = 0
        lr = args.lr * min(1.0, (step + 1) / 50) * 0.5 * (
            1 + np.cos(np.pi * step / total_steps))
        for g in opt.param_groups:
            g["lr"] = float(lr)
        p0, p1, p2 = predict(cond)
        loss = (F.mse_loss(p0, tgt) + 0.3 * F.mse_loss(p1, tgt)
                + 0.1 * F.mse_loss(p2, tgt))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % 200 == 0 or step == total_steps - 1:
            print(f"pretrain step {step}/{total_steps} "
                  f"loss {loss.item():.4f} "
                  f"avg100 {np.mean(losses[-100:]):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    final_eval = eval_mse()
    print(f"eval latent MSE after {final_eval:.4f}", flush=True)
    # 장치 버그 수정 지점: cuda generator 사용
    small_init_heads(encoder, args.seed)
    os.makedirs(args.out, exist_ok=True)
    torch.save(encoder.state_dict(),
               os.path.join(args.out, "cond_encoder_pretrained.pt"))
    summary = {"steps": total_steps, "batch": args.batch, "lr": args.lr,
               "seed": args.seed, "cond_mode": args.cond_mode,
               "train_pairs": len(train_idx),
               "eval_pairs": len(eval_idx),
               "eval_latent_mse_before": round(base_eval, 4),
               "eval_latent_mse_after": round(final_eval, 4),
               "loss_first100": round(float(np.mean(losses[:100])), 4),
               "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "head_init": "normal std0.01 (was zero-conv)",
               "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "pretrain_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)
    return summary


# ---------- train (변수 인자화) ----------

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
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    conds = {i: load_cond2(args.prep, i, mean, std, n_pairs,
                           args.cond_mode).astype(np.float16)
             for i in train_idx}
    print(f"train pairs={len(train_idx)} cond_mode={args.cond_mode} "
          f"inject={args.inject} head_init={args.head_init} "
          f"seed={args.seed}", flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        MODEL, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").to("cuda:0")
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
    encoder = build_encoder(in_ch=COND_CHANNELS).to("cuda:0").float()
    if args.init_encoder:
        encoder.load_state_dict(torch.load(args.init_encoder))
        print(f"init encoder from {args.init_encoder}", flush=True)
    if args.head_init == "small":
        small_init_heads(encoder, args.seed)
        print("head small-init std0.01 applied", flush=True)
    lora_params = [p_ for p_ in unet.parameters() if p_.requires_grad]
    enc_params = list(encoder.parameters())
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora},
        {"params": enc_params, "lr": args.lr_enc}],
        weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    scheduler = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")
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
            down, mid = apply_inject(down, mid, args.inject)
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
        if step % 200 == 0 or step == total_steps - 1:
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
               "seed": args.seed, "cond_mode": args.cond_mode,
               "inject": args.inject, "head_init": args.head_init,
               "init_encoder": args.init_encoder or None,
               "train_pairs": len(train_idx),
               "cond_channels": COND_CHANNELS,
               "loss_first100": round(float(np.mean(losses[:100])), 4),
               "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "elapsed_s": round(time.time() - t_start, 1),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)
    return summary


# ---------- media ----------

def cmd_media(args):
    """--cols label:evaldir,label:evaldir... 첫 열 GT는 첫 evaldir에서.
    --disp evaldir --label 이름 (GT|결과 영상 재료)"""
    from PIL import ImageDraw
    os.makedirs(args.out, exist_ok=True)
    cols = []
    for spec in args.cols.split(","):
        label, d = spec.split(":", 1)
        with open(os.path.join(d, "metrics.json")) as f:
            m = json.load(f)
        cols.append((label, d, m, agg(m)))
    pairs = cols[0][2]["pairs"]
    sel = [pairs[i] for i in (0, 3, 6, 9, 12, 14) if i < len(pairs)]
    TW, TH = 384, 216
    ncol = 1 + len(cols)
    sheet = Image.new("RGB", (TW * ncol, (TH + 22) * len(sel) + 26),
                      (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    titles = ["GT"] + [f"{c[0]} ssim={c[3]['ssim']:.4f}" for c in cols]
    for j, t in enumerate(titles):
        draw.text((j * TW + 6, 6), t, fill=(255, 255, 0))
    per = [{p["id"]: p["after"]["ssim_gt"] for p in c[2]["pairs"]}
           for c in cols]
    for i, p in enumerate(sel):
        pid = p["id"]
        y = 26 + i * (TH + 22)
        gt = Image.open(os.path.join(cols[0][1], f"{pid}_gt.png")) \
            .resize((TW, TH))
        sheet.paste(gt, (0, y + 22))
        for j, c in enumerate(cols):
            img = Image.open(os.path.join(c[1], f"{pid}_after.png")) \
                .resize((TW, TH))
            sheet.paste(img, ((j + 1) * TW, y + 22))
        draw.text((6, y + 5), pid + " " + " ".join(
            f"{cols[j][0]}={per[j][pid]:.3f}" for j in range(len(cols))),
            fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    print("sheet", sheet.size, flush=True)
    if args.disp:
        with open(os.path.join(args.disp, "metrics.json")) as f:
            disp = json.load(f)
        frames_dir = os.path.join(args.out, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        for i, p in enumerate(disp["pairs"]):
            pid = p["id"]
            gt = Image.open(os.path.join(args.disp, f"{pid}_gt.png")) \
                .resize((768, 432))
            res = Image.open(os.path.join(args.disp, f"{pid}_after.png")) \
                .resize((768, 432))
            frame = Image.new("RGB", (1536, 432 + 28), (15, 15, 15))
            frame.paste(gt, (0, 28)); frame.paste(res, (768, 28))
            d = ImageDraw.Draw(frame)
            d.text((8, 7), "GT", fill=(255, 255, 0))
            d.text((776, 7), f"{args.label} {pid}", fill=(255, 255, 0))
            frame.save(os.path.join(frames_dir, f"f{i:03d}.png"))
        print("frames", len(disp["pairs"]), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--dataset", required=True)
        sp.add_argument("--prep", required=True)
        sp.add_argument("--cache", required=True)

    ev = sub.add_parser("eval"); common(ev)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", required=True)
    ev.add_argument("--cond-scale", type=float, default=0.6)
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--res", default="768x432")
    ev.add_argument("--cond-mode", default="stretch")
    ev.add_argument("--inject", default="all")
    ev.set_defaults(fn=cmd_eval)

    sw = sub.add_parser("sweep0"); common(sw)
    sw.add_argument("--train-out", required=True)
    sw.add_argument("--out", required=True)
    sw.add_argument("--pair-ids", required=True)
    sw.set_defaults(fn=cmd_sweep0)

    pt = sub.add_parser("pretrain")
    pt.add_argument("--prep", required=True)
    pt.add_argument("--cache", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--steps", type=int, default=2300)
    pt.add_argument("--batch", type=int, default=8)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--cond-mode", default="stretch")
    pt.set_defaults(fn=cmd_pretrain)

    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cache", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--init-encoder", default="")
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--cond-mode", default="stretch")
    tr.add_argument("--inject", default="all")
    tr.add_argument("--head-init", default="zero")
    tr.set_defaults(fn=cmd_train)

    md = sub.add_parser("media")
    md.add_argument("--out", required=True)
    md.add_argument("--cols", required=True)
    md.add_argument("--disp", default="")
    md.add_argument("--label", default="")
    md.set_defaults(fn=cmd_media)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
