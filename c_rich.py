#!/usr/bin/env python3
"""(깊이센서) C안 재실험: 학습된 조건 인코더에 센서 깊이 조건 입력.

기존 C안(c_cond_encoder.py)은 DA3 추정 깊이로 만든 A안 특징 BEV
(PCA64)+가중치+canny 66채널을 T2I-Adapter식 인코더로 SDXL에
넣었다(대표 7쌍 SSIM 0.393, 옛 B안 0.416 미달). 이번에는
깊이센서 조건으로 처음부터 다시 만든다:

- 조건 68채널 = 센서 깊이 한 점+빈 셀 1칸 채움으로 투영한
  DINOv2 특징 BEV(PCA64, A안 센서 팔 방식 그대로)
  + 높이 숫자(셀별 최고점 z) + 깊이 숫자(셀별 최소 센서 거리 log)
  + 관측 커버리지(특징 가중치) + 깊이 투영 BEV canny(B안 조건).
  시맨틱 GT는 수집에도 없고 입력으로 쓰지 않는다.
- 데이터: B안 깊이 팔과 같은 303쌍 학습, 같은 대표 15쌍 평가
  (Town15 6 + 비 6 + train 3), 표시 연속 50프레임도 B안과 동일 구간.
- 학습: 2,424스텝(B안 combos4 x 2epoch와 같은 스텝 수, 쌍당 8회),
  LoRA r16 lr2e-4(B안 동일) + 조건 인코더 lr5e-4(기존 C안 동일),
  warmup100, 512x288. B안과 다른 점: 동결 ControlNet 대신 학습
  인코더, noise/timestep 매 스텝 재샘플링(B안은 쌍당 4조합 캐시 반복).
- 평가: seed0, 20스텝, 768x432, cond-scale 스윕(0.6 확정값 포함).
  게이트: B안 깊이 팔 0.428 대비 ΔSSIM +0.01, 엣지 유지 80%.

단계: prep(DINO 특징/깊이 숫자 BEV memmap) -> cache(기존 C안 재사용)
-> train -> eval. CARLA와 동시 실행 금지.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from c_cond_encoder import (COND_H, COND_W, FEAT_DIM, build_encoder,
                            normalize_feat, residual_shapes_for)
from sdxl_lora_train import (INFER_RES, LORA_ALPHA, LORA_RANK,
                             LORA_TARGETS, NEGATIVE, TRAIN_RES,
                             image_metrics, lr_factor, select_eval_pairs)

# 특징64 + 높이 + log깊이 + 커버리지 + canny
COND_CHANNELS = FEAT_DIM + 4 + 12
BEV_N = 120


# ---------- prep ----------

def _height_depth_maps(depths):
    """전해상도 센서 깊이 -> 120x120 (높이 최고점, 최소 거리, 관측 마스크).

    b_depth_dataset.depth_bev와 같은 투영/자차 제외 규칙을 쓴다.
    빈 셀은 0으로 두고 관측 마스크로 구분한다(채움은 호출자 몫).
    """
    from da3_depth import CAMERAS, RIG, ground_range
    extent, res = 15.0, 0.25
    height = np.full((BEV_N, BEV_N), -np.inf, dtype=np.float32)
    rng_min = np.full((BEV_N, BEV_N), np.inf, dtype=np.float32)
    for name in CAMERAS:
        depth = depths[name]
        h, w = depth.shape
        _t, _theta, dirs = ground_range(name, w, h)
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
        pts = np.array(RIG[name]["pos"], dtype=np.float32)[None, None, :] \
            + dirs.astype(np.float32) * depth[..., None].astype(np.float32)
        valid &= ~((np.abs(pts[..., 0]) < 2.6)
                   & (np.abs(pts[..., 1]) < 1.2) & (pts[..., 2] < 1.6))
        ix = ((pts[..., 1] + extent) / res).astype(int)
        iy = ((extent - pts[..., 0]) / res).astype(int)
        ok = valid & (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
        iy, ix = iy[ok], ix[ok]
        z, d = pts[..., 2][ok], depth[ok].astype(np.float32)
        order = np.argsort(z)          # 오름차순으로 찍으면 최고점이 남음
        height[iy[order], ix[order]] = z[order]
        order = np.argsort(-d)         # 내림차순으로 찍으면 최소 거리가 남음
        rng_min[iy[order], ix[order]] = d[order]
    seen = np.isfinite(height)
    height[~seen] = 0.0
    rng_min[~seen] = 0.0
    return height, rng_min, seen.astype(np.float32)


def cmd_prep(args):
    """쌍별 DINO 특징(원본 패치) 저장 -> PCA64 -> 특징/숫자 BEV memmap."""
    from da3_depth import CAMERAS, RIG
    from da3_multiview import VIEWS, decode_carla_depth, unfold_view
    from dinov2_lss import (LSS_VIEWS, build_dinov2, depth_distribution,
                            dino_features, fill_empty, merge_bev,
                            sample_grid, splat_bev)
    t_start = time.time()
    with open(os.path.join(args.dataset, "manifest.json")) as f:
        pairs = json.load(f)["pairs"]
    n = len(pairs)
    os.makedirs(args.out, exist_ok=True)
    dino, info = build_dinov2(os.path.expanduser(args.dino_weights),
                              "vits14")
    assert not info["missing"], info
    # 뷰 기하(방향/축각)는 리그 고정이라 첫 프레임에서 한 번만 뽑는다
    view_geom = {}
    raw_path = os.path.join(args.out, "raw_patch_feat.f16")
    raw = np.memmap(raw_path, dtype=np.float16, mode="w+",
                    shape=(n, 12, 972, 384))
    grid_depth = np.memmap(os.path.join(args.out, "grid_depth.f16"),
                           dtype=np.float16, mode="w+",
                           shape=(n, 12, 972))
    extra = np.memmap(os.path.join(args.out, "bev_extra.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, 3))  # 높이, log거리, 관측
    canny = np.memmap(os.path.join(args.out, "canny.u8"),
                      dtype=np.uint8, mode="w+", shape=(n, 432, 768))
    for i, p in enumerate(pairs):
        frame_dir = os.path.join(
            args.data_root, p["run"],
            f"frame_{p['source_frame_index']:06d}")
        images, depths = {}, {}
        for name in CAMERAS:
            images[name] = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
            depths[name] = decode_carla_depth(np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}_depth.png"))
                .convert("RGB")))
        vi = 0
        for name in CAMERAS:
            for view_name in LSS_VIEWS:
                yaw, pitch = VIEWS[view_name]
                view = unfold_view(images[name], None, name, yaw, pitch)
                feat = dino_features(dino, [view["image"]])[0]
                raw[i, vi] = feat.reshape(-1, 384).astype(np.float16)
                sensor_view = depths[name][view["src_v"], view["src_u"]]
                grid_depth[i, vi] = sample_grid(
                    sensor_view).ravel().astype(np.float16)
                if (name, view_name) not in view_geom:
                    view_geom[(name, view_name)] = (
                        sample_grid(view["dirs"]).reshape(-1, 3),
                        sample_grid(np.cos(view["axis_angle"])).ravel())
                vi += 1
        height, rng_min, seen = _height_depth_maps(depths)
        extra[i, :, :, 0] = height
        extra[i, :, :, 1] = np.where(
            seen > 0, np.log(np.clip(rng_min, 0.5, 30.0)), 0.0)
        extra[i, :, :, 2] = seen
        c = np.asarray(Image.open(os.path.join(
            args.dataset, p["canny"])).convert("L"))
        canny[i] = (c > 0).astype(np.uint8) * 255
        if (i + 1) % 50 == 0:
            print(f"prep pass1 {i+1}/{n} {time.time()-t_start:.0f}s",
                  flush=True)
    raw.flush(); grid_depth.flush(); extra.flush(); canny.flush()
    del dino
    import torch
    torch.cuda.empty_cache()

    # PCA64 기저: train 쌍 패치 표본(4개 중 1개)으로 공분산 추정
    train_idx = [i for i, p in enumerate(pairs) if p["split"] == "train"]
    samples = []
    for i in train_idx:
        samples.append(np.asarray(raw[i], dtype=np.float32)
                       .reshape(-1, 384)[::4])
    samples = np.concatenate(samples, axis=0)
    mean = samples.mean(axis=0)
    cov = np.cov((samples - mean).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, comps = vals[order], vecs[:, order].T[:FEAT_DIM]
    print(f"pca64 var ratio {vals[:FEAT_DIM].sum()/vals.sum():.4f} "
          f"samples {len(samples)}", flush=True)
    del samples

    feats = np.memmap(os.path.join(args.out, "bev_feat.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, FEAT_DIM))
    weights = np.memmap(os.path.join(args.out, "bev_weight.f16"),
                        dtype=np.float16, mode="w+",
                        shape=(n, BEV_N, BEV_N))
    cov_pre, cov_post, hd_cov = [], [], []
    for i, p in enumerate(pairs):
        parts = []
        vi = 0
        for name in CAMERAS:
            for view_name in LSS_VIEWS:
                dirs, cos_axis = view_geom[(name, view_name)]
                feat64 = (np.asarray(raw[i, vi], dtype=np.float32)
                          - mean) @ comps.T
                prob = depth_distribution(
                    np.asarray(grid_depth[i, vi], dtype=np.float32),
                    "gt_point")
                prob = prob * (((cos_axis + 1.0) / 2.0) ** 2)[:, None]
                parts.append(splat_bev(
                    feat64.astype(np.float32), dirs,
                    np.array(RIG[name]["pos"]), prob))
                vi += 1
        feat, weight = merge_bev(parts)
        cov_pre.append(float((weight > 0.01).mean()))
        feat, weight = fill_empty(feat, weight)
        cov_post.append(float((weight > 0.01).mean()))
        feats[i] = feat.astype(np.float16)
        weights[i] = weight.astype(np.float16)
        # 높이/log거리 빈 셀도 같은 1칸 채움(관측 마스크 가중)
        ex = np.asarray(extra[i], dtype=np.float32)
        hd, _w = fill_empty(ex[:, :, :2], ex[:, :, 2])
        extra[i, :, :, :2] = hd.astype(np.float16)
        hd_cov.append(float((ex[:, :, 2] > 0).mean()))
        if (i + 1) % 100 == 0:
            print(f"prep pass2 {i+1}/{n} {time.time()-t_start:.0f}s",
                  flush=True)
    feats.flush(); weights.flush(); extra.flush()
    # 채널 표준화 통계: train 쌍 관측 셀 표본
    rng = np.random.default_rng(0)
    cells_all = []
    for i in train_idx:
        w = np.asarray(weights[i], dtype=np.float32)
        cells = np.asarray(feats[i], dtype=np.float32)[w > 0.01]
        idx = rng.choice(len(cells), size=min(2000, len(cells)),
                         replace=False)
        cells_all.append(cells[idx])
    cells_all = np.concatenate(cells_all, axis=0)
    meta = {"pairs": [{"id": p["id"], "split": p["split"],
                       "prompt": p["prompt"]} for p in pairs],
            "feat_mean": cells_all.mean(axis=0).tolist(),
            "feat_std": cells_all.std(axis=0).tolist(),
            "cond_channels": COND_CHANNELS,
            "feat_coverage_pre_fill": round(float(np.mean(cov_pre)), 4),
            "feat_coverage_post_fill": round(float(np.mean(cov_post)), 4),
            "height_depth_coverage": round(float(np.mean(hd_cov)), 4),
            "pca64_var_ratio": round(
                float(vals[:FEAT_DIM].sum() / vals.sum()), 4),
            "elapsed_s": round(time.time() - t_start, 1)}
    with open(os.path.join(args.out, "prep_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("feat_coverage_pre_fill",
                       "feat_coverage_post_fill",
                       "height_depth_coverage", "pca64_var_ratio",
                       "elapsed_s")}))
    return meta


def load_cond(prep_dir, idx, mean, std, n_pairs=None):
    """쌍 하나의 조건 텐서 재료 (numpy): (68,72,128) float32."""
    import torch
    import torch.nn.functional as F
    if n_pairs is None:
        with open(os.path.join(prep_dir, "prep_meta.json")) as f:
            n_pairs = len(json.load(f)["pairs"])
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
    x = F.interpolate(x, size=(COND_H, COND_W), mode="bilinear",
                      align_corners=False)[0]
    c = torch.from_numpy(np.asarray(canny[idx], dtype=np.float32)
                         / 255.0)[None, None]
    c = F.interpolate(c, size=(COND_H, COND_W), mode="area")[0]
    rich = np.memmap(os.path.join(prep_dir, "rich.f16"), dtype=np.float16,
                     mode="r", shape=(n_pairs, BEV_N, BEV_N, 12))
    r = torch.from_numpy(np.asarray(rich[idx], dtype=np.float32)).permute(2,0,1)[None]
    r = F.interpolate(r, size=(COND_H, COND_W), mode="bilinear", align_corners=False)[0]
    return torch.cat([x, c, r], dim=0).numpy()


# ---------- train (기존 C안 루프, 채널 수만 교체) ----------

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
    n_pairs = len(prep_meta["pairs"])
    latents = torch.load(os.path.join(args.cache, "latents.pt"))
    text_emb = torch.load(os.path.join(args.cache, "text_emb.pt"))
    conds = {i: load_cond(args.prep, i, mean, std, n_pairs)
             .astype(np.float16) for i in train_idx}
    print(f"train pairs={len(train_idx)} conds loaded "
          f"{time.time()-t_start:.0f}s", flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    for p_ in unet.parameters():
        p_.requires_grad_(False)
    unet = get_peft_model(unet, LoraConfig(
        r=args.rank, lora_alpha=args.rank,
        target_modules=LORA_TARGETS))
    for name, p_ in unet.named_parameters():
        if "lora_" in name:
            p_.data = p_.data.float()
            p_.requires_grad_(True)
    unet.enable_gradient_checkpointing()
    import os as _os
    _il=_os.environ.get('TWOSTAGE_INIT_LORA','')
    if _il:
        from peft import set_peft_model_state_dict as _set_sd
        from safetensors.torch import load_file as _lf
        _set_sd(unet,_lf(_os.path.join(_il,'adapter_model.safetensors')))
        for _n,_p in unet.named_parameters():
            if 'lora_' in _n:
                _p.data=_p.data.float(); _p.requires_grad_(True)
        print('init lora from',_il,flush=True)
    encoder = build_encoder(in_ch=COND_CHANNELS).cuda().float()
    _ie=_os.environ.get('TWOSTAGE_INIT_ENC','')
    if _ie:
        encoder.load_state_dict(torch.load(_ie))
        print('init encoder from',_ie,flush=True)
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
    rng_drop = np.random.default_rng(args.seed+999)
    n_drop = 0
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
            if args.cond_dropout>0 and rng_drop.random()<args.cond_dropout:
                down=[d*0 for d in down]; mid=mid*0; n_drop+=1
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
               "cond_channels": COND_CHANNELS, "rank": args.rank, "cond_dropout": args.cond_dropout, "n_drop": n_drop,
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


# ---------- eval (기존 C안 루프, 채널 수만 교체) ----------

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
        r=args.rank, lora_alpha=args.rank,
        target_modules=LORA_TARGETS))
    sd = load_file(os.path.join(args.train_out, "lora-final",
                                "adapter_model.safetensors"))
    set_peft_model_state_dict(unet, sd)
    unet = unet.half().eval()
    encoder = build_encoder(in_ch=COND_CHANNELS).cuda().float().eval()
    encoder.load_state_dict(torch.load(
        os.path.join(args.train_out, "cond_encoder.pt")))
    scheduler = EulerDiscreteScheduler.from_pretrained(
        args.model, subfolder="scheduler")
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

    latents_out, infer_s = {}, {}
    with torch.no_grad():
        for pair in pairs:
            t0 = time.time()
            cond = torch.from_numpy(load_cond(
                args.prep, prep_idx[pair["id"]], mean, std,
                len(prep_meta["pairs"])).astype(np.float32))[None].cuda()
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
            infer_s[pair["id"]] = round(time.time() - t0, 2)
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
                   "after": {**image_metrics(img, np.asarray(gt),
                                             np.asarray(bev)),
                             "infer_s": infer_s[pair["id"]]}}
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
    pr.add_argument("--data-root", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--dino-weights",
                    default="~/carla-work/dinov2-weights/"
                            "dinov2_vits14_pretrain.pth")
    pr.set_defaults(fn=cmd_prep)
    ca = sub.add_parser("cache")
    ca.add_argument("--dataset", required=True)
    ca.add_argument("--model", required=True)
    ca.add_argument("--out", required=True)
    from c_cond_encoder import cmd_cache
    ca.set_defaults(fn=cmd_cache)
    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cache", required=True)
    tr.add_argument("--model", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--rank", type=int, default=16)
    tr.add_argument("--cond-dropout", type=float, default=0.0)
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--prep", required=True)
    ev.add_argument("--cache", required=True)
    ev.add_argument("--model", required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", default="")
    ev.add_argument("--n-town15", type=int, default=6)
    ev.add_argument("--n-rain", type=int, default=6)
    ev.add_argument("--n-train", type=int, default=3)
    ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--cond-scale", type=float, default=0.6)
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.add_argument("--rank", type=int, default=16)
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
