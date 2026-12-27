#!/usr/bin/env python3
"""(깊이센서) 메인 C안 데이터 확장 + 조건 인코더 사전학습 (2026-12-27).

배경: C직접 0.4183 (train 303쌍), B안 0.4283, C-rich 0.4024 기각
(조건 이득 -0.002). 조건 정보를 늘려도 인코더가 소비하지 못한다는
결론 뒤에 Lee가 데이터 확장·인코더 사전학습을 지시했다.

두 팔, 같은 본학습 예산(2,424스텝, LoRA lr2e-4 + 인코더 lr5e-4):
- P팔: 기존 303쌍 + 인코더 사전학습만.
- E+P팔: 확장 682쌍 + 인코더 사전학습. 확장은 이미 수집돼 있으나
  B/C 데이터셋에 안 들어간 낮 런 재사용(신규 CARLA 수집 없음):
  town10_cloudy 78 + town10_rain_tr 56 + town12_fog(젖은 흐림) 97
  + town12_rain_tr 80 + town12_sunset 68 = +379. 밤 109·안개 5는
  평가(낮/비)와 분포가 달라 제외. Town15 평가는 그대로 미학습 맵,
  비 평가는 비 학습쌍이 생겨 '미본 날씨'가 아니게 됨을 명시한다.

사전학습: 조건(68채널 BEV) -> GT latent(4x36x64) 직접 회귀.
확산 노이즈 MSE는 인코더에 약하고 간접적인 신호만 주므로, 화면
배치를 직접 맞히는 보조 과제로 인코더 몸통(stem/s0/s1/s2)을 먼저
가르친다. s0/s1/s2 세 스케일 모두에 1x1 보조 헤드를 달아 전 단계가
학습되고, 좌우 반전 증강(BEV 반전=화면 반전) + 조건 직사각 마스킹
(외우기 방지)을 쓴다. 본학습 시작 시 zero-conv 헤드는 작은 무작위
초기화(std 0.01)로 바꿔 사전학습된 몸통에 기울기가 바로 흐르게
한다(zero 헤드는 몸통 기울기를 0으로 막는다). 시맨틱 GT 없음,
깊이센서만, 에고 Model3는 기존 데이터셋 그대로.

단계: build(CPU) -> prep(DINO 직접 splat, 확장분 포함 전체) ->
cache -> pretrain -> train(초기 인코더 주입) -> eval(기존 코드).
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

from c_cond_encoder import FEAT_DIM, build_encoder
from c_depth_cond import BEV_N, COND_CHANNELS, load_cond

EXPAND_RUNS = ["town10_cloudy", "town10_rain_tr", "town12_fog",
               "town12_rain_tr", "town12_sunset"]
NIGHT_PROMPT = {"ClearNight": "clear night, dark street",
                "CloudyNight": "cloudy night, dark street"}


def prompt_for(weather):
    from lora_dataset import prompt_for_weather
    if weather in NIGHT_PROMPT:
        return ("third person view of a car driving on a city street, "
                "seen from behind and above, photorealistic, "
                + NIGHT_PROMPT[weather])
    return prompt_for_weather(weather)


# ---------- build: 확장 데이터셋 (CPU, Union과 병행 가능) ----------

def _build_new_one(job):
    from b_depth_dataset import depth_bev
    from da3_multiview import decode_carla_depth
    from bev import CAMERA_NAMES
    from sdxl_prep import INFER_RES, canny_edges
    frame_dir, paths = job
    images, depths = {}, {}
    for name in CAMERA_NAMES:
        images[name] = np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        depths[name] = decode_carla_depth(np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_depth.png"))
            .convert("RGB")))
    dep_bev, coverage = depth_bev(images, depths)
    bev_img = Image.fromarray(dep_bev.astype(np.uint8)).resize(
        INFER_RES, Image.LANCZOS)
    bev_img.save(paths["bev"])
    Image.fromarray(canny_edges(np.asarray(bev_img))).save(paths["canny"])
    Image.open(os.path.join(frame_dir, "gt.png")).convert("RGB").resize(
        INFER_RES, Image.LANCZOS).save(paths["gt"])
    return coverage


def cmd_build(args):
    from multiprocessing import Pool
    t0 = time.time()
    with open(os.path.join(args.src_dataset, "manifest.json")) as f:
        src = json.load(f)
    pairs = list(src["pairs"])
    known = {p["id"] for p in pairs}
    for split in ("train", "eval", "disp"):
        for kind in ("bev", "canny", "gt"):
            os.makedirs(os.path.join(args.out, split, kind),
                        exist_ok=True)
    # 기존 쌍은 원본 파일 symlink (원본 데이터셋 무수정)
    for p in pairs:
        for kind in ("bev", "canny", "gt"):
            dst = os.path.join(args.out, p[kind])
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(
                    os.path.join(args.src_dataset, p[kind])), dst)
    jobs, new_pairs = [], []
    for run in EXPAND_RUNS:
        run_dir = os.path.join(args.data_root, run)
        frame_dirs = sorted(d for d in os.listdir(run_dir)
                            if d.startswith("frame_"))
        meta0 = json.load(open(os.path.join(
            run_dir, frame_dirs[0], "meta.json")))
        assert meta0["semantic"] is False and meta0["depth"] is True
        assert meta0["rig"] == "surface" and meta0["fisheye_fov"] == 190.0
        map_name = meta0["map"].split("/")[-1]
        print(run, len(frame_dirs), map_name, meta0["weather"],
              flush=True)
        for d in frame_dirs:
            idx = int(d.split("_")[1])
            tag = f"{run}_frame_{idx:06d}"
            assert tag not in known, tag
            rel = {kind: os.path.join("train", kind, f"{tag}.png")
                   for kind in ("bev", "canny", "gt")}
            paths = {k: os.path.join(args.out, v)
                     for k, v in rel.items()}
            if not all(os.path.exists(v) for v in paths.values()):
                jobs.append((os.path.join(run_dir, d), paths))
            new_pairs.append({
                "id": tag, "split": "train", "run": run,
                "map": map_name, "weather": meta0["weather"],
                "spawn_index": meta0["spawn_index"],
                "traffic": meta0["traffic"],
                "source_frame_index": idx,
                "prompt": prompt_for(meta0["weather"]), **rel})
    if jobs:
        with Pool(args.workers) as pool:
            covs = pool.map(_build_new_one, jobs)
        print(f"built {len(jobs)} new pairs, depth coverage mean "
              f"{np.mean(covs):.4f}", flush=True)
    all_pairs = pairs + new_pairs
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"pairs": all_pairs, "size": src["size"],
                   "condition": "sensor_depth_projection",
                   "note": "C expand: original 530 + day runs "
                           f"{EXPAND_RUNS}; night/fog excluded; "
                           "semantic GT not used as input"},
                  f, ensure_ascii=False, indent=2)
    from collections import Counter
    print(json.dumps({
        "pairs": len(all_pairs),
        "splits": dict(Counter(p["split"] for p in all_pairs)),
        "new_train": len(new_pairs),
        "elapsed_s": round(time.time() - t0, 1)}))
    return all_pairs


# ---------- prep: 어안 직접 splat + 높이/깊이/canny 자체 생성 ----------

def cmd_prep(args):
    from c_depth_cond import _height_depth_maps
    from da3_depth import CAMERAS, RIG, ground_range
    from da3_multiview import decode_carla_depth
    from dinov2_lss import (build_dinov2, dino_features, fill_empty,
                            sample_grid)
    t0 = time.time()
    with open(os.path.join(args.dataset, "manifest.json")) as f:
        pairs = json.load(f)["pairs"]
    n = len(pairs)
    os.makedirs(args.out, exist_ok=True)
    dino, info = build_dinov2(os.path.expanduser(args.dino_weights),
                              "vits14")
    assert not info["missing"], info
    raw = np.memmap(os.path.join(args.out, "raw_patch_feat.f16"),
                    dtype=np.float16, mode="w+", shape=(n, 4, 972, 384))
    grid_depth = np.memmap(os.path.join(args.out, "grid_depth.f16"),
                           dtype=np.float16, mode="w+", shape=(n, 4, 972))
    extra = np.memmap(os.path.join(args.out, "bev_extra.f16"),
                      dtype=np.float16, mode="w+",
                      shape=(n, BEV_N, BEV_N, 3))
    canny = np.memmap(os.path.join(args.out, "canny.u8"),
                      dtype=np.uint8, mode="w+", shape=(n, 432, 768))
    dirs_by_cam, coverages = {}, []
    for i, p in enumerate(pairs):
        frame_dir = os.path.join(args.data_root, p["run"],
                                 f"frame_{p['source_frame_index']:06d}")
        depths = {}
        for ci, name in enumerate(CAMERAS):
            img = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
            depth = decode_carla_depth(np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}_depth.png"))
                .convert("RGB")))
            depths[name] = depth
            feat = dino_features(dino, [img])[0]
            raw[i, ci] = feat.reshape(-1, 384).astype(np.float16)
            grid_depth[i, ci] = sample_grid(depth).ravel() \
                .astype(np.float16)
            if name not in dirs_by_cam:
                _t, _th, dirs_full = ground_range(
                    name, img.shape[1], img.shape[0])
                dirs_by_cam[name] = sample_grid(dirs_full) \
                    .reshape(-1, 3).astype(np.float32)
        height, rng_min, seen = _height_depth_maps(depths)
        logrng = np.where(seen > 0, np.log(np.maximum(rng_min, 0.3)),
                          0.0)
        extra[i] = np.stack([height, logrng, seen], -1) \
            .astype(np.float16)
        coverages.append(float(seen.mean()))
        canny[i] = np.asarray(Image.open(
            os.path.join(args.dataset, p["canny"])).convert("L")
            .resize((768, 432)))
        if (i + 1) % 100 == 0:
            print(f"prep pass1 {i+1}/{n} {time.time()-t0:.0f}s",
                  flush=True)
    raw.flush(); grid_depth.flush(); extra.flush(); canny.flush()
    del dino
    import torch
    torch.cuda.empty_cache()

    train_idx = [i for i, p in enumerate(pairs) if p["split"] == "train"]
    samples = np.concatenate(
        [np.asarray(raw[i], dtype=np.float32).reshape(-1, 384)[::2]
         for i in train_idx], axis=0)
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
    cov_pre, cov_post = [], []
    for i, p in enumerate(pairs):
        acc = np.zeros((BEV_N * BEV_N, FEAT_DIM), dtype=np.float32)
        cnt = np.zeros(BEV_N * BEV_N, dtype=np.float32)
        for ci, name in enumerate(CAMERAS):
            feat64 = (np.asarray(raw[i, ci], dtype=np.float32)
                      - mean) @ comps.T
            depth = np.asarray(grid_depth[i, ci], dtype=np.float32)
            pts = np.array(RIG[name]["pos"], dtype=np.float32)[None, :] \
                + dirs_by_cam[name] * depth[:, None]
            ix = ((pts[:, 1] + 15.0) / 0.25).astype(int)
            iy = ((15.0 - pts[:, 0]) / 0.25).astype(int)
            ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N) \
                & np.isfinite(depth) & (depth > 0.3) & (depth < 60.0)
            cell = iy[ok] * BEV_N + ix[ok]
            np.add.at(acc, cell, feat64[ok])
            np.add.at(cnt, cell, 1.0)
        feat = acc / np.maximum(cnt, 1.0)[:, None]
        feat = feat.reshape(BEV_N, BEV_N, FEAT_DIM)
        weight = (cnt > 0).astype(np.float32).reshape(BEV_N, BEV_N)
        cov_pre.append(float((weight > 0.01).mean()))
        feat, weight = fill_empty(feat, weight)
        cov_post.append(float((weight > 0.01).mean()))
        feats[i] = feat.astype(np.float16)
        weights[i] = weight.astype(np.float16)
    feats.flush(); weights.flush()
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
            "method": "fisheye-direct exact splat, expanded day runs",
            "feat_coverage_pre_fill": round(float(np.mean(cov_pre)), 4),
            "feat_coverage_post_fill": round(float(np.mean(cov_post)), 4),
            "height_depth_coverage": round(float(np.mean(coverages)), 4),
            "pca64_var_ratio": round(
                float(vals[:FEAT_DIM].sum() / vals.sum()), 4),
            "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "prep_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("feat_coverage_pre_fill",
                       "feat_coverage_post_fill", "pca64_var_ratio",
                       "height_depth_coverage", "elapsed_s")}))
    return meta


# ---------- pretrain: 조건 -> GT latent 직접 회귀 ----------

def _trunk(encoder, x):
    s0 = encoder.s0(encoder.stem(x))
    s1 = encoder.s1(encoder.down1(s0))
    s2 = encoder.s2(encoder.down2(s1))
    return s0, s1, s2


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
    assert [p["id"] for p in cache_pairs] == [p["id"] for p in pairs], \
        "cache/prep pair order mismatch"
    train_idx = [i for i, p in enumerate(pairs)
                 if p["split"] == "train"]
    eval_idx = [i for i, p in enumerate(pairs) if p["split"] == "eval"]
    conds = {i: load_cond(args.prep, i, mean, std, n).astype(np.float16)
             for i in train_idx + eval_idx}
    print(f"pretrain train={len(train_idx)} eval={len(eval_idx)} "
          f"latent shape {list(latents.shape)} "
          f"latent std {latents.float().std():.3f}", flush=True)

    encoder = build_encoder(in_ch=COND_CHANNELS).cuda().float()
    aux0 = nn.Conv2d(320, 4, 1).cuda()
    aux1 = nn.Conv2d(640, 4, 1).cuda()
    aux2 = nn.Conv2d(1280, 4, 1).cuda()
    params = (list(encoder.parameters()) + list(aux0.parameters())
              + list(aux1.parameters()) + list(aux2.parameters()))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4,
                            betas=(0.9, 0.999))

    def predict(cond):
        s0, s1, s2 = _trunk(encoder, cond)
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
        # 좌우 반전 증강: BEV 조건 반전 = 화면 반전
        flip = torch.rand(len(idx), device="cuda") < 0.5
        cond[flip] = cond[flip].flip(-1)
        tgt[flip] = tgt[flip].flip(-1)
        # 조건 직사각 마스킹 (외우기 방지, p=0.3/샘플)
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
    # zero-conv 헤드 -> 작은 무작위 초기화 (몸통 기울기 차단 해제)
    gen = torch.Generator().manual_seed(args.seed)
    with torch.no_grad():
        for mod in (list(encoder.heads0) + [encoder.head_d0]
                    + list(encoder.heads1) + [encoder.head_d1]
                    + list(encoder.heads2) + [encoder.head_mid]):
            mod.weight.normal_(0, 0.01, generator=gen)
            mod.bias.zero_()
    os.makedirs(args.out, exist_ok=True)
    torch.save(encoder.state_dict(),
               os.path.join(args.out, "cond_encoder_pretrained.pt"))
    summary = {"steps": total_steps, "batch": args.batch, "lr": args.lr,
               "train_pairs": len(train_idx),
               "eval_pairs": len(eval_idx),
               "eval_latent_mse_before": round(base_eval, 4),
               "eval_latent_mse_after": round(final_eval, 4),
               "loss_first100": round(float(np.mean(losses[:100])), 4),
               "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "head_init": "normal std0.01 (was zero-conv)",
               "aug": "hflip p0.5 + cond rect-mask p0.3",
               "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "pretrain_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    return summary


# ---------- train: 사전학습 인코더 초기값 주입 (기존 루프 동일) ----------

def cmd_train(args):
    import torch
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from c_cond_encoder import COND_H, COND_W  # noqa: F401
    from sdxl_lora_train import (LORA_ALPHA, LORA_RANK, LORA_TARGETS,
                                 TRAIN_RES, _time_ids, lr_factor)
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
        r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS))
    for name, p_ in unet.named_parameters():
        if "lora_" in name:
            p_.data = p_.data.float()
            p_.requires_grad_(True)
    unet.enable_gradient_checkpointing()
    encoder = build_encoder(in_ch=COND_CHANNELS).cuda().float()
    if args.init_encoder:
        encoder.load_state_dict(torch.load(args.init_encoder))
        print(f"init encoder from {args.init_encoder}", flush=True)
    lora_params = [p_ for p_ in unet.parameters() if p_.requires_grad]
    enc_params = list(encoder.parameters())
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
               "cond_channels": COND_CHANNELS,
               "init_encoder": args.init_encoder or None,
               "loss_first100": round(float(np.mean(losses[:100])), 4),
               "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "elapsed_s": round(time.time() - t_start, 1),
               "peak_vram_mib": round(
                   torch.cuda.max_memory_allocated() / 1024 ** 2)}
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    return summary


# ---------- media: 집계 + contact sheet + 영상 재료 ----------

def cmd_media(args):
    import statistics as st
    home = os.path.expanduser("~/carla-work")
    out = os.path.join(home, "c-expand-pretrain-media")
    os.makedirs(os.path.join(out, "frames_p"), exist_ok=True)
    os.makedirs(os.path.join(out, "frames_ep"), exist_ok=True)

    def load(p):
        with open(p) as f:
            return json.load(f)

    def agg(metrics):
        ps = metrics["pairs"]

        def mean(k, group=None):
            rows = [p for p in ps if group is None or group(p)]
            return round(st.mean(p["after"][k] for p in rows), 4) \
                if rows else None
        groups = {"town15": lambda p: p["map"] == "Town15",
                  "rain": lambda p: p["weather"] == "MidRainyNoon",
                  "train3": lambda p: p["split"] == "train"}
        return {"n": len(ps), "ssim": mean("ssim_gt"),
                "psnr": mean("psnr_gt"), "edge_f1": mean("edge_f1_gt"),
                "hist_corr": mean("hist_corr_gt"),
                "groups_ssim": {g: mean("ssim_gt", f)
                                for g, f in groups.items()},
                "per_pair_ssim": {p["id"]: p["after"]["ssim_gt"]
                                  for p in ps}}

    summary = {}
    for name, path in [
            ("b_depth_cond0.6", "b-depth-eval-depth"),
            ("c_direct_cond0", "c-direct-eval15-cond0"),
            ("c_direct_cond0.6", "c-direct-eval15-cond0.6"),
            ("c_rich_cond0.6", "c-rich-eval15-cond0.6"),
            ("p_cond0", "c-pretrain-eval15-cond0"),
            ("p_cond0.6", "c-pretrain-eval15-cond0.6"),
            ("ep_cond0", "c-expand-pretrain-eval15-cond0"),
            ("ep_cond0.6", "c-expand-pretrain-eval15-cond0.6"),
            ("p_disp50", "c-pretrain-eval-disp50"),
            ("ep_disp50", "c-expand-pretrain-eval-disp50"),
            ("c_direct_disp50", "c-direct-eval-disp50")]:
        fp = os.path.join(home, path, "metrics.json")
        if os.path.exists(fp):
            summary[name] = agg(load(fp))
    for arm in ("p", "ep"):
        a, b = f"{arm}_cond0.6", f"{arm}_cond0"
        if a in summary and b in summary:
            summary[f"{arm}_cond_gain"] = round(
                summary[a]["ssim"] - summary[b]["ssim"], 4)
    with open(os.path.join(out, "agg.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items()
                           if kk != "per_pair_ssim"}
                          if isinstance(v, dict) else v)
                      for k, v in summary.items()},
                     ensure_ascii=False))

    from PIL import ImageDraw
    pairs = load(os.path.join(
        home, "c-expand-pretrain-eval15-cond0.6",
        "metrics.json"))["pairs"]
    sel = [pairs[i] for i in (0, 3, 6, 9, 12, 14)]
    cols = [("GT", "c-expand-pretrain-eval15-cond0.6", "_gt.png"),
            ("B안", "b-depth-eval-depth", "_after.png"),
            ("C직접", "c-direct-eval15-cond0.6", "_after.png"),
            ("P 사전학습", "c-pretrain-eval15-cond0.6", "_after.png"),
            ("E+P 확장+사전", "c-expand-pretrain-eval15-cond0.6",
             "_after.png")]
    W, H, lab = 384, 216, 22
    sheet = Image.new("RGB", (W * len(cols), (H + lab) * len(sel)),
                      (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for r, p in enumerate(sel):
        for c, (label, d, suf) in enumerate(cols):
            fp = os.path.join(home, d, p["id"] + suf)
            if os.path.exists(fp):
                img = Image.open(fp).convert("RGB").resize((W, H))
                sheet.paste(img, (c * W, r * (H + lab) + lab))
            dr.text((c * W + 6, r * (H + lab) + 4),
                    f"{label} {p['id'][:28]}", fill=(255, 255, 0))
    sheet.save(os.path.join(out, "contact_sheet.jpg"), quality=88)
    # GT|결과 2분할 영상 재료 (disp50)
    for arm, d in (("p", "c-pretrain-eval-disp50"),
                   ("ep", "c-expand-pretrain-eval-disp50")):
        mp = os.path.join(home, d, "metrics.json")
        if not os.path.exists(mp):
            continue
        for i, p in enumerate(load(mp)["pairs"]):
            gt = Image.open(os.path.join(
                home, d, p["id"] + "_gt.png")).convert("RGB") \
                .resize((640, 360))
            res = Image.open(os.path.join(
                home, d, p["id"] + "_after.png")).convert("RGB") \
                .resize((640, 360))
            frame = Image.new("RGB", (1280, 392), (0, 0, 0))
            frame.paste(gt, (0, 32)); frame.paste(res, (640, 32))
            d2 = ImageDraw.Draw(frame)
            d2.text((8, 8), f"GT {p['id']}", fill=(255, 255, 0))
            d2.text((648, 8), f"{arm.upper()} cond0.6 "
                     f"SSIM {p['after']['ssim_gt']:.3f}",
                    fill=(255, 255, 0))
            frame.save(os.path.join(out, f"frames_{arm}",
                                    f"f{i:03d}.png"))
    print("media done", out)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src-dataset", required=True)
    b.add_argument("--data-root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--workers", type=int, default=4)
    b.set_defaults(fn=cmd_build)
    pr = sub.add_parser("prep")
    pr.add_argument("--dataset", required=True)
    pr.add_argument("--data-root", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--dino-weights",
                    default="~/carla-work/dinov2-weights/"
                            "dinov2_vits14_pretrain.pth")
    pr.set_defaults(fn=cmd_prep)
    pt = sub.add_parser("pretrain")
    pt.add_argument("--prep", required=True)
    pt.add_argument("--cache", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--steps", type=int, default=2300)
    pt.add_argument("--batch", type=int, default=8)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--seed", type=int, default=0)
    pt.set_defaults(fn=cmd_pretrain)
    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cache", required=True)
    tr.add_argument("--model", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--init-encoder", default="")
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.set_defaults(fn=cmd_train)
    md = sub.add_parser("media")
    md.set_defaults(fn=cmd_media)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
