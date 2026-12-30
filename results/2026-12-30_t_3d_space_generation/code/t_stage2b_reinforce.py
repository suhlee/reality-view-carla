#!/usr/bin/env python3
"""T안 2단계 보강 전부 (2026-12-30 11:50 Lee 지시: 2단계부터 다시).

제로샷 FLUX 아틀라스 인페인팅(2단계 최고 cur_s07_blend25 0.6613,
base_harmonic 0.6863)에 대해 보강 축을 전부 실행한다:
  프롬프트(빈/최소/횡단보도억제/연속성), 강도 세분(0.05~1.0),
  시드 앙상블8/4, 생성 해상도 512/1024, 조건 강화(cur+conf 결합,
  마스크 팽창, 윤곽선 오버레이, 스텝8, guidance1),
  FLUX LoRA 도메인 학습(260장) + 데이터 확대(회전/반전 증강) LoRA,
  SD3.5 medium 같은 조건 비교(공식 가중치 접근 가능할 때만; 게이트
  차단이면 기록하고 건너뜀 - 우회 다운로드 안 함).
합성 변형은 오프라인으로 전부 평가: fixed/blend10/25/50/near6/8/10/12/
비폴백/거리램프. 조건: 어안4 RGB+깊이만, 시맨틱 GT 금지, 아틀라스768
+-15m, Model3, 뒤8m 위5m, 평가 768x432, 대표15/맑음9/비6/표시50.
게이트 대표15 base 대비 +0.01, 엣지 유지 80%, 표시50 하락 없음.
VRAM 가드 여유<6,144MiB 자기 중단, 삭제 없음, 생성 캐시 재개 가능.
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import cv2
import t_stage2_flux as T2
import t_stage1 as S

RES = 768
CFG = {}

# arm: base, strength, prompt, seeds, gen_res, steps, guidance, dilate, edgeov, lora, model
def A(base="cur", s=0.7, prompt="std", seeds=(0,), res=768, steps=4,
      guidance=0.0, dilate=0, edgeov=False, lora=None, model="flux"):
    return dict(base=base, s=s, prompt=prompt, seeds=list(seeds), res=res,
                steps=steps, guidance=guidance, dilate=dilate,
                edgeov=edgeov, lora=lora, model=model)

GRID_ARMS = {
    # 프롬프트
    "p_empty_cur_s07": A(prompt="empty"),
    "p_min_cur_s07": A(prompt="min"),
    "p_nocross_cur_s07": A(prompt="nocross"),
    "p_cont_cur_s07": A(prompt="cont"),
    # 강도 세분 (cur)
    "cur_s005": A(s=0.05), "cur_s01": A(s=0.1), "cur_s02": A(s=0.2),
    "cur_s045": A(s=0.45), "cur_s055": A(s=0.55),
    "cur_s085": A(s=0.85), "cur_s10": A(s=1.0),
    # 시드 앙상블
    "cur_ens8_s07": A(seeds=tuple(range(8))),
    "conf_ens4_s07": A(base="conf", seeds=(0, 1, 2, 3)),
    # 생성 해상도
    "cur_res1024_s07": A(res=1024),
    "cur_res512_s07": A(res=512),
    # 조건 강화
    "curconf_s07": A(base="curconf"),
    "cur_dil16_s07": A(dilate=16),
    "cur_edgeov_s07": A(edgeov=True),
    "cur_steps8_s07": A(steps=8),
    "cur_guid1_s07": A(guidance=1.0),
}
LORA_ARMS = {
    "lora260_cur_s07": A(lora="lora260"),
    "lora260_conf_s07": A(base="conf", lora="lora260"),
    "loraaug_cur_s07": A(lora="loraaug"),
    "loraaug_conf_s07": A(base="conf", lora="loraaug"),
}
SD3_ARMS = {
    "sd3_cur_s07": A(model="sd3"),
    "sd3_conf_s07": A(base="conf", model="sd3"),
}
OLD_ARMS = {  # 2단계 기존 생성 재평가 (같은 합성 변형으로)
    "old_cur_s07": ("flux_cur_s07", "cur"),
    "old_conf_s07": ("flux_accum_conf_s07", "conf"),
    "old_accum_s07": ("flux_accum_s07", "accum"),
    "old_ens_s07": ("flux_accum_ens_s07", "accum"),
}


def prompt_for(variant, run, rain):
    if variant == "empty":
        return ""
    if variant == "min":
        return "asphalt road texture, top-down"
    w = ("wet asphalt after rain, dark reflective road surface" if rain
         else "overcast daylight asphalt" if "cloudy" in run
         else "sunny daylight asphalt")
    if variant == "nocross":
        return ("top-down aerial view of plain city road surface texture, "
                "asphalt with lane markings continuing the existing lines, "
                f"photorealistic, {w}, seamless ground texture, "
                "no crosswalk, no zebra stripes, no cars, no buildings, no sky")
    if variant == "cont":
        return ("top-down aerial view of city road surface texture, "
                "continue the existing lane markings, curbs and sidewalk "
                "edges exactly where they are, do not invent new markings, "
                f"photorealistic, {w}, seamless ground texture, "
                "no cars, no buildings, no sky")
    return T2.prompt_for(run, rain)


def arm_input(prep, base):
    """(조화 입력, 생성 마스크, 고정 관측, 관측 색)"""
    if base in ("cur", "curconf"):
        col, obs, cnt = prep["col_c"], prep["obs_c"], prep["cnt_c"]
        key = "cur"
    else:
        col, obs, cnt = prep["col_a"], prep["obs_a"], prep["cnt_a"]
        key = "accum"
    cache = prep.setdefault("_harm_cache", {})
    if key not in cache:
        cache[key] = T2.fast_atlas_harmonic(col, obs)
    harm = cache[key]
    rain = bool(prep["rain"])
    if base == "conf":
        fixed = obs & (cnt >= 3) & (~rain)
    elif base == "curconf":
        fixed = obs & ((~rain) | (cnt >= 2))
    else:
        fixed = obs.copy()
    fixed &= ~T2.EGO_M
    return harm, ~fixed, fixed, col


def guard(torch):
    free, _ = torch.cuda.mem_get_info()
    if free < 6144 * 1024 * 1024:
        raise RuntimeError(f"VRAM guard: free {free/2**20:.0f}MiB")


def gen_one_flux(pipe, torch, prep, run, arm):
    harm, mask, fixed, col = arm_input(prep, arm["base"])
    if arm["dilate"]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (arm["dilate"] * 2 + 1,) * 2)
        mask = cv2.dilate(mask.astype(np.uint8), k) > 0
    inp = harm.copy()
    if arm["edgeov"]:
        # 관측 경계 윤곽을 옅게 얹는 조건 강화 (선 오염 여부까지 측정)
        edge = cv2.Canny((fixed * 255).astype(np.uint8), 50, 150) > 0
        inp[edge] = 0.5 * inp[edge] + 0.5 * np.array([255, 255, 0])
    res = arm["res"]
    img = Image.fromarray(np.rot90(np.clip(inp, 0, 255).astype(np.uint8)))
    mimg = Image.fromarray(np.rot90((mask * 255).astype(np.uint8)))
    if res != RES:
        img = img.resize((res, res), Image.LANCZOS)
        mimg = mimg.resize((res, res), Image.NEAREST)
    acc = None
    for seed in arm["seeds"]:
        guard(torch)
        gen = pipe(prompt=prompt_for(arm["prompt"], run, bool(prep["rain"])),
                   image=img, mask_image=mimg, height=res, width=res,
                   num_inference_steps=arm["steps"],
                   guidance_scale=arm["guidance"],
                   max_sequence_length=256, strength=arm["s"],
                   generator=torch.Generator("cuda").manual_seed(seed)
                   ).images[0]
        arr = np.rot90(np.asarray(gen.resize((RES, RES))), -1).astype(np.float32)
        acc = arr if acc is None else acc + arr
    return np.clip(acc / len(arm["seeds"]), 0, 255).astype(np.uint8)


def load_flux(torch):
    from diffusers import FluxInpaintPipeline
    pipe = FluxInpaintPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def jobs_all():
    return S.EVAL15 + S.DISP


def load_preps(jobs):
    preps = {}
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        preps[pid] = dict(np.load(os.path.join(
            CFG["stage2_out"], "prep", pid + ".npz")))
    return preps


def generate_arms(pipe, torch, arms, jobs, preps):
    gen_dir = os.path.join(CFG["out"], "gen")
    os.makedirs(gen_dir, exist_ok=True)
    timing = {}
    for name, arm in arms.items():
        secs = []
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            outp = os.path.join(gen_dir, f"{pid}_{name}.png")
            if os.path.isfile(outp):
                continue
            t0 = time.perf_counter()
            arr = gen_one_flux(pipe, torch, preps[pid], run, arm)
            Image.fromarray(arr).save(outp)
            secs.append(time.perf_counter() - t0)
            print("gen", name, pid, round(secs[-1], 2), "s", flush=True)
        timing[name] = round(float(np.mean(secs)), 3) if secs else None
    return timing


# ---------- FLUX LoRA (수동 주입, peft 없음) ----------
class LoRALinear:
    pass


def inject_lora(torch, transformer, rank=16, alpha=16.0):
    nn = torch.nn
    targets = []

    def make(orig):
        class L(nn.Module):
            def __init__(self, orig):
                super().__init__()
                self.orig = orig
                self.lora_a = nn.Linear(orig.in_features, rank, bias=False)
                self.lora_b = nn.Linear(rank, orig.out_features, bias=False)
                nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
                nn.init.zeros_(self.lora_b.weight)
                self.scale = alpha / rank

            def forward(self, x):
                return self.orig(x) + self.scale * self.lora_b(
                    self.lora_a(x.float())).to(x.dtype)
        mod = L(orig)
        return mod.to(orig.weight.device)

    for mod_name, mod in list(transformer.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and (
                    child_name in ("to_q", "to_k", "to_v", "to_out")
                    or "attn" in mod_name and child_name in ("proj",)):
                setattr(mod, child_name, make(child))
                targets.append(f"{mod_name}.{child_name}")
    return targets


def lora_state(transformer):
    return {k: v.detach().cpu() for k, v in transformer.state_dict().items()
            if "lora_" in k}


def load_lora_state(transformer, state):
    cur = transformer.state_dict()
    for k, v in state.items():
        cur[k].copy_(v.to(cur[k].device, cur[k].dtype))


def train_lora(tag, augment, steps=700, lr=1e-4, rank=16):
    """아틀라스 도메인 LoRA. 정답 아틀라스(자기지도 누적) flow-matching.
    augment=True면 회전/반전 증강 = 데이터 확대 팔."""
    import torch
    outp = os.path.join(CFG["out"], f"{tag}.pt")
    if os.path.isfile(outp):
        print(tag, "exists, skip train", flush=True)
        return outp
    torch.manual_seed(0); np.random.seed(0)
    # 학습 이미지 준비 (train split만, 평가 런 분리 유지)
    prep_dir = os.path.join(CFG["stage3_out"], "train_prep")
    imgs, prompts = [], []
    for fn in sorted(os.listdir(prep_dir)):
        if not fn.endswith(".npz"):
            continue
        d = dict(np.load(os.path.join(prep_dir, fn)))
        if str(d["split"]) != "train":
            continue
        harm = T2.fast_atlas_harmonic(d["col_a"], d["obs_a"])
        obs_t = d["obs_t"] & (d["cnt_t"] >= 1)
        y = np.where(obs_t[..., None], d["col_t"], harm)
        y = np.rot90(np.clip(y, 0, 255).astype(np.uint8))  # 전방 위
        imgs.append(y)
        run = fn.rsplit("_frame_", 1)[0]
        prompts.append(prompt_for("std", run, bool(d["rain"])))
    print(tag, "train images", len(imgs), "augment", augment, flush=True)
    pipe = load_flux(torch)
    vae, transformer = pipe.vae, pipe.transformer
    for p in transformer.parameters():
        p.requires_grad_(False)
    targets = inject_lora(torch, transformer, rank=rank)
    print(tag, "lora targets", len(targets), flush=True)
    transformer.enable_gradient_checkpointing()
    lora_params = [p for n, p in transformer.named_parameters()
                   if "lora_" in n]
    for p in lora_params:
        p.requires_grad_(True)
    print(tag, "lora params", sum(p.numel() for p in lora_params), flush=True)
    # 프롬프트 임베딩 캐시 (종류별)
    emb_cache = {}
    for pr in set(prompts):
        with torch.no_grad():
            pe, ppe, _ = pipe.encode_prompt(
                prompt=pr, prompt_2=None, device="cuda",
                num_images_per_prompt=1, max_sequence_length=256)
        emb_cache[pr] = (pe, ppe)
    txt_ids = torch.zeros(pe.shape[1], 3, device="cuda", dtype=torch.float32)
    # latent ids 48x48
    from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
    img_ids = FluxPipeline._prepare_latent_image_ids(
        1, 48, 48, "cuda", torch.float32)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0)
    t0 = time.time(); hist = []
    transformer.train()
    for step in range(1, steps + 1):
        guard(torch)
        i = int(rng.integers(0, len(imgs)))
        im = imgs[i]
        if augment:
            k = int(rng.integers(0, 4))
            im = np.rot90(im, k)
            if rng.random() < 0.5:
                im = im[:, ::-1]
            im = np.ascontiguousarray(im)
        x = torch.as_tensor(np.ascontiguousarray(im), device="cuda",
                            dtype=torch.float32)
        x = (x / 127.5 - 1).permute(2, 0, 1)[None].to(torch.bfloat16)
        with torch.no_grad():
            lat = vae.encode(x).latent_dist.sample()
            lat = (lat - vae.config.shift_factor) * vae.config.scaling_factor
        packed = FluxPipeline._pack_latents(lat, 1, lat.shape[1],
                                            lat.shape[2], lat.shape[3])
        noise = torch.randn_like(packed)
        sigma = float(rng.random())
        # schnell 4스텝 구간에 가중: sigma를 낮은 쪽으로 살짝 편향
        sigma = sigma ** 0.8
        x_t = (1 - sigma) * packed + sigma * noise
        target = noise - packed
        pe, ppe = emb_cache[prompts[i]]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = transformer(
                hidden_states=x_t,
                timestep=torch.tensor([sigma], device="cuda",
                                      dtype=torch.float32),
                guidance=None, pooled_projections=ppe,
                encoder_hidden_states=pe, txt_ids=txt_ids,
                img_ids=img_ids, return_dict=False)[0]
        loss = ((pred.float() - target.float()) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step(); sched.step()
        if step % 50 == 0 or step == steps:
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row); print(tag, row, flush=True)
    torch.save({"lora": lora_state(transformer), "rank": rank,
                "steps": steps, "augment": augment, "hist": hist,
                "n_train": len(imgs)}, outp)
    print(tag, "saved", outp, flush=True)
    del pipe, transformer, vae
    torch.cuda.empty_cache()
    return outp


def gen_lora_arms(jobs, preps):
    import torch
    timing = {}
    for tag in ("lora260", "loraaug"):
        arms = {n: a for n, a in LORA_ARMS.items() if a["lora"] == tag}
        missing = [n for n in arms if any(
            not os.path.isfile(os.path.join(
                CFG["out"], "gen", f"{r}_frame_{i:06d}_{n}.png"))
            for r, i in jobs)]
        if not missing:
            continue
        pipe = load_flux(torch)
        st = torch.load(os.path.join(CFG["out"], f"{tag}.pt"),
                        map_location="cuda")
        inject_lora(torch, pipe.transformer, rank=st["rank"])
        load_lora_state(pipe.transformer, st["lora"])
        timing.update(generate_arms(pipe, torch, arms, jobs, preps))
        del pipe
        torch.cuda.empty_cache()
    return timing


def gen_sd3_arms(jobs, preps):
    """SD3.5 medium 공식 가중치. 게이트 차단이면 기록 후 건너뜀."""
    import torch
    info = {"model": "stabilityai/stable-diffusion-3.5-medium"}
    try:
        from diffusers import StableDiffusion3InpaintPipeline
        pipe = StableDiffusion3InpaintPipeline.from_pretrained(
            info["model"], dtype=torch.bfloat16).to("cuda")
    except Exception as e:
        info["status"] = "blocked"
        info["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        print("SD3 blocked:", info["error"], flush=True)
        return info, {}
    pipe.set_progress_bar_config(disable=True)
    gen_dir = os.path.join(CFG["out"], "gen")
    timing = {}
    for name, arm in SD3_ARMS.items():
        secs = []
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            outp = os.path.join(gen_dir, f"{pid}_{name}.png")
            if os.path.isfile(outp):
                continue
            guard(torch)
            harm, mask, fixed, col = arm_input(preps[pid], arm["base"])
            img = Image.fromarray(np.rot90(
                np.clip(harm, 0, 255).astype(np.uint8)))
            mimg = Image.fromarray(np.rot90((mask * 255).astype(np.uint8)))
            t0 = time.perf_counter()
            gen = pipe(prompt=prompt_for("std", run,
                                         bool(preps[pid]["rain"])),
                       image=img, mask_image=mimg, height=RES, width=RES,
                       num_inference_steps=28, guidance_scale=4.5,
                       strength=arm["s"],
                       generator=torch.Generator("cuda").manual_seed(0)
                       ).images[0]
            arr = np.rot90(np.asarray(gen.resize((RES, RES))), -1)
            Image.fromarray(arr.astype(np.uint8)).save(outp)
            secs.append(time.perf_counter() - t0)
            print("gen", name, pid, round(secs[-1], 2), "s", flush=True)
        timing[name] = round(float(np.mean(secs)), 3) if secs else None
    info["status"] = "done"
    del pipe
    torch.cuda.empty_cache()
    return info, timing


# ---------- 합성/평가 ----------
def composite_variants(prep, base, gen):
    harm, mask, fixed, col = arm_input(prep, base)
    gen = gen.astype(np.float32)
    f = fixed[..., None].astype(np.float32)
    m = mask[..., None].astype(np.float32)
    out = {}
    out["fixed"] = f * col + (1 - f) * gen
    for a, tag in ((0.1, "blend10"), (0.25, "blend25"), (0.5, "blend50")):
        blend = harm + a * m * (gen - harm)
        out[tag] = f * col + (1 - f) * blend
    # 거리 램프: 자차에서 멀수록 생성 반영 감소
    cell = 2 * S.ATLAS_HALF / RES
    xs = -S.ATLAS_HALF + (np.arange(RES) + 0.5) * cell
    X, Y = np.meshgrid(xs, xs)
    dist = np.hypot(X, Y)
    ramp = np.clip(1.0 - dist / 15.0, 0, 1)[..., None].astype(np.float32)
    out["ramp"] = f * col + (1 - f) * (harm + ramp * m * (gen - harm))
    return out


def evaluate_frame(job):
    run, idx, arm_defs = job
    pid = f"{run}_frame_{idx:06d}"
    prep = dict(np.load(os.path.join(CFG["stage2_out"], "prep",
                                     pid + ".npz")))
    gt = S.load_gt(run, idx)
    T2.CFG.update({"out": CFG["stage2_out"]})
    base_final = T2.apply_ego_fast(prep["base"].copy())
    arms = {"base_harmonic": S.metrics(base_final, gt, prep["hole"])}
    finals = {"base_harmonic": base_final}
    dist_screen = np.hypot(prep["gx"], prep["gy"])
    for name, (gen_path, base) in arm_defs.items():
        if not os.path.isfile(gen_path):
            continue
        gen = np.asarray(Image.open(gen_path).convert("RGB"))
        for variant, atlas in composite_variants(prep, base, gen).items():
            img = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                prep["gy"], prep["gvalid"])
            final = T2.apply_ego_fast(img)
            arms[f"{name}_{variant}"] = S.metrics(final, gt, prep["hole"])
            finals[f"{name}_{variant}"] = final
            if variant in ("fixed", "blend25"):
                for r in (6, 8, 10, 12):
                    near = prep["gvalid"] & (dist_screen <= r)
                    img_n = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                          prep["gy"], near)
                    fn = T2.apply_ego_fast(img_n)
                    arms[f"{name}_{variant}_near{r}"] = S.metrics(
                        fn, gt, prep["hole"])
                fb = base_final if bool(prep["rain"]) else final
                arms[f"{name}_{variant}_rainfb"] = S.metrics(
                    fb, gt, prep["hole"])
                finals[f"{name}_{variant}_rainfb"] = fb
    keep = {}
    if pid in S.REP or run == "town10_disp":
        keep = finals
    return {"id": pid, "run": run, "index": idx,
            "rain": bool(prep["rain"]), "arms": arms}, keep, gt


def evaluate(arm_defs, jobs, workers=8):
    import multiprocessing as mp
    job_list = [(r, i, arm_defs) for r, i in jobs]
    with mp.Pool(workers, initializer=_init, initargs=(CFG,)) as pool:
        results = pool.map(evaluate_frame, job_list)
    rows = [r[0] for r in results]
    finals_all = {r[0]["id"]: (r[2], r[1]) for r in results if r[1]}
    return rows, finals_all


def _init(cfg):
    CFG.update(cfg)
    S.CFG.update(cfg)
    T2.CFG.update(cfg)
    cv2.setNumThreads(1)


def make_media(best, finals_all):
    img_dir = os.path.join(CFG["out"], "img")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for pid in S.REP:
        gt, finals = finals_all[pid]
        cells = []
        for suffix, tag in (("gt", "GT"), ("base_harmonic", "base"),
                            (best, best)):
            im = gt if suffix == "gt" else finals[suffix]
            im = np.asarray(Image.fromarray(im).resize((512, 288),
                                                       Image.LANCZOS))
            cells.append(S.label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    contact = os.path.join(CFG["out"], f"contact_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    fdir = os.path.join(CFG["out"], "frames_best")
    os.makedirs(fdir, exist_ok=True)
    gt_seq, im_seq = [], []
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt, finals = finals_all[pid]
        im = finals[best]
        gt_seq.append(gt.astype(np.float32))
        im_seq.append(im.astype(np.float32))
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(gt).resize((512, 288))), "GT"),
            S.label(np.asarray(Image.fromarray(im).resize((512, 288))), best)])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(CFG["out"], f"gt_vs_{best}.mp4")
    subprocess.run([CFG.get("ffmpeg") or "ffmpeg", "-y", "-framerate", "10",
                    "-i", os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=False, capture_output=True)

    def motion(seq):
        return float(np.mean([np.abs(seq[i + 1] - seq[i]).mean()
                              for i in range(len(seq) - 1)]))
    return {"contact": contact, "video": video,
            "bg_motion_ratio": round(motion(im_seq) /
                                     max(motion(gt_seq), 1e-9), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage2-out", required=True)
    ap.add_argument("--stage3-out", required=True)
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--phase", default="all",
                    choices=("grid", "lora", "sd3", "eval", "all"))
    ap.add_argument("--lora-steps", type=int, default=700)
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out),
           "stage2_out": os.path.abspath(args.stage2_out),
           "stage3_out": os.path.abspath(args.stage3_out),
           "ffmpeg": args.ffmpeg, "g_img": ""}
    _init(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    jobs = jobs_all()
    preps = load_preps(jobs)
    timing, sd3_info = {}, {}
    t0 = time.time()
    if args.phase in ("grid", "all"):
        import torch
        missing = any(not os.path.isfile(os.path.join(
            cfg["out"], "gen", f"{r}_frame_{i:06d}_{n}.png"))
            for n in GRID_ARMS for r, i in jobs)
        if missing:
            pipe = load_flux(torch)
            timing.update(generate_arms(pipe, torch, GRID_ARMS, jobs, preps))
            del pipe; torch.cuda.empty_cache()
        print("GRID DONE", round(time.time() - t0, 1), flush=True)
    if args.phase in ("lora", "all"):
        train_lora("lora260", augment=False, steps=args.lora_steps)
        train_lora("loraaug", augment=True, steps=args.lora_steps)
        timing.update(gen_lora_arms(jobs, preps))
        print("LORA DONE", round(time.time() - t0, 1), flush=True)
    if args.phase in ("sd3", "all"):
        sd3_info, sd3_timing = gen_sd3_arms(jobs, preps)
        timing.update(sd3_timing)
        print("SD3 DONE", sd3_info, round(time.time() - t0, 1), flush=True)
    if args.phase in ("eval", "all"):
        arm_defs = {}
        for name, arm in {**GRID_ARMS, **LORA_ARMS, **SD3_ARMS}.items():
            arm_defs[name] = arm["base"]
        # arm_defs를 프레임별 경로로 변환하는 대신 이름->base만 넘기고
        # evaluate_frame에서 경로를 만들 수 있게 전역 규칙 사용
        defs = {}
        for name, base in arm_defs.items():
            defs[name] = base
        # evaluate()는 (gen_path, base) 형태를 받으므로 프레임 의존 처리:
        rows, finals_all = evaluate_named(defs, jobs)
        agg = T2.aggregate(rows)
        cand = {a: m for a, m in agg["eval15"]["arms"].items()
                if a != "base_harmonic"}
        best = max(cand, key=lambda a: cand[a]["ssim_gt"])
        media = make_media(best, finals_all)
        summary = {"experiment": "T stage2 reinforcements all",
                   "condition": "fisheye4 RGB+depth only, no semantic GT, "
                                "atlas768 +-15m, ego Model3 rear8m up5m, "
                                "eval 768x432",
                   "arms_grid": GRID_ARMS, "arms_lora": LORA_ARMS,
                   "arms_sd3": SD3_ARMS, "sd3": sd3_info,
                   "gen_sec_per_frame": timing, "best_eval15": best,
                   "media": media, "agg": agg, "rows": rows,
                   "total_sec": round(time.time() - t0, 1)}
        path = os.path.join(cfg["out"], "summary_stage2b.json")
        with open(path, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        for k, v in agg.items():
            print(k, "n", v["n"], "base",
                  v["arms"]["base_harmonic"]["ssim_gt"], flush=True)
            top = sorted(v["arms"].items(),
                         key=lambda kv: -kv[1]["ssim_gt"])[:15]
            for a, m in top:
                print(" ", a, m["ssim_gt"], "d",
                      m["delta_vs_base_harmonic"], "edge", m["edge_f1_gt"],
                      "ret", m["edge_ret"], "psnr", m["psnr_gt"], flush=True)
        print("BEST", best, "DONE", path, flush=True)


def evaluate_named(defs, jobs, workers=8):
    """defs: name->base. 생성 파일은 out/gen, old_ 팔은 stage2 gen."""
    import multiprocessing as mp
    job_list = []
    for r, i in jobs:
        pid = f"{r}_frame_{i:06d}"
        arm_defs = {}
        for name, base in defs.items():
            arm_defs[name] = (os.path.join(CFG["out"], "gen",
                                           f"{pid}_{name}.png"), base)
        for name, (old, base) in OLD_ARMS.items():
            arm_defs[name] = (os.path.join(CFG["stage2_out"], "gen",
                                           f"{pid}_{old}.png"), base)
        job_list.append((r, i, arm_defs))
    with mp.Pool(workers, initializer=_init, initargs=(CFG,)) as pool:
        results = pool.map(evaluate_frame, job_list)
    rows = [r[0] for r in results]
    finals_all = {r[0]["id"]: (r[2], r[1]) for r in results if r[1]}
    return rows, finals_all


if __name__ == "__main__":
    main()
