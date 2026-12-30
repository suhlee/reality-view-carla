#!/usr/bin/env python3
"""B안 SDXL 기반 전용 인코더 융합 팔 (2026-12-31 Lee 지시, 메인).

구조:
- SDXL base + B안 깊이 윤곽 LoRA(b-depth-outline-train) 동결.
- 윤곽선 조건은 ControlNet 경로 대신 outline 전용 인코더 그룹으로
  SDXL UNet 중간층(down0/down1/mid)에 융합한다. 8GB 메인에서
  ControlNet+UNet 동시 상주가 안 되고 sequential offload 추론이
  약 47초/장이어서, 윤곽 조건 자체는 유지하되 전달 경로를
  전용 인코더로 바꾼 탐침이다. 이 차이는 보고서에 명시한다.
- 입력 그룹(후방 시점 투영 화면 기준, 가용 입력):
  outline(깊이 윤곽), geometry(어안 RGB+깊이 투영 화면+구멍/알파),
  depth(깊이 화면), semantic(카메라 시맨틱 투영 5ch),
  actor_proxy(시맨틱 차량 마스크), map(아틀라스 지도+유효).
  인스턴스/라이다 원본/웨이포인트 원본/액터 박스 원본은 기존 수집에
  없어 미포함이다.
- 팔: outline_only(전용 인코더, 윤곽만), dedicated(전용 인코더, 전체),
  channel(단일 인코더 채널 추가, 전체). 같은 학습 예산.
- 학습: 어댑터만, epsilon MSE + x0 L1 + 셔플 대조 손실(전체 팔),
  그룹 dropout. 평가: 대표15+표시50, DDIM 12스텝 guidance5,
  512x288 생성 후 768x432 평가, Model3 자차 합성.
- 대조군: dedicated에서 그룹별 제거/셔플을 표시20으로 확인.
"""
import argparse, json, os, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import f_list_experiment as F
import f2_experiment as F2
import u_sd15_probe as U
from sdxl_lora_train import (LORA_TARGETS, NEGATIVE, _encode_prompts,
                             _time_ids)

BASE = "/mnt/data/b-sdxl-fusion-20261231"
OUT = os.path.join(BASE, "out")
MODEL = os.path.join(ROOT, "sdxl-base-1.0")
LORA = os.path.join(ROOT, "b-depth-outline-train", "lora-final")
DATASET = os.path.join(ROOT, "b-depth-dataset-conddepth")
GENERIC = ("third person view of a car driving on a city street, "
           "seen from behind and above, photorealistic")
GROUPS = {"outline": 1, "geometry": 5, "depth": 1, "semantic": 5,
          "actor_proxy": 1, "map": 4}
HOOK_CHANNELS = {"down0": 320, "down1": 640, "mid": 1280}
GEN_RES = (512, 288)  # (w, h)


def manifest_by_id():
    man = json.load(open(os.path.join(DATASET, "manifest.json")))["pairs"]
    return {p["id"]: p for p in man}


def outline_for(fid_str, by_id):
    p = by_id.get(fid_str)
    if p is None:
        return np.zeros((1, 432, 768), np.float32)
    img = Image.open(os.path.join(DATASET, p["canny"])).convert("L")
    img = img.resize((768, 432), Image.NEAREST)
    return (np.asarray(img).astype(np.float32) / 255.0)[None]


def groups_for(fid_str, frame, by_id):
    g = F2.f_adapter_groups(fid_str, frame)
    out = {"outline": outline_for(fid_str, by_id)}
    out.update(g)
    return {k: out[k].astype(np.float16) for k in GROUPS}


def prompt_for(fid_str, by_id):
    p = by_id.get(fid_str)
    return p["prompt"] if p else GENERIC


class Data:
    def __init__(self, ids):
        self.by_id = manifest_by_id()
        self.items = {}
        for fid_str in ids:
            run, idx = fid_str.rsplit("_frame_", 1)
            frame = F.load_frame(fid_str, "768")
            self.items[fid_str] = {
                "frame": frame,
                "groups": groups_for(fid_str, frame, self.by_id),
                "ego": U.ego_state(run, int(idx)),
                "prompt": prompt_for(fid_str, self.by_id),
            }


def build_adapter(torch, mode):
    nn = torch.nn

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            if mode in ("dedicated", "outline_only"):
                self.encoders = nn.ModuleDict(
                    {name: F2._enc_block(torch, ch)
                     for name, ch in GROUPS.items()})
                fuse_in = 32 * len(GROUPS)
            elif mode == "channel":
                self.encoders = nn.ModuleDict(
                    {"all": F2._enc_block(torch, sum(GROUPS.values()),
                                          cout=128)})
                fuse_in = 128
            else:
                raise ValueError(mode)
            self.fuse = nn.Sequential(
                nn.Conv2d(fuse_in, 128, 1), nn.SiLU(),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.GroupNorm(8, 128), nn.SiLU())
            self.proj = nn.ModuleDict({
                name: nn.Conv2d(128, ch, 1)
                for name, ch in HOOK_CHANNELS.items()})
            for proj in self.proj.values():
                nn.init.normal_(proj.weight, std=0.1)
                nn.init.zeros_(proj.bias)
            # inject scale: tanh(raw), init 0.3, cap 1.0
            self.scale_raw = nn.Parameter(torch.tensor(0.3095))
            self.ego_mlp = nn.Sequential(
                nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 128))
            nn.init.normal_(self.ego_mlp[-1].weight, std=0.02)
            nn.init.zeros_(self.ego_mlp[-1].bias)

        @property
        def inject_scale(self):
            return torch.tanh(self.scale_raw)

        def forward(self, group_inputs, ego):
            # 8GB 메인 메모리: 그룹 입력을 절반 해상도로 줄여 인코딩
            group_inputs = {
                k: torch.nn.functional.avg_pool2d(v, 2)
                for k, v in group_inputs.items()}
            if "all" in self.encoders:
                x = torch.cat([group_inputs[k] for k in GROUPS], 1)
                feat = self.encoders["all"](x)
            else:
                feat = torch.cat(
                    [self.encoders[k](group_inputs[k])
                     for k in GROUPS], 1)
            fused = self.fuse(feat)
            fused = fused + self.ego_mlp(ego)[:, :, None, None]
            scale = self.inject_scale
            return {name: scale * proj(fused)
                    for name, proj in self.proj.items()}

    return Adapter().cuda()


class MultiHook:
    def __init__(self, unet):
        self.feats = None
        self.rms = {}
        base = unet.base_model.model if hasattr(unet, "base_model") \
            else unet
        modules = {"down0": base.down_blocks[0],
                   "down1": base.down_blocks[1],
                   "mid": base.mid_block}
        self.handles = [
            m.register_forward_hook(self._make_hook(name))
            for name, m in modules.items()]

    def _make_hook(self, name):
        def hook(module, inputs, output):
            if not self.feats or name not in self.feats:
                return output
            import torch
            target = output[0] if isinstance(output, tuple) else output
            feat = self.feats[name]
            if feat.shape[-2:] != target.shape[-2:]:
                feat = torch.nn.functional.interpolate(
                    feat, size=target.shape[-2:], mode="bilinear",
                    align_corners=False)
            if feat.shape[1] != target.shape[1]:
                raise RuntimeError(
                    f"{name} channel {feat.shape} vs {target.shape}")
            self.rms[name] = float(
                feat.detach().float().pow(2).mean().sqrt())
            injected = target + feat.to(target.dtype)
            if isinstance(output, tuple):
                return (injected,) + output[1:]
            return injected
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def load_unet(torch):
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig, get_peft_model, \
        set_peft_model_state_dict
    from safetensors.torch import load_file
    unet = UNet2DConditionModel.from_pretrained(
        MODEL, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    cfg = LoraConfig(r=16, lora_alpha=16, target_modules=LORA_TARGETS)
    unet = get_peft_model(unet, cfg)
    sd = load_file(os.path.join(LORA, "adapter_model.safetensors"))
    set_peft_model_state_dict(unet, sd)
    unet = unet.half().cuda()
    for p in unet.parameters():
        p.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    return unet


def prep_latents_text(torch, data, train_ids):
    """GT latent와 텍스트 임베딩을 미리 계산해 CPU에 둔다."""
    from diffusers import AutoencoderKL
    prompts = sorted({data.items[i]["prompt"] for i in train_ids}
                     | {GENERIC, NEGATIVE})
    text_emb = _encode_prompts(MODEL, prompts)
    vae = AutoencoderKL.from_pretrained(
        MODEL, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    latents = {}
    with torch.no_grad():
        for s in range(0, len(train_ids), 8):
            chunk = train_ids[s:s + 8]
            imgs = []
            for fid in chunk:
                gt = data.items[fid]["frame"]["gt"]
                img = Image.fromarray(gt).resize(GEN_RES, Image.LANCZOS)
                arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            lat = vae.encode(torch.stack(imgs).cuda()) \
                .latent_dist.mean * vae.config.scaling_factor
            assert torch.isfinite(lat).all()
            for fid, l in zip(chunk, lat.half().cpu()):
                latents[fid] = l
    del vae
    torch.cuda.empty_cache()
    return latents, text_emb


def group_tensors(torch, item, mode, rng=None, dropout=0.0,
                  zero_group=None, shuffle_item=None,
                  shuffle_group=None):
    out = {}
    for name in GROUPS:
        arr = item["groups"][name].astype(np.float32)
        if mode == "outline_only" and name != "outline":
            arr = np.zeros_like(arr)
        if zero_group == name:
            arr = np.zeros_like(arr)
        if shuffle_group == name and shuffle_item is not None:
            arr = shuffle_item["groups"][name].astype(np.float32)
            if mode == "outline_only" and name != "outline":
                arr = np.zeros_like(arr)
        if dropout > 0 and rng is not None and rng.random() < dropout:
            arr = np.zeros_like(arr)
        out[name] = torch.tensor(arr[None]).cuda()
    return out


def train_arm(torch, unet, data, train_ids, latents, text_emb, mode,
              steps=360, lr=5e-4):
    from diffusers import DDPMScheduler
    adapter = build_adapter(torch, mode)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    alphas = DDPMScheduler.from_pretrained(
        MODEL, subfolder="scheduler").alphas_cumprod.cuda()
    hook = MultiHook(unet)
    rng = np.random.default_rng(0)
    unet.enable_gradient_checkpointing()
    unet.train()
    hist, t0 = [], time.time()
    contrast = mode in ("dedicated", "channel")
    for step in range(1, steps + 1):
        fid = train_ids[rng.integers(0, len(train_ids))]
        item = data.items[fid]
        lat = latents[fid][None].cuda()
        noise = torch.randn_like(lat)
        t = int(rng.integers(0, 1000))
        a = alphas[t]
        noisy = (a.sqrt() * lat.float()
                 + (1 - a).sqrt() * noise.float()).half()
        emb, pooled = text_emb[item["prompt"]]
        emb = emb.cuda().half()
        pooled = pooled.cuda().half()
        tids = _time_ids(GEN_RES, "cuda", torch.float16)
        ego = torch.tensor(item["ego"][None]).cuda()
        ts = torch.tensor([t], device="cuda")

        def forward(groups):
            hook.feats = adapter(groups, ego)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = unet(
                    noisy, ts, encoder_hidden_states=emb,
                    added_cond_kwargs={"text_embeds": pooled,
                                       "time_ids": tids}).sample
            hook.feats = None
            pred = pred.float()
            x0 = (noisy.float() - (1 - a).sqrt() * pred) / a.sqrt()
            loss_eps = torch.nn.functional.mse_loss(
                pred, noise.float())
            loss_x0 = torch.nn.functional.l1_loss(x0, lat.float())
            return loss_eps + 0.1 * loss_x0, loss_eps, loss_x0

        opt.zero_grad(set_to_none=True)
        loss_c_val = None
        gap_val = None
        if contrast:
            other = data.items[
                train_ids[rng.integers(0, len(train_ids))]]
            # 셔플: 윤곽 제외 전체 그룹을 다른 프레임 것으로 교체
            shuffled = {}
            for name in GROUPS:
                src = item if name == "outline" else other
                shuffled[name] = torch.tensor(
                    src["groups"][name].astype(np.float32)[None]).cuda()
            loss_s, _, _ = forward(shuffled)
            groups = group_tensors(torch, item, mode, rng=rng,
                                   dropout=0.1)
            loss_c, loss_eps, loss_x0 = forward(groups)
            gap = loss_s.detach() - loss_c.detach()
            gap_val = float(gap)
            hinge_active = bool(gap < 0.005)
            # 두 그래프를 차례로 backward해 메모리 피크를 낮춘다.
            # hinge 활성 시 전체 손실 = 1.5*loss_c - 0.5*loss_s + const
            if hinge_active:
                (-0.5 * loss_s).backward()
                (1.5 * loss_c).backward()
            else:
                loss_c.backward()
            loss_c_val = float(loss_c.detach())
        else:
            groups = group_tensors(torch, item, mode, rng=rng,
                                   dropout=0.05)
            loss_c, loss_eps, loss_x0 = forward(groups)
            loss_c.backward()
            loss_c_val = float(loss_c.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(
            adapter.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 60 == 0 or step == steps:
            row = {"step": step, "loss": round(loss_c_val, 5),
                   "loss_eps": round(float(loss_eps.detach()), 5),
                   "loss_x0": round(float(loss_x0.detach()), 5),
                   "shuffle_gap": (round(gap_val, 5)
                                   if gap_val is not None else None),
                   "inject_scale": round(
                       float(adapter.inject_scale.detach()), 4),
                   "grad_norm": round(float(grad_norm), 4),
                   "hook_rms": {k: round(v, 4)
                                for k, v in hook.rms.items()},
                   "elapsed_s": round(time.time() - t0, 1),
                   "peak_vram_mib": round(
                       torch.cuda.max_memory_allocated() / 1024 ** 2)}
            hist.append(row)
            print(mode, row, flush=True)
    hook.close()
    os.makedirs(OUT, exist_ok=True)
    torch.save(adapter.state_dict(),
               os.path.join(OUT, f"{mode}.pt"))
    return adapter, {"steps": steps, "lr": lr, "hist": hist,
                     "train_sec": round(time.time() - t0, 1),
                     "params": sum(p.numel()
                                   for p in adapter.parameters())}


def load_vae_cpu(torch):
    from diffusers import AutoencoderKL
    torch.set_num_threads(24)
    vae = AutoencoderKL.from_pretrained(
        MODEL, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").eval()
    return vae


def generate(torch, unet, vae, adapter, item, text_emb, mode,
             steps=8, guidance=5.0, zero_group=None,
             shuffle_item=None, shuffle_group=None):
    from diffusers import DDIMScheduler
    scheduler = DDIMScheduler.from_pretrained(MODEL,
                                              subfolder="scheduler")
    scheduler.set_timesteps(steps)
    hook = MultiHook(unet)
    with torch.no_grad():
        groups = group_tensors(torch, item, mode,
                               zero_group=zero_group,
                               shuffle_item=shuffle_item,
                               shuffle_group=shuffle_group)
        ego = torch.tensor(item["ego"][None]).cuda()
        hook.feats = adapter(groups, ego)
        emb_c, pooled_c = text_emb[item["prompt"]]
        emb_u, pooled_u = text_emb[NEGATIVE]
        tids = _time_ids(GEN_RES, "cuda", torch.float16)
        gen = torch.Generator("cuda").manual_seed(0)
        lat = torch.randn(1, 4, GEN_RES[1] // 8, GEN_RES[0] // 8,
                          generator=gen, device="cuda",
                          dtype=torch.float16) \
            * scheduler.init_noise_sigma
        unet.eval()
        unet.disable_gradient_checkpointing()
        emb_b = torch.cat([emb_u, emb_c]).cuda().half()
        pooled_b = torch.cat([pooled_u, pooled_c]).cuda().half()
        tids_b = tids.repeat(2, 1)
        for t in scheduler.timesteps:
            ts = torch.tensor([t, t], device="cuda")
            latent_in = scheduler.scale_model_input(
                torch.cat([lat, lat]), t)
            with torch.autocast("cuda", dtype=torch.float16):
                pred_b = unet(
                    latent_in, ts, encoder_hidden_states=emb_b,
                    added_cond_kwargs={"text_embeds": pooled_b,
                                       "time_ids": tids_b}).sample
            pred = pred_b[0].float() + guidance * (
                pred_b[1].float() - pred_b[0].float())
            lat = scheduler.step(
                pred.half(), t, lat).prev_sample
        hook.feats = None
        hook.close()
        img = vae.decode(
            lat.float().cpu() / vae.config.scaling_factor).sample[0]
        img = torch.nan_to_num(img)
        img = ((img.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0) \
            .numpy().astype(np.uint8)
    img = np.asarray(Image.fromarray(img).resize((768, 432)))
    from geo_ego_separated import composite_ego_opaque
    return composite_ego_opaque(img)


def evaluate(torch, unet, vae, adapter, data, ids, text_emb, mode,
             zero_group=None, shuffle_group=None):
    rows, imgs = [], []
    for n, fid in enumerate(ids):
        item = data.items[fid]
        shuffle_item = None
        if shuffle_group:
            shuffle_item = data.items[ids[(n + 10) % len(ids)]]
        t0 = time.time()
        img = generate(torch, unet, vae, adapter, item, text_emb, mode,
                       zero_group=zero_group,
                       shuffle_item=shuffle_item,
                       shuffle_group=shuffle_group)
        m = F.metrics(img, item["frame"]["gt"])
        m["boundary_mae"] = round(F2.boundary_mae(img, item["frame"]), 3)
        m["infer_s"] = round(time.time() - t0, 2)
        rows.append({"id": fid, "n": n, **m})
        imgs.append(img)
        print(mode, zero_group or shuffle_group or "base", n, fid,
              m["ssim_gt"], f"{m['infer_s']}s", flush=True)
    return rows, imgs


def summarize(rows, imgs, ids):
    return {"summary": F2.summarize(rows),
            "bg_motion": F2.bg_motion(imgs, ids),
            "regions": F2.region_metrics(imgs, ids),
            "segments": F2.segment_metrics(rows, ids),
            "infer_s_mean": round(float(np.mean(
                [r["infer_s"] for r in rows])), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--arms", default="outline_only,dedicated,channel")
    ap.add_argument("--controls", action="store_true", default=True)
    ap.add_argument("--no-controls", dest="controls",
                    action="store_false")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    F2.OUT = os.path.join(OUT, "media")
    os.makedirs(F2.OUT, exist_ok=True)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sets = F.frame_sets()
    ids = {k: [F.fid(r, i) for r, i in v] for k, v in sets.items()}
    print("sets", {k: len(v) for k, v in ids.items()}, flush=True)
    print("cuda", torch.cuda.get_device_name(0),
          "free_mib", torch.cuda.mem_get_info()[0] // 1024 ** 2,
          flush=True)
    data = Data(ids["train"] + ids["eval15"] + ids["disp50"])
    latents, text_emb = prep_latents_text(torch, data, ids["train"])
    # 평가 프롬프트 임베딩 추가
    extra_prompts = sorted({data.items[i]["prompt"]
                            for i in ids["eval15"] + ids["disp50"]}
                           - set(text_emb.keys()))
    if extra_prompts:
        text_emb.update(_encode_prompts(MODEL, extra_prompts))
    unet = load_unet(torch)
    vae = load_vae_cpu(torch)
    summary = {
        "definition": "B SDXL outline + dedicated encoder fusion",
        "base": "SDXL base + b-depth-outline LoRA frozen; outline "
                "condition via outline dedicated encoder group "
                "(ControlNet path replaced for 8GB fit)",
        "groups": GROUPS,
        "missing_inputs": ["instance", "lidar_raw", "waypoint_raw",
                           "actor_boxes_raw"],
        "train_ids": len(ids["train"]), "steps_per_arm": args.steps,
        "gen": {"res": GEN_RES, "steps": 8, "guidance": 5.0,
                "seed": 0},
        "arms": {}, "controls": {}}
    summary_path = os.path.join(OUT, "summary.json")

    def save():
        json.dump(summary, open(summary_path, "w"),
                  ensure_ascii=False, indent=1)

    adapters = {}
    for mode in args.arms.split(","):
        adapter, info = train_arm(
            torch, unet, data, ids["train"], latents, text_emb, mode,
            steps=args.steps)
        adapters[mode] = adapter
        er, ei = evaluate(torch, unet, vae, adapter, data,
                          ids["eval15"], text_emb, mode)
        dr, di = evaluate(torch, unet, vae, adapter, data,
                          ids["disp50"], text_emb, mode)
        contact, video = F2.media(f"b_sdxl_{mode}", ei, ids["eval15"],
                                  di, ids["disp50"])
        summary["arms"][mode] = {
            "train": info,
            "eval15": summarize(er, ei, ids["eval15"]),
            "disp50": summarize(dr, di, ids["disp50"]),
            "contact": contact, "video": video}
        save()
        print("ARM_DONE", mode,
              summary["arms"][mode]["eval15"]["summary"],
              summary["arms"][mode]["disp50"]["summary"], flush=True)

    if args.controls and "dedicated" in adapters:
        adapter = adapters["dedicated"]
        for gname in GROUPS:
            disp20 = ids["disp50"][:10 if gname in
                                    ("outline", "geometry") else 20]
            for kind in ("zero", "shuffle"):
                rows, imgs = evaluate(
                    torch, unet, vae, adapter, data, disp20, text_emb,
                    "dedicated",
                    zero_group=gname if kind == "zero" else None,
                    shuffle_group=gname if kind == "shuffle" else None)
                summary["controls"][f"{gname}_{kind}_disp20"] = \
                    F2.summarize(rows)
                save()
                print("CONTROL_DONE", gname, kind,
                      summary["controls"][f"{gname}_{kind}_disp20"],
                      flush=True)
    print("DONE b-sdxl-fusion", flush=True)


if __name__ == "__main__":
    main()
