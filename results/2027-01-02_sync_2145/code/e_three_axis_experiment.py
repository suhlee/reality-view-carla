#!/usr/bin/env python3
"""메인 C/E/F/F2 대조 손실 + F2/B 재실험 큐 (2026-12-31 Lee 지시).

사전 선언:
- 강화 대조 손실: hinge margin 0.01, weight 1.0
  (기존 E 대조 margin 0.005, weight 0.5의 2배).
  L = MSE_correct + 1.0 * relu(0.01 - (MSE_shuffled - MSE_correct))
  C/E/B는 노이즈 예측 MSE, F/F2는 (L1 + 2*edge) 합성 손실에 같은
  margin/weight를 적용한다.
- C: 기본 68ch + extra 8ch(시맨틱 BEV5+모의 라이다2+웨이포인트1).
  채널 팔은 76ch 단일 인코더, 전용 팔은 68ch/8ch 인코더 분리 잔차 합.
  LoRA+인코더 공동, Adafactor(기존 c-slw와 동일), 2424스텝,
  lr LoRA 2e-4 / 인코더 5e-4, warmup100, seed0, cond-scale0.6,
  guidance3.0, 생성 512x288, 지표 768x432.
- E: 기본 67ch + extra 8ch. 채널 75ch / 전용 67+8. B LoRA+ControlNet
  동결, 인코더만 AdamW lr5e-4, 2424스텝, cn0.6 enc0.3, guidance3.0.
- 대조 팔은 스텝당 U-Net 표본 2개(맞는 extra / 섞은 extra, 기본 조건
  동일)라 비-대조 기존 팔 대비 계산량 2배다. 스텝 수는 동일하다.
  전용 인코더 팔은 인코더 파라미터가 채널 팔의 약 2배다.
- F/F2 어댑터: 1500스텝, 스텝당 표본 2개, 각 표본마다 맞는 입력과
  섞은 입력(기하 그룹 제외 전부 다른 학습 표본에서) 2회 forward.
- 7번 F2 재실험 사다리: 7a 전용 인코더 융합(시맨틱/웨이포인트/
  인스턴스 대리) -> 7b +차선 위치 손실 -> 7c +대조 손실 ->
  7d +어려운 장면 과표집. 각 단계 1500스텝.
- 8번 B 재실험 사다리: 8a B+extra8 전용 인코더 -> 8b +대조 손실 ->
  8c +차선 위치 가중 MSE -> 8d +어려운 장면 과표집. 각 2424스텝,
  B LoRA+ControlNet 동결, 인코더만 학습, cn0.6 enc0.3 guidance3.0.
- 차선 위치 손실: 시맨틱 tag24(RoadLine, 횡단보도 표지 포함, 별도
  횡단보도 태그 없음) 화면 마스크. F2는 마스크 영역 L1에 5배 추가,
  B는 latent 공간 가중 w=1+9*mask(3x3 팽창)의 가중 MSE.
- 어려운 장면 과표집: 비/차량 많음/곡선/교차로 대리 지표 플래그 수만큼
  표집 가중치 1+플래그. 스텝 수는 동일하다.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
MARGIN = 0.01
WEIGHT = 1.0
# --- C three-axis (2027-01-02, 메인 큐) 최신 규칙 최소 패치 ---
# 원래 설계: dedicated encoder + contrastive margin0.01 weight1.0 +
# hard-scene oversampling + extra_scale 0.5/1.0/1.5 sweep, seed0/1+disp50,
# zero/shuffle controls, 2424 steps.
# 최신 규칙 적용:
# - 구멍 보간 제거 팔: C 조건은 BEV(top-down) 68ch+extra8ch이고 화면 공간
#   hole mask가 없다. 가능한 최소 패치로 관측 가중치 채널(66번, bev_weight)
#   w<0.05를 구멍으로 정의해 구멍 안 조건 입력(특징64/높이/거리/canny/
#   시맨틱0-3/라이다)을 0으로 비우고 가중치·시맨틱유효·웨이포인트만 남긴다.
#   특징 BEV는 fill 후 coverage 0.4093(전 0.1239)이라 구멍 안 채워진 값이
#   보간 shortcut이며, 이를 제거하는 것이 이 팔의 목적이다.
# - 판정: remove/far-shuffle gap + 구멍 proxy gap(조건 격자 hole 가중 MSE,
#   화면 구멍 L1 아님). 화면 공간 hole L1은 C 구조에 투영 캐시가 없어
#   측정 불가로 기록한다(억지 대체 금지).
# - 관측 고정 복사/ego 분리: C는 전체 화면을 생성하는 구조라 적용 불가.
#   raw 생성본만 평가한다(합성/feather 없음이 기존 c-eval 그대로).
# - 층 주입 ON/OFF: ON=잔차 전부 주입, OFF=잔차 전부 0(기존 C2/F2 정의).
# - branch dropout 0.25/0.25(base/extra 중 하나만, 대조 쌍 동일 마스크).
# - 본학습 전 진단: branch/fused 토큰 cosine(centering 전/후), gradient
#   비율, entropy proxy, 8장면 overfit probe, far-shuffle gap.
#   cosine>=0.99면 인코더 재초기화 최대 3회, 그래도면 본학습 금지(exit44).
# - far-shuffle: 다른 run(맵/날씨 다름) 장면의 extra/base 사용.
HOLE_W_THRESH = 0.05
BRANCH_DROPOUT = 0.25


def run_prefix(pair_id):
    return pair_id.rsplit("_frame_", 1)[0]


def far_idx(idx, pair_ids, rng=None):
    """다른 run의 인덱스. rng 없으면 결정적 탐색(eval 재현성)."""
    pref = run_prefix(pair_ids[idx])
    n = len(pair_ids)
    if rng is not None:
        for _ in range(200):
            j = int(rng.integers(n))
            if run_prefix(pair_ids[j]) != pref:
                return j
    for k in range(1, n):
        j = (idx + 37 * k) % n
        if run_prefix(pair_ids[j]) != pref:
            return j
    return (idx + 37) % n


def hole_zero(cond):
    """cond (76,72,128) numpy. 구멍(w<0.05) 안 조건 입력 zeroing."""
    out = cond.copy()
    hole = cond[66] < HOLE_W_THRESH
    if hole.any():
        out[0:66][:, hole] = 0.0    # 특징64+높이+거리
        out[67][hole] = 0.0         # canny
        out[68:72][:, hole] = 0.0   # 시맨틱 0-3
        out[73:75][:, hole] = 0.0   # 모의 라이다 2
        # 유지: 66 관측가중치, 72 시맨틱유효, 75 웨이포인트(경로 안내)
    return out


def hole_frac(cond):
    return float((cond[66] < HOLE_W_THRESH).mean())
PREP = "/mnt/data/c-cam1920-depth1920-prep"
EVAL15 = ("town15_clear_frame_000010,town15_clear_frame_000082,"
          "town15_clear_frame_000124,town15_clear_frame_000163,"
          "town15_clear_frame_000205,town15_clear_frame_000247,"
          "town10_rain_frame_000010,town10_rain_frame_000037,"
          "town10_rain_frame_000064,town10_rain_frame_000094,"
          "town10_rain_frame_000121,town10_rain_frame_000154,"
          "town10_clear_frame_000010,town12_clear_frame_000034,"
          "town12_cloudy_frame_000199").split(",")
DISP50 = [f"town10_disp_frame_{i:06d}" for i in range(30, 80)]


def extra_of(idx, n_pairs, mode="correct"):
    from ce_slw_experiment import load_extra
    if mode == "zero":
        return np.zeros((8, 72, 128), np.float32)
    if mode == "shuffle":
        idx = (idx + 37) % n_pairs
    return load_extra(idx, n_pairs)


def make_encoder(mode, base_ch):
    """channel: (base+8)ch 단일. dedicated: base/8 분리 잔차 합."""
    import torch
    import torch.nn as nn
    from c_cond_encoder import build_encoder
    if mode == "channel":
        return build_encoder(in_ch=base_ch + 8)
    if mode == "extra_only":
        base = build_encoder(in_ch=8)

        class ExtraOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.extra = base

            def forward(self, x, scale=1.0):
                # x는 base+extra 연결 텐서, extra만 사용
                return self.extra(x[:, base_ch:], scale=scale)
        return ExtraOnly()

    class Dual(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = build_encoder(in_ch=base_ch)
            self.extra = build_encoder(in_ch=8)
            self.extra_scale = 1.0
            self.base_scale = 1.0  # shortcut 제거 팔: 0.25로 base 약화
            self.drop_base = False
            self.drop_extra = False

        def forward(self, x, scale=1.0):
            import torch
            if torch.is_grad_enabled() and self.training:
                d1, m1 = torch.utils.checkpoint.checkpoint(
                    self.base, x[:, :base_ch], use_reentrant=False)
                d2, m2 = torch.utils.checkpoint.checkpoint(
                    self.extra, x[:, base_ch:], use_reentrant=False)
            else:
                d1, m1 = self.base(x[:, :base_ch])
                d2, m2 = self.extra(x[:, base_ch:])
            bs = 0.0 if self.drop_base else getattr(self, "base_scale", 1.0)
            es = 0.0 if self.drop_extra else self.extra_scale
            down = [bs * a + es * b for a, b in zip(d1, d2)]
            mid = bs * m1 + es * m2
            if scale != 1.0:
                down = [d * scale for d in down]
                mid = mid * scale
            return down, mid
    return Dual()


def hinge_stats(correct, shuffled):
    import torch
    gap = shuffled - correct
    hinge = torch.relu(MARGIN - gap)
    return correct + WEIGHT * hinge, gap, hinge


# ---------------- C ----------------

def _s2_token(enc_branch, x):
    """zero-head라 잔차가 0인 초기화 시점에도 의미 있는 pre-head 토큰."""
    s0 = enc_branch.s0(enc_branch.stem(x))
    s1 = enc_branch.s1(enc_branch.down1(s0))
    s2 = enc_branch.s2(enc_branch.down2(s1))
    return s2


def c_diagnostics(unet, encoder, meta, train_idx, base_conds, extras,
                  latents, text_emb, layer_inject, hole_nointerp):
    """본학습 전 진단. cosine>=0.99 게이트는 호출자가 강제한다."""
    import torch
    import torch.nn.functional as F
    from sdxl_lora_train import TRAIN_RES, _time_ids
    pair_ids = [p["id"] for p in meta["pairs"]]
    scenes = train_idx[::max(1, len(train_idx) // 8)][:8]
    far = []
    for i in scenes:
        pref = run_prefix(pair_ids[i])
        cand = [j for j in train_idx if run_prefix(pair_ids[j]) != pref]
        far.append(cand[(i * 37) % len(cand)])

    def cond_np(idx, extra_i):
        c = np.concatenate([base_conds[idx], extras[extra_i]], 0) \
            .astype(np.float32)
        return hole_zero(c) if hole_nointerp else c

    def tokens(base_i, extra_i):
        # branch cosine은 각 branch 자기 입력을 far 장면으로 바꿔 측정한다.
        # base를 고정하면 base cosine이 구조상 1.0이 되는 측정 오류가 된다.
        c_np = np.concatenate([base_conds[base_i], extras[extra_i]], 0) \
            .astype(np.float32)
        if hole_nointerp:
            c_np = hole_zero(c_np)
        c = torch.from_numpy(c_np)[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            tb = _s2_token(encoder.base, c[:, :68]).float()
            te = _s2_token(encoder.extra, c[:, 68:]).float()
        return tb, te, tb + te

    ok = [tokens(i, i) for i in scenes]
    sh = [tokens(f, f) for f in far]
    cos_pre, cos_post, entropies = {}, {}, []
    for bi, name in enumerate(("base", "extra", "fused")):
        a = torch.stack([o[bi].flatten() for o in ok])
        b = torch.stack([x[bi].flatten() for x in sh])
        cos_pre[name] = float(F.cosine_similarity(a, b, dim=1).mean())
        ac = a - a.mean(0, keepdim=True)
        bc = b - b.mean(0, keepdim=True)
        cos_post[name] = float(F.cosine_similarity(ac, bc, dim=1).mean())
    for o in ok:
        mag = o[2][0].abs().mean(0).flatten()
        p = torch.softmax(mag / (mag.mean() + 1e-9), dim=0)
        entropies.append(float(-(p * (p + 1e-12).log()).sum()
                               / np.log(len(p))))
    # 8장면 overfit probe + gradient 비율 (실제 손실, 종료 후 복원)
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    enc_params = list(encoder.parameters())
    saved_lora = [p.data.detach().cpu().clone() for p in lora_params]
    saved_enc = {k: v.detach().cpu().clone()
                 for k, v in encoder.state_dict().items()}
    opt = torch.optim.Adafactor([
        {"params": lora_params, "lr": 2e-4},
        {"params": enc_params, "lr": 5e-4}])
    from diffusers import DDPMScheduler
    import c_reverify as _cr
    alphas = DDPMScheduler.from_pretrained(
        _cr.MODEL, subfolder="scheduler").alphas_cumprod.cuda()
    gen = torch.Generator("cuda").manual_seed(1234)
    rng = np.random.default_rng(1234)
    losses, grad_ratio, far_gaps = [], None, []
    unet.train(); encoder.train()
    for step in range(20):
        idx = scenes[step % len(scenes)]
        fidx = far[step % len(scenes)]
        prompt = meta["pairs"][idx]["prompt"]
        emb, pooled = text_emb[prompt]
        t = 500  # 장면별 t/noise 고정 (무작위 t면 overfit 손실 비교 불가)
        _g = torch.Generator("cuda").manual_seed(7000 + idx)
        noise = torch.randn(latents.shape[1:], generator=_g, device="cuda")
        ac = alphas[t]
        noisy = (ac.sqrt() * latents[idx].cuda().float()
                 + (1 - ac).sqrt() * noise)[None].half()
        mses = []
        for extra_i in (idx, fidx):
            cond = torch.from_numpy(cond_np(idx, extra_i))[None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                down, mid = encoder(cond)
                if layer_inject == "off":
                    down = [d * 0 for d in down]; mid = mid * 0
                pred = unet(
                    noisy, torch.tensor([t], device="cuda"),
                    encoder_hidden_states=emb.cuda(),
                    added_cond_kwargs={
                        "text_embeds": pooled.cuda(),
                        "time_ids": _time_ids(TRAIN_RES, "cuda",
                                              torch.float16)},
                    down_block_additional_residuals=down,
                    mid_block_additional_residual=mid).sample
            mses.append(((pred.float() - noise[None].float()) ** 2)
                        .mean(dim=(1, 2, 3))[0])
        far_gaps.append(float(mses[1].detach() - mses[0].detach()))
        loss = mses[0]
        loss.backward()
        if step == 0:
            def gnorm(params):
                return float(np.sqrt(sum(
                    float((p.grad.float() ** 2).sum())
                    for p in params if p.grad is not None)) or 0.0)
            gb = gnorm(list(encoder.base.parameters()))
            ge = gnorm(list(encoder.extra.parameters()))
            gl = gnorm(lora_params)
            grad_ratio = {
                "base_grad_norm": gb, "extra_grad_norm": ge,
                "lora_grad_norm": gl,
                "extra_over_base": (ge / gb) if gb > 0 else None,
                "note": "zero-head 초기화라 trunk gradient는 0에서 시작, "
                        "head gradient 포함 전체 norm"}
        opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
    with torch.no_grad():
        for p, v in zip(lora_params, saved_lora):
            p.data.copy_(v.cuda())
    encoder.load_state_dict({k: v.cuda() for k, v in saved_enc.items()})
    for p in lora_params + enc_params:
        p.grad = None
    torch.cuda.empty_cache()
    first = float(np.mean(losses[:3])); last = float(np.mean(losses[-3:]))
    diag = {
        "scenes": [pair_ids[i] for i in scenes],
        "far_scenes": [pair_ids[i] for i in far],
        "cosine_pre_centering": {k: round(v, 5) for k, v in cos_pre.items()},
        "cosine_post_centering": {k: round(v, 5)
                                  for k, v in cos_post.items()},
        "attention_entropy_proxy": round(float(np.mean(entropies)), 5),
        "entropy_note": "attention 모듈 없음, fused 토큰 공간 softmax proxy",
        "branch_grad": grad_ratio,
        "far_shuffle_mse_gap_probe": round(float(np.mean(far_gaps)), 5),
        "far_gap_note": "zero-head 초기화라 학습 전 잔차=0, gap~0은 구조상 "
                        "당연하며 입력 미사용 증거가 아님",
        "overfit_note": "장면별 t=500/noise 고정, 20스텝 후 초기값 복원",
        "overfit8_loss_first3": round(first, 5),
        "overfit8_loss_last3": round(last, 5),
        "overfit8_drop_pct": round(100.0 * (first - last) / first, 2)
        if first else None,
        "layer_inject": layer_inject, "hole_nointerp": hole_nointerp,
    }
    diag["cosine_gate_pass"] = bool(max(cos_post.values()) < 0.99)
    diag["criteria"] = {
        "cosine<=0.95": bool(max(cos_post.values()) <= 0.95),
        "entropy<=0.95": bool(diag["attention_entropy_proxy"] <= 0.95),
        "overfit_drop>=30pct": bool((diag["overfit8_drop_pct"] or 0) >= 30),
        "far_gap>=0.005": bool(diag["far_shuffle_mse_gap_probe"] >= 0.005),
    }
    print("C_DIAGNOSTICS", json.dumps(diag, ensure_ascii=False), flush=True)
    return diag


def c_train(args):
    import torch
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    import c_reverify
    from sdxl_lora_train import (LORA_ALPHA, LORA_RANK, LORA_TARGETS,
                                 TRAIN_RES, lr_factor, _time_ids)
    t0 = time.time(); torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    meta = json.load(open(os.path.join(PREP, "prep_meta.json")))
    mean = np.array(meta["feat_mean"], np.float32)
    std = np.array(meta["feat_std"], np.float32)
    train_idx = [i for i, p in enumerate(meta["pairs"])
                 if p["split"] == "train"]
    n_pairs = len(meta["pairs"])
    latents = torch.load(os.path.join(ROOT, "c-cam1920-cache/latents.pt"))
    text_emb = torch.load(os.path.join(ROOT, "c-cam1920-cache/text_emb.pt"))
    base_conds = {i: c_reverify.load_cond2(PREP, i, mean, std, n_pairs,
                                           "stretch").astype(np.float16)
                  for i in train_idx}
    extras = {i: extra_of(i, n_pairs).astype(np.float16)
              for i in train_idx}
    unet = UNet2DConditionModel.from_pretrained(
        c_reverify.MODEL, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    for p in unet.parameters():
        p.requires_grad_(False)
    unet = get_peft_model(unet, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS))
    for name, p in unet.named_parameters():
        if "lora_" in name:
            p.data = p.data.float(); p.requires_grad_(True)
    unet.enable_gradient_checkpointing()
    encoder = make_encoder(args.mode, 68).cuda().float()
    if hasattr(encoder, "base_scale"):
        encoder.base_scale = args.base_scale
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    enc_params = list(encoder.parameters())
    print(f"C {args.mode} enc_params={sum(p.numel() for p in enc_params)} "
          f"lora_params={sum(p.numel() for p in lora_params)}", flush=True)
    print("C_THREE_AXIS_CONFIG", json.dumps({
        "layer_inject": args.layer_inject,
        "hole_nointerp": bool(args.hole_nointerp),
        "branch_dropout": args.branch_dropout,
        "base_scale": args.base_scale,
        "hole_loss_weight": args.hole_loss_weight,
        "shortcut_removed": bool(args.base_scale < 1.0 or args.hole_loss_weight > 0),
        "oversample": bool(args.oversample), "steps": args.steps,
        "margin": MARGIN, "weight": WEIGHT, "far_shuffle": True,
        "raw_only_eval": True, "observed_fix": False,
        "ego_separate": False,
        "limitations": ["화면 공간 hole mask 없음: 구멍은 조건 격자 "
                        "w<0.05 proxy, 화면 구멍 L1 측정 불가",
                        "관측 고정/ego 분리 불가: 전체 화면 생성 구조"]}),
        flush=True)
    os.makedirs(args.out, exist_ok=True)
    diag = None
    if not args.skip_diag:
        for attempt in range(3):
            diag = c_diagnostics(unet, encoder, meta, train_idx,
                                 base_conds, extras, latents, text_emb,
                                 args.layer_inject, args.hole_nointerp)
            diag["attempt"] = attempt
            json.dump(diag, open(os.path.join(args.out, "diagnostics.json"),
                                 "w"), ensure_ascii=False, indent=2)
            if diag["cosine_gate_pass"]:
                break
            print(f"COSINE_GATE_FAIL attempt={attempt} reinit encoder",
                  flush=True)
            torch.manual_seed(1000 + attempt)
            encoder = make_encoder(args.mode, 68).cuda().float()
            if hasattr(encoder, "base_scale"):
                encoder.base_scale = args.base_scale
            enc_params = list(encoder.parameters())
        if not diag["cosine_gate_pass"]:
            print("BLOCKED cosine>=0.99 after 3 attempts; no main training",
                  flush=True)
            sys.exit(44)
    if args.diag_only:
        print("DIAG_ONLY_DONE", flush=True)
        return
    # 기존 c-slw와 동일: Adafactor (CE_OPT=adafactor 경로 재현)
    opt = torch.optim.Adafactor([
        {"params": lora_params, "lr": 2e-4},
        {"params": enc_params, "lr": 5e-4}])
    scheduler = DDPMScheduler.from_pretrained(c_reverify.MODEL,
                                              subfolder="scheduler")
    alphas = scheduler.alphas_cumprod.cuda()
    rng = np.random.default_rng(0)
    shuf_rng = np.random.default_rng(10007)
    gen = torch.Generator("cuda").manual_seed(0)
    if args.oversample:
        veh = {i: float(extras[i][2].mean()) for i in train_idx}
        road = {i: float(extras[i][0].mean()) for i in train_idx}
        way_lat = {}
        for i in train_idx:
            wch = extras[i][7].astype(np.float32)
            ys, xs = np.nonzero(wch > 0.5)
            way_lat[i] = float(xs.std()) if len(xs) > 5 else 0.0
        vthr = np.quantile(list(veh.values()), 2 / 3)
        rthr = np.quantile(list(road.values()), 2 / 3)
        wth = np.quantile(list(way_lat.values()), 2 / 3)
        wts = np.array([1.0 + int("rain" in meta["pairs"][i]["id"])
                        + int(veh[i] >= vthr) + int(road[i] >= rthr)
                        + int(way_lat[i] >= wth) for i in train_idx])
        wts /= wts.sum()
        order = [train_idx[i] for i in rng.choice(len(train_idx),
                                                  size=args.steps, p=wts)]
        print(f"oversample weight mean {wts.mean()*len(wts):.2f}", flush=True)
    else:
        order = []
        while len(order) < args.steps:
            order += list(rng.permutation(train_idx))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    corr_l, shuf_l, gaps, hinges, hole_gaps = [], [], [], [], []
    unet.train(); encoder.train()
    for step in range(args.steps):
        idx = int(order[step])
        pair_ids_all = [p["id"] for p in meta["pairs"]]
        sidx = far_idx(idx, pair_ids_all, rng=shuf_rng)
        while sidx not in base_conds:
            sidx = far_idx(sidx, pair_ids_all, rng=shuf_rng)
        prompt = meta["pairs"][idx]["prompt"]
        emb, pooled = text_emb[prompt]
        t = int(rng.integers(0, 1000))
        noise = torch.randn(latents.shape[1:], generator=gen, device="cuda")
        ac = alphas[t]
        noisy = (ac.sqrt() * latents[idx].cuda().float()
                 + (1 - ac).sqrt() * noise)[None].half()
        for g, base_lr in zip(opt.param_groups, (2e-4, 5e-4)):
            g["lr"] = base_lr * lr_factor(step, args.steps, 100)
        # 배치2 동시 forward는 8GB OOM(스모크 확인)이라 순차 forward 후
        # hinge 손실을 합쳐 한 번 backward한다. FLOPs/스텝은 동일하다.
        per_list = []
        hole_list = []
        inj_rms = 0.0
        drop_roll = float(rng.random())
        if hasattr(encoder, "drop_base"):
            encoder.drop_extra = drop_roll < args.branch_dropout
            encoder.drop_base = (args.branch_dropout <= drop_roll
                                 < 2 * args.branch_dropout)
        hole_np = (base_conds[idx][66].astype(np.float32)
                   < HOLE_W_THRESH).astype(np.float32)
        hole_lat = torch.from_numpy(
            hole_np.reshape(36, 2, 64, 2).mean(axis=(1, 3)))[None].cuda()
        for extra_i in (idx, sidx):
            cond_np = np.concatenate(
                [base_conds[idx], extras[extra_i]], 0).astype(np.float32)
            if args.hole_nointerp:
                cond_np = hole_zero(cond_np)
            cond = torch.from_numpy(cond_np)[None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                if args.mode == "channel":
                    down, mid = torch.utils.checkpoint.checkpoint(
                        encoder, cond, use_reentrant=False)
                else:
                    down, mid = encoder(cond)
                if args.layer_inject == "off":
                    down = [d * 0 for d in down]; mid = mid * 0
                inj_rms = float(torch.sqrt(
                    torch.cat([d.float().flatten() for d in down]
                              + [mid.float().flatten()]).pow(2).mean()))
                pred = unet(
                    noisy, torch.tensor([t], device="cuda"),
                    encoder_hidden_states=emb.cuda(),
                    added_cond_kwargs={
                        "text_embeds": pooled.cuda(),
                        "time_ids": _time_ids(TRAIN_RES, "cuda",
                                              torch.float16)},
                    down_block_additional_residuals=down,
                    mid_block_additional_residual=mid).sample
            err = (pred.float() - noise[None].float()) ** 2
            err_map = err.mean(dim=1)
            if args.hole_loss_weight > 0:
                # 구멍 중심 손실: 관측 영역 shortcut이 손실을 지배하지 못하게
                wmap = 1.0 + args.hole_loss_weight * hole_lat
                per_list.append((err_map * wmap).sum() / wmap.sum())
            else:
                per_list.append(err.mean(dim=(1, 2, 3))[0])
            hole_list.append(float(((err_map * hole_lat).sum()
                                    / (hole_lat.sum() + 1e-9)).detach()))
        if hasattr(encoder, "drop_base"):
            encoder.drop_base = False; encoder.drop_extra = False
        per = torch.stack(per_list)
        loss, gap, hinge = hinge_stats(per[0], per[1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params + enc_params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        corr_l.append(per[0].item()); shuf_l.append(per[1].item())
        gaps.append(gap.item()); hinges.append(float(hinge.item() > 0))
        hole_gaps.append(hole_list[1] - hole_list[0])
        log_f.write(json.dumps({"step": step, "correct_mse": round(corr_l[-1], 5),
                                "shuffled_mse": round(shuf_l[-1], 5),
                                "gap": round(gaps[-1], 5),
                                "hole_proxy_mse": round(hole_list[0], 5),
                                "hole_proxy_gap": round(hole_gaps[-1], 5),
                                "inj_rms": round(inj_rms, 6),
                                "drop": ("extra" if drop_roll < args.branch_dropout
                                         else "base" if drop_roll < 2 * args.branch_dropout
                                         else "none")}) + "\n")
        if step % 200 == 0 or step == args.steps - 1:
            print(f"step {step}/{args.steps} corr100 {np.mean(corr_l[-100:]):.4f} "
                  f"gap100 {np.mean(gaps[-100:]):.4f} hinge100 {np.mean(hinges[-100:]):.2f} "
                  f"{time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True); log_f.flush()
    unet.save_pretrained(os.path.join(args.out, "lora-final"))
    torch.save(encoder.state_dict(), os.path.join(args.out, "cond_encoder.pt"))
    log_f.close()
    summary = {"arm": f"c_three_axis_{args.mode}_{args.layer_inject}",
               "steps": args.steps,
               "layer_inject": args.layer_inject,
               "hole_nointerp": bool(args.hole_nointerp),
               "branch_dropout": args.branch_dropout,
               "base_scale": args.base_scale,
               "hole_loss_weight": args.hole_loss_weight,
               "shortcut_removed": bool(args.base_scale < 1.0 or args.hole_loss_weight > 0),
               "far_shuffle": True,
               "hole_proxy_gap_last100": round(
                   float(np.mean(hole_gaps[-100:])), 5) if hole_gaps else None,
               "hole_proxy_note": "조건 격자 w<0.05 가중 MSE gap, "
                                  "화면 구멍 L1 아님",
               "diagnostics": diag,
               "raw_only_eval": True, "observed_fix": False,
               "ego_separate": False,
               "margin": MARGIN, "weight": WEIGHT, "optimizer": "Adafactor (same as c-slw)",
               "lr_lora": 2e-4, "lr_enc": 5e-4, "warmup": 100, "seed": 0,
               "train_pairs": len(train_idx), "unet_samples_per_step": 2,
               "oversample": bool(args.oversample), "sequential_contrastive": True,
               "encoder_params": sum(p.numel() for p in enc_params),
               "correct_mse_first100": round(float(np.mean(corr_l[:100])), 4),
               "correct_mse_last100": round(float(np.mean(corr_l[-100:])), 4),
               "shuffled_mse_last100": round(float(np.mean(shuf_l[-100:])), 4),
               "gap_first100": round(float(np.mean(gaps[:100])), 4),
               "gap_last100": round(float(np.mean(gaps[-100:])), 4),
               "hinge_active_last100": round(float(np.mean(hinges[-100:])), 4),
               "elapsed_s": round(time.time() - t0, 1),
               "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2)}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)


def c_eval(args):
    import c_reverify
    orig_load = c_reverify.load_cond2
    mode = args.mode
    control = args.control
    if control == "none" and args.extra_mode != "correct":
        control = {"zero": "zero_extra",
                   "shuffle": "shuffle_extra"}[args.extra_mode]
    meta = json.load(open(os.path.join(PREP, "prep_meta.json")))
    pair_ids_all = [p["id"] for p in meta["pairs"]]
    hole_fracs = []

    def load2(prep_dir, idx, mean, std, n_pairs, cond_mode="stretch"):
        fidx = far_idx(idx, pair_ids_all)
        if control == "zero_base":
            base = np.zeros((68, 72, 128), np.float32)
        elif control == "shuffle_base":
            base = orig_load(prep_dir, fidx, mean, std, n_pairs, cond_mode)
        else:
            base = orig_load(prep_dir, idx, mean, std, n_pairs, cond_mode)
        if control == "zero_extra":
            extra = np.zeros((8, 72, 128), np.float32)
        elif control == "shuffle_extra":
            extra = extra_of(fidx, n_pairs)
        else:
            extra = extra_of(idx, n_pairs)
        cond = np.concatenate([base, extra], 0).astype(np.float32)
        hole_fracs.append(hole_frac(cond))
        if args.hole_nointerp and control != "zero_base":
            cond = hole_zero(cond)
        return cond
    c_reverify.load_cond2 = load2
    c_reverify.COND_CHANNELS = 76
    if args.layer_inject == "off":
        c_reverify.apply_inject = lambda down, mid, inject: (
            [d * 0 for d in down], mid * 0)
    def _build(in_ch=76):
        enc = make_encoder(mode, 68)
        if hasattr(enc, "extra_scale"):
            enc.extra_scale = args.extra_scale if args.layer_inject=="on" else 0.0
            enc.base_scale = 1.0 if args.layer_inject=="on" else 0.0
        if hasattr(enc, "base_scale"):
            enc.base_scale = args.base_scale
        return enc
    c_reverify.build_encoder = _build
    ev = c_reverify.Evaluator("b-depth1920-dataset", PREP,
                              os.path.join(ROOT, "c-cam1920-cache"),
                              args.train_out)
    ids = EVAL15 if args.pair_set == "eval15" else DISP50
    if args.limit:
        ids = ids[:args.limit]
    ev.run(ids, args.out, cond_scale=0.6, guidance=3.0, seed=args.seed,
           res=(512, 288), cond_mode="stretch", inject="all")
    extra_summary = {
        "control": control, "layer_inject": args.layer_inject,
        "hole_nointerp": bool(args.hole_nointerp),
        "extra_scale": args.extra_scale, "base_scale": args.base_scale,
        "seed": args.seed,
        "pair_set": args.pair_set, "raw_only": True,
        "observed_fix": False, "ego_separate": False,
        "cond_hole_frac_mean": round(float(np.mean(hole_fracs)), 4)
        if hole_fracs else None,
        "hole_l1_screen": None,
        "hole_l1_note": "C 구조에 화면 공간 hole mask/투영 캐시 없음, "
                        "측정 불가로 기록(대체값 사용 금지)"}
    json.dump(extra_summary,
              open(os.path.join(args.out, "eval_summary_extra.json"), "w"),
              ensure_ascii=False, indent=2)
    print("C_EVAL_EXTRA", json.dumps(extra_summary, ensure_ascii=False),
          flush=True)


# ---------------- E / B (인코더만, ControlNet 캐시) ----------------

def lane_weight_map(pair_id, cache_dir):
    """tag24 화면 마스크 -> latent(36x64) 가중 지도 (캐시)."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, pair_id + "_lane_w.npy")
    if os.path.exists(path):
        return np.load(path)
    from f_semantic_experiment import semantic_screen
    run, idx = pair_id.rsplit("_frame_", 1)
    res = semantic_screen(run, int(idx))
    if res is None:
        w = np.ones((36, 64), np.float32)
    else:
        tag, valid = res
        mask = ((tag == 24) & valid).astype(np.float32)
        # 432x768 -> 36x64 max pool 12x12, 3x3 팽창
        m = mask.reshape(36, 12, 64, 12).max(axis=(1, 3))
        d = m.copy()
        d[1:] = np.maximum(d[1:], m[:-1]); d[:-1] = np.maximum(d[:-1], m[1:])
        d[:, 1:] = np.maximum(d[:, 1:], m[:, :-1])
        d[:, :-1] = np.maximum(d[:, :-1], m[:, 1:])
        w = (1.0 + 9.0 * d).astype(np.float32)
    np.save(path, w)
    return w


def e_train(args):
    """mode: channel|dedicated (E), extra_only (B 재실험).
    contrastive/lane/oversample 플래그로 8번 사다리 구성."""
    import torch
    from diffusers import DDPMScheduler
    import e_depth1920_maskgate_cond as E
    from sdxl_lora_train import TRAIN_RES, lr_factor, _time_ids
    t0 = time.time(); torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    meta = json.load(open(os.path.join(PREP, "prep_meta.json")))
    cn_meta = json.load(open("/mnt/data/e-depth1920-cn-cache/meta.json"))
    mean = np.array(meta["feat_mean"], np.float32)
    std = np.array(meta["feat_std"], np.float32)
    prep_idx = {p["id"]: i for i, p in enumerate(meta["pairs"])}
    cache_to_prep = [prep_idx[p["id"]] for p in cn_meta["pairs"]]
    n_pairs = len(meta["pairs"])
    latents = torch.load("/mnt/data/e-depth1920-cn-cache/latents.pt")
    text_emb = torch.load("/mnt/data/e-depth1920-cn-cache/text_emb.pt")
    base_conds = {i: E.load_cond67(PREP, i, mean, std, n_pairs).astype(np.float16)
                  for i in cache_to_prep}
    extras = {i: extra_of(i, n_pairs).astype(np.float16)
              for i in cache_to_prep}
    lane_w = {}
    if args.lane:
        for p in cn_meta["pairs"]:
            lane_w[p["id"]] = lane_weight_map(
                p["id"], "/mnt/data/ceff-20261231/lane_cache")
        print(f"lane weight maps {len(lane_w)} {time.time()-t0:.0f}s", flush=True)
    # 과표집 가중치 (예제 단위)
    ex_weights = None
    if args.oversample:
        veh = {i: float(extras[i][2].mean()) for i in cache_to_prep}
        road = {i: float(extras[i][0].mean()) for i in cache_to_prep}
        way_lat = {}
        for i in cache_to_prep:
            wch = extras[i][7].astype(np.float32)
            ys, xs = np.nonzero(wch > 0.5)
            way_lat[i] = float(xs.std()) if len(xs) > 5 else 0.0
        veh_thr = np.quantile(list(veh.values()), 2 / 3)
        road_thr = np.quantile(list(road.values()), 2 / 3)
        way_thr = np.quantile(list(way_lat.values()), 2 / 3)
        pair_w = []
        for p in cn_meta["pairs"]:
            i = prep_idx[p["id"]]
            flags = (int("rain" in p["id"]) + int(veh[i] >= veh_thr)
                     + int(road[i] >= road_thr) + int(way_lat[i] >= way_thr))
            pair_w.append(1.0 + flags)
        # 예제 -> pair 매핑은 ex 파일의 pair_idx로만 알 수 있어,
        # 순서 생성 시 예제 가중치를 pair 가중치 평균으로 근사하지 않고
        # ex 메타를 미리 읽는다.
        ex_weights = np.ones(cn_meta["n_examples"], np.float64)
        for e in range(cn_meta["n_examples"]):
            ex = torch.load(f"/mnt/data/e-depth1920-cn-cache/ex_{e:06d}.pt",
                            weights_only=False)
            ex_weights[e] = pair_w[ex["pair_idx"]]
        ex_weights /= ex_weights.sum()
        print(f"oversample weights mean {np.mean(pair_w):.2f} "
              f"max {max(pair_w)} {time.time()-t0:.0f}s", flush=True)
    model = os.path.join(ROOT, "sdxl-base-1.0")
    unet = E._load_frozen_lora_unet(
        model, os.path.join(ROOT, "e-depth1920-b-train/lora-final"))
    unet.enable_gradient_checkpointing()
    encoder = make_encoder(args.mode, 67).cuda().float()
    enc_params = list(encoder.parameters())
    print(f"E/B {args.mode} enc_params={sum(p.numel() for p in enc_params)} "
          f"contrastive={args.contrastive} lane={args.lane} "
          f"oversample={args.oversample}", flush=True)
    # diagnostic gate: branch token cosine correct vs far scene
    diag = {"layer_inject": args.layer_inject, "hole_nointerp": bool(args.hole_nointerp), "ego_separate": False, "ego_note": "E whole-screen generation, ego separate composite not possible in this structure; recorded limitation"}
    try:
        import torch as _t
        i0 = cache_to_prep[0]; i1 = cache_to_prep[len(cache_to_prep)//2]
        def _tok(branch, x):
            with _t.no_grad(): return _s2_token(branch, x.cuda()).flatten().float()
        for name, branch, sl in [("base", encoder.base, slice(0,67)), ("extra", encoder.extra, slice(67,75))]:
            a = np.concatenate([base_conds[i0], extras[i0]],0).astype(np.float32)[sl]
            b = np.concatenate([base_conds[i1], extras[i1]],0).astype(np.float32)[sl]
            ta = _tok(branch, _t.from_numpy(a)[None]); tb = _tok(branch, _t.from_numpy(b)[None])
            diag[name+"_cosine"] = float(_t.nn.functional.cosine_similarity(ta, tb, dim=0))
        diag["cosine_gate_pass"] = bool(max(diag["base_cosine"], diag["extra_cosine"]) < 0.99)
    except Exception as e:
        diag["error"] = repr(e); diag["cosine_gate_pass"] = False
    os.makedirs(args.out, exist_ok=True)
    json.dump(diag, open(os.path.join(args.out,"diagnostics.json"),"w"), ensure_ascii=False, indent=2)
    print("E_DIAGNOSTICS", json.dumps(diag), flush=True)
    if not diag["cosine_gate_pass"]:
        raise SystemExit(44)
    opt = torch.optim.AdamW(enc_params, lr=5e-4, weight_decay=0.0,
                            betas=(0.9, 0.999), eps=1e-8)
    scheduler = DDPMScheduler.from_pretrained(model, subfolder="scheduler")
    alphas = scheduler.alphas_cumprod.cuda()
    rng = np.random.default_rng(0)
    shuf_rng = np.random.default_rng(10007)
    n_ex = cn_meta["n_examples"]
    if ex_weights is not None:
        order = list(rng.choice(n_ex, size=args.steps, p=ex_weights))
    else:
        order = []
        while len(order) < args.steps:
            order += list(rng.permutation(n_ex))
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")
    corr_l, shuf_l, gaps, hinges = [], [], [], []
    unet.train(); encoder.train()
    for step in range(args.steps):
        ex = torch.load(f"/mnt/data/e-depth1920-cn-cache/ex_{int(order[step]):06d}.pt")
        pair_idx = ex["pair_idx"]
        pid = cn_meta["pairs"][pair_idx]["id"]
        prompt = cn_meta["pairs"][pair_idx]["prompt"]
        emb, pooled = text_emb[prompt]
        t = ex["t"]; noise = ex["noise"].cuda().float()
        ac = alphas[t]
        noisy = (ac.sqrt() * latents[pair_idx].cuda().float()
                 + (1 - ac).sqrt() * noise)[None].half()
        prep_i = cache_to_prep[pair_idx]
        extra_list = [prep_i]
        if args.contrastive:
            s_pair = int(shuf_rng.integers(len(cache_to_prep)))
            if s_pair == pair_idx:
                s_pair = (s_pair + 1) % len(cache_to_prep)
            extra_list.append(cache_to_prep[s_pair])
        for g in opt.param_groups:
            g["lr"] = 5e-4 * lr_factor(step, args.steps, 100)
        cn_down = [d.cuda()[None] for d in ex["down"]]
        cn_mid = ex["mid"].cuda()[None]
        per_list = []
        for extra_i in extra_list:
            cond_np = np.concatenate([base_conds[prep_i], extras[extra_i]], 0).astype(np.float32)
            if args.hole_nointerp:
                hole = cond_np[66] < 0.05
                cond_np[0:66][:, hole] = 0.0
            cond = torch.from_numpy(cond_np)[None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                if args.mode == "channel":
                    enc_out = torch.utils.checkpoint.checkpoint(
                        encoder, cond, use_reentrant=False)
                else:
                    enc_out = encoder(cond)
                enc_down, enc_mid = E.gate_residuals(*enc_out, cond)
                if args.layer_inject == "off":
                    enc_down = [d * 0.0 for d in enc_down]; enc_mid = enc_mid * 0.0
                down, mid = E.add_residuals(cn_down, cn_mid, enc_down,
                                            enc_mid, 1.0, 1.0)
                pred = unet(
                    noisy, torch.tensor([t], device="cuda"),
                    encoder_hidden_states=emb.cuda(),
                    added_cond_kwargs={
                        "text_embeds": pooled.cuda(),
                        "time_ids": _time_ids(TRAIN_RES, "cuda",
                                              torch.float16)},
                    down_block_additional_residuals=down,
                    mid_block_additional_residual=mid).sample
            err = (pred.float() - noise[None].float()) ** 2
            if args.lane:
                w = torch.from_numpy(lane_w[pid]).cuda()
                per_list.append((err * w[None, None]).sum() / (4 * w.sum()))
            else:
                per_list.append(err.mean())
        per = torch.stack(per_list)
        if args.contrastive:
            loss, gap, hinge = hinge_stats(per[0], per[1])
            shuf_l.append(per[1].item()); gaps.append(gap.item())
            hinges.append(float(hinge.item() > 0))
        else:
            loss = per[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        corr_l.append(per[0].item())
        log_f.write(json.dumps({"step": step, "correct_mse": round(corr_l[-1], 5),
                                "gap": round(gaps[-1], 5) if gaps else None}) + "\n")
        if step % 200 == 0 or step == args.steps - 1:
            print(f"step {step}/{args.steps} corr100 {np.mean(corr_l[-100:]):.4f} "
                  f"gap100 {np.mean(gaps[-100:]) if gaps else 0:.4f} "
                  f"{time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True); log_f.flush()
    torch.save(encoder.state_dict(), os.path.join(args.out, "cond_encoder.pt"))
    log_f.close()
    summary = {"arm": args.arm_name, "mode": args.mode, "steps": args.steps,
               "contrastive": bool(args.contrastive), "lane_loss": bool(args.lane),
               "oversample": bool(args.oversample), "layer_inject": args.layer_inject, "hole_nointerp": bool(args.hole_nointerp), "diagnostics": diag, "hole_l1_screen": None, "hole_l1_note": "no screen hole mask in E structure; hole proxy via remove/far-shuffle gap", "ego_separate": False,
               "margin": MARGIN if args.contrastive else None,
               "weight": WEIGHT if args.contrastive else None,
               "optimizer": "AdamW", "lr_enc": 5e-4, "warmup": 100, "seed": 0,
               "train_pairs": len(cache_to_prep),
               "unet_samples_per_step": 2 if args.contrastive else 1,
               "encoder_params": sum(p.numel() for p in enc_params),
               "correct_mse_first100": round(float(np.mean(corr_l[:100])), 4),
               "correct_mse_last100": round(float(np.mean(corr_l[-100:])), 4),
               "shuffled_mse_last100": round(float(np.mean(shuf_l[-100:])), 4) if shuf_l else None,
               "gap_last100": round(float(np.mean(gaps[-100:])), 4) if gaps else None,
               "hinge_active_last100": round(float(np.mean(hinges[-100:])), 4) if hinges else None,
               "elapsed_s": round(time.time() - t0, 1),
               "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2)}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)


def e_eval(args):
    import e_depth1920_maskgate_cond as E
    orig_load = E.load_cond67
    mode, extra_mode = args.mode, args.extra_mode

    def load67(prep_dir, idx, mean, std, n_pairs):
        base = orig_load(prep_dir, idx, mean, std, n_pairs)
        out = np.concatenate([base, extra_of(idx, n_pairs, extra_mode)], 0)
        if args.hole_nointerp:
            hole = out[66] < 0.05; out[0:66][:, hole] = 0.0
        return out
    E.load_cond67 = load67
    E.COND_CHANNELS = 75
    def _build(in_ch=75):
        enc = make_encoder(mode, 67)
        if hasattr(enc, "extra_scale"):
            enc.extra_scale = args.extra_scale if args.layer_inject=="on" else 0.0
            enc.base_scale = 1.0 if args.layer_inject=="on" else 0.0
        return enc
    E.build_encoder = _build
    ids = EVAL15 if args.pair_set == "eval15" else DISP50
    ns = argparse.Namespace(
        dataset="b-depth1920-dataset", prep=PREP,
        cache=os.path.join(ROOT, "c-cam1920-cache"),
        model=os.path.join(ROOT, "sdxl-base-1.0"),
        controlnet=os.path.join(ROOT, "controlnet-canny-sdxl-1.0"),
        lora=os.path.join(ROOT, "e-depth1920-b-train/lora-final"),
        train_out=args.train_out, out=args.out,
        pair_ids=",".join(ids), n_town15=6, n_rain=6, n_train=3,
        steps=20, seed=args.seed, scale_pairs="0.6:0.3", guidance=3.0,
        res="512x288", shuffle_cond=False)
    E.cmd_eval(ns)


# ---------------- F/F2 어댑터 + 7번 사다리 ----------------

def waypoint_screen(fid_str):
    """미래 자차 궤적(최대 25m)을 후방 화면에 래스터한 1ch."""
    import f_list_experiment as F
    run, idx = fid_str.rsplit("_frame_", 1); idx = int(idx)
    out = np.zeros((432, 768), np.float32)
    try:
        pos, basis, _ = F.pose_of(run, idx)
    except Exception:
        return out[None]
    pts, total, prev = [np.array([0.0, 0.0])], 0.0, pos
    for fi in [i for i in F.available(run) if i > idx][:40]:
        try:
            fpos, _b, _m = F.pose_of(run, fi)
        except Exception:
            continue
        total += float(np.linalg.norm(fpos - prev)); prev = fpos
        pts.append((fpos - pos) @ basis)
        if total > 25.0:
            break
    if len(pts) < 2:
        return out[None]
    samples = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.linalg.norm(b - a) / 0.1))
        for t in np.linspace(0, 1, n):
            samples.append(a * (1 - t) + b * t)
    samples = np.array(samples)
    pts3 = np.stack([samples[:, 0], samples[:, 1],
                     np.zeros(len(samples))], 1).astype(np.float32)
    uu, vv, depth = F.project_points(pts3, 768, 432)
    iu, iv = np.round(uu).astype(int), np.round(vv).astype(int)
    ok = (depth > 0.5) & (iu >= 0) & (iu < 768) & (iv >= 0) & (iv < 432)
    out[iv[ok], iu[ok]] = 1.0
    for _ in range(2):  # 3x3 팽창
        m = out.copy()
        m[1:] = np.maximum(m[1:], out[:-1]); m[:-1] = np.maximum(m[:-1], out[1:])
        m[:, 1:] = np.maximum(m[:, 1:], out[:, :-1])
        m[:, :-1] = np.maximum(m[:, :-1], out[:, 1:])
        out = m
    return out[None].astype(np.float32)


def adapter_groups(arm, fid_str, frame, prev_img, prev_frame, prev_idx,
                   base_model, torch):
    """arm별 입력 그룹. 반환 (groups, motion)."""
    import f2_experiment as F2
    import f_list_experiment as F
    run, idx = fid_str.rsplit("_frame_", 1); idx = int(idx)
    _inp = frame["inp"].astype(np.float32) / 255.0
    if os.environ.get("HOLE_NOINTERP") == "1":
        _inp[frame["hole"].astype(bool)] = 0.0
    geometry = np.concatenate([
        _inp.transpose(2, 0, 1),
        frame["hole"][None].astype(np.float32),
        np.clip(frame["alpha"].astype(np.float32), 0, 1)[None]], 0)
    if arm.startswith("f_adapter"):
        return F2.f_adapter_groups(fid_str, frame), None
    # prev_hint 그룹 (f2 계열 공통)
    if prev_img is None:
        hint = np.zeros((432, 768, 3), np.uint8)
        hv = np.zeros((432, 768), bool); motion = np.zeros(4, np.float32)
    else:
        hint, hv = F2.warp_image(prev_img, prev_frame, run, prev_idx, idx)
        pos_p, basis_p, _ = F.pose_of(run, prev_idx)
        pos_c, basis_c, _ = F.pose_of(run, idx)
        delta = (pos_c - pos_p) @ basis_p
        dyaw = float(np.arctan2(basis_c[1, 0], basis_c[0, 0])
                     - np.arctan2(basis_p[1, 0], basis_p[0, 0]))
        motion = np.array([delta[0] / 10.0, delta[1] / 10.0,
                           np.sin(dyaw), np.cos(dyaw)], np.float32)
    groups = {"geometry": geometry,
              "prev_hint": np.concatenate([
                  hint.transpose(2, 0, 1).astype(np.float32) / 255.0,
                  hv[None].astype(np.float32)], 0)}
    if arm.startswith("f2r"):  # 7번 사다리: 전용 인코더 그룹 추가
        fg = F2.f_adapter_groups(fid_str, frame)
        groups["semantic"] = fg["semantic"]
        groups["actor_proxy"] = fg["actor_proxy"]
        groups["map"] = fg["map"]
        groups["waypoint"] = waypoint_screen(fid_str)
    return groups, motion


GROUP_CH = {
    "f_adapter": {"geometry": 5, "depth": 1, "semantic": 5,
                  "actor_proxy": 1, "map": 4},
    "f2_adapter": {"geometry": 5, "prev_hint": 4},
    "f2r": {"geometry": 5, "prev_hint": 4, "semantic": 5,
            "actor_proxy": 1, "map": 4, "waypoint": 1},
}


def lane_mask(fid_str):
    path = f"/mnt/data/f-semantic-20261230/cache/{fid_str}_sem.npz"
    if not os.path.exists(path):
        return np.zeros((432, 768), np.float32)
    d = np.load(path)
    return ((d["sem_tag"] == 24) & d["sem_valid"]).astype(np.float32)


def f_arm(args):
    """F/F2 대조 어댑터 및 7번 사다리 한 팔: 학습+평가+대조군+미디어."""
    import torch
    import f2_experiment as F2
    import f_list_experiment as F
    arm = args.arm
    if getattr(args, "hole_nointerp", False):
        os.environ["HOLE_NOINTERP"] = "1"
    key = ("f2r" if arm.startswith("f2r") else
           "f_adapter" if arm.startswith("f_adapter") else "f2_adapter")
    group_ch = GROUP_CH[key]
    os.makedirs(args.outdir, exist_ok=True)
    F2.OUT = args.outdir
    sets = F.frame_sets()
    ids = {k: [F.fid(r, i) for r, i in v] for k, v in sets.items()}
    base_model = F2.load_model(torch, 5, "/mnt/data/f-list-20261230/out/base768.pt")

    def build(id_list):
        data = []
        for fid_str in id_list:
            run, idx = fid_str.rsplit("_frame_", 1); idx = int(idx)
            frame = F.load_frame(fid_str, "768")
            if arm.startswith("f_adapter"):
                groups, motion = adapter_groups(arm, fid_str, frame, None,
                                                None, None, base_model, torch)
            else:
                p = F.prev_of(run, idx)
                if p is None:
                    groups, motion = adapter_groups(
                        arm, fid_str, frame, None, None, None, base_model, torch)
                else:
                    prev_frame = F.load_frame(F.fid(run, p), "768")
                    prev_img = F.predict(torch, base_model, prev_frame, "base768")
                    groups, motion = adapter_groups(
                        arm, fid_str, frame, prev_img, prev_frame, p,
                        base_model, torch)
            data.append((fid_str, frame, groups, motion))
        return data

    train_data = build(ids["train"]); val_data = build(ids["val"])
    # 과표집 가중치
    sample_w = None
    if args.oversample:
        veh = np.array([d[2]["actor_proxy"].mean() for d in train_data])
        road = np.array([d[2]["semantic"][0].mean() for d in train_data])
        yaw = np.array([abs(d[3][2]) if d[3] is not None else 0
                        for d in train_data])
        flags = np.array([
            int("rain" in d[0]) + int(veh[i] >= np.quantile(veh, 2/3))
            + int(road[i] >= np.quantile(road, 2/3))
            + int(yaw[i] >= np.quantile(yaw, 2/3))
            for i, d in enumerate(train_data)], float)
        sample_w = 1.0 + flags; sample_w /= sample_w.sum()
        print(f"oversample flags mean {flags.mean():.2f}", flush=True)
    torch.manual_seed(0)
    model = F2.build_adapter_model(torch, group_ch)
    model.layer_inject = (getattr(args, "layer_inject", "on") == "on")
    print("F2_CONFIG", {"arm": arm, "hole_nointerp": bool(getattr(args, "hole_nointerp", False)), "layer_inject": getattr(args, "layer_inject", "on"), "contrastive": bool(args.contrastive)}, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    rng = np.random.default_rng(0)
    best, best_state, hist = -1, None, []
    gaps, hinges = [], []
    t0 = time.time()

    def loss_of(frame, groups, motion, fid_str):
        x = F2.make_x_hint(frame, np.zeros((432, 768, 3), np.uint8),
                           np.zeros((432, 768), bool))[:5]
        if os.environ.get("HOLE_NOINTERP") == "1":
            x[:3] *= (1.0 - frame["hole"][None].astype(np.float32))
        xt = torch.tensor(x[None]).cuda()
        gi = {k: torch.tensor(v[None]).cuda() for k, v in groups.items()}
        mt_ = torch.tensor(motion[None]).cuda() if motion is not None else None
        resid = model(xt, gi, mt_)
        inp = xt[:, :3]; cand = (inp + resid).clamp(0, 1)
        mt = torch.tensor(frame["hole"][None, None].astype(np.float32)).cuda()
        md = torch.nn.functional.max_pool2d(mt, 3, stride=1, padding=1)
        out = inp * (1 - md) + cand * md
        y = torch.tensor(frame["gt"].transpose(2, 0, 1)[None]
                         .astype(np.float32) / 255.0).cuda()
        denom = md.sum() * 3 + 1e-6
        l1 = ((out - y).abs() * md).sum() / denom
        gx = ((out[..., 1:] - out[..., :-1]) - (y[..., 1:] - y[..., :-1])).abs()
        gy = ((out[..., 1:, :] - out[..., :-1, :])
              - (y[..., 1:, :] - y[..., :-1, :])).abs()
        edge = (gx * md[..., 1:]).sum() / (md[..., 1:].sum() * 3 + 1e-6) \
            + (gy * md[..., 1:, :]).sum() / (md[..., 1:, :].sum() * 3 + 1e-6)
        loss = l1 + 2.0 * edge
        if args.lane:
            lm = torch.tensor(lane_mask(fid_str)[None, None]).cuda()
            lmd = torch.nn.functional.max_pool2d(lm, 3, stride=1, padding=1)
            wmask = lmd * md
            if wmask.sum() > 10:
                loss = loss + 5.0 * ((out - y).abs() * wmask).sum() \
                    / (wmask.sum() * 3 + 1e-6)
        return loss

    for step in range(1, args.steps + 1):
        if sample_w is not None:
            sel = rng.choice(len(train_data), 2, p=sample_w)
        else:
            sel = rng.integers(0, len(train_data), 2)
        opt.zero_grad(set_to_none=True)
        step_losses = []
        for j in sel:
            fid_str, frame, groups, motion = train_data[j]
            correct = loss_of(frame, groups, motion, fid_str)
            if args.contrastive:
                k = int(rng.integers(0, len(train_data)))
                if k == j:
                    k = (k + 1) % len(train_data)
                _f2, _fr2, groups2, motion2 = train_data[k]
                shuffled_groups = {g: (groups[g] if g == "geometry"
                                       else groups2[g]) for g in groups}
                shuffled = loss_of(frame, shuffled_groups,
                                   motion2 if motion is not None else None,
                                   fid_str)
                total, gap, hinge = hinge_stats(correct, shuffled)
                gaps.append(gap.item()); hinges.append(float(hinge.item() > 0))
            else:
                total = correct
            (total / len(sel)).backward()
            step_losses.append(float(correct))
        opt.step(); sched.step()
        if step % 500 == 0 or step == args.steps:
            model.eval(); vals = []
            with torch.no_grad():
                for fid_str, frame, groups, motion in val_data:
                    img = F2.adapter_predict(torch, model, frame, groups, motion)
                    vals.append(F.metrics(img, frame["gt"])["ssim_gt"])
            model.train(); v = float(np.mean(vals))
            hist.append({"step": step, "loss": round(float(np.mean(step_losses)), 5),
                         "val_ssim768": round(v, 4),
                         "gap_recent": round(float(np.mean(gaps[-200:])), 5) if gaps else None})
            print(arm, hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, os.path.join(args.outdir, f"{arm}.pt"))
    train_info = {"steps": args.steps, "val_best_ssim768": round(best, 4),
                  "hist": hist, "groups": group_ch,
                  "contrastive": bool(args.contrastive),
                  "margin": MARGIN if args.contrastive else None,
                  "weight": WEIGHT if args.contrastive else None,
                  "lane_loss": bool(args.lane),
                  "oversample": bool(args.oversample),
                  "gap_last200": round(float(np.mean(gaps[-200:])), 5) if gaps else None,
                  "hinge_active_last200": round(float(np.mean(hinges[-200:])), 4) if hinges else None,
                  "train_sec": round(time.time() - t0, 1)}
    if args.skip_eval:
        print(json.dumps(train_info)); return

    # 평가: 대표15 + 표시50 연속 + 대조군
    def groups_for(fid_str, frame, prev_img, prev_frame, prev_idx):
        return adapter_groups(arm, fid_str, frame, prev_img, prev_frame,
                              prev_idx, base_model, torch)
    erows, eimgs = [], []
    for fid_str in ids["eval15"]:
        run, idx = fid_str.rsplit("_frame_", 1); idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        p = F.prev_of(run, idx)
        if p is None or arm.startswith("f_adapter"):
            groups, motion = groups_for(fid_str, frame, None, None, None)
        else:
            prev_frame = F.load_frame(F.fid(run, p), "768")
            prev_img = F.predict(torch, base_model, prev_frame, "base768")
            groups, motion = groups_for(fid_str, frame, prev_img, prev_frame, p)
        img = F2.adapter_predict(torch, model, frame, groups, motion)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(F2.boundary_mae(img, frame), 3)
        erows.append({"id": fid_str, **m}); eimgs.append(img)

    def sequence(zero_groups=None, shuffle_groups=None):
        # 올바른 롤아웃으로 그룹 캐시 후 대조군 적용 (기존 adapter_eval 방식)
        cached, prev_img, prev_frame, prev_idx = [], None, None, None
        for fid_str in ids["disp50"]:
            frame = F.load_frame(fid_str, "768")
            groups, motion = groups_for(fid_str, frame, prev_img,
                                        prev_frame, prev_idx)
            cached.append((fid_str, frame, groups, motion))
            prev_img = F2.adapter_predict(torch, model, frame, groups, motion)
            prev_frame = frame
            prev_idx = int(fid_str.rsplit("_frame_", 1)[1])
        rows, imgs = [], []
        for n, (fid_str, frame, groups, motion) in enumerate(cached):
            g2 = dict(groups); mot = motion
            if zero_groups:
                for g in zero_groups:
                    g2[g] = np.zeros_like(groups[g])
            if shuffle_groups:
                src = cached[(n + 25) % len(cached)]
                for g in shuffle_groups:
                    g2[g] = src[2][g]
                if "prev_hint" in shuffle_groups:
                    mot = src[3]
            img = F2.adapter_predict(torch, model, frame, g2, mot)
            m = F.metrics(img, frame["gt"])
            m["boundary_mae"] = round(F2.boundary_mae(img, frame), 3)
            rows.append({"id": fid_str, "n": n, **m}); imgs.append(img)
        return rows, imgs

    drows, dimgs = sequence()
    controls = {}
    if arm.startswith("f_adapter"):
        for g in group_ch:
            if g == "geometry":
                continue
            zr, _ = sequence(zero_groups=[g])
            sr, _ = sequence(shuffle_groups=[g])
            controls[g] = {"zero_disp50_ssim": F2.summarize(zr)["ssim"],
                           "shuffle_disp50_ssim": F2.summarize(sr)["ssim"]}
    else:
        non_geo = [g for g in group_ch if g != "geometry"]
        zr, _ = sequence(zero_groups=non_geo)
        sr, _ = sequence(shuffle_groups=non_geo)
        controls["all_non_geometry"] = {
            "zero_disp50_ssim": F2.summarize(zr)["ssim"],
            "shuffle_disp50_ssim": F2.summarize(sr)["ssim"]}
        if not arm.startswith("f2_adapter"):
            zr, _ = sequence(zero_groups=["prev_hint"])
            sr, _ = sequence(shuffle_groups=["prev_hint"])
            controls["prev_hint"] = {
                "zero_disp50_ssim": F2.summarize(zr)["ssim"],
                "shuffle_disp50_ssim": F2.summarize(sr)["ssim"]}
    contact, video = F2.media(arm, eimgs, ids["eval15"], dimgs, ids["disp50"])
    summary = {"arm": arm, "train": train_info,
               "eval15": F2.summarize(erows), "disp50": F2.summarize(drows),
               "disp50_bg_motion": F2.bg_motion(dimgs, ids["disp50"]),
               "controls": controls, "contact": contact, "video": video,
               "eval15_rows": erows, "disp50_rows": drows}
    json.dump(summary, open(os.path.join(args.outdir, f"{arm}_summary.json"), "w"),
              ensure_ascii=False, indent=1)
    print("ARM_DONE", arm, summary["eval15"], summary["disp50"],
          summary["disp50_bg_motion"], controls, flush=True)


# ---------------- C/E 미디어 ----------------

def _media_path(base, pid, suf):
    direct = os.path.join(base, pid + suf)
    if os.path.isfile(direct):
        return direct
    import glob as _glob
    hits = sorted(_glob.glob(os.path.join(base, "*", pid + suf)))
    if hits:
        return hits[0]
    return direct


def media_ce(args):
    os.makedirs(args.outdir, exist_ok=True)
    sel = [EVAL15[i] for i in (0, 3, 6, 9, 12, 14)]
    W, H, lh = 512, 288, 24
    sheet = Image.new("RGB", (W * 2, (H + lh) * len(sel)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for r, pid in enumerate(sel):
        for c, (label, suf) in enumerate([("GT", "_gt.png"),
                                          (args.label, "_after.png")]):
            im = Image.open(_media_path(args.eval15_dir, pid, suf)) \
                .convert("RGB").resize((W, H))
            sheet.paste(im, (c * W, r * (H + lh) + lh))
            d.text((c * W + 6, r * (H + lh) + 5), f"{label} | {pid}",
                   fill=(255, 255, 0))
    contact = os.path.join(args.outdir, f"contact_{args.name}.jpg")
    sheet.save(contact, quality=90)
    tmp = f"/tmp/ceff_{args.name}_frames"; os.makedirs(tmp, exist_ok=True)
    res_mad, gt_mad = [], []
    prev_r = prev_g = None
    for n, pid in enumerate(DISP50):
        canvas = Image.new("RGB", (1024, 288))
        imgs = []
        for c, suf in enumerate(("_gt.png", "_after.png")):
            im = Image.open(_media_path(args.disp_dir, pid, suf)) \
                .convert("RGB").resize((512, 288))
            canvas.paste(im, (c * 512, 0)); imgs.append(np.asarray(im, np.float32))
        dd = ImageDraw.Draw(canvas)
        dd.rectangle((0, 0, 420, 22), fill=(0, 0, 0))
        dd.text((6, 5), f"GT | {args.label}", fill=(255, 255, 255))
        canvas.save(os.path.join(tmp, f"{n:04d}.png"))
        if prev_r is not None:
            res_mad.append(np.abs(imgs[1] - prev_r).mean())
            gt_mad.append(np.abs(imgs[0] - prev_g).mean())
        prev_g, prev_r = imgs
    video = os.path.join(args.outdir, f"gt_vs_{args.name}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(tmp, "%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", video],
                   capture_output=True)
    motion = {"result_mad": round(float(np.mean(res_mad)), 3),
              "gt_mad": round(float(np.mean(gt_mad)), 3),
              "ratio": round(float(np.mean(res_mad) / max(np.mean(gt_mad), 1e-6)), 4)}
    out = {"contact": contact, "video": video, "disp50_bg_motion": motion}
    json.dump(out, open(os.path.join(args.outdir, f"{args.name}_media.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(out), flush=True)



def summarize(args):
    """OUT 아래 metrics.json 전부 집계, fusion 대비 remove/far-shuffle gap."""
    import c_reverify
    rows = {}
    for name in sorted(os.listdir(args.outdir)):
        mp = os.path.join(args.outdir, name, "metrics.json")
        if not os.path.isfile(mp):
            continue
        m = json.load(open(mp))
        a = c_reverify.agg(m)
        ep = os.path.join(args.outdir, name, "eval_summary_extra.json")
        rows[name] = {"agg": a,
                      "extra": json.load(open(ep)) if os.path.isfile(ep)
                      else None}
    gaps = {}
    for layer in ("on", "off"):
        fusion = rows.get(f"{layer}-eval15-s0", {}).get("agg", {})
        if not fusion:
            continue
        for ctrl in ("zero_extra", "shuffle_extra", "zero_base",
                     "shuffle_base"):
            c = rows.get(f"{layer}-{ctrl}15", {}).get("agg", {})
            if c:
                gaps[f"{layer}_fusion_minus_{ctrl}_ssim"] = round(
                    fusion["ssim"] - c["ssim"], 4)
        for scale in ("0.5", "1.5"):
            c = rows.get(f"{layer}-fusion{scale}", {}).get("agg", {})
            if c:
                gaps[f"{layer}_fusion{scale}_minus_fusion1.0_ssim"] = round(
                    c["ssim"] - fusion["ssim"], 4)
    out = {"arms": rows, "gaps": gaps,
           "judgment": "fusion이 remove와 far-shuffle을 모두 이길 때만 "
                       "입력 사용 증거. 화면 구멍 L1은 C 구조상 측정 불가, "
                       "구멍 proxy gap은 train_summary 참조",
           "raw_only": True, "observed_fix": False, "ego_separate": False}
    json.dump(out, open(os.path.join(args.outdir, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"gaps": gaps,
                      "ssim": {k: v["agg"]["ssim"]
                               for k, v in rows.items()},
                      "edge": {k: v["agg"]["edge_f1"]
                               for k, v in rows.items()}},
                     ensure_ascii=False, indent=2), flush=True)

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    ct = sub.add_parser("c-train"); ct.add_argument("--mode", required=True)
    ct.add_argument("--out", required=True)
    ct.add_argument("--steps", type=int, default=2424)
    ct.add_argument("--oversample", action="store_true")
    ct.add_argument("--layer-inject", choices=["on", "off"], default="on")
    ct.add_argument("--hole-nointerp", action="store_true", default=True)
    ct.add_argument("--branch-dropout", type=float, default=BRANCH_DROPOUT)
    ct.add_argument("--base-scale", type=float, default=1.0)
    ct.add_argument("--hole-loss-weight", type=float, default=0.0)
    ct.add_argument("--skip-diag", action="store_true")
    ct.add_argument("--diag-only", action="store_true")
    ct.set_defaults(fn=c_train)
    ce = sub.add_parser("c-eval"); ce.add_argument("--mode", required=True)
    ce.add_argument("--train-out", required=True); ce.add_argument("--out", required=True)
    ce.add_argument("--pair-set", default="eval15"); ce.add_argument("--seed", type=int, default=0)
    ce.add_argument("--extra-mode", default="correct")
    ce.add_argument("--extra-scale", type=float, default=1.0)
    ce.add_argument("--base-scale", type=float, default=1.0)
    ce.add_argument("--layer-inject", choices=["on", "off"], default="on")
    ce.add_argument("--hole-nointerp", action="store_true", default=True)
    ce.add_argument("--control", default="none",
                    choices=["none", "zero_extra", "shuffle_extra",
                             "zero_base", "shuffle_base"])
    ce.add_argument("--limit", type=int, default=0)
    ce.set_defaults(fn=c_eval)
    et = sub.add_parser("e-train"); et.add_argument("--mode", required=True)
    et.add_argument("--out", required=True); et.add_argument("--arm-name", default="e")
    et.add_argument("--steps", type=int, default=2424)
    et.add_argument("--contrastive", action="store_true")
    et.add_argument("--lane", action="store_true")
    et.add_argument("--oversample", action="store_true")
    et.add_argument("--layer-inject", choices=["on","off"], default="on")
    et.add_argument("--hole-nointerp", action="store_true", default=True)
    et.set_defaults(fn=e_train)
    ee = sub.add_parser("e-eval"); ee.add_argument("--mode", required=True)
    ee.add_argument("--train-out", required=True); ee.add_argument("--out", required=True)
    ee.add_argument("--pair-set", default="eval15"); ee.add_argument("--seed", type=int, default=0)
    ee.add_argument("--extra-mode", default="correct")
    ee.add_argument("--extra-scale", type=float, default=1.0)
    ee.add_argument("--layer-inject", choices=["on","off"], default="on")
    ee.add_argument("--hole-nointerp", action="store_true", default=True)
    ee.set_defaults(fn=e_eval)
    fa = sub.add_parser("f-arm"); fa.add_argument("--arm", required=True)
    fa.add_argument("--outdir", required=True)
    fa.add_argument("--steps", type=int, default=1500)
    fa.add_argument("--contrastive", action="store_true")
    fa.add_argument("--lane", action="store_true")
    fa.add_argument("--oversample", action="store_true")
    fa.add_argument("--skip-eval", action="store_true")
    fa.add_argument("--hole-nointerp", action="store_true")
    fa.add_argument("--layer-inject", choices=["on", "off"], default="on")
    fa.set_defaults(fn=f_arm)
    md = sub.add_parser("media-ce"); md.add_argument("--eval15-dir", required=True)
    md.add_argument("--disp-dir", required=True); md.add_argument("--outdir", required=True)
    md.add_argument("--name", required=True); md.add_argument("--label", required=True)
    sm = sub.add_parser("summarize"); sm.add_argument("--outdir", required=True)
    sm.set_defaults(fn=summarize)
    md.set_defaults(fn=media_ce)
    args = p.parse_args(); args.fn(args)


if __name__ == "__main__":
    main()
