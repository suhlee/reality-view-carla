#!/usr/bin/env python3
"""메인: Difix masked zero-shot 3팔 (F안 보강, research-only 격리).

Difix(arXiv 2503.01774, NVIDIA License 비상업) 공개 가중치를
zero-shot으로 현행 본선 키프레임 렌더(DA3 가상 핀홀 전개 +
post_snap_far + 가우시안 헤드 control_rgb, 기준 0.6061)에 적용.

원격 코드 검토(2026-12-24): HF vae/autoencoder_kl.py와
difix_ref unet/unet_2d_condition.py, GitHub pipeline_difix.py를
텍스트로 검토했다. 표준 diffusers 복사본 + VAE skip 연결 +
ref multi-view self-attention이 전부이고, os/sys/subprocess/
socket/eval류 호출은 없었다. 다만 실행 안전성 검사를 통과하지
못한 외부 코드는 실행하지 않는다는 규칙에 따라, 외부 코드를
import하지 않고 가중치(safetensors)만 표준 diffusers 모듈에
얹어 같은 구조(skip conv, 2뷰 self-attention)를 자체 구현했다.
trust_remote_code는 쓰지 않는다.

팔:
  base    헤드 렌더 그대로 (0.6061 재현 대조)
  raw     Difix 전체 화면 수리
  ref     Difix_ref, 참조 = 전방 어안 가상 핀홀 전개 뷰 (GT 금지)
  masked  raw 출력을 마스크(구멍 + zbuf 깊이 불연속 상위 10%,
          자차 제외, feather) 안에만 합성. 관측 영역 고정 = F안 원칙.

입력 해상도 768x432 (표시 해상도, 8의 배수). prompt
"remove degradation", timestep 199 1-step (official), guidance 0.
진단 팔: t49 (약한 수리), native 1024x576 해상도.
평가: town10_day 표시 50프레임, 자차 분리, slerp2+ema0.5
(evaluate_sequence 동일 경로). 게이트: 기준 대비 SSIM +0.01,
엣지 유지 80%+, 커버리지 0.85+.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from da3_depth import unfold_pinhole
from geo_flicker import label_frame, W, H
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
from geo_nosem import warmup_splat_kernel, points_from_depths_gpu
from geo_3dgs_render import build_gaussians
from geo_ego_separated import ego_pixel_mask, filter_ego_points
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN
from geo_cand_offset_expand import CandHead, make_gs, sample_dino
from geo_depth_boundary import VARIANTS, depth_for_variant
from geo_depth_boundary_retrain import geom_features_gpu
from geo_mapsplat_head import collect, SPEC, SPEC_HEAD


def load_difix(torch, path, ref=False, dtype=None):
    """표준 diffusers 모듈 + 자체 skip/mv 구현으로 가중치만 로드."""
    from diffusers import AutoencoderKL, UNet2DConditionModel, \
        DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    dt = dtype or torch.float16
    vae = AutoencoderKL.from_pretrained(
        os.path.join(path, "vae"), torch_dtype=dt,
        local_files_only=True)
    # VAE skip conv (자체 구현): 인코더 down block 입력들을
    # 디코더 up block 입력에 1x1 conv로 더한다.
    vae.decoder.skip_conv_1 = torch.nn.Conv2d(512, 512, 1, bias=False)
    vae.decoder.skip_conv_2 = torch.nn.Conv2d(256, 512, 1, bias=False)
    vae.decoder.skip_conv_3 = torch.nn.Conv2d(128, 512, 1, bias=False)
    vae.decoder.skip_conv_4 = torch.nn.Conv2d(128, 256, 1, bias=False)
    # VAE LoRA (config lora_rank=4, vae_skip, 디코더만): peft를
    # 쓰지 않고 수동 병합. LoraConfig 기본 lora_alpha=8이라
    # scaling = alpha/r = 2. base_layer 접두사를 벗기고
    # W + 2*B@A 로 합친다 (conv는 커널 축 유지).
    from safetensors.torch import load_file
    raw = load_file(os.path.join(
        path, "vae/diffusion_pytorch_model.safetensors"))
    sd = {}
    for k, v in raw.items():
        if ".lora_" in k:
            continue
        sd[k.replace(".base_layer.", ".")] = v
    n_lora = 0
    for k, a in raw.items():
        if ".lora_A." not in k:
            continue
        mod = k.split(".lora_A.")[0]
        b = raw[mod + ".lora_B.vae_skip.weight"]
        if a.dim() == 4:
            delta = torch.einsum("orxy,rixy->oixy",
                                 b.float(), a.float())
        else:
            delta = b.float() @ a.float()
        wkey = mod + ".weight"
        sd[wkey] = (sd[wkey].float() + 2.0 * delta).to(sd[wkey].dtype)
        n_lora += 1
    print("vae lora merged", n_lora, flush=True)
    missing, unexpected = vae.load_state_dict(
        sd, strict=False, assign=True)
    print("vae load missing", len(missing), missing[:5],
          "unexpected", len(unexpected), unexpected[:5], flush=True)
    vae = vae.to("cuda", dt).eval()
    unet = UNet2DConditionModel.from_pretrained(
        os.path.join(path, "unet"), torch_dtype=dt,
        local_files_only=True).to("cuda").eval()
    if ref:
        patch_mv_attention(torch, unet)
    text = CLIPTextModel.from_pretrained(
        os.path.join(path, "text_encoder"), torch_dtype=dt,
        local_files_only=True).to("cuda").eval()
    tok = CLIPTokenizer.from_pretrained(
        os.path.join(path, "tokenizer"), local_files_only=True)
    sched = DDPMScheduler.from_pretrained(
        os.path.join(path, "scheduler"), local_files_only=True)
    return vae, unet, text, tok, sched


def patch_mv_attention(torch, unet):
    """ref: BasicTransformerBlock self-attention을 2뷰 토큰 합쳐 수행."""
    from diffusers.models.attention import BasicTransformerBlock
    orig = BasicTransformerBlock.forward

    def fwd(self, hidden_states, attention_mask=None,
            encoder_hidden_states=None, encoder_attention_mask=None,
            timestep=None, cross_attention_kwargs=None,
            class_labels=None, added_cond_kwargs=None):
        # self-attention만 2뷰 합치고 나머지는 원본 경로 재사용이
        # 어려워, norm1+attn1 구간만 직접 수행하고 나머지는
        # 원본 forward의 후반부와 동일하게 처리한다.
        b2, n, d = hidden_states.shape
        hs = hidden_states.reshape(b2 // 2, 2 * n, d)
        if self.use_ada_layer_norm:
            norm = self.norm1(hs, timestep)
        elif self.use_layer_norm:
            norm = self.norm1(hs)
        else:
            raise ValueError("unsupported norm for mv patch")
        if self.pos_embed is not None:
            norm = self.pos_embed(norm)
        attn = self.attn1(
            norm,
            encoder_hidden_states=encoder_hidden_states
            if self.only_cross_attention else None,
            attention_mask=attention_mask)
        hs = (attn + hs).reshape(b2, n, d)
        # cross-attention + feedforward (원본과 동일 순서)
        if self.attn2 is not None:
            if self.use_ada_layer_norm:
                norm2 = self.norm2(hs, timestep)
            elif self.use_layer_norm:
                norm2 = self.norm2(hs)
            else:
                norm2 = hs
            hs = self.attn2(norm2,
                            encoder_hidden_states=encoder_hidden_states,
                            attention_mask=encoder_attention_mask) + hs
        norm3 = self.norm3(hs, timestep) \
            if self.use_ada_layer_norm else self.norm3(hs)
        if self._chunk_size is not None:
            from diffusers.models.attention import _chunked_feed_forward
            ff = _chunked_feed_forward(
                self.ff, norm3, self._chunk_dim, self._chunk_size)
        else:
            ff = self.ff(norm3)
        return hs + ff

    for mod in unet.modules():
        if isinstance(mod, BasicTransformerBlock):
            mod.forward = fwd.__get__(mod, BasicTransformerBlock)
    print("mv attention patched", flush=True)


def difix_run(torch, model, imgs, ref_imgs=None, seed=0,
              timestep=199, prompt="remove degradation", mode=False):
    """imgs: list of uint8 (H,W,3). 반환 같은 형식 list, 장당 ms."""
    vae, unet, text, tok, sched = model
    ids = tok(prompt, padding="max_length",
              max_length=tok.model_max_length, truncation=True,
              return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        emb = text(ids)[0]
    sched.set_timesteps(timesteps=[timestep], device="cuda")
    out, ms = [], []
    for i, img in enumerate(imgs):
        batch = [img] + ([ref_imgs[i]] if ref_imgs else [])
        x = torch.tensor(np.stack(batch), device="cuda",
                         dtype=next(vae.parameters()).dtype) / 127.5 - 1.0
        x = x.permute(0, 3, 1, 2)
        gen = torch.Generator(device="cuda").manual_seed(seed + i)
        t0 = time.perf_counter()
        with torch.no_grad():
            # 인코더 skip 캡처 (자체 구현)
            skips = []
            s = vae.encoder.conv_in(x)
            for blk in vae.encoder.down_blocks:
                skips.append(s)
                s = blk(s)
            s = vae.encoder.mid_block(s)
            s = vae.encoder.conv_act(vae.encoder.conv_norm_out(s))
            moments = vae.quant_conv(vae.encoder.conv_out(s))
            mean, logvar = moments.chunk(2, dim=1)
            std = torch.exp(0.5 * logvar)
            lat = (mean if mode else mean + std * torch.randn(
                mean.shape, generator=gen, device="cuda",
                dtype=mean.dtype)) * vae.config.scaling_factor
            emb_b = emb.repeat(len(batch), 1, 1)
            noise = unet(sched.scale_model_input(lat, timestep), timestep,
                         encoder_hidden_states=emb_b,
                         return_dict=False)[0]
            lat = sched.step(noise, timestep, lat,
                             return_dict=False)[0]
            # 디코더 skip 합성 (자체 구현)
            d = vae.decoder.conv_in(vae.post_quant_conv(
                lat / vae.config.scaling_factor))
            d = vae.decoder.mid_block(d)
            convs = [vae.decoder.skip_conv_1, vae.decoder.skip_conv_2,
                     vae.decoder.skip_conv_3, vae.decoder.skip_conv_4]
            for idx, blk in enumerate(vae.decoder.up_blocks):
                d = d + convs[idx](skips[::-1][idx])
                d = blk(d)
            d = vae.decoder.conv_out(
                vae.decoder.conv_act(vae.decoder.conv_norm_out(d)))
        ms.append((time.perf_counter() - t0) * 1000)
        img_out = ((d[0].float().cpu().numpy().transpose(1, 2, 0)
                    + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        out.append(img_out)
    return out, ms


def repair_mask(zbuf, ego):
    """구멍 + zbuf 깊이 불연속 상위 10% (자차 제외), feather 0..1."""
    import cv2
    hole = ~np.isfinite(zbuf)
    z = np.where(np.isfinite(zbuf), zbuf, np.nan)
    gx = np.abs(np.gradient(np.nan_to_num(z, nan=0), axis=1))
    gy = np.abs(np.gradient(np.nan_to_num(z, nan=0), axis=0))
    score = gx + gy
    score[ego] = 0
    thr = np.quantile(score[~ego], 0.90)
    m = ((score >= thr) | hole) & ~ego
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((5, 5), np.uint8))
    feather = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)
    return np.clip(feather, 0, 1), float(m.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--difix", default=os.path.expanduser(
        "~/carla-work/difix-weights/difix"))
    ap.add_argument("--difix-ref", default=os.path.expanduser(
        "~/carla-work/difix-weights/difix_ref"))
    ap.add_argument("--head", default=os.path.expanduser(
        "~/carla-work/mapsplat-head-out/head_control_rgb.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    print("warmup", warmup_splat_kernel(), flush=True)
    from geo_sdxl_combo import make_depth_src

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    da3 = make_depth_src("da3", A())
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    items = collect(da3, torch, dino, [(EVAL_RUN, KEYS)], False)
    del da3, dino
    torch.cuda.empty_cache()
    head = CandHead(torch, 32)
    head.net.load_state_dict(torch.load(args.head, map_location="cuda"))
    head.net.eval()
    renders, covs, zbufs, ms = [], [], [], []
    for item in items:
        t0 = time.perf_counter()
        gs, feat, cand_t = make_gs(item, SPEC_HEAD, torch)
        with torch.no_grad():
            head.apply(gs, feat, cand_t, 0.25, 0.25)
        img, cov, zbuf = render_gt_view(gs, torch)
        renders.append(img); covs.append(cov); zbufs.append(zbuf)
        ms.append((time.perf_counter() - t0) * 1000)
        del gs, feat, cand_t
        torch.cuda.empty_cache()
    print("base renders", len(renders), "cov",
          round(float(np.mean(covs)), 4), flush=True)

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    ego = ego_pixel_mask(W, H)
    summary = {"variants": {}, "ref": {"snap_far": 0.6061,
                                       "mainline": 0.6041},
               "license": "NVIDIA License non-commercial, "
                          "research-only isolation",
               "remote_code": "reviewed as text, not executed; "
                              "weights only, own implementation"}
    images = {}

    def evaluate(name, key_imgs, extra_ms):
        key_renders = [(key_imgs[i], covs[i], zbufs[i])
                       for i in range(len(KEYS))]
        total_ms = [ms[i] + extra_ms[i] for i in range(len(KEYS))]
        m, imgs = evaluate_sequence(name, key_renders, gts, metas,
                                    total_ms)
        m["sidecar"] = sidecar_diag(imgs, gts)
        m["difix_ms_median"] = round(
            float(statistics.median(extra_ms)), 1) \
            if any(extra_ms) else 0
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"],
              "sidecar", m["sidecar"].get("mae"), flush=True)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    evaluate("base", renders, [0] * len(KEYS))

    model = load_difix(torch, args.difix, ref=False)
    raw, raw_ms = difix_run(torch, model, renders)
    evaluate("raw", raw, raw_ms)
    masks, fracs = [], []
    for z in zbufs:
        f, frac = repair_mask(z, ego)
        masks.append(f); fracs.append(frac)
    summary["mask_frac_mean"] = round(float(np.mean(fracs)), 4)
    masked = []
    for base_img, raw_img, f in zip(renders, raw, masks):
        comp = base_img.astype(np.float32) * (1 - f[..., None]) \
            + raw_img.astype(np.float32) * f[..., None]
        masked.append(comp.clip(0, 255).astype(np.uint8))
    evaluate("masked", masked, raw_ms)

    def composite(raw_imgs):
        out = []
        for base_img, raw_img, f in zip(renders, raw_imgs, masks):
            comp = base_img.astype(np.float32) * (1 - f[..., None]) \
                + raw_img.astype(np.float32) * f[..., None]
            out.append(comp.clip(0, 255).astype(np.uint8))
        return out

    # 진단: 약한 timestep 49
    raw49, raw49_ms = difix_run(torch, model, renders, timestep=49)
    evaluate("raw_t49", raw49, raw49_ms)
    evaluate("masked_t49", composite(raw49), raw49_ms)
    # 진단: native 해상도 1024x576 입력 후 복귀
    big = [np.asarray(Image.fromarray(r).resize((1024, 576)))
           for r in renders]
    raw_nat_big, raw_nat_ms = difix_run(torch, model, big)
    raw_nat = [np.asarray(Image.fromarray(r).resize((W, H)))
               for r in raw_nat_big]
    evaluate("raw_native", raw_nat, raw_nat_ms)
    evaluate("masked_native", composite(raw_nat), raw_nat_ms)
    # 고신뢰 영역 색 변화 (masked는 마스크 밖 0이어야 정상)
    diffs = []
    for base_img, raw_img, f in zip(renders, raw, masks):
        outside = f < 0.01
        diffs.append(float(np.abs(
            raw_img.astype(float) - base_img.astype(float)
        )[outside].mean()))
    summary["raw_outside_mask_mae"] = round(float(np.mean(diffs)), 2)
    del model
    torch.cuda.empty_cache()

    refs = []
    for idx in KEYS:
        fd = os.path.join(ROOT, EVAL_RUN, f"frame_{idx:06d}")
        front = np.asarray(Image.open(
            os.path.join(fd, "front.png")).convert("RGB"))
        sem_path = os.path.join(fd, "front_semantic.png")
        sem = np.asarray(Image.open(sem_path).resize(
            (front.shape[1], front.shape[0]), Image.NEAREST)) \
            if os.path.exists(sem_path) else np.zeros(
                front.shape[:2], np.uint8)
        unfolded = unfold_pinhole(front, sem, "front",
                                  out_w=W, out_h=H)[0]
        refs.append(np.asarray(Image.fromarray(unfolded).resize((W, H))))
    model_ref = load_difix(torch, args.difix_ref, ref=True)
    ref_out, ref_ms = difix_run(torch, model_ref, renders,
                                ref_imgs=refs)
    evaluate("ref", ref_out, ref_ms)
    ref49_out, ref49_ms = difix_run(torch, model_ref, renders,
                                    ref_imgs=refs, timestep=49)
    evaluate("ref_t49", ref49_out, ref49_ms)
    del model_ref
    torch.cuda.empty_cache()

    mid = len(INDICES) // 2
    rows = []
    for name in ["base", "raw", "ref", "masked", "raw_t49",
                 "masked_t49", "ref_t49", "masked_native"]:
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], images[name][mid],
            f"main difix {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    # 마스크 패널 (키프레임 중간)
    ki = len(KEYS) // 2
    panel = np.hstack([renders[ki], raw[ki],
                       (masks[ki][..., None] * 255).astype(np.uint8)
                       .repeat(3, axis=2), masked[ki]])
    Image.fromarray(panel).save(
        os.path.join(args.out, "mask_panel.jpg"), quality=88)
    for name in ["raw", "ref", "masked", "masked_t49"]:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main difix {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
