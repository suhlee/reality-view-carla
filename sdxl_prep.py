#!/usr/bin/env python3
"""B안 SDXL 생성 준비 (2026-12-16).

B안: SDXL + ControlNet + 자체 LoRA. 조건 입력은 시간 누적 BEV 지도와
마스크, 목표 출력은 GT 관전 시점(차량 뒤 8m, 높이 5m) 화면이다.

이 스크립트는 준비 단계 검증용이다.
- dataset: busy13 프레임에서 (BEV 조건 이미지, canny 엣지, GT 목표)
  쌍을 만든다. LoRA 학습 데이터 파이프라인의 최소 단위다.
- infer: SDXL fp16 + ControlNet(canny) 추론이 RTX 3070 Ti 8GiB에서
  도는지 VRAM/시간을 잰다.
- lora-smoke: U-Net에 LoRA(r=4)를 붙이고 forward/backward 1스텝이
  8GiB에서 도는지 잰다. 실제 학습 품질 검증이 아니다.

가중치: 서버 ~/carla-work/sdxl-base-1.0 (fp16),
~/carla-work/controlnet-canny-sdxl-1.0 (fp16).
Hugging Face는 회사 TLS 인터셉션으로 서버에서 직접 받을 수 없어
ModelScope 미러에서 받았고 SHA-256으로 대조한다.
CARLA와 동시 실행 금지 (순차 실행 원칙).
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

PROMPT = ("third person view of a car driving on a city street, "
          "seen from behind and above, photorealistic, daytime")
NEGATIVE = "blurry, distorted, deformed car, extra wheels, text, watermark"
# LoRA 기본 설정 (8GiB 전제): U-Net만, dim 4~8, gradient checkpointing
LORA_RANK = 4
LORA_ALPHA = 4
TRAIN_RES = (512, 288)   # 학습 해상도 (가로, 세로)
INFER_RES = (768, 432)   # 추론 해상도


def canny_edges(rgb):
    """RGB uint8 -> canny 엣지 RGB. cv2가 있으면 쓰고 없으면 기울기 근사."""
    try:
        import cv2
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return np.stack([edges] * 3, axis=-1)
    except ImportError:
        gray = rgb.mean(axis=-1)
        gx = np.abs(np.gradient(gray, axis=1))
        gy = np.abs(np.gradient(gray, axis=0))
        edges = np.clip((gx + gy) * 4, 0, 255).astype(np.uint8)
        return np.stack([edges] * 3, axis=-1)


def build_pair(frame_dir, rig_path, size=INFER_RES):
    """프레임 하나에서 (bev, canny, gt) PIL 이미지 3장을 만든다."""
    from bev import load_rig, make_bev, CAMERA_NAMES
    cams = load_rig(rig_path)
    images = {}
    for name in CAMERA_NAMES:
        images[name] = np.asarray(
            Image.open(os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
    bev, coverage, xx, yy, footprint = make_bev(
        images, cams, extent=15.0, res=0.05)
    bev_img = Image.fromarray(bev.astype(np.uint8)).resize(size, Image.LANCZOS)
    canny_img = Image.fromarray(canny_edges(np.asarray(bev_img)))
    gt_img = Image.open(os.path.join(frame_dir, "gt.png")).convert("RGB")
    gt_img = gt_img.resize(size, Image.LANCZOS)
    return bev_img, canny_img, gt_img


def cmd_dataset(args):
    os.makedirs(args.out, exist_ok=True)
    frames = [int(x) for x in args.frames.split(",")]
    manifest = []
    for idx in frames:
        frame_dir = os.path.join(args.data_dir, f"frame_{idx:06d}")
        bev, canny, gt = build_pair(frame_dir, args.rig)
        tag = f"frame_{idx:06d}"
        bev.save(os.path.join(args.out, f"{tag}_bev.png"))
        canny.save(os.path.join(args.out, f"{tag}_canny.png"))
        gt.save(os.path.join(args.out, f"{tag}_gt.png"))
        manifest.append({"frame": idx, "prompt": PROMPT,
                         "bev": f"{tag}_bev.png", "canny": f"{tag}_canny.png",
                         "gt": f"{tag}_gt.png"})
        print(tag, "done")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"pairs": manifest, "size": INFER_RES,
                   "train_res": TRAIN_RES, "lora_rank": LORA_RANK}, f,
                  ensure_ascii=False, indent=2)
    print(f"pairs={len(manifest)} out={args.out}")


def _vram():
    import torch
    return torch.cuda.max_memory_allocated() / 1024**2


def cmd_infer(args):
    import torch
    from diffusers import (ControlNetModel,
                           StableDiffusionXLControlNetPipeline)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        args.model, controlnet=controlnet, torch_dtype=torch.float16,
        variant="fp16")
    # 8GiB: model offload로는 U-Net+ControlNet 동시 적재가 OOM이라
    # sequential offload(모듈 단위 이동)를 쓴다. 느리지만 들어간다.
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()
    load_s = time.time() - t0
    canny = Image.open(args.canny).convert("RGB").resize(INFER_RES)
    t0 = time.time()
    out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=canny,
               num_inference_steps=args.steps, guidance_scale=7.0,
               controlnet_conditioning_scale=0.8,
               generator=torch.Generator("cuda").manual_seed(0))
    infer_s = time.time() - t0
    out.images[0].save(args.out)
    result = {"load_s": round(load_s, 1), "infer_s": round(infer_s, 1),
              "steps": args.steps, "res": INFER_RES,
              "peak_vram_mib": round(_vram()), "out": args.out}
    print(json.dumps(result))
    return result


def cmd_lora_smoke(args):
    """U-Net LoRA forward/backward 1스텝 메모리 검증 (품질 검증 아님)."""
    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    torch.cuda.reset_peak_memory_stats()
    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", torch_dtype=torch.float16,
        variant="fp16").cuda()
    unet.enable_gradient_checkpointing()
    cfg = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA,
                     target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    unet = get_peft_model(unet, cfg)
    unet.print_trainable_parameters()
    opt = torch.optim.AdamW(unet.parameters(), lr=1e-4)
    h, w = TRAIN_RES[1] // 8, TRAIN_RES[0] // 8
    latents = torch.randn(1, 4, h, w, device="cuda", dtype=torch.float16)
    text_emb = torch.randn(1, 77, 2048, device="cuda", dtype=torch.float16)
    pooled = torch.randn(1, 1280, device="cuda", dtype=torch.float16)
    time_ids = torch.tensor([[TRAIN_RES[1], TRAIN_RES[0], 0, 0,
                              TRAIN_RES[1], TRAIN_RES[0]]],
                            device="cuda", dtype=torch.float16)
    t0 = time.time()
    for step in range(2):
        noise = torch.randn_like(latents)
        pred = unet(latents, 500, encoder_hidden_states=text_emb,
                    added_cond_kwargs={"text_embeds": pooled,
                                       "time_ids": time_ids}).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
        loss.backward()
        opt.step()
        opt.zero_grad()
        print(f"step {step} loss {loss.item():.4f}")
    result = {"train_res": TRAIN_RES, "lora_rank": LORA_RANK,
              "steps": 2, "elapsed_s": round(time.time() - t0, 1),
              "peak_vram_mib": round(_vram())}
    print(json.dumps(result))
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--data-dir", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--frames", default="30,40,50,60,70,80,90,100,110")
    d.add_argument("--rig", default="rig.yaml")
    d.set_defaults(fn=cmd_dataset)
    i = sub.add_parser("infer")
    i.add_argument("--model", required=True)
    i.add_argument("--controlnet", required=True)
    i.add_argument("--canny", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--steps", type=int, default=20)
    i.set_defaults(fn=cmd_infer)
    l = sub.add_parser("lora-smoke")
    l.add_argument("--model", required=True)
    l.set_defaults(fn=cmd_lora_smoke)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
