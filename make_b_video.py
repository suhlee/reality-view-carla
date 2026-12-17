#!/usr/bin/env python3
"""B안 LoRA 연속 구간 생성 동영상.

미학습 맵 Town15 원본 연속 구간에서 stride 간격 16프레임을 뽑아
BEV/canny/GT를 만들고, 새 LoRA로 프레임별 생성한 뒤
BEV | GT | 생성 3열 동영상(mp4)과 깜빡임 지표를 낸다.
프레임 간 평균 절대 픽셀 차이(생성 vs GT)를 시간 일관성 대리지표로 쓴다.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from bev import CAMERA_NAMES, load_rig
from lora_dataset import BevSampler, prompt_for_weather
from sdxl_lora_train import LORA_TARGETS, image_metrics
from sdxl_prep import INFER_RES, NEGATIVE, canny_edges


def build_segment(data_dir, start, count, stride, rig, out):
    sampler = BevSampler(load_rig(rig))
    os.makedirs(out, exist_ok=True)
    frames = []
    for k in range(count):
        idx = start + k * stride
        fdir = os.path.join(data_dir, f"frame_{idx:06d}")
        images = {name: np.asarray(Image.open(
            os.path.join(fdir, f"{name}.png")).convert("RGB"))
            for name in CAMERA_NAMES}
        bev = Image.fromarray(sampler.make_bev(images).astype(np.uint8)) \
            .resize(INFER_RES, Image.LANCZOS)
        canny = Image.fromarray(canny_edges(np.asarray(bev)))
        gt = Image.open(os.path.join(fdir, "gt.png")).convert("RGB") \
            .resize(INFER_RES, Image.LANCZOS)
        tag = f"seg_{k:02d}_frame_{idx:06d}"
        bev.save(os.path.join(out, f"{tag}_bev.png"))
        canny.save(os.path.join(out, f"{tag}_canny.png"))
        gt.save(os.path.join(out, f"{tag}_gt.png"))
        frames.append({"k": k, "source_frame": idx, "tag": tag})
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--weather", default="ClearNoon")
    p.add_argument("--start", type=int, default=200)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--rig", default="rig.yaml")
    p.add_argument("--model", required=True)
    p.add_argument("--controlnet", required=True)
    p.add_argument("--lora", required=True)
    p.add_argument("--cond-scale", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.out = os.path.expanduser(args.out)
    frames = build_segment(os.path.expanduser(args.data_dir), args.start,
                           args.count, args.stride, args.rig, args.out)
    print("segment built", frames[0], frames[-1], flush=True)

    import torch
    from diffusers import ControlNetModel, \
        StableDiffusionXLControlNetPipeline
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    torch.cuda.reset_peak_memory_stats()
    controlnet = ControlNetModel.from_pretrained(
        os.path.expanduser(args.controlnet), torch_dtype=torch.float16,
        variant="fp16")
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        os.path.expanduser(args.model), controlnet=controlnet,
        torch_dtype=torch.float16, variant="fp16")
    cfg = LoraConfig(r=16, lora_alpha=16, target_modules=LORA_TARGETS)
    pipe.unet = get_peft_model(pipe.unet, cfg)
    sd = load_file(os.path.join(os.path.expanduser(args.lora),
                                "adapter_model.safetensors"))
    set_peft_model_state_dict(pipe.unet, sd)
    pipe.unet = pipe.unet.half()
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()

    prompt = prompt_for_weather(args.weather)
    prev_gen = prev_gt = None
    gen_diffs, gt_diffs = [], []
    for fr in frames:
        t0 = time.time()
        canny = Image.open(os.path.join(
            args.out, f"{fr['tag']}_canny.png")).convert("RGB")
        gen = torch.Generator("cuda").manual_seed(args.seed)
        img = pipe(prompt=prompt, negative_prompt=NEGATIVE, image=canny,
                   num_inference_steps=args.steps, guidance_scale=7.0,
                   controlnet_conditioning_scale=args.cond_scale,
                   generator=gen, width=INFER_RES[0],
                   height=INFER_RES[1]).images[0]
        img.save(os.path.join(args.out, f"{fr['tag']}_gen.png"))
        gt = Image.open(os.path.join(args.out, f"{fr['tag']}_gt.png")) \
            .convert("RGB")
        bev = Image.open(os.path.join(args.out, f"{fr['tag']}_bev.png")) \
            .convert("RGB")
        fr["metrics"] = image_metrics(np.asarray(img), np.asarray(gt),
                                      np.asarray(bev))
        fr["infer_s"] = round(time.time() - t0, 1)
        g, t = np.asarray(img, dtype=float), np.asarray(gt, dtype=float)
        if prev_gen is not None:
            gen_diffs.append(float(np.abs(g - prev_gen).mean()))
            gt_diffs.append(float(np.abs(t - prev_gt).mean()))
        prev_gen, prev_gt = g, t
        print(fr["tag"], fr["metrics"], flush=True)

    # 3열 합성 프레임 + 라벨
    cell = (512, 288)
    label_h = 26
    comp_dir = os.path.join(args.out, "comp")
    os.makedirs(comp_dir, exist_ok=True)
    for fr in frames:
        comp = Image.new("RGB", (cell[0] * 3, cell[1] + label_h),
                         (255, 255, 255))
        draw = ImageDraw.Draw(comp)
        for c, (kind, label) in enumerate(
                (("bev", "BEV condition"), ("gt", "GT"),
                 ("gen", "B-path generated"))):
            img = Image.open(os.path.join(
                args.out, f"{fr['tag']}_{kind}.png")).convert("RGB") \
                .resize(cell)
            comp.paste(img, (c * cell[0], label_h))
            draw.text((c * cell[0] + 8, 6),
                      f"{label}  frame {fr['source_frame']}",
                      fill=(0, 0, 0))
        comp.save(os.path.join(comp_dir, f"comp_{fr['k']:02d}.png"))
    mp4 = os.path.join(args.out, "b_video_gt_compare.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(args.fps), "-i",
         os.path.join(comp_dir, "comp_%02d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-r", str(args.fps), mp4],
        check=True, capture_output=True, text=True)
    # 16프레임 생성만 모아 본 contact sheet (4x4)
    sheet = Image.new("RGB", (384 * 4, (216 + 20) * 4), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for fr in frames:
        r, c = divmod(fr["k"], 4)
        img = Image.open(os.path.join(
            args.out, f"{fr['tag']}_gen.png")).convert("RGB") \
            .resize((384, 216))
        sheet.paste(img, (c * 384, r * 236 + 20))
        draw.text((c * 384 + 6, r * 236 + 4),
                  f"{fr['k']} frame {fr['source_frame']}", fill=(0, 0, 0))
    sheet.save(os.path.join(args.out, "gen_contact_sheet.jpg"), quality=88)

    summary = {
        "segment": {"data_dir": os.path.basename(
            os.path.expanduser(args.data_dir)),
            "start": args.start, "count": args.count,
            "stride": args.stride, "fps": args.fps,
            "sim_seconds": round(args.count * args.stride * 0.05, 2)},
        "cond_scale": args.cond_scale, "seed": args.seed,
        "steps": args.steps,
        "mean_ssim_gt": round(float(np.mean(
            [f["metrics"]["ssim_gt"] for f in frames])), 4),
        "mean_psnr_gt": round(float(np.mean(
            [f["metrics"]["psnr_gt"] for f in frames])), 3),
        "frame_diff_gen_mean": round(float(np.mean(gen_diffs)), 3),
        "frame_diff_gt_mean": round(float(np.mean(gt_diffs)), 3),
        "frame_diff_ratio_gen_over_gt": round(
            float(np.mean(gen_diffs) / np.mean(gt_diffs)), 3),
        "frame_diffs_gen": [round(x, 3) for x in gen_diffs],
        "frame_diffs_gt": [round(x, 3) for x in gt_diffs],
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2),
        "mp4": mp4, "frames": frames}
    with open(os.path.join(args.out, "video_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in summary if k != "frames"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
