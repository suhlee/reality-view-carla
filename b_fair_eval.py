#!/usr/bin/env python3
"""(깊이센서) B안 공정 비교 평가: C 재검증 채택 프로토콜(512, g3/g7)
에서도 B 깊이 팔을 같은 대표15·네이티브 GT 지표로 평가한다.
C가 512에서 게이트를 넘은 것이 프로토콜 이득인지 가리기 위함."""
import json
import os
import statistics as st

import numpy as np
from PIL import Image

from sdxl_lora_train import (INFER_RES, LORA_TARGETS, NEGATIVE,
                             _load_manifest, image_metrics)

HOME = os.path.expanduser("~/carla-work")
DS = os.path.join(HOME, "b-depth-dataset-depth")
OUT = os.path.join(HOME, "b-fair-512")


def main():
    import torch
    from diffusers import (ControlNetModel,
                           StableDiffusionXLControlNetPipeline)
    from peft import LoraConfig, get_peft_model, \
        set_peft_model_state_dict
    from safetensors.torch import load_file
    pairs_all = _load_manifest(DS)
    with open(os.path.join(HOME, "c-direct-eval15-cond0.6",
                           "metrics.json")) as f:
        ids = [p["id"] for p in json.load(f)["pairs"]]
    by_id = {p["id"]: p for p in pairs_all}
    pairs = [by_id[i] for i in ids]
    controlnet = ControlNetModel.from_pretrained(
        os.path.join(HOME, "controlnet-canny-sdxl-1.0"),
        torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        os.path.join(HOME, "sdxl-base-1.0"), controlnet=controlnet,
        torch_dtype=torch.float16, variant="fp16")
    pipe.unet = get_peft_model(pipe.unet, LoraConfig(
        r=16, lora_alpha=16, target_modules=LORA_TARGETS))
    sd = load_file(os.path.join(
        HOME, "b-depth-train-depth/lora-final/adapter_model.safetensors"))
    set_peft_model_state_dict(pipe.unet, sd)
    pipe.unet = pipe.unet.half()
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()
    os.makedirs(OUT, exist_ok=True)
    plan = [(3.0, 0.6, 0), (3.0, 0.6, 1), (7.0, 0.6, 0), (7.0, 0.6, 1),
            (3.0, 0.0, 0), (7.0, 0.0, 0)]
    rows = []
    for g, cs, seed in plan:
        name = f"r512_g{g}_c{cs}_s{seed}"
        odir = os.path.join(OUT, name)
        os.makedirs(odir, exist_ok=True)
        if os.path.exists(os.path.join(odir, "metrics.json")):
            with open(os.path.join(odir, "metrics.json")) as f:
                m = json.load(f)
        else:
            results = []
            for pair in pairs:
                canny = Image.open(os.path.join(DS, pair["canny"])) \
                    .convert("RGB").resize((512, 288))
                gen = torch.Generator("cuda").manual_seed(seed)
                img = pipe(prompt=pair["prompt"],
                           negative_prompt=NEGATIVE, image=canny,
                           num_inference_steps=20, guidance_scale=g,
                           controlnet_conditioning_scale=cs,
                           generator=gen, width=512, height=288).images[0]
                gt = Image.open(os.path.join(DS, pair["gt"])) \
                    .convert("RGB").resize(INFER_RES)
                bev = Image.open(os.path.join(DS, pair["bev"])) \
                    .convert("RGB").resize(INFER_RES)
                img.save(os.path.join(odir, f"{pair['id']}_after.png"))
                gt.save(os.path.join(odir, f"{pair['id']}_gt.png"))
                img_m = np.asarray(img.resize(INFER_RES))
                row = {"id": pair["id"], "split": pair["split"],
                       "map": pair["map"], "weather": pair["weather"],
                       "after": image_metrics(img_m, np.asarray(gt),
                                              np.asarray(bev))}
                print(name, pair["id"], row["after"], flush=True)
                results.append(row)
            m = {"pairs": results, "guidance": g, "cond_scale": cs,
                 "seed": seed, "res": [512, 288]}
            with open(os.path.join(odir, "metrics.json"), "w") as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
        ps = m["pairs"]
        a = {"guidance": g, "cond_scale": cs, "seed": seed,
             "ssim": round(st.mean(p["after"]["ssim_gt"] for p in ps), 4),
             "edge_f1": round(st.mean(p["after"]["edge_f1_gt"]
                                      for p in ps), 4),
             "psnr": round(st.mean(p["after"]["psnr_gt"] for p in ps), 4)}
        print("AGG", a, flush=True)
        rows.append(a)
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
