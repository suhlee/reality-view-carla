#!/usr/bin/env python3
"""(깊이센서) C안 깊이 해상도 검증용 데이터셋/캐시 빌더 (2026-12-28).

서브1 RGB1920+깊이1920 수집본(같은 7런/씨앗, 단 일부 런 궤적 발산)에서
C 쌍 530프레임의 RGB/GT/깊이를 가져와 내부 일관 데이터셋을 만든다.
- dataset: manifest(기존 쌍 그대로) + gt(768x432) + bev/canny(깊이1920
  투영 BEV, 표시/참조용)
- cache: text_emb는 기존 캐시 재사용(프롬프트 동일), latents는 새 GT로
  VAE 재인코딩 (512x288)
누락 3프레임(town10_sunset 283/289/295)은 기존 메인 수집 RGB/GT/깊이640
업스케일로 채운 상태이며 두/세 팔 모두 동일하게 공유한다.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
from PIL import Image


def build_dataset(args):
    from b_depth_dataset import depth_bev
    from da3_depth import CAMERAS
    from da3_multiview import decode_carla_depth
    from sdxl_prep import canny_edges
    pairs = json.load(open(os.path.join(args.src_dataset,
                                        "manifest.json")))["pairs"]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    for i, q in enumerate(pairs):
        fr = "frame_%06d" % q["source_frame_index"]
        src = os.path.join(args.data_root, q["run"], fr)
        for kind in ("gt", "bev", "canny"):
            os.makedirs(os.path.join(args.out, q["split"], kind),
                        exist_ok=True)
        gt = Image.open(os.path.join(src, "gt.png")).convert("RGB") \
            .resize((768, 432), Image.LANCZOS)
        gt.save(os.path.join(args.out, q["gt"]))
        images, depths = {}, {}
        for name in CAMERAS:
            img = Image.open(os.path.join(src, name + ".png")) \
                .convert("RGB")
            if img.size != (1280, 720):
                img = img.resize((1280, 720), Image.LANCZOS)
            images[name] = np.asarray(img)
            depths[name] = decode_carla_depth(np.asarray(Image.open(
                os.path.join(src, name + "_depth.png")).convert("RGB")))
        bev_arr, _cov = depth_bev(images, depths)
        bev_img = Image.fromarray(bev_arr.astype(np.uint8)) \
            .resize((768, 432), Image.LANCZOS)
        bev_img.save(os.path.join(args.out, q["bev"]))
        Image.fromarray(canny_edges(np.asarray(bev_img))) \
            .save(os.path.join(args.out, q["canny"]))
        if (i + 1) % 50 == 0:
            print(f"dataset {i+1}/{len(pairs)} {time.time()-t0:.0f}s",
                  flush=True)
    manifest = {"pairs": pairs, "size": [768, 432],
                "condition": "sensor_depth_projection_depth1920_source",
                "note": "sub1 RGB1920+depth1920 collection, same 7 runs; "
                        "3 sunset frames filled from main 640 collection; "
                        "semantic GT not used"}
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("dataset done", round(time.time() - t0, 1))


def build_cache(args):
    import torch
    from diffusers import AutoencoderKL
    from sdxl_lora_train import TRAIN_RES
    pairs = json.load(open(os.path.join(args.dataset,
                                        "manifest.json")))["pairs"]
    os.makedirs(args.out, exist_ok=True)
    shutil.copyfile(os.path.join(args.old_cache, "text_emb.pt"),
                    os.path.join(args.out, "text_emb.pt"))
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.float32,
        variant="fp16").cuda().eval()
    latents = []
    with torch.no_grad():
        for i in range(0, len(pairs), 8):
            imgs = []
            for p in pairs[i:i + 8]:
                img = Image.open(os.path.join(args.dataset, p["gt"])) \
                    .convert("RGB").resize(TRAIN_RES, Image.LANCZOS)
                arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            lat = vae.encode(torch.stack(imgs).cuda()) \
                .latent_dist.mean * vae.config.scaling_factor
            latents.append(lat.half().cpu())
    latents = torch.cat(latents)
    torch.save(latents, os.path.join(args.out, "latents.pt"))
    meta = {"pairs": [{"id": p["id"], "split": p["split"],
                       "prompt": p["prompt"]} for p in pairs]}
    with open(os.path.join(args.out, "cache_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("cache latents", list(latents.shape))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--src-dataset", required=True)
    d.add_argument("--data-root", required=True)
    d.add_argument("--out", required=True)
    d.set_defaults(fn=build_dataset)
    c = sub.add_parser("cache")
    c.add_argument("--dataset", required=True)
    c.add_argument("--old-cache", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=build_cache)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
