#!/usr/bin/env python3
"""(깊이센서) F안 추가안: 헤드 본체(0.6240) 뒤 SDXL 디퓨전 수리.

관측 고정: 후보를 구멍(hole)/구멍+저신뢰 마스크 안에서만 합성,
마스크 밖 바이트 동일 assert. 약한 strength 0.15/0.25 (기존 규칙
본체 s0.35 구멍만 -0.004 실패보다 약하게). 입력은 헤드 최종
화면(color025_edge4), 마스크는 f-depth-cache 알파 기반.
oracle 팔로 헤드 기준 천장도 같이 잰다.
"""
import json, os, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
from geo_ego_separated import composite_ego_opaque
from geo_reproject import dilate
from sdxl_lora_train import NEGATIVE, image_metrics

CACHE = "/mnt/data/f-depth-cache"
HEAD_IMG = "/mnt/data/geo-head-color2-out/img"
OUT = "/mnt/data/f-head-diffusion-out"
MODEL = os.path.join(ROOT, "sdxl-base-1.0")
PROMPTS = {
    "town15_clear": "clear sunny day", "town10_clear": "clear sunny day",
    "town12_clear": "clear sunny day", "town12_cloudy": "overcast cloudy day",
    "town10_rain": "rainy day, wet road",
}
BASE = ("third person view of a car driving on a city street, "
        "seen from behind and above, photorealistic, ")


def main():
    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline
    os.makedirs(OUT, exist_ok=True)
    ids = sorted(f[:-4] for f in os.listdir(CACHE) if f.endswith(".npz")
                 and "town10_disp" not in f)
    print("eval frames", len(ids), flush=True)
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()
    rows = []
    for pid in ids:
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        gt, hole, low1 = d["gt"], d["hole"], d["low1"]
        head = np.asarray(Image.open(os.path.join(
            HEAD_IMG, pid + "_color025_edge4.png")).convert("RGB"))
        run = pid.rsplit("_frame_", 1)[0]
        row = {"id": pid, "run": run, "arms": {}}
        met = image_metrics(head, gt, gt); met.pop("ssim_bev")
        row["arms"]["head"] = met
        for mask_name, mask in (("hole", hole), ("holelow1", hole | low1)):
            m = dilate(mask, 1)
            img = head.copy(); img[m] = gt[m]
            om = image_metrics(composite_ego_opaque(img), gt, gt)
            om.pop("ssim_bev"); om["mask_frac"] = round(float(m.mean()), 4)
            row["arms"][f"oracle_{mask_name}"] = om
        for strength in (0.15, 0.25):
            gen = torch.Generator("cuda").manual_seed(0)
            t0 = time.time()
            cand = pipe(prompt=BASE + PROMPTS.get(run, "clear sunny day"),
                        negative_prompt=NEGATIVE,
                        image=Image.fromarray(head),
                        strength=strength, num_inference_steps=20,
                        guidance_scale=7.0, generator=gen).images[0]
            cand = np.asarray(cand.resize((768, 432), Image.LANCZOS))
            infer = time.time() - t0
            for mask_name, mask in (("hole", hole),
                                    ("holelow1", hole | low1)):
                m = dilate(mask, 1)
                img = head.copy(); img[m] = cand[m]
                assert np.array_equal(img[~m], head[~m])
                final = composite_ego_opaque(img)
                name = f"sdxl_{mask_name}_s{int(strength*100)}"
                met = image_metrics(final, gt, gt); met.pop("ssim_bev")
                met["mask_frac"] = round(float(m.mean()), 4)
                met["infer_s"] = round(infer, 1)
                row["arms"][name] = met
                Image.fromarray(final).save(
                    os.path.join(OUT, f"{pid}_{name}.png"))
            print(pid, strength,
                  {k: v["ssim_gt"] for k, v in row["arms"].items()},
                  flush=True)
        rows.append(row)
    agg = {}
    for name in rows[0]["arms"]:
        agg[name] = {m: round(float(np.mean(
            [r["arms"][name][m] for r in rows])), 4)
            for m in ("ssim_gt", "psnr_gt", "edge_f1_gt", "hist_corr_gt")
            if m in rows[0]["arms"][name]}
        agg[name]["wins_vs_head"] = int(sum(
            1 for r in rows
            if r["arms"][name]["ssim_gt"] > r["arms"]["head"]["ssim_gt"]))
    out = {"primary": "sdxl_hole_s15", "agg": agg, "rows": rows}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(agg, indent=1))
    print("DONE f-head-diffusion", flush=True)


if __name__ == "__main__":
    main()
