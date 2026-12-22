#!/usr/bin/env python3
"""3번 DA3+가상핀홀펼치기+SDXL 마스크 복구 (2026-12-22).

원칙: SDXL native inpainting 입출력(mask_image/control_image) 사용,
합성은 미관측/무효 마스크 안에서만, 관측 영역 바이트 동일 assert,
관측영역 변형률(합성 후/원본 SDXL 출력) 가드레일 지표 기록.
베이스 렌더는 geo-hole-repair-out 재사용(같은 구간/설정, 표시 SSIM
0.5745 재현 기록). 변형은 마스크 정의 x 가이드 x cond/strength.
"""
import argparse, json, os, statistics, time
import numpy as np
from PIL import Image

SRC = os.path.expanduser("~/carla-work/geo-hole-repair-out")
OUT = os.path.expanduser("~/carla-work/geo-da3-sdxl-mask-out")
PROMPT = ("photorealistic driving scene from behind and above a car, "
          "asphalt road with lane markings, sidewalk, buildings, "
          "trees, parked cars, daylight, sharp")
NEGATIVE = "cartoon, painting, blurry, distorted, extra cars, text, watermark"

# mask: hole / edge1(깊이 기울기>1.0 무효밴드) / edge05(>0.5) / dil15
VARIANTS = {
    "hole_mild":      dict(mask="hole",   guide="semdepth",  cond=0.8, strength=0.25, steps=20),
    "hole_strong":    dict(mask="hole",   guide="semdepth",  cond=1.2, strength=0.35, steps=20),
    "edge1_mild":     dict(mask="edge1",  guide="semdepth",  cond=0.8, strength=0.25, steps=20),
    "edge1_strong":   dict(mask="edge1",  guide="semdepth",  cond=1.2, strength=0.35, steps=20),
    "edge05_mild":    dict(mask="edge05", guide="semdepth",  cond=0.8, strength=0.25, steps=20),
    "dil15_mild":     dict(mask="dil15",  guide="semdepth",  cond=0.8, strength=0.25, steps=20),
    "hole_mild_canny":dict(mask="hole",   guide="basecanny", cond=0.8, strength=0.25, steps=20),
    "edge1_mild_canny":dict(mask="edge1", guide="basecanny", cond=0.8, strength=0.25, steps=20),
    "hole_mild_s8":   dict(mask="hole",   guide="semdepth",  cond=0.8, strength=0.25, steps=8),
}
SUBSET = [2, 7, 12, 17, 22]

def tags():
    with open(os.path.join(SRC, "collect.json")) as f:
        c = json.load(f)
    return c, [r["tag"] for r in c["rows"]]

def make_mask(kind, hole, zbuf):
    import cv2
    if kind == "hole":
        return hole
    if kind == "dil15":
        return cv2.dilate(hole.astype(np.uint8),
                          np.ones((15, 15), np.uint8)).astype(bool)
    thr = 1.0 if kind == "edge1" else 0.5
    z = np.where(np.isfinite(zbuf), zbuf, np.nan)
    gy, gx = np.gradient(z)
    g = np.sqrt(gx * gx + gy * gy)
    band = np.nan_to_num(g) > thr
    band = cv2.dilate(band.astype(np.uint8),
                      np.ones((3, 3), np.uint8)).astype(bool)
    return hole | band

def guide_for(kind, tag, base):
    if kind == "basecanny":
        import cv2
        e = cv2.Canny(base, 50, 150)
        return np.repeat(e[:, :, None], 3, axis=2)
    from geo_hole_repair import guide_image
    sem = np.asarray(Image.open(os.path.join(
        SRC, f"{tag}_sem.png")).convert("RGB"))
    zbuf = np.load(os.path.join(SRC, f"{tag}_zbuf.npy"))
    return guide_image(sem, zbuf)

def repair(args):
    import cv2, torch
    from diffusers import (ControlNetModel,
                           StableDiffusionXLControlNetInpaintPipeline)
    os.makedirs(OUT, exist_ok=True)
    _, tg = tags()
    kis = list(range(26)) if args.full else SUBSET
    if args.kis:
        kis = [int(v) for v in args.kis.split(",")]
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    cn = ControlNetModel.from_pretrained(
        os.path.expanduser("~/carla-work/controlnet-canny-sdxl-1.0"),
        torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        os.path.expanduser("~/carla-work/sdxl-base-1.0"),
        controlnet=cn, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_sequential_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    meta_path = os.path.join(OUT, "repair_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for vname in variants:
        cfg = VARIANTS[vname]
        for ki in kis:
            tag = tg[ki]
            dst = os.path.join(OUT, f"{tag}_{vname}.png")
            key = f"{tag}_{vname}"
            if os.path.exists(dst) and key in meta and not args.force:
                print("skip", key, flush=True); continue
            base = np.asarray(Image.open(os.path.join(
                SRC, f"{tag}_base.png")).convert("RGB"))
            hole = np.load(os.path.join(SRC, f"{tag}_hole.npy"))
            zbuf = np.load(os.path.join(SRC, f"{tag}_zbuf.npy"))
            mask = make_mask(cfg["mask"], hole, zbuf)
            guide = guide_for(cfg["guide"], tag, base)
            mask_img = cv2.dilate(mask.astype(np.uint8),
                                  np.ones((5, 5), np.uint8)) * 255
            gen = torch.Generator("cpu").manual_seed(0)
            t0 = time.perf_counter()
            result = pipe(prompt=PROMPT, negative_prompt=NEGATIVE,
                          image=Image.fromarray(base),
                          mask_image=Image.fromarray(mask_img),
                          control_image=Image.fromarray(guide),
                          controlnet_conditioning_scale=cfg["cond"],
                          strength=cfg["strength"],
                          num_inference_steps=cfg["steps"],
                          guidance_scale=5.0, generator=gen).images[0]
            ms = (time.perf_counter() - t0) * 1000
            cand = np.asarray(result.convert("RGB").resize(
                (base.shape[1], base.shape[0]), Image.BILINEAR))
            repaired = base.copy()
            repaired[mask] = cand[mask]
            assert np.array_equal(repaired[~mask], base[~mask]), \
                "관측 영역이 바뀌었다"
            Image.fromarray(repaired).save(dst)
            obs = ~mask
            meta[key] = dict(
                variant=vname, ki=ki, mask_frac=round(float(mask.mean()), 4),
                hole_frac=round(float(hole.mean()), 4),
                observed_deform_frac=0.0,
                raw_observed_mae=round(float(np.abs(
                    cand[obs].astype(np.float32)
                    - base[obs].astype(np.float32)).mean()), 3),
                raw_observed_changed_frac=round(float(np.any(
                    cand[obs] != base[obs], axis=1).mean()), 4),
                repair_ms=round(ms, 1), **cfg)
            json.dump(meta, open(meta_path, "w"),
                      ensure_ascii=False, indent=2)
            print(key, meta[key], flush=True)

def report(args):
    from geo_da3 import image_metrics
    from geo_splat import edge_f1
    collect, tg = tags()
    meta = json.load(open(os.path.join(OUT, "repair_meta.json")))
    def metrics(img, gt, hole):
        return dict(ssim=image_metrics(img, gt, img)["ssim_gt"],
                    edge_f1=edge_f1(img, gt),
                    hole_mae=float(np.abs(img[hole].astype(np.float32)
                                          - gt[hole].astype(np.float32)).mean()),
                    brightness=float(img.mean()))
    summary = {}
    names = ["base"] + sorted({m["variant"] for m in meta.values()})
    for vname in names:
        for scope, kis in (("subset", SUBSET), ("full", list(range(26)))):
            rows = []
            for ki in kis:
                tag = tg[ki]
                p = os.path.join(SRC if vname == "base" else OUT,
                                 f"{tag}_{vname}.png")
                if not os.path.exists(p):
                    rows = None; break
                img = np.asarray(Image.open(p).convert("RGB"))
                gt = np.asarray(Image.open(os.path.join(
                    SRC, f"{tag}_gt.png")).convert("RGB"))
                hole = np.load(os.path.join(SRC, f"{tag}_hole.npy"))
                rows.append(metrics(img, gt, hole))
            if rows:
                summary.setdefault(vname, {})[scope] = {
                    k: round(float(np.mean([r[k] for r in rows])), 4)
                    for k in rows[0]}
        ms = [m for m in meta.values() if m["variant"] == vname]
        if ms:
            summary[vname]["mask_frac"] = round(float(np.mean(
                [m["mask_frac"] for m in ms])), 4)
            summary[vname]["raw_observed_mae"] = round(float(np.mean(
                [m["raw_observed_mae"] for m in ms])), 3)
            summary[vname]["raw_observed_changed_frac"] = round(float(
                np.mean([m["raw_observed_changed_frac"] for m in ms])), 4)
            summary[vname]["observed_deform_frac"] = 0.0
            summary[vname]["repair_ms_median"] = round(float(
                statistics.median([m["repair_ms"] for m in ms])), 1)
            summary[vname]["n_repaired"] = len(ms)
    # 표시 50프레임 지표: full 키가 다 있는 변형 + base
    from geo_night_gap import sequence_metrics
    from geo_slerp import slerp2_ema05_sequence
    from geo_video import _load_gt, _load_meta, is_keyframe
    indices = collect["indices"]; run = collect["run"]
    data_root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(data_root, run, i) for i in indices]
    metas = [_load_meta(data_root, run, i) for i in indices]
    for vname in names:
        if vname != "base" and not all(os.path.exists(os.path.join(
                OUT, f"{tg[ki]}_{vname}.png")) for ki in range(26)):
            continue
        renders = [None] * len(indices); zbufs = [None] * len(indices)
        covs = [None] * len(indices)
        for ki, row in enumerate(collect["rows"]):
            n = indices.index(row["index"])
            renders[n] = np.asarray(Image.open(os.path.join(
                SRC if vname == "base" else OUT,
                f"{tg[ki]}_{vname}.png")).convert("RGB"))
            zbufs[n] = np.load(os.path.join(SRC, f"{tg[ki]}_zbuf.npy"))
            covs[n] = row["coverage"]
        imgs, holes = slerp2_ema05_sequence(renders, zbufs, metas)
        it = iter(holes)
        for n in range(len(indices)):
            if not is_keyframe(n, len(indices)):
                covs[n] = 1.0 - next(it)
        m = sequence_metrics(imgs, gts, covs, [])
        m.pop("rows", None); m.pop("keyframe_median_ms", None)
        d = {k: round(float(v), 4) for k, v in m.items()
             if isinstance(v, (int, float))}
        d["edge_f1"] = round(float(np.mean(
            [edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
        summary[vname]["display"] = d
    base_d = summary["base"]["display"]
    for vname, e in summary.items():
        if "display" in e and vname != "base":
            e["delta_ssim_display"] = round(
                e["display"]["ssim_mean"] - base_d["ssim_mean"], 4)
            e["edge_retention"] = round(
                e["display"].get("edge_f1", 0) / base_d.get("edge_f1", 1), 4) \
                if base_d.get("edge_f1") else None
            e["gate_pass"] = bool(e["delta_ssim_display"] >= 0.01
                                  and (e["edge_retention"] or 0) >= 0.80
                                  and e.get("observed_deform_frac", 0) == 0)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["repair", "report"])
    ap.add_argument("--variants", default=None)
    ap.add_argument("--kis", default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    repair(a) if a.stage == "repair" else report(a)
