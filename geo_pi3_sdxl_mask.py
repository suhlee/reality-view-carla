#!/usr/bin/env python3
"""12번 π³+Fisheye3R+SDXL 마스크 복구 (메인 트랙) (2026-12-22).

10번 최고(인접 쌍 입력+미세조정 토큰+신뢰도 상위50%+누적1.2초+scale40+평활ema0.35)를
자차 분리 조건으로 렌더한 주변 화면 위에, SDXL ControlNet
인페인팅을 미관측/무효 마스크 안에서만 합성한다.
관측 영역 바이트 동일 assert, 변형률 0% 가드레일.
가이드는 실차 가능 base canny (3번에서 정답 의미 가이드와 동급).
자차는 평활 이후 불투명 합성 (자차 분리 기본 조건).
"""
import argparse, json, os, statistics, subprocess, sys, time
sys.path.append(os.path.expanduser(
    "~/carla-work/vggt-fisheye3r-exp/venv/lib/python3.12/site-packages"))
import numpy as np
from PIL import Image

SRC = os.path.expanduser("~/carla-work/geo-pi3-sdxl-src")
OUT = os.path.expanduser("~/carla-work/geo-pi3-sdxl-mask-out")
PROMPT = ("photorealistic driving scene from behind and above a car, "
          "asphalt road with lane markings, sidewalk, buildings, "
          "trees, parked cars, daylight, sharp")
NEGATIVE = "cartoon, painting, blurry, distorted, extra cars, text, watermark"
VARIANTS = {
    "hole_mild":   dict(mask="hole",  cond=0.8, strength=0.25, steps=20),
    "hole_strong": dict(mask="hole",  cond=1.2, strength=0.35, steps=20),
    "dil15_mild":  dict(mask="dil15", cond=0.8, strength=0.25, steps=20),
    "dil31_mild":  dict(mask="dil31", cond=0.8, strength=0.25, steps=20),
    "edge1_mild":  dict(mask="edge1", cond=0.8, strength=0.25, steps=20),
    "hole_mild_s8":dict(mask="hole",  cond=0.8, strength=0.25, steps=8),
}
SUBSET = [2, 7, 12, 17, 22]


def make_mask(kind, hole, zbuf):
    import cv2
    if kind == "hole":
        return hole
    if kind in ("dil15", "dil31"):
        k = 15 if kind == "dil15" else 31
        return cv2.dilate(hole.astype(np.uint8),
                          np.ones((k, k), np.uint8)).astype(bool)
    z = np.where(np.isfinite(zbuf), zbuf, np.nan)
    gy, gx = np.gradient(z)
    band = np.nan_to_num(np.sqrt(gx * gx + gy * gy)) > 1.0
    band = cv2.dilate(band.astype(np.uint8),
                      np.ones((3, 3), np.uint8)).astype(bool)
    return hole | band


def collect_stage():
    """10번 최고 설정 자차분리 주변 렌더를 키프레임별로 저장."""
    import geo_pi3_native as base
    from geo_nosem import render, warmup_splat_kernel
    from geo_video import _load_gt, is_keyframe
    base.ACCUM["a12"] = (0, -4, -8, -12, -16, -20, -24)
    base.NEEDED = sorted({k + o for k in base.KEYS
                          for offs in base.ACCUM.values()
                          for o in offs if k + o >= 0})
    os.makedirs(SRC, exist_ok=True)
    print("warmup", warmup_splat_kernel(), flush=True)
    net = base.Pi3Native(); cache = base.Cache(net)
    cache.prefetch("pair", "ft")
    kp, cms = base.collect(cache, "pair", "ft", "depth_ray", 0.5,
                           "raw", "a12")
    rows, ki = [], 0
    for n, index in enumerate(base.INDICES):
        if not is_keyframe(n, len(base.INDICES)):
            continue
        pts, cols = kp[ki]
        img, cov, zbuf = render(
            pts, cols, modes=("soft_r2",), return_zbuf=True,
            ego_brightness=1.0, splat_mode="scale40_tol30",
            ego=False)["soft_r2"]
        tag = f"key{ki:02d}_f{index}"
        Image.fromarray(img).save(os.path.join(SRC, f"{tag}_base.png"))
        Image.fromarray(_load_gt(base.ROOT, base.RUN, index)).save(
            os.path.join(SRC, f"{tag}_gt.png"))
        np.save(os.path.join(SRC, f"{tag}_hole.npy"),
                ~np.isfinite(zbuf))
        np.save(os.path.join(SRC, f"{tag}_zbuf.npy"), zbuf)
        rows.append(dict(ki=ki, index=index, tag=tag,
                         coverage=float(cov),
                         hole_frac=float((~np.isfinite(zbuf)).mean()),
                         collect_ms=float(cms[ki])))
        print(tag, rows[-1], flush=True)
        ki += 1
    json.dump(dict(run=base.RUN, indices=base.INDICES, rows=rows,
                   peak_vram_mib=int(net.peak_mib),
                   infer_ms_median=round(float(np.median(net.infer_ms)),1)
                   if net.infer_ms else None),
              open(os.path.join(SRC, "collect.json"), "w"),
              ensure_ascii=False, indent=2)
    print("COLLECT_DONE", ki, flush=True)


def tags():
    c = json.load(open(os.path.join(SRC, "collect.json")))
    return c, [r["tag"] for r in c["rows"]]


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
            guide = np.repeat(cv2.Canny(base, 50, 150)[:, :, None],
                              3, axis=2)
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
                variant=vname, ki=ki,
                mask_frac=round(float(mask.mean()), 4),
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
    print("REPAIR_DONE", flush=True)


def report(args):
    from geo_da3 import image_metrics
    from geo_ego_separated import (composite_ego_opaque,
                                   composite_sequence_opaque,
                                   coverage_with_ego)
    from geo_flicker import ema_sequence, label_frame
    from geo_night_gap import sequence_metrics
    from geo_slerp import display_sequence
    from geo_splat import edge_f1
    from geo_video import _load_gt, _load_meta, is_keyframe
    collect, tg = tags()
    meta = json.load(open(os.path.join(OUT, "repair_meta.json")))
    indices, run = collect["indices"], collect["run"]
    root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(root, run, i) for i in indices]
    metas = [_load_meta(root, run, i) for i in indices]

    def key_metrics(img, gt, hole):
        comp = composite_ego_opaque(img)
        return dict(
            ssim=image_metrics(comp, gt, comp)["ssim_gt"],
            edge_f1=edge_f1(comp, gt),
            hole_mae=float(np.abs(img[hole].astype(np.float32)
                                  - gt[hole].astype(np.float32)).mean()))

    summary = {}
    names = ["base"] + sorted({m["variant"] for m in meta.values()})
    for vname in names:
        for scope, kis in (("subset", SUBSET), ("full", list(range(26)))):
            rows = []
            for ki in kis:
                p = os.path.join(SRC if vname == "base" else OUT,
                                 f"{tg[ki]}_{vname}.png")
                if not os.path.exists(p):
                    rows = None; break
                img = np.asarray(Image.open(p).convert("RGB"))
                gt = np.asarray(Image.open(os.path.join(
                    SRC, f"{tg[ki]}_gt.png")).convert("RGB"))
                hole = np.load(os.path.join(SRC, f"{tg[ki]}_hole.npy"))
                rows.append(key_metrics(img, gt, hole))
            if rows:
                summary.setdefault(vname, {})[scope] = {
                    k: round(float(np.mean([r[k] for r in rows])), 4)
                    for k in rows[0]}
        ms = [m for m in meta.values() if m["variant"] == vname]
        if ms:
            summary[vname].update(
                mask_frac=round(float(np.mean(
                    [m["mask_frac"] for m in ms])), 4),
                hole_frac=round(float(np.mean(
                    [m["hole_frac"] for m in ms])), 4),
                raw_observed_mae=round(float(np.mean(
                    [m["raw_observed_mae"] for m in ms])), 3),
                raw_observed_changed_frac=round(float(np.mean(
                    [m["raw_observed_changed_frac"] for m in ms])), 4),
                observed_deform_frac=0.0,
                repair_ms_median=round(float(statistics.median(
                    [m["repair_ms"] for m in ms])), 1),
                n_repaired=len(ms))
    # 표시 50프레임 (자차 분리: 평활은 주변만, 자차는 이후 합성)
    display_imgs = {}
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
        seq, holes = display_sequence(renders, zbufs, metas, "slerp2")
        imgs = composite_sequence_opaque(ema_sequence(seq, 0.35))
        it = iter(holes)
        for n in range(len(indices)):
            if not is_keyframe(n, len(indices)):
                covs[n] = 1.0 - next(it)
        covs = [coverage_with_ego(c) for c in covs]
        m = sequence_metrics(imgs, gts, covs, [])
        m.pop("rows", None); m.pop("keyframe_median_ms", None)
        d = {k: round(float(v), 4) for k, v in m.items()
             if isinstance(v, (int, float))}
        d["edge_f1"] = round(float(np.mean(
            [edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
        summary[vname]["display"] = d
        display_imgs[vname] = imgs
    base_d = summary["base"]["display"]
    for vname, e in summary.items():
        if "display" in e and vname != "base":
            e["delta_ssim_vs_no10"] = round(
                e["display"]["ssim_mean"] - base_d["ssim_mean"], 4)
            e["delta_ssim_vs_base"] = round(
                e["display"]["ssim_mean"] - 0.5753, 4)
            e["edge_retention_vs_no10"] = round(
                e["display"]["edge_f1"] / base_d["edge_f1"], 4)
            e["edge_retention_vs_base"] = round(
                e["display"]["edge_f1"] / 0.1064, 4)
            e["gate_pass"] = bool(
                e["delta_ssim_vs_base"] >= 0.01
                and e["edge_retention_vs_base"] >= 0.80
                and e["display"]["coverage_mean"] >= 0.85
                and e.get("observed_deform_frac", 0) == 0)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    # 미디어: 최고 변형 GT|결과
    full = [v for v in display_imgs if v != "base"]
    if full:
        best = max(full, key=lambda v: summary[v]["display"]["ssim_mean"])
        mid = len(indices) // 2
        ki = min(range(26), key=lambda k: abs(
            indices.index(collect["rows"][k]["index"]) - mid))
        tag = tg[ki]
        base = np.asarray(Image.open(os.path.join(
            SRC, f"{tag}_base.png")).convert("RGB"))
        cand = np.asarray(Image.open(os.path.join(
            OUT, f"{tag}_{best}.png")).convert("RGB"))
        hole = np.load(os.path.join(SRC, f"{tag}_hole.npy"))
        zbuf = np.load(os.path.join(SRC, f"{tag}_zbuf.npy"))
        mask = make_mask(VARIANTS[best]["mask"], hole, zbuf)
        mask_vis = np.repeat((mask * 255).astype(np.uint8)[:, :, None],
                             3, axis=2)
        rows = [label_frame(gts[mid], composite_ego_opaque(base),
                            "GT | no10 base ego-sep 0.5897",
                            smoothing="ego_separated"),
                label_frame(gts[mid], composite_ego_opaque(cand),
                            f"GT | {best} disp "
                            f"{summary[best]['display']['ssim_mean']}",
                            smoothing="ego_separated"),
                label_frame(mask_vis, mask_vis,
                            f"mask {best} frac {mask.mean():.3f}",
                            smoothing="mask")]
        Image.fromarray(np.vstack(rows)).save(
            os.path.join(OUT, "contact_sheet.jpg"), quality=88)
        seg = os.path.join(OUT, "frames_best")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(display_imgs[best], gts)):
            Image.fromarray(label_frame(
                gt, img, f"pi3+sdxl {best} frame {indices[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18",
                        os.path.join(OUT, "gt_vs_pi3_sdxl_best.mp4")],
                       check=True, capture_output=True)
        print("BEST", best, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "repair", "report"])
    ap.add_argument("--variants", default=None)
    ap.add_argument("--kis", default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"collect": lambda: collect_stage(),
     "repair": lambda: repair(a),
     "report": lambda: report(a)}[a.stage]()
