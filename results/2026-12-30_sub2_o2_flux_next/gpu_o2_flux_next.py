#!/usr/bin/env python3
"""O2 FLUX next GPU arms (sub2, depth-sensor mode). Lee order 2026-12-29:
O2 FLUX before C FLUX / H resume. Same input O render (base_pre cache),
same prompt/steps4/guidance0/ego/metrics as o2_flux.py + refine.

Arms on eval15 (representative 15), in effect order:
  core_s015 : mask = hole core only (no 9px dilation), strength 0.15, seed 0
  core_s03  : mask = hole core only, strength 0.3, seed 0
  ens_s07   : repair mask (hole+9px dilate), strength 0.7, seeds 0..3,
              raw candidates averaged, then composites (seed0 regenerated
              because only its composite final was saved previously)
  hires_s07 : repair mask, strength 0.7, seed 0, generated at 1536x864
              (2x upscale input/mask) then downscaled to 768x432
Composites evaluated per candidate (pre-ego, ego applied after):
  raw, blend50 (gen-mask), feather48_a30, holefeather32_a30,
  hole_a30, mask_a10
Best arm+composite on eval15 is then run on disp50 (display 50) with
identical settings; input baselines and disp motion also computed.
Raw candidates saved for every arm/seed; existing candidate PNGs are
reused so a guard-killed run can resume without regenerating.
Media: contact GT|input O|best (6 eval scenes) + video GT|best disp50,
H.264 1024x288 yuv420p 10fps faststart.
"""
import hashlib, json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/o2-flux-next-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT = os.path.join(ROOT, "gpu_out")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("SSL_CERT_FILE", "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("HF_HOME", "/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache")
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
import cv2

ARMS = {
    "core_s015": dict(mask="hole", strength=0.15, seeds=[0], scale=1),
    "core_s03":  dict(mask="hole", strength=0.3,  seeds=[0], scale=1),
    "ens_s07":   dict(mask="repair", strength=0.7, seeds=[0, 1, 2, 3], scale=1),
    "hires_s07": dict(mask="repair", strength=0.7, seeds=[0], scale=2),
}
COMPOSITES = ["raw", "blend50", "feather48_a30", "holefeather32_a30",
              "hole_a30", "mask_a10"]


def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def prompt_for(name):
    if "rain" in name: w = "rainy day, wet road"
    elif "cloudy" in name: w = "cloudy day"
    elif "sunset" in name: w = "sunset"
    else: w = "clear sunny day"
    return ("third person view of a car driving on a city street, seen from behind "
            f"and above, photorealistic, {w}")


def alpha_maps(hole, gen_mask):
    mask = repair_mask(hole)
    dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dh = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 5)
    return {
        "raw": gen_mask.astype(np.float32),
        "blend50": gen_mask.astype(np.float32) * 0.5,
        "feather48_a30": np.clip(dm / 48, 0, 1).astype(np.float32) * 0.30,
        "holefeather32_a30": np.clip(dh / 32, 0, 1).astype(np.float32) * 0.30,
        "hole_a30": hole.astype(np.float32) * 0.30,
        "mask_a10": mask.astype(np.float32) * 0.10,
    }


def aggregate(rows):
    agg = {"n": len(rows)}
    for k in ("ssim", "psnr", "edge", "hole_psnr", "input_ssim"):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        agg[k] = round(float(np.mean(vals)), 4) if vals else None
    return agg


def gen_one(pipe, pid, base_pre, gen_mask, cfg, seed):
    import torch
    scale = cfg["scale"]
    if scale == 1:
        img = Image.fromarray(base_pre)
        msk = Image.fromarray((gen_mask * 255).astype(np.uint8))
    else:
        img = Image.fromarray(base_pre).resize((768 * scale, 432 * scale),
                                               Image.LANCZOS)
        msk = Image.fromarray((gen_mask * 255).astype(np.uint8)).resize(
            (768 * scale, 432 * scale), Image.NEAREST)
    gen = pipe(prompt=prompt_for(pid), image=img, mask_image=msk,
               num_inference_steps=4, guidance_scale=0.0,
               max_sequence_length=256, strength=cfg["strength"],
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    return np.asarray(gen.resize((768, 432), Image.LANCZOS))


def candidate(pipe, pid, base_pre, hole, arm, cfg):
    """Return (cand, gen_mask). Reuses saved raw candidate PNGs."""
    gen_mask = hole if cfg["mask"] == "hole" else repair_mask(hole)
    mean_path = os.path.join(OUT, f"gpu_{pid}_{arm}_cand.png")
    if os.path.exists(mean_path):
        return np.asarray(Image.open(mean_path).convert("RGB")), gen_mask
    cands = []
    for seed in cfg["seeds"]:
        sp = os.path.join(OUT, f"gpu_{pid}_{arm}_seed{seed}_cand.png")
        if os.path.exists(sp):
            cands.append(np.asarray(Image.open(sp).convert("RGB")).astype(np.float32))
            continue
        c = gen_one(pipe, pid, base_pre, gen_mask, cfg, seed)
        Image.fromarray(c).save(sp)
        cands.append(c.astype(np.float32))
    cand = np.clip(np.round(np.mean(cands, axis=0)), 0, 255).astype(np.uint8)
    Image.fromarray(cand).save(mean_path)
    return cand, gen_mask


def run_arm(pipe, jobs, arm, apply_ego, metrics, save_finals=True,
            only_composite=None):
    cfg = ARMS[arm]
    comp_rows = {}
    finals = {}
    t0 = time.time()
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        hole, gt, base_pre = d["hole"].astype(bool), d["gt"], d["base_pre"]
        cand, gen_mask = candidate(pipe, pid, base_pre, hole, arm, cfg)
        base_final = apply_ego(base_pre)
        mb = metrics(base_final, gt, hole)
        amaps = alpha_maps(hole, gen_mask)
        b, c = base_pre.astype(np.float32), cand.astype(np.float32)
        for cname in COMPOSITES:
            if only_composite and cname != only_composite:
                continue
            a = amaps[cname][..., None]
            pre = np.clip(np.round((1 - a) * b + a * c), 0, 255).astype(np.uint8)
            final = apply_ego(pre)
            m = metrics(final, gt, hole)
            comp_rows.setdefault(cname, []).append(
                {"id": pid, "ssim": m.get("ssim_gt"), "psnr": m.get("psnr_gt"),
                 "edge": m.get("edge_f1_gt"), "hole_psnr": m.get("hole_psnr"),
                 "input_ssim": mb.get("ssim_gt"),
                 "hole_frac": round(float(hole.mean()), 4),
                 "mask_frac": round(float(repair_mask(hole).mean()), 4)})
            finals[(pid, cname)] = final
            if save_finals:
                Image.fromarray(final).save(
                    os.path.join(OUT, f"gpu_{pid}_{arm}_{cname}.png"))
        print(arm, pid, "input", mb.get("ssim_gt"),
              {k: v[-1]["ssim"] for k, v in comp_rows.items()}, flush=True)
    res = {c: {"agg": aggregate(r), "rows": r} for c, r in comp_rows.items()}
    return res, finals, round(time.time() - t0, 1)


def label(im, text):
    im = im.copy()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, len(text) * 7 + 10, 18], fill=(0, 0, 0))
    d.text((5, 4), text, fill=(255, 255, 0))
    return im


def make_media(best_arm, best_comp, apply_ego):
    scenes = ["town15_clear_frame_000010", "town15_clear_frame_000124",
              "town10_rain_frame_000064", "town10_rain_frame_000121",
              "town12_clear_frame_000034", "town12_cloudy_frame_000199"]
    tag = f"{best_arm}_{best_comp}"
    sheet = Image.new("RGB", (1152, 216 * len(scenes)))
    for i, pid in enumerate(scenes):
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        panels = [label(Image.fromarray(d["gt"]).resize((384, 216)), "GT"),
                  label(Image.fromarray(apply_ego(d["base_pre"])).resize((384, 216)),
                        "input O"),
                  label(Image.open(os.path.join(
                      OUT, f"gpu_{pid}_{best_arm}_{best_comp}.png")).convert("RGB")
                      .resize((384, 216)), tag)]
        for j, p in enumerate(panels):
            sheet.paste(p, (384 * j, 216 * i))
    contact = os.path.join(ROOT, f"gpu_media_{tag}_contact.jpg")
    sheet.save(contact, quality=88)
    frames = []
    fdir = os.path.join(ROOT, "gpu_pair_frames")
    os.makedirs(fdir, exist_ok=True)
    for idx in range(30, 80):
        pid = f"town10_disp_frame_{idx:06d}"
        path = os.path.join(OUT, f"gpu_{pid}_{best_arm}_{best_comp}.png")
        if not os.path.exists(path):
            continue
        gt = Image.fromarray(np.load(os.path.join(CACHE, pid + ".npz"))["gt"])
        pair = Image.new("RGB", (1024, 288))
        pair.paste(label(gt.resize((512, 288)), "GT"), (0, 0))
        pair.paste(label(Image.open(path).convert("RGB").resize((512, 288)), tag),
                   (512, 0))
        fp = os.path.join(fdir, f"gpu_pair_{idx:06d}.png")
        pair.save(fp)
        frames.append(fp)
    lst = os.path.join(ROOT, "gpu_frames.txt")
    with open(lst, "w") as f:
        for fr in frames:
            f.write(f"file '{fr}'\nduration 0.1\n")
        f.write(f"file '{frames[-1]}'\n")
    video = os.path.join(ROOT, f"gpu_media_{tag}_video.mp4")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-r", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    out = {}
    for p in (contact, video):
        data = open(p, "rb").read()
        out[os.path.basename(p)] = {"bytes": len(data),
                                    "sha256": hashlib.sha256(data).hexdigest()}
        print(os.path.basename(p), len(data), out[os.path.basename(p)]["sha256"],
              flush=True)
    out["disp_frames"] = len(frames)
    return out


def motion_disp(best_arm, best_comp, apply_ego):
    """Frame-diff magnitude vs GT on disp50 for best and for input O."""
    mags = {"best": [], "input": [], "gt": []}
    errs = {"best": [], "input": []}
    prev = {}
    for idx in range(30, 80):
        pid = f"town10_disp_frame_{idx:06d}"
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        imgs = {"gt": d["gt"].astype(np.float32),
                "input": apply_ego(d["base_pre"]).astype(np.float32),
                "best": np.asarray(Image.open(os.path.join(
                    OUT, f"gpu_{pid}_{best_arm}_{best_comp}.png")).convert("RGB")
                ).astype(np.float32)}
        if prev:
            gdiff = np.abs(imgs["gt"] - prev["gt"])
            mags["gt"].append(float(gdiff.mean()))
            for k in ("best", "input"):
                diff = np.abs(imgs[k] - prev[k])
                mags[k].append(float(diff.mean()))
                errs[k].append(float(np.abs(diff - gdiff).mean()))
        prev = imgs
    gt_mag = float(np.mean(mags["gt"]))
    return {k: {"ratio_vs_gt": round(float(np.mean(mags[k])) / gt_mag, 4),
                "diff_err_vs_gt": round(float(np.mean(errs[k])), 4)}
            for k in ("best", "input")}


def main():
    import torch
    from diffusers import FluxInpaintPipeline
    from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics
    t_start = time.time()
    pipe = FluxInpaintPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    summary = {"arms": {}, "order": list(ARMS),
               "prior": {"input_eval15": 0.6746,
                         "s07_feather48_a30_eval15": 0.6790,
                         "s015_blend50_eval15": 0.6775,
                         "s015_blend50_disp50": 0.6653,
                         "input_disp50": 0.6632, "gate_delta": 0.01}}
    spath = os.path.join(ROOT, "gpu_summary.json")

    def dump():
        summary["elapsed_s"] = round(time.time() - t_start, 1)
        summary["peak_vram_mib"] = round(
            torch.cuda.max_memory_allocated() / 1048576)
        json.dump(summary, open(spath, "w"), ensure_ascii=False, indent=1)

    for arm in ARMS:
        res, _, secs = run_arm(pipe, EVAL15, arm, apply_ego, metrics)
        summary["arms"][arm] = {
            "cfg": ARMS[arm], "eval15_seconds": secs,
            "composites": {c: v["agg"] for c, v in res.items()},
            "rows": {c: v["rows"] for c, v in res.items()}}
        print("ARM", arm, secs, "s",
              {c: v["agg"]["ssim"] for c, v in res.items()}, flush=True)
        dump()

    best = None
    for arm, info in summary["arms"].items():
        for cname, agg in info["composites"].items():
            if best is None or agg["ssim"] > best[2]:
                best = (arm, cname, agg["ssim"])
    summary["best_eval15"] = {"arm": best[0], "composite": best[1],
                              "ssim": best[2]}
    print("BEST_EVAL15", summary["best_eval15"], flush=True)
    dump()

    res, _, secs = run_arm(pipe, DISP, best[0], apply_ego, metrics,
                           only_composite=best[1])
    summary["disp50"] = {"arm": best[0], "composite": best[1],
                         "seconds": secs,
                         "agg": res[best[1]]["agg"],
                         "rows": res[best[1]]["rows"]}
    print("DISP50", summary["disp50"]["agg"], flush=True)
    summary["motion_disp50"] = motion_disp(best[0], best[1], apply_ego)
    summary["media"] = make_media(best[0], best[1], apply_ego)
    dump()
    print("GPU_NEXT_DONE best", summary["best_eval15"],
          "disp50", summary["disp50"]["agg"],
          "motion", summary["motion_disp50"], flush=True)


if __name__ == "__main__":
    main()
