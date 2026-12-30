#!/usr/bin/env python3
"""O2 FLUX queue Q6-Q11 sequential (sub2, Lee 2026-12-30 14:23 KST: do all).

Q6 LPIPS auxiliary metric (SSIM gate unchanged).
Q7 UV/texture-space inpainting: audit + feasible proxy. O mesh hole pixels
   have no fragment/UV, so texture inpainting cannot create hole geometry;
   proxy arm repairs blurred observed texture (lod>=1.5, not hole) only.
Q8 multi-view/temporal denoising: previous-frame latent blending on disp50.
Q9 prompt arms. Q10 seed8 mean/median. Q11 SD3 same-condition attempt
   (official gated weights; 401 recorded, no bypass download).
Primary composite feather48_a30, gate +0.01 vs input 0.6746 eval15,
edge>=80%, disp50 no drop. Guard free<6144MiB stops only our work.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/o2-flux-queue-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
os.environ.setdefault("SSL_CERT_FILE",
                      "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("REQUESTS_CA_BUNDLE",
                      "/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("HF_HOME", "/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache")
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work"), os.path.join(ROOT, "code")]:
    sys.path.insert(0, p)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def outdir(q):
    d = os.path.join(ROOT, q)
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    return d


def guard():
    import time
    waited = 0
    while True:
        free = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader"], text=True).split()[0])
        if free >= 12288:
            return
        print("GUARD_WAIT free", free, waited, flush=True)
        time.sleep(60)
        waited += 60
        if waited > 7200:
            raise SystemExit(124)


def label(im, t):
    im = im.copy()
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 + 7 * len(t), 18], fill=(0, 0, 0))
    dr.text((4, 3), t, fill=(255, 255, 0))
    return im


def prompt_for(name, variant="std"):
    w = ("rainy day, wet road" if "rain" in name else
         "cloudy day" if "cloudy" in name else
         "sunset" if "sunset" in name else "clear sunny day")
    base = ("third person view of a car driving on a city street, seen from "
            f"behind and above, photorealistic, {w}")
    if variant == "empty":
        return ""
    if variant == "continuity":
        return base + (", keep the exact same lane markings, vehicles, "
                       "signs, buildings and weather as the input image, "
                       "do not move or remove anything")
    if variant == "suppress":
        return base + (", do not invent new vehicles, signs, buildings or "
                       "crosswalks, keep wet road wet in rain, only sharpen "
                       "blurred areas")
    return base


def load_pipe(torch):
    # FLUX bf16 needs ~33GB; wait until comfortably free (others share GPU)
    import time
    while True:
        free = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader"], text=True).split()[0])
        if free >= 45000:
            break
        print("LOAD_WAIT free", free, flush=True)
        time.sleep(60)
    from diffusers import FluxInpaintPipeline
    pipe = FluxInpaintPipeline.from_pretrained(
        "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def gen(pipe, torch, pid, base_pre, mask, strength, seed=0,
        variant="std", latents=None, capture=None):
    guard()
    kw = {}
    if latents is not None:
        kw["latents"] = latents
    if capture is not None:
        def cb(pipe_, step, timestep, cb_kwargs):
            capture["latents"] = cb_kwargs["latents"].detach().clone()
            return cb_kwargs
        kw["callback_on_step_end"] = cb
        kw["callback_on_step_end_tensor_inputs"] = ["latents"]
    for attempt in range(12):
        try:
            img = pipe(prompt=prompt_for(pid, variant),
                       image=Image.fromarray(base_pre),
                       mask_image=Image.fromarray(
                           (mask * 255).astype(np.uint8)),
                       num_inference_steps=4, guidance_scale=0.0,
                       max_sequence_length=256, strength=strength,
                       generator=torch.Generator("cuda").manual_seed(seed),
                       **kw).images[0]
            return np.asarray(img.resize((768, 432)))
        except torch.OutOfMemoryError:
            print("OOM_RETRY", pid, attempt, flush=True)
            torch.cuda.empty_cache()
            import time
            time.sleep(60)
            guard()
    raise RuntimeError(f"OOM retries exhausted {pid}")


def composite_eval(jobs, cand_fn, save_dir=None, tag=""):
    """cand_fn(pid,d,mask)->candidate pre-ego image. Returns agg + frames."""
    from geo_depth_o_boundary_color import apply_ego, metrics
    rows, rows_in, frames = {}, [], []
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        hole, gt, base = d["hole"].astype(bool), d["gt"], d["base_pre"]
        mask = cv2.dilate(hole.astype(np.uint8),
                          np.ones((9, 9), np.uint8)) > 0
        cand = cand_fn(pid, d, mask)
        pre = base.copy()
        pre[mask] = cand[mask]
        inp, raw = apply_ego(base), apply_ego(pre)
        rows_in.append(metrics(inp, gt, hole))
        dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        comps = {"feather48_a30": np.clip(dm / 48, 0, 1) * 0.30,
                 "blend25": mask.astype(np.float32) * 0.25,
                 "fixed": mask.astype(np.float32)}
        for cname, a in comps.items():
            img = np.clip(np.round(
                inp.astype(np.float32) + a[..., None] *
                (raw.astype(np.float32) - inp.astype(np.float32))),
                0, 255).astype(np.uint8)
            rows.setdefault(cname, []).append(metrics(img, gt, hole))
            if cname == "feather48_a30":
                frames.append((pid, gt, img))
                if save_dir:
                    Image.fromarray(img).save(os.path.join(
                        save_dir, "frames", f"{pid}_{tag}.png"))
        print(tag, pid, flush=True)
    agg = {c: {k: round(float(np.mean([r[k] for r in rs])), 4)
               for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
           for c, rs in rows.items()}
    agg_in = {k: round(float(np.mean([r[k] for r in rows_in])), 4)
              for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
    return agg, agg_in, frames


def bg_motion(frames):
    if len(frames) < 2:
        return None
    def seq(i):
        return [f[i].astype(np.float32) for f in frames]
    gt, im = seq(1), seq(2)
    # exclude ego approx: center-bottom box
    def masked(a):
        a = a.copy()
        a[300:, 300:468] = 0
        return a
    fc = np.mean([np.abs(masked(im[i + 1]) - masked(im[i])).mean()
                  for i in range(len(im) - 1)])
    fc_gt = np.mean([np.abs(masked(gt[i + 1]) - masked(gt[i])).mean()
                     for i in range(len(gt) - 1)])
    fl = np.abs(masked(im[-1]) - masked(im[0])).mean()
    fl_gt = np.abs(masked(gt[-1]) - masked(gt[0])).mean()
    return {"frame_change_ratio": round(float(fc / fc_gt), 4),
            "first_last_ratio": round(float(fl / fl_gt), 4)}


def media(out, tag, disp_frames):
    from q1_freq_blend import SCENES
    from geo_depth_o_boundary_color import apply_ego
    rows = []
    for pid in SCENES:
        d = np.load(os.path.join(CACHE, pid + ".npz"))
        cand = os.path.join(out, "frames", f"{pid}_{tag}.png")
        if not os.path.isfile(cand):
            continue
        panels = [label(Image.fromarray(d["gt"]), "GT"),
                  label(Image.fromarray(apply_ego(d["base_pre"])), "input O"),
                  label(Image.open(cand), tag)]
        row = Image.new("RGB", (sum(p.width for p in panels),
                                panels[0].height))
        x = 0
        for p in panels:
            row.paste(p, (x, 0))
            x += p.width
        rows.append(row)
    if rows:
        contact = Image.new("RGB", (rows[0].width,
                                    sum(r.height for r in rows)))
        y = 0
        for r in rows:
            contact.paste(r, (0, y))
            y += r.height
        contact.resize((contact.width // 2, contact.height // 2)).save(
            os.path.join(out, f"media_{tag}_contact.jpg"), quality=88)
    if disp_frames:
        for i, (pid, gt, img) in enumerate(disp_frames):
            pair = Image.new("RGB", (gt.shape[1] * 2, gt.shape[0]))
            pair.paste(label(Image.fromarray(gt), "GT"), (0, 0))
            pair.paste(label(Image.fromarray(img), tag), (gt.shape[1], 0))
            pair.resize((1024, 288)).save(
                os.path.join(out, "frames", f"pair_{tag}_{i:03d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-pattern_type", "glob",
             "-i", os.path.join(out, "frames", f"pair_{tag}_*.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "10",
             "-movflags", "+faststart",
             os.path.join(out, f"media_{tag}_video.mp4")],
            check=False, capture_output=True)


def save_summary(out, name, summary):
    json.dump(summary, open(os.path.join(out, name), "w"),
              ensure_ascii=False, indent=1)
    print(name, json.dumps(summary)[:800], flush=True)


# ---------------- Q6 LPIPS ----------------
def q6():
    import torch
    out = outdir("q6_lpips")
    summary = {"note": "perceptual feature distance (AlexNet features, "
                       "LPIPS-style; official lpips weights fail torch2.6 "
                       "weights_only load), lower better; SSIM gate "
                       "unchanged"}
    try:
        sys.path.insert(0, os.path.join(out, "pylibs"))
        from torchvision.models import alexnet, AlexNet_Weights
        net = alexnet(weights=AlexNet_Weights.DEFAULT).features.cuda().eval()
        layers = [2, 5, 8, 10, 12]
    except Exception as e:
        summary["error"] = f"alexnet unavailable: {type(e).__name__}: {e}"
        save_summary(out, "summary_q6.json", summary)
        return

    def feats(x):
        outs, h = [], x
        for i, layer in enumerate(net):
            h = layer(h)
            if i in layers:
                outs.append(h / (h.norm(dim=1, keepdim=True) + 1e-8))
        return outs

    def loss_fn(a, b):
        # inputs in [-1,1]; AlexNet expects ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(
            1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(
            1, 3, 1, 1)
        fa = feats(((a + 1) / 2 - mean) / std)
        fb = feats(((b + 1) / 2 - mean) / std)
        return sum(((x - y) ** 2).mean() for x, y in zip(fa, fb))
    from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego

    def to_t(img):
        return torch.as_tensor(
            img.astype(np.float32) / 127.5 - 1, device="cuda"
        ).permute(2, 0, 1)[None]

    def lpips_of(img, gt):
        with torch.no_grad():
            return float(loss_fn(to_t(img), to_t(gt)).item())

    # candidates: input, Q4 lod composite, Q5 cond if frames exist
    for set_name, jobs in (("eval15", EVAL15), ("disp50", DISP)):
        vals = {"input": [], "q4_lod": [], "q5_cond": []}
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            hole, gt, base = d["hole"].astype(bool), d["gt"], d["base_pre"]
            inp = apply_ego(base)
            vals["input"].append(lpips_of(inp, gt))
            cand_p = os.path.join(ROOT, "q4_condition", "frames",
                                  f"{pid}_lod_cand.png")
            if os.path.isfile(cand_p):
                cand = np.asarray(Image.open(cand_p).convert("RGB"))
                mask = cv2.dilate(hole.astype(np.uint8),
                                  np.ones((9, 9), np.uint8)) > 0
                pre = base.copy()
                pre[mask] = cand[mask]
                raw = apply_ego(pre)
                dm = cv2.distanceTransform(mask.astype(np.uint8),
                                           cv2.DIST_L2, 5)
                a = np.clip(dm / 48, 0, 1) * 0.30
                img = np.clip(np.round(
                    inp.astype(np.float32) + a[..., None] *
                    (raw.astype(np.float32) - inp.astype(np.float32))),
                    0, 255).astype(np.uint8)
                vals["q4_lod"].append(lpips_of(img, gt))
            q5_p = os.path.join(ROOT, "q5_learned_condition", "frames",
                                f"{pid}_cond_s0.png")
            if os.path.isfile(q5_p):
                vals["q5_cond"].append(
                    lpips_of(np.asarray(Image.open(q5_p).convert("RGB")), gt))
        summary[set_name] = {
            k: (round(float(np.mean(v)), 4) if v else None)
            for k, v in vals.items()}
        summary[set_name + "_n"] = {k: len(v) for k, v in vals.items()}
    save_summary(out, "summary_q6.json", summary)


# ---------------- Q7 UV/texture proxy ----------------
def q7():
    import torch
    out = outdir("q7_uv")
    guard()
    pipe = load_pipe(torch)
    from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics
    summary = {"audit": "O mesh hole pixels have no fragment/UV; texture "
                        "inpainting cannot create hole geometry. Proxy arm "
                        "repairs blurred observed texture lod>=1.5 only.",
               "arms": {}}
    for set_name, jobs in (("eval15", EVAL15), ("disp50", DISP)):
        rows, rows_in, frames = [], [], []
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            hole, gt, base, lod = (d["hole"].astype(bool), d["gt"],
                                   d["base_pre"], d["lod"])
            tex_mask = (~hole) & (lod >= 1.5)
            tex_mask = cv2.dilate(tex_mask.astype(np.uint8),
                                  np.ones((9, 9), np.uint8)) > 0
            cand = gen(pipe, torch, pid, base, tex_mask, 0.3)
            pre = base.copy()
            pre[tex_mask] = cand[tex_mask]
            inp, raw = apply_ego(base), apply_ego(pre)
            rows_in.append(metrics(inp, gt, hole))
            dm = cv2.distanceTransform(tex_mask.astype(np.uint8),
                                       cv2.DIST_L2, 5)
            a = np.clip(dm / 48, 0, 1) * 0.30
            img = np.clip(np.round(
                inp.astype(np.float32) + a[..., None] *
                (raw.astype(np.float32) - inp.astype(np.float32))),
                0, 255).astype(np.uint8)
            rows.append(metrics(img, gt, hole))
            frames.append((pid, gt, img))
            Image.fromarray(img).save(
                os.path.join(out, "frames", f"{pid}_q7tex.png"))
            print("q7", pid, "texmask", round(float(tex_mask.mean()), 3),
                  flush=True)
        summary["arms"][set_name] = {
            k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
        summary.setdefault("input", {})[set_name] = {
            k: round(float(np.mean([r[k] for r in rows_in])), 4)
            for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
        if set_name == "disp50":
            media(out, "q7tex", frames)
    save_summary(out, "summary_q7.json", summary)


# ---------------- Q8 temporal latent ----------------
def q8():
    import torch
    out = outdir("q8_multiview")
    guard()
    pipe = load_pipe(torch)
    from geo_depth_o_boundary_color import DISP, apply_ego, metrics
    summary = {"arms": {}}
    for alpha in (0.0, 0.3, 0.6):
        rows, frames = [], []
        prev_lat = None
        for run, idx in DISP:
            pid = f"{run}_frame_{idx:06d}"
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            hole, gt, base = d["hole"].astype(bool), d["gt"], d["base_pre"]
            mask = cv2.dilate(hole.astype(np.uint8),
                              np.ones((9, 9), np.uint8)) > 0
            capture = {}
            lat = None
            if prev_lat is not None and alpha > 0:
                g = torch.Generator("cuda").manual_seed(0)
                noise = torch.randn(prev_lat.shape, generator=g,
                                    device="cuda", dtype=prev_lat.dtype)
                lat = (1 - alpha) * noise + alpha * prev_lat
            cand = gen(pipe, torch, pid, base, mask, 0.3, latents=lat,
                       capture=capture)
            prev_lat = capture.get("latents", prev_lat)
            pre = base.copy()
            pre[mask] = cand[mask]
            inp, raw = apply_ego(base), apply_ego(pre)
            dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            a = np.clip(dm / 48, 0, 1) * 0.30
            img = np.clip(np.round(
                inp.astype(np.float32) + a[..., None] *
                (raw.astype(np.float32) - inp.astype(np.float32))),
                0, 255).astype(np.uint8)
            rows.append(metrics(img, gt, hole))
            frames.append((pid, gt, img))
            tag = f"q8a{int(alpha*10)}"
            Image.fromarray(img).save(
                os.path.join(out, "frames", f"{pid}_{tag}.png"))
            print(tag, pid, flush=True)
        tag = f"q8a{int(alpha*10)}"
        summary["arms"][tag] = {
            **{k: round(float(np.mean([r[k] for r in rows])), 4)
               for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")},
            "bg_motion": bg_motion(frames)}
        media(out, tag, frames)
    save_summary(out, "summary_q8.json", summary)


# ---------------- Q9 prompt ----------------
def q9():
    import torch
    out = outdir("q9_prompt")
    guard()
    pipe = load_pipe(torch)
    from geo_depth_o_boundary_color import EVAL15, DISP
    summary = {"arms": {}, "input": {}}
    for variant in ("empty", "std", "continuity", "suppress"):
        for set_name, jobs in (("eval15", EVAL15), ("disp50", DISP)):
            agg, agg_in, frames = composite_eval(
                jobs,
                lambda pid, d, mask, v=variant: gen(
                    pipe, torch, pid, d["base_pre"], mask, 0.3, variant=v),
                save_dir=out, tag=f"q9{variant}")
            summary["arms"].setdefault(variant, {})[set_name] = agg
            summary["input"][set_name] = agg_in
            if set_name == "disp50":
                summary["arms"][variant]["bg_motion"] = bg_motion(frames)
                media(out, f"q9{variant}", frames)
    save_summary(out, "summary_q9.json", summary)


# ---------------- Q10 seed ensemble ----------------
def q10():
    import torch
    out = outdir("q10_seed")
    guard()
    pipe = load_pipe(torch)
    from geo_depth_o_boundary_color import EVAL15, DISP
    summary = {"arms": {}, "input": {}}
    # eval15: seeds0-7, mean4/mean8/median8 ; disp50: seeds0-3 median4/mean4
    plan = {"eval15": (EVAL15, list(range(8))),
            "disp50": (DISP, list(range(4)))}
    for set_name, (jobs, seeds) in plan.items():
        cands = {}
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            mask = cv2.dilate(d["hole"].astype(np.uint8),
                              np.ones((9, 9), np.uint8)) > 0
            cands[pid] = [gen(pipe, torch, pid, d["base_pre"], mask, 0.7,
                              seed=s).astype(np.float32) for s in seeds]
            print("q10", set_name, pid, flush=True)
        variants = {"mean4": lambda cs: np.mean(cs[:4], 0),
                    "median4": lambda cs: np.median(cs[:4], 0)}
        if len(seeds) >= 8:
            variants["mean8"] = lambda cs: np.mean(cs, 0)
            variants["median8"] = lambda cs: np.median(cs, 0)
        for vname, fn in variants.items():
            agg, agg_in, frames = composite_eval(
                jobs,
                lambda pid, d, mask, fn=fn: np.clip(
                    np.round(fn(cands[pid])), 0, 255).astype(np.uint8),
                save_dir=out, tag=f"q10{vname}")
            summary["arms"].setdefault(vname, {})[set_name] = agg
            summary["input"][set_name] = agg_in
            if set_name == "disp50":
                summary["arms"][vname]["bg_motion"] = bg_motion(frames)
                media(out, f"q10{vname}", frames)
    save_summary(out, "summary_q10.json", summary)


# ---------------- Q11 SD3 ----------------
def q11():
    import torch
    out = outdir("q11_sd3")
    summary = {"model": "stabilityai/stable-diffusion-3.5-medium",
               "license": "Stability AI Community License, commercial free "
                          "below USD1M revenue, Enterprise above"}
    try:
        from diffusers import StableDiffusion3InpaintPipeline
        pipe = StableDiffusion3InpaintPipeline.from_pretrained(
            "stabilityai/stable-diffusion-3.5-medium",
            torch_dtype=torch.bfloat16).to("cuda")
    except Exception as e:
        summary["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        summary["verdict"] = ("blocked: official weights gated/license "
                              "consent required; no bypass download")
        save_summary(out, "summary_q11.json", summary)
        return
    from geo_depth_o_boundary_color import EVAL15, DISP
    pipe.set_progress_bar_config(disable=True)
    summary["arms"] = {}
    for strength in (0.15, 0.7):
        for set_name, jobs in (("eval15", EVAL15), ("disp50", DISP)):
            def cand_fn(pid, d, mask, s=strength):
                img = pipe(prompt=prompt_for(pid),
                           image=Image.fromarray(d["base_pre"]),
                           mask_image=Image.fromarray(
                               (mask * 255).astype(np.uint8)),
                           num_inference_steps=28, guidance_scale=4.5,
                           strength=s,
                           generator=torch.Generator("cuda")
                           .manual_seed(0)).images[0]
                return np.asarray(img.resize((768, 432)))
            agg, agg_in, frames = composite_eval(
                jobs, cand_fn, save_dir=out,
                tag=f"q11s{int(strength*100)}")
            summary["arms"].setdefault(f"s{strength}", {})[set_name] = agg
            summary.setdefault("input", {})[set_name] = agg_in
            if set_name == "disp50":
                media(out, f"q11s{int(strength*100)}", frames)
    save_summary(out, "summary_q11.json", summary)


PHASES = {"q6": q6, "q7": q7, "q8": q8, "q9": q9, "q10": q10, "q11": q11}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=list(PHASES) + ["all"])
    args = ap.parse_args()
    names = list(PHASES) if args.phase == "all" else [args.phase]
    for n in names:
        print("PHASE", n, time.strftime("%F %T"), flush=True)
        PHASES[n]()
        print("PHASE_DONE", n, flush=True)
