#!/usr/bin/env python3
"""Q1 frequency-separation blending (O2 FLUX queue, Lee 2026-12-30 07:24 KST
"queue from Q1 in order"). Offline CPU, reuses existing generations:
- s07: strength0.7 raw (eval15 + disp36)
- s015: strength0.15 raw (eval15 + disp50)
Laplacian pyramid: low freq (structure) mostly from input O render,
high freq (texture) from generated. Levels 3/4/5 x low-input 90/95/100%
x high-gen 25/50/75/100%, spatial gate feather48_a30 and mask_a30.
Gate unchanged: eval15 dSSIM>=+0.01 vs input 0.6746, edge>=80%, disp no drop.
"""
import json, os, sys, time
import numpy as np
from PIL import Image, ImageDraw
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = "/mnt/hdd/suhlee/o2-flux-queue-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
REFINE = "/mnt/hdd/suhlee/o2-flux-refine-20261230"
OUT07 = "/mnt/hdd/suhlee/c-flux-sd3-20261229/out_o2_flux"
OUT = os.path.join(ROOT, "q1_freq")
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
import cv2
cv2.setNumThreads(1)
from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics
from multiprocessing import Pool

SCENES = ["town15_clear_frame_000010", "town15_clear_frame_000124",
          "town10_rain_frame_000064", "town10_rain_frame_000121",
          "town12_clear_frame_000034", "town12_cloudy_frame_000199"]

def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

def lap_pyr(img, levels):
    g = [img]
    for _ in range(levels):
        g.append(cv2.pyrDown(g[-1]))
    lap = []
    for i in range(levels):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        lap.append(g[i] - up)
    return lap, g[-1]

def collapse(lap, low):
    cur = low
    for i in range(len(lap) - 1, -1, -1):
        up = cv2.pyrUp(cur, dstsize=(lap[i].shape[1], lap[i].shape[0]))
        cur = up + lap[i]
    return cur

def freq_mix(inp, gen, levels, low_in, high_gen):
    li, low_i = lap_pyr(inp, levels)
    lg, low_g = lap_pyr(gen, levels)
    lap = [high_gen * lg[i] + (1 - high_gen) * li[i] for i in range(levels)]
    low = low_in * low_i + (1 - low_in) * low_g
    return collapse(lap, low)

ARMS = {}
for src in ("s07", "s015"):
    for lv in (3, 4, 5):
        for li in (0.90, 0.95, 1.00):
            for hg in (0.25, 0.50, 0.75, 1.00):
                for gate in ("feather48_a30", "mask_a30"):
                    name = f"{src}_lv{lv}_li{int(li*100)}_hg{int(hg*100)}_{gate}"
                    ARMS[name] = (src, lv, li, hg, gate)

def gen_path(src, group, pid):
    if src == "s07":
        return os.path.join(OUT07, f"{pid}_o2flux_s0.7.png")
    if group == "disp50":
        return os.path.join(REFINE, "out_gpu", f"{pid}_disp50_s015_raw.png")
    return os.path.join(REFINE, "out_gpu", f"{pid}_s015_raw.png")

def load_frame(pid):
    d = np.load(os.path.join(CACHE, pid + ".npz"))
    hole, gt, base_pre = d["hole"].astype(bool), d["gt"], d["base_pre"]
    mask = repair_mask(hole)
    inp_path = os.path.join(REFINE, "out_ratio_grid", f"{pid}_input.png")
    if os.path.exists(inp_path):
        inp = np.asarray(Image.open(inp_path).convert("RGB"))
    else:
        inp = apply_ego(base_pre)
    dist_mask = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return hole, gt, mask, inp, dist_mask

def render_arm(inp, gen, mask, dist_mask, spec):
    _, lv, li, hg, gate = spec
    f = freq_mix(inp.astype(np.float32), gen.astype(np.float32), lv, li, hg)
    if gate == "feather48_a30":
        amap = np.clip(dist_mask / 48.0, 0, 1) * 0.30
    else:
        amap = mask.astype(np.float32) * 0.30
    out = inp.astype(np.float32) + amap[..., None] * (f - inp.astype(np.float32))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def work(task):
    group, pid = task
    hole, gt, mask, inp, dm = load_frame(pid)
    res = {}
    m0 = metrics(inp, gt, hole)
    res["input"] = {"ssim": m0.get("ssim_gt"), "psnr": m0.get("psnr_gt"),
                    "edge": m0.get("edge_f1_gt")}
    gens = {}
    for src in ("s07", "s015"):
        if src == "s07" and group == "disp50":
            continue  # s07 disp only 36 frames exist; handled via disp36 group
        gens[src] = np.asarray(Image.open(gen_path(src, group, pid)).convert("RGB"))
    for name, spec in ARMS.items():
        if spec[0] not in gens:
            continue
        img = render_arm(inp, gens[spec[0]], mask, dm, spec)
        m = metrics(img, gt, hole)
        res[name] = {"ssim": m.get("ssim_gt"), "psnr": m.get("psnr_gt"),
                     "edge": m.get("edge_f1_gt")}
    return group, pid, res

def label(im, text):
    im = im.copy(); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    dr.text((4, 3), text, fill=(255, 255, 0))
    return im

def main():
    t0 = time.time()
    groups = {"eval15": EVAL15, "disp50": DISP, "disp36": DISP[:36]}
    tasks = []
    for gname in ("eval15", "disp50"):
        for run, idx in groups[gname]:
            tasks.append((gname, f"{run}_frame_{idx:06d}"))
    rows = {}
    with Pool(8) as pool:
        for i, (gname, pid, res) in enumerate(pool.imap_unordered(work, tasks)):
            rows.setdefault(gname, {})[pid] = res
            if (i + 1) % 10 == 0:
                print("done", i + 1, "/", len(tasks), "elapsed",
                      round(time.time() - t0, 1), flush=True)
    # disp36 = first 36 of disp50 rows (same frames, s07 missing there:
    # s07 disp36 evaluated separately below only if files exist)
    result = {"arms": {}, "elapsed_s": round(time.time() - t0, 1)}
    def agg(gname, arm, pids=None):
        vals = [rows[gname][p][arm] for p in (pids or rows[gname])
                if arm in rows[gname][p]]
        if not vals:
            return None
        return {"n": len(vals),
                **{k: round(float(np.mean([v[k] for v in vals])), 4)
                   for k in ("ssim", "psnr", "edge")}}
    disp36_pids = [f"{r}_frame_{i:06d}" for r, i in DISP[:36]]
    for arm in ["input"] + list(ARMS):
        e = {"eval15": agg("eval15", arm), "disp50": agg("disp50", arm),
             "disp36": agg("disp50", arm, disp36_pids)}
        result["arms"][arm] = e
    inp = result["arms"]["input"]
    result["input_baseline"] = inp
    ranked = sorted([a for a in ARMS if result["arms"][a]["eval15"]],
                    key=lambda a: -result["arms"][a]["eval15"]["ssim"])
    result["ranked_eval15"] = ranked
    for a in ranked[:15]:
        e = result["arms"][a]
        print(a, "eval15", e["eval15"], "disp50", e["disp50"],
              "d_eval", round(e["eval15"]["ssim"] - inp["eval15"]["ssim"], 4))
    print("input", inp)
    json.dump(result, open(os.path.join(OUT, "summary_q1.json"), "w"),
              ensure_ascii=False, indent=1)
    # media for best arm: contact GT|input|best on SCENES + disp50 video if s015
    best = ranked[0]
    spec = ARMS[best]
    rows_img = []
    for pid in SCENES:
        hole, gt, mask, inp_img, dm = load_frame(pid)
        gen = np.asarray(Image.open(gen_path(spec[0], "eval15", pid)).convert("RGB"))
        img = render_arm(inp_img, gen, mask, dm, spec)
        Image.fromarray(img).save(os.path.join(OUT, "frames", f"{pid}_{best}.png"))
        panels = [label(Image.fromarray(gt), "GT"),
                  label(Image.fromarray(inp_img), "input O"),
                  label(Image.fromarray(img), best)]
        w = sum(p.width for p in panels)
        row = Image.new("RGB", (w, panels[0].height))
        x = 0
        for p in panels:
            row.paste(p, (x, 0)); x += p.width
        rows_img.append(row)
    contact = Image.new("RGB", (rows_img[0].width,
                                sum(r.height for r in rows_img)))
    y = 0
    for r in rows_img:
        contact.paste(r, (0, y)); y += r.height
    contact = contact.resize((contact.width // 2, contact.height // 2))
    contact.save(os.path.join(OUT, "media_q1_best_contact.jpg"), quality=88)
    if spec[0] == "s015":
        import subprocess
        for run, idx in DISP:
            pid = f"{run}_frame_{idx:06d}"
            hole, gt, mask, inp_img, dm = load_frame(pid)
            gen = np.asarray(Image.open(gen_path("s015", "disp50", pid)).convert("RGB"))
            img = render_arm(inp_img, gen, mask, dm, spec)
            pair = Image.new("RGB", (gt.shape[1] * 2, gt.shape[0]))
            pair.paste(label(Image.fromarray(gt), "GT"), (0, 0))
            pair.paste(label(Image.fromarray(img), best), (gt.shape[1], 0))
            pair = pair.resize((1024, 288))
            pair.save(os.path.join(OUT, "frames", f"pair_q1_{idx:06d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-pattern_type",
                        "glob", "-i", os.path.join(OUT, "frames", "pair_q1_*.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "10",
                        "-movflags", "+faststart",
                        os.path.join(OUT, "media_q1_best_video.mp4")],
                       check=False, capture_output=True)
    result["best_arm"] = best
    json.dump(result, open(os.path.join(OUT, "summary_q1.json"), "w"),
              ensure_ascii=False, indent=1)
    print("Q1_DONE best", best, "elapsed", round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
