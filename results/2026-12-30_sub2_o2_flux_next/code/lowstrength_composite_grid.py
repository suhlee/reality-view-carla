#!/usr/bin/env python3
"""O2 FLUX follow-up 1: best composites on low-strength direct generations.

Depth-sensor mode (fisheye4+depth, no semantic GT, Model3 ego rear8m/up5m).
Reuses saved raw candidates in out_gpu (no GPU inference):
  s015          strength0.15, eval15 + disp50 (only arm with disp cand)
  s03, s05      strength0.3/0.5, eval15 only
  prompt_s0.3   continuity prompt strength0.3, eval15 only
  steps8_s0.3   steps8 strength0.3, eval15 only
Composite = input_O + alpha_map * (fin_raw - input_O), where fin_raw is the
saved mask-composite final (apply_ego after mask replace). Alpha maps are
zero outside the repair mask, and ego compositing is linear in the
background, so this equals pre-ego blending then apply_ego up to rounding.
Validated against saved s015 blend50/feather16/raw aggregates before grid.
Grid: mask/hole alpha, feather/holefeather width x alpha (incl. prior best
feather48_a30, holefeather32_a30), twozone, distance-ramp powers.
Metrics SSIM/PSNR/edge/hole_psnr (same metrics() as prior arms) on eval15,
disp50 and disp36 subset; background motion for selected s015 arms.
CPU only, run under nice. No deletions.
"""
import json, os, sys, time, hashlib, subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw
from multiprocessing import Pool

ROOT = "/mnt/hdd/suhlee/o2-flux-refine-20261230"
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT = os.path.join(ROOT, "out_next_lowstrength")
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
import cv2
cv2.setNumThreads(1)
from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics

ARMS = {  # arm -> (fin filename tag, groups)
    "s015": ("s015", ["eval15", "disp50"]),
    "s03": ("s03", ["eval15"]),
    "s05": ("s05", ["eval15"]),
    "prompt_s0.3": ("prompt_s0.3", ["eval15"]),
    "steps8_s0.3": ("steps8_s0.3", ["eval15"]),
}
GROUPS = {"eval15": EVAL15, "disp50": DISP}
SCENES = ["town15_clear_frame_000010", "town15_clear_frame_000124",
          "town10_rain_frame_000064", "town10_rain_frame_000121",
          "town12_clear_frame_000034", "town12_cloudy_frame_000199"]

# spec: name -> (kind, params); alpha = a * ramp(kind, params)
SPECS = {"input": ("input", {})}
for a in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    SPECS[f"mask_a{int(round(a*100)):02d}"] = ("mask", {"a": a})
    SPECS[f"hole_a{int(round(a*100)):02d}"] = ("hole", {"a": a})
for w in (8, 16, 24, 32, 48, 64, 96):
    for a in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        SPECS[f"feather{w}_a{int(round(a*100)):02d}"] = ("feather", {"w": w, "a": a})
        SPECS[f"holefeather{w}_a{int(round(a*100)):02d}"] = ("holefeather", {"w": w, "a": a})
for ah in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
    for ar in (0.05, 0.10, 0.20):
        SPECS[f"twozone_h{int(round(ah*100)):02d}_r{int(round(ar*100)):02d}"] = \
            ("twozone", {"ah": ah, "ar": ar})
for w in (32, 48):
    for pw in (0.5, 2.0):
        for a in (0.3, 0.5, 0.8):
            SPECS[f"feather{w}pow{pw}_a{int(round(a*100)):02d}"] = \
                ("featherpow", {"w": w, "a": a, "p": pw})
            SPECS[f"holefeather{w}pow{pw}_a{int(round(a*100)):02d}"] = \
                ("holefeatherpow", {"w": w, "a": a, "p": pw})


def repair_mask(hole):
    return cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def ramp(kind, prm, hole, mask, dist_mask, dist_hole):
    """Unit-alpha map; final alpha = a * ramp (twozone handled separately)."""
    if kind == "mask":
        return mask.astype(np.float32)
    if kind == "hole":
        return hole.astype(np.float32)
    if kind == "feather":
        return np.clip(dist_mask / prm["w"], 0, 1).astype(np.float32)
    if kind == "holefeather":
        return np.clip(dist_hole / prm["w"], 0, 1).astype(np.float32)
    if kind == "featherpow":
        return (np.clip(dist_mask / prm["w"], 0, 1) ** prm["p"]).astype(np.float32)
    if kind == "holefeatherpow":
        return (np.clip(dist_hole / prm["w"], 0, 1) ** prm["p"]).astype(np.float32)
    raise ValueError(kind)


def alpha_map(spec, hole, mask, dist_mask, dist_hole):
    kind, prm = spec
    if kind == "input":
        return None
    if kind == "twozone":
        ring = mask & ~hole
        return (hole * prm["ah"] + ring * prm["ar"]).astype(np.float32)
    return ramp(kind, prm, hole, mask, dist_mask, dist_hole) * prm["a"]


def render(inp, fin, amap):
    if amap is None:
        return inp
    out = inp.astype(np.float32) + amap[..., None] * \
        (fin.astype(np.float32) - inp.astype(np.float32))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def load_frame(pid):
    d = np.load(os.path.join(CACHE, pid + ".npz"))
    hole, gt, base_pre = d["hole"].astype(bool), d["gt"], d["base_pre"]
    mask = repair_mask(hole)
    inp_path = os.path.join(ROOT, "out_ratio_grid", f"{pid}_input.png")
    if os.path.exists(inp_path):
        inp = np.asarray(Image.open(inp_path).convert("RGB"))
    else:  # disp frames 66-79: input O not saved before; render ego on CPU
        inp = apply_ego(base_pre)
        Image.fromarray(inp).save(os.path.join(OUT, "frames", f"{pid}_input.png"))
    dist_mask = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist_hole = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 5)
    return hole, gt, mask, inp, dist_mask, dist_hole


def fin_path(arm, group, pid):
    tag = ARMS[arm][0]
    if group == "disp50":
        return os.path.join(ROOT, "out_gpu", f"{pid}_disp50_{tag}_raw.png")
    return os.path.join(ROOT, "out_gpu", f"{pid}_{tag}_raw.png")


def work(task):
    arm, group, pid = task
    hole, gt, mask, inp, dm, dh = load_frame(pid)
    fin = np.asarray(Image.open(fin_path(arm, group, pid)).convert("RGB"))
    rows = {}
    for name, spec in SPECS.items():
        img = render(inp, fin, alpha_map(spec, hole, mask, dm, dh))
        m = metrics(img, gt, hole)
        rows[name] = {"ssim": m.get("ssim_gt"), "psnr": m.get("psnr_gt"),
                      "edge": m.get("edge_f1_gt"), "hole_psnr": m.get("hole_psnr")}
    return arm, group, pid, rows


def agg(rows):
    out = {"n": len(rows)}
    for k in ("ssim", "psnr", "edge", "hole_psnr"):
        out[k] = round(float(np.mean([r[k] for r in rows])), 4)
    return out


def validate():
    """Reproduce saved s015 blend50/feather16/raw eval15 aggregates."""
    known = {"mask_a50": 0.6775, "feather16_a100": None, "mask_a100": 0.6661}
    summ = json.load(open(os.path.join(ROOT, "out_gpu", "summary_gpu.json")))
    comp = summ["arms"]["s015"]["composites"]
    known = {"mask_a50": comp["blend50"]["ssim"],
             "feather16_a100": comp["feather16"]["ssim"],
             "mask_a100": comp["raw"]["ssim"]}
    vals = {k: [] for k in known}
    outside = []
    for run, idx in EVAL15:
        pid = f"{run}_frame_{idx:06d}"
        hole, gt, mask, inp, dm, dh = load_frame(pid)
        fin = np.asarray(Image.open(fin_path("s015", "eval15", pid)).convert("RGB"))
        outside.append(float(np.abs(fin.astype(int) - inp.astype(int))[~mask].max()))
        for name in known:
            img = render(inp, fin, alpha_map(SPECS[name], hole, mask, dm, dh))
            vals[name].append(metrics(img, gt, hole)["ssim_gt"])
    res = {k: {"recomputed": round(float(np.mean(v)), 4), "known": known[k],
               "diff": round(float(np.mean(v)) - known[k], 4)}
           for k, v in vals.items()}
    res["max_abs_diff_outside_mask"] = max(outside)
    print("VALIDATE", json.dumps(res), flush=True)
    if any(abs(res[k]["diff"]) > 0.001 for k in known):
        raise SystemExit("validation mismatch, aborting grid")
    return res


def motion_for(spec_names):
    """Background motion on disp50 sequence (and disp36 subset), s015."""
    prev = {n: None for n in spec_names}
    prev_gt = None
    mags = {n: [] for n in spec_names}
    errs = {n: [] for n in spec_names}
    mags36 = {n: [] for n in spec_names}
    errs36 = {n: [] for n in spec_names}
    gt_mags, gt_mags36 = [], []
    for i, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        hole, gt, mask, inp, dm, dh = load_frame(pid)
        fin = np.asarray(Image.open(fin_path("s015", "disp50", pid)).convert("RGB"))
        gt_f = gt.astype(np.float32)
        gt_diff = None
        if prev_gt is not None:
            gt_diff = np.abs(gt_f - prev_gt)
            gt_mags.append(float(gt_diff.mean()))
            if i < 36:
                gt_mags36.append(float(gt_diff.mean()))
        for name in spec_names:
            img = render(inp, fin, alpha_map(SPECS[name], hole, mask, dm, dh))
            f = img.astype(np.float32)
            if prev[name] is not None and gt_diff is not None:
                diff = np.abs(f - prev[name])
                mags[name].append(float(diff.mean()))
                errs[name].append(float(np.abs(diff - gt_diff).mean()))
                if i < 36:
                    mags36[name].append(float(diff.mean()))
                    errs36[name].append(float(np.abs(diff - gt_diff).mean()))
            prev[name] = f
        prev_gt = gt_f
    out = {}
    for name in spec_names:
        out[name] = {
            "disp50": {"ratio_vs_gt": round(float(np.mean(mags[name])) / float(np.mean(gt_mags)), 4),
                       "diff_err_vs_gt": round(float(np.mean(errs[name])), 4), "n_diff": len(mags[name])},
            "disp36": {"ratio_vs_gt": round(float(np.mean(mags36[name])) / float(np.mean(gt_mags36)), 4),
                       "diff_err_vs_gt": round(float(np.mean(errs36[name])), 4), "n_diff": len(mags36[name])}}
    out["_gt_diff_mag"] = {"disp50": round(float(np.mean(gt_mags)), 4),
                           "disp36": round(float(np.mean(gt_mags36)), 4)}
    return out


def save_frames(arm, spec_name, groups):
    for group in groups:
        for run, idx in GROUPS[group]:
            pid = f"{run}_frame_{idx:06d}"
            hole, gt, mask, inp, dm, dh = load_frame(pid)
            fin = np.asarray(Image.open(fin_path(arm, group, pid)).convert("RGB"))
            img = render(inp, fin, alpha_map(SPECS[spec_name], hole, mask, dm, dh))
            Image.fromarray(img).save(os.path.join(
                OUT, "frames", f"{pid}_{arm}_{spec_name}.png"))
            Image.fromarray(gt).save(os.path.join(OUT, "frames", f"{pid}_gt.png"))
            Image.fromarray(inp).save(os.path.join(OUT, "frames", f"{pid}_input.png"))


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, len(text) * 7 + 10, 18], fill=(0, 0, 0))
    d.text((5, 4), text, fill=(255, 255, 0))
    return im


def make_media(arm, spec_name, prefix):
    sheet = Image.new("RGB", (1152, 216 * len(SCENES)))
    for i, pid in enumerate(SCENES):
        panels = [
            label(Image.open(os.path.join(OUT, "frames", f"{pid}_gt.png"))
                  .convert("RGB").resize((384, 216)), "GT"),
            label(Image.open(os.path.join(OUT, "frames", f"{pid}_input.png"))
                  .convert("RGB").resize((384, 216)), "input O"),
            label(Image.open(os.path.join(
                OUT, "frames", f"{pid}_{arm}_{spec_name}.png"))
                .convert("RGB").resize((384, 216)), f"{arm} {spec_name}")]
        for j, p in enumerate(panels):
            sheet.paste(p, (384 * j, 216 * i))
    contact = os.path.join(OUT, f"media_{prefix}_contact.jpg")
    sheet.save(contact, quality=88)
    frames = []
    for run, idx in DISP:
        pid = f"{run}_frame_{idx:06d}"
        pair = Image.new("RGB", (1024, 288))
        pair.paste(label(Image.open(os.path.join(OUT, "frames", f"{pid}_gt.png"))
                         .convert("RGB").resize((512, 288)), "GT"), (0, 0))
        pair.paste(label(Image.open(os.path.join(
            OUT, "frames", f"{pid}_{arm}_{spec_name}.png"))
            .convert("RGB").resize((512, 288)), f"{arm} {spec_name}"), (512, 0))
        fp = os.path.join(OUT, "frames", f"pair_{prefix}_{idx:06d}.png")
        pair.save(fp)
        frames.append(fp)
    lst = f"/tmp/{prefix}_frames.txt"
    with open(lst, "w") as f:
        for fr in frames:
            f.write(f"file '{fr}'\nduration 0.1\n")
        f.write(f"file '{frames[-1]}'\n")
    video = os.path.join(OUT, f"media_{prefix}_video.mp4")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-r", "10", "-frames:v", str(len(frames)),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    # verify: ffprobe + actual motion between decoded frames
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames",
         "-of", "json", video], capture_output=True, text=True)
    cap = cv2.VideoCapture(video)
    diffs, prev = [], None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = fr.astype(np.float32)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    info = {"contact": contact, "video": video, "n_video_frames": len(frames),
            "ffprobe": json.loads(probe.stdout) if probe.stdout else None,
            "video_frame_diff_mean": round(float(np.mean(diffs)), 4) if diffs else None,
            "video_frame_diff_min": round(float(np.min(diffs)), 4) if diffs else None,
            "video_frame_diff_max": round(float(np.max(diffs)), 4) if diffs else None}
    for p in (contact, video):
        data = open(p, "rb").read()
        info[os.path.basename(p) + "_bytes"] = len(data)
        info[os.path.basename(p) + "_sha256"] = hashlib.sha256(data).hexdigest()
    print("MEDIA", json.dumps(info), flush=True)
    return info


def main():
    t0 = time.time()
    validation = validate()
    tasks = []
    for arm, (_, groups) in ARMS.items():
        for group in groups:
            for run, idx in GROUPS[group]:
                tasks.append((arm, group, f"{run}_frame_{idx:06d}"))
    print(f"tasks {len(tasks)} specs {len(SPECS)} evals {len(tasks)*len(SPECS)}",
          flush=True)
    # rows[arm][group][spec] = list of per-frame metric dicts (pid order kept)
    rows = {a: {g: {s: {} for s in SPECS} for g in ARMS[a][1]} for a in ARMS}
    with Pool(8) as pool:
        for i, (arm, group, pid, r) in enumerate(
                pool.imap_unordered(work, tasks, chunksize=1)):
            for name, m in r.items():
                rows[arm][group][name][pid] = m
            if (i + 1) % 25 == 0:
                print(f"done {i+1}/{len(tasks)} elapsed {round(time.time()-t0,1)}",
                      flush=True)
    result = {"validation": validation, "n_specs": len(SPECS),
              "arms": {}, "elapsed_s": None}
    # input baselines from s015 rows (identical input every arm)
    base = {}
    for group in ("eval15", "disp50"):
        base[group] = agg(list(rows["s015"][group]["input"].values()))
    disp36_pids = [f"{r}_frame_{i:06d}" for r, i in DISP[:36]]
    base["disp36"] = agg([rows["s015"]["disp50"]["input"][p] for p in disp36_pids])
    result["input_baseline"] = base
    for arm in ARMS:
        entry = {"groups": ARMS[arm][1], "specs": {}}
        for name in SPECS:
            e = {}
            for group in ARMS[arm][1]:
                e[group] = agg(list(rows[arm][group][name].values()))
            if arm == "s015":
                e["disp36"] = agg([rows[arm]["disp50"][name][p] for p in disp36_pids])
                e["balanced_eval15_disp50"] = round(
                    (e["eval15"]["ssim"] + e["disp50"]["ssim"]) / 2, 4)
                e["balanced_eval15_disp36"] = round(
                    (e["eval15"]["ssim"] + e["disp36"]["ssim"]) / 2, 4)
            # gate: dSSIM>=+0.01 on eval15, edge retention>=80%, disp no drop
            gate = {"d_eval15": round(e["eval15"]["ssim"] - base["eval15"]["ssim"], 4),
                    "edge_retention_eval15": round(
                        e["eval15"]["edge"] / base["eval15"]["edge"], 4)}
            if arm == "s015":
                gate["d_disp50"] = round(e["disp50"]["ssim"] - base["disp50"]["ssim"], 4)
                gate["d_disp36"] = round(e["disp36"]["ssim"] - base["disp36"]["ssim"], 4)
                gate["edge_retention_disp50"] = round(
                    e["disp50"]["edge"] / base["disp50"]["edge"], 4)
            gate["pass"] = bool(gate["d_eval15"] >= 0.01
                                and gate["edge_retention_eval15"] >= 0.80
                                and gate.get("d_disp50", 0) >= 0
                                and gate.get("d_disp36", 0) >= 0)
            e["gate"] = gate
            entry["specs"][name] = e
        entry["ranked_eval15"] = sorted(
            SPECS, key=lambda s: -entry["specs"][s]["eval15"]["ssim"])
        if arm == "s015":
            entry["ranked_disp50"] = sorted(
                SPECS, key=lambda s: -entry["specs"][s]["disp50"]["ssim"])
            entry["ranked_balanced"] = sorted(
                SPECS, key=lambda s: -entry["specs"][s]["balanced_eval15_disp50"])
        result["arms"][arm] = entry
    result["ranked_overall_eval15"] = sorted(
        [(arm, s) for arm in ARMS for s in SPECS],
        key=lambda t: -result["arms"][t[0]]["specs"][t[1]]["eval15"]["ssim"])[:30]
    # motion for selected s015 specs
    sel = []
    for s in (result["arms"]["s015"]["ranked_disp50"][:10]
              + result["arms"]["s015"]["ranked_eval15"][:5]
              + result["arms"]["s015"]["ranked_balanced"][:5]
              + ["input", "mask_a50", "mask_a100", "feather48_a30",
                 "holefeather32_a30"]):
        if s not in sel:
            sel.append(s)
    result["motion_s015"] = motion_for(sel)
    result["motion_specs"] = sel
    # best s015 arm for media: balanced, excluding input
    best_bal = next(s for s in result["arms"]["s015"]["ranked_balanced"]
                    if s != "input")
    best_eval_s015 = next(s for s in result["arms"]["s015"]["ranked_eval15"]
                          if s != "input")
    result["best_s015_balanced"] = best_bal
    result["best_s015_eval15"] = best_eval_s015
    for spec_name in {best_bal, best_eval_s015, "feather48_a30",
                      "holefeather32_a30"}:
        save_frames("s015", spec_name, ["eval15", "disp50"])
    prefix = f"next_s015_{best_bal}"
    result["media"] = make_media("s015", best_bal, prefix)
    result["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(result, open(os.path.join(OUT, "summary_next.json"), "w"),
              ensure_ascii=False, indent=1)
    print("INPUT", json.dumps(base))
    for arm in ARMS:
        top = result["arms"][arm]["ranked_eval15"][:5]
        for s in top:
            e = result["arms"][arm]["specs"][s]
            print(arm, s, "eval15", e["eval15"],
                  "disp50", e.get("disp50"), "disp36", e.get("disp36"),
                  "gate", e["gate"])
    print("BEST_S015_BALANCED", best_bal,
          result["arms"]["s015"]["specs"][best_bal])
    print("NAMED feather48_a30 s015",
          result["arms"]["s015"]["specs"]["feather48_a30"])
    print("NAMED holefeather32_a30 s015",
          result["arms"]["s015"]["specs"]["holefeather32_a30"])
    print("NEXT_GRID_DONE", result["elapsed_s"])


if __name__ == "__main__":
    main()
