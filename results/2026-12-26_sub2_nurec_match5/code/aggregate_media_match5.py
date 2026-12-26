#!/usr/bin/env python3
"""Aggregate match5 sequential ladder metrics + media. Run on sub2."""
import json, os, subprocess
from PIL import Image, ImageDraw

BASE = "${DATA_ROOT}/nurec-match5"
RENDER = os.path.join(BASE, "eval", "render")
ARMS = ["bg05", "bg05sky", "bg05skyego", "bg05skyegopp240"]
LABELS = {"bg05": "A bg0.5+cap0.04", "bg05sky": "B +sky",
          "bg05skyego": "C +egomask", "bg05skyegopp240": "D +pp240"}
VALS = ["val01", "val02", "val03", "val04"]
BASELINE = {
    "zeroshot_5cam": {"ssim": 0.4261, "edge": 0.2255, "coverage": 0.9542, "ego_box_diag": 0.4861},
    "expand5_stage2_400_bg0_uncapped": {"ssim": 0.4703, "edge": 0.1722, "coverage": 0.5532, "ego_box_diag": 0.5206},
    "sub1_best_3cam_bg05_cap004": {"ssim": 0.4879, "edge": 0.2147, "coverage": 0.9454, "ego_box_diag": 0.5370},
}
out = {"condition": "depth-sensor, sub2, NuRec 5cam 504x280, train100/val4, stage1=expand5 last (800 depth-only), stage2 400 steps/arm sequential cumulative ladder, merge cap 8000000, val01-04 x18f, GT rear 8m above 5m, ego not composited (no Model3 asset on sub2)",
       "gate": {"delta_ssim_vs_expand5_400": 0.01, "edge_retention_vs_zeroshot": 0.8, "coverage": 0.85},
       "baseline": BASELINE, "arms": {}}
for arm in ARMS:
    out["arms"][arm] = {}
    for variant in ["cap004_100", "cap004_200", "cap004_300", "cap004_400",
                    "uncapped_200", "uncapped_400"]:
        tag = f"{arm}_{variant}"
        per, agg = {}, {"ssim": [], "edge": [], "coverage": [], "ego_box_diag": [], "gaussians": []}
        missing = False
        for v in VALS:
            p = os.path.join(RENDER, v, f"{tag}_{v}_metrics.json")
            if not os.path.exists(p):
                missing = True; break
            d = json.load(open(p)); m = d["mean"]
            per[v] = {"ssim": m["ssim"], "edge": m["edge"], "coverage": m["coverage"],
                      "ego_box_diag": m["ssim_ego_box_filled_gt"], "gaussians": d["n_gaussians"]}
            for k in agg:
                agg[k].append(per[v][k])
        if missing:
            out["arms"][arm][variant] = None
            print(tag, "MISSING"); continue
        mean = {k: sum(x) / len(x) for k, x in agg.items()}
        mean["gaussians"] = int(mean["gaussians"])
        out["arms"][arm][variant] = {"mean": mean, "per_clip": per}
        print(tag, {k: round(mean[k], 4) for k in ["ssim", "edge", "coverage", "ego_box_diag"]})
    caps = {s: out["arms"][arm][f"cap004_{s}"]["mean"]["ssim"]
            for s in [100, 200, 300, 400] if out["arms"][arm][f"cap004_{s}"]}
    if caps:
        peak_step = max(caps, key=caps.get)
        out["arms"][arm]["peak_cap004_step"] = peak_step
        out["arms"][arm]["peak_cap004"] = out["arms"][arm][f"cap004_{peak_step}"]["mean"]
prev = None
for arm in ARMS:
    pk = out["arms"][arm].get("peak_cap004")
    if not pk:
        continue
    b = BASELINE["expand5_stage2_400_bg0_uncapped"]; z = BASELINE["zeroshot_5cam"]
    out["arms"][arm]["gate_check_peak"] = {
        "delta_ssim_vs_expand5": pk["ssim"] - b["ssim"],
        "delta_ssim_vs_prev_arm_peak": (pk["ssim"] - prev) if prev is not None else None,
        "edge_retention_vs_zeroshot": pk["edge"] / z["edge"],
        "coverage": pk["coverage"],
        "pass_delta": pk["ssim"] - b["ssim"] >= 0.01,
        "pass_edge": pk["edge"] / z["edge"] >= 0.8,
        "pass_coverage": pk["coverage"] >= 0.85}
    prev = pk["ssim"]
best_arm = max([a for a in ARMS if out["arms"][a].get("peak_cap004")],
               key=lambda a: out["arms"][a]["peak_cap004"]["ssim"])
out["best_arm"] = best_arm
os.makedirs(os.path.join(BASE, "media"), exist_ok=True)
json.dump(out, open(os.path.join(BASE, "metrics_match5.json"), "w"), indent=1)
print("BEST", best_arm, out["arms"][best_arm]["peak_cap004"])

def labeled(img, text):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 460, 40], fill=(0, 0, 0)); d.text((10, 10), text, fill=(255, 255, 0))
    return img

GT = "${DATA_ROOT}/nurec-pilot-data/val01/clip00"
EXP_RENDER = "${DATA_ROOT}/nurec-expand5/eval/render/val01/expand_stage2_400_val01_frame14.png"
panels = [labeled(Image.open(f"{GT}/frame14/gt.png").convert("RGB").resize((640, 360)), "GT val01 f14"),
          labeled(Image.open(EXP_RENDER).convert("RGB").resize((640, 360)), "expand5 bg0 uncapped 0.4703")]
for arm in ARMS:
    if not out["arms"][arm].get("peak_cap004"):
        continue
    step = out["arms"][arm]["peak_cap004_step"]
    pk = out["arms"][arm]["peak_cap004"]
    p = os.path.join(RENDER, "val01", f"{arm}_cap004_{step}_val01_frame14.png")
    panels.append(labeled(Image.open(p).convert("RGB").resize((640, 360)),
                          f"{LABELS[arm]} s{step} {pk['ssim']:.4f}"))
comp = Image.new("RGB", (640 * len(panels), 360))
for i, p in enumerate(panels):
    comp.paste(p, (640 * i, 0))
comp.save(os.path.join(BASE, "media", "compare_val01_frame14_match5.jpg"), quality=88)

bstep = out["arms"][best_arm]["peak_cap004_step"]
vdir = os.path.join(BASE, "media", "vframes"); os.makedirs(vdir, exist_ok=True)
for i in range(18):
    gt = labeled(Image.open(f"{GT}/frame{i:02d}/gt.png").convert("RGB").resize((640, 360)), "GT val01")
    ft = labeled(Image.open(os.path.join(
        RENDER, "val01", f"{best_arm}_cap004_{bstep}_val01_frame{i:02d}.png")
    ).convert("RGB").resize((640, 360)), f"{LABELS[best_arm]} s{bstep}")
    fr = Image.new("RGB", (1280, 360)); fr.paste(gt, (0, 0)); fr.paste(ft, (640, 0))
    fr.save(os.path.join(vdir, f"f{i:02d}.png"))
subprocess.run(["ffmpeg", "-y", "-framerate", "2", "-i", os.path.join(vdir, "f%02d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-r", "30",
                os.path.join(BASE, "media", "gt_vs_match5_best_val01.mp4")],
               check=True, capture_output=True)
print("AGGREGATE_MEDIA_OK best=", best_arm, os.listdir(os.path.join(BASE, "media")))
