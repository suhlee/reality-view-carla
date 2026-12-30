#!/usr/bin/env python3
"""E안 카메라1920·깊이1920 재검증 집계·사진·영상 프레임 생성."""
import json
import os
import statistics as st

import numpy as np
from PIL import Image, ImageDraw

HOME = os.path.expanduser("~/carla-work")
OUT = os.path.join(HOME, "e-depth1920-media")
os.makedirs(OUT, exist_ok=True)

ARMS = {
    "rep512_g7_s0_enc0": "e-depth1920-eval15-r512-g7-s0/cn0.6-enc0.0",
    "rep512_g7_s0_enc0.3": "e-depth1920-eval15-r512-g7-s0/cn0.6-enc0.3",
    "rep512_g7_s0_enc0.6": "e-depth1920-eval15-r512-g7-s0/cn0.6-enc0.6",
    "rep512_g7_s1_enc0": "e-depth1920-eval15-r512-g7-s1/cn0.6-enc0.0",
    "rep512_g7_s1_enc0.3": "e-depth1920-eval15-r512-g7-s1/cn0.6-enc0.3",
    "rep512_g3_s0_enc0": "e-depth1920-eval15-r512-g3-s0/cn0.6-enc0.0",
    "rep512_g3_s0_enc0.3": "e-depth1920-eval15-r512-g3-s0/cn0.6-enc0.3",
    "rep768_g7_s0_enc0": "e-depth1920-eval15-r768-g7-s0/cn0.6-enc0.0",
    "rep768_g7_s0_enc0.3": "e-depth1920-eval15-r768-g7-s0/cn0.6-enc0.3",
    "disp512_g7_s0_enc0": "e-depth1920-eval-disp50-r512-g7-s0/cn0.6-enc0.0",
    "disp512_g7_s0_enc0.3": "e-depth1920-eval-disp50-r512-g7-s0/cn0.6-enc0.3",
}


def load(rel):
    with open(os.path.join(HOME, rel, "metrics.json")) as f:
        return json.load(f)


def agg(metrics):
    ps = metrics["pairs"]

    def mean(key, group=None):
        rows = [p for p in ps if group is None or group(p)]
        return round(st.mean(p["after"][key] for p in rows), 4)

    groups = {
        "town15": lambda p: p["map"] == "Town15",
        "rain": lambda p: p["weather"] == "MidRainyNoon",
        "train3": lambda p: p["split"] == "train",
    }
    return {
        "n": len(ps),
        "ssim": mean("ssim_gt"),
        "psnr": mean("psnr_gt"),
        "edge_f1": mean("edge_f1_gt"),
        "hist_corr": mean("hist_corr_gt"),
        "infer_s": mean("infer_s"),
        "groups_ssim": {
            g: mean("ssim_gt", f) for g, f in groups.items()
            if any(f(p) for p in ps)
        },
        "per_pair_ssim": {p["id"]: p["after"]["ssim_gt"] for p in ps},
        "elapsed_s": metrics.get("elapsed_s"),
        "peak_vram_mib": metrics.get("peak_vram_mib"),
    }


def background_motion(rel):
    metrics = load(rel)
    gt_frames, res_frames = [], []
    for p in metrics["pairs"]:
        gt_frames.append(np.asarray(Image.open(os.path.join(
            HOME, rel, p["id"] + "_gt.png")).convert("L"),
            dtype=np.float32) / 255.0)
        res_frames.append(np.asarray(Image.open(os.path.join(
            HOME, rel, p["id"] + "_after.png")).convert("L"),
            dtype=np.float32) / 255.0)

    def step(frames):
        return float(np.mean([
            np.mean(np.abs(frames[i + 1] - frames[i]))
            for i in range(len(frames) - 1)]))

    def first_last(frames):
        return float(np.mean(np.abs(frames[-1] - frames[0])))

    gt_step, res_step = step(gt_frames), step(res_frames)
    gt_fl, res_fl = first_last(gt_frames), first_last(res_frames)
    return {
        "frames": len(gt_frames),
        "gt_step_mean_abs": round(gt_step, 4),
        "result_step_mean_abs": round(res_step, 4),
        "step_ratio_pct_of_gt": round(100 * res_step / gt_step, 1),
        "gt_first_last_mean_abs": round(gt_fl, 4),
        "result_first_last_mean_abs": round(res_fl, 4),
        "first_last_ratio_pct_of_gt": round(100 * res_fl / gt_fl, 1),
        "note": "판정 참고 지표, 게이트 아님",
    }


summary = {name: agg(load(rel)) for name, rel in ARMS.items()}
for name in ("disp512_g7_s0_enc0", "disp512_g7_s0_enc0.3"):
    summary[name]["background_motion"] = background_motion(ARMS[name])


def seed_avg(enc):
    a = summary[f"rep512_g7_s0_enc{enc}"]
    b = summary[f"rep512_g7_s1_enc{enc}"]
    return {
        "ssim": round((a["ssim"] + b["ssim"]) / 2, 4),
        "psnr": round((a["psnr"] + b["psnr"]) / 2, 4),
        "edge_f1": round((a["edge_f1"] + b["edge_f1"]) / 2, 4),
        "hist_corr": round((a["hist_corr"] + b["hist_corr"]) / 2, 4),
        "groups_ssim": {
            g: round((a["groups_ssim"][g] + b["groups_ssim"][g]) / 2, 4)
            for g in a["groups_ssim"]
        },
    }


primary = seed_avg("0.3")
control = seed_avg("0")
disp_delta = round(summary["disp512_g7_s0_enc0.3"]["ssim"]
                   - summary["disp512_g7_s0_enc0"]["ssim"], 4)
summary["primary_rep512_g7_enc0.3_seedavg"] = primary
summary["control_rep512_g7_enc0_seedavg"] = control
summary["gate"] = {
    "criterion": "primary enc0.3 vs enc0: rep15 delta >= +0.01, "
                 "edge retention >= 0.80, disp50 delta >= 0",
    "rep15_delta": round(primary["ssim"] - control["ssim"], 4),
    "edge_retention": round(primary["edge_f1"] / control["edge_f1"], 4),
    "disp50_delta": disp_delta,
    "pass": bool(primary["ssim"] - control["ssim"] >= 0.01
                 and primary["edge_f1"] / control["edge_f1"] >= 0.80
                 and disp_delta >= 0),
}
summary["reference_c_depth1920"] = {
    "rep15_cond0.6_seedavg_guidance3": 0.4995,
    "edge_cond0.6": 0.3032,
    "psnr_cond0.6": 17.506,
    "disp50_ssim_guidance3": 0.4254,
    "source": "c-depthres-cam1920-rerun-summary.json depth1920",
}
summary["reference_old_e_depth_20261225"] = {
    "rep15_enc0.3_guidance7_res768": 0.4281,
    "rep15_enc0_guidance7_res768": 0.4283,
    "disp50_enc0.3": 0.3741,
}
for name in ARMS:
    if name.startswith("rep"):
        base_name = name.rsplit("_enc", 1)[0] + "_enc0"
        if name != base_name:
            ep = summary[name]["per_pair_ssim"]
            bp = summary[base_name]["per_pair_ssim"]
            summary[name]["wins_vs_enc0"] = (
                f"{sum(ep[k] > bp[k] for k in bp)}/{len(bp)}")

with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps({
    k: {kk: vv for kk, vv in v.items() if kk != "per_pair_ssim"}
    if isinstance(v, dict) else v for k, v in summary.items()
}, ensure_ascii=False))

# 사진: GT | B(enc0) | E(enc0.3) | C(최신 깊이1920 seed0)
primary_rel = ARMS["rep512_g7_s0_enc0.3"]
control_rel = ARMS["rep512_g7_s0_enc0"]
c_rel = "c-cam1920-depth1920-eval15-cond0.6-seed0"
pairs = load(primary_rel)["pairs"]
sel = [pairs[i] for i in (0, 3, 6, 9, 12, 14)]
TW, TH = 384, 216
sheet = Image.new("RGB", (TW * 4, (TH + 22) * len(sel) + 26),
                  (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for j, title in enumerate([
        "GT", "B depth1920 enc0", "E B+C enc0.3",
        "C depth1920 cond0.6"]):
    draw.text((j * TW + 6, 6), title, fill=(255, 255, 0))
bp = summary["rep512_g7_s0_enc0"]["per_pair_ssim"]
for i, p in enumerate(sel):
    pid = p["id"]
    paths = [
        os.path.join(HOME, primary_rel, pid + "_gt.png"),
        os.path.join(HOME, control_rel, pid + "_after.png"),
        os.path.join(HOME, primary_rel, pid + "_after.png"),
        os.path.join(HOME, c_rel, pid + "_after.png"),
    ]
    y = 26 + i * (TH + 22)
    for j, path in enumerate(paths):
        img = Image.open(path).convert("RGB").resize((TW, TH))
        sheet.paste(img, (j * TW, y + 22))
    draw.text(
        (6, y + 5),
        f"{pid} B={bp[pid]:.3f} E={p['after']['ssim_gt']:.3f}",
        fill=(255, 255, 255))
sheet.save(os.path.join(OUT, "contact_sheet.jpg"), quality=90)
print("sheet", sheet.size,
      os.path.getsize(os.path.join(OUT, "contact_sheet.jpg")))

# 영상 프레임: GT | E, 각 512x288 -> 1024x288
disp_rel = ARMS["disp512_g7_s0_enc0.3"]
disp = load(disp_rel)
frames_dir = os.path.join(OUT, "frames")
os.makedirs(frames_dir, exist_ok=True)
for i, p in enumerate(disp["pairs"]):
    pid = p["id"]
    gt = Image.open(os.path.join(HOME, disp_rel, pid + "_gt.png")) \
        .convert("RGB").resize((512, 288))
    res = Image.open(os.path.join(HOME, disp_rel, pid + "_after.png")) \
        .convert("RGB").resize((512, 288))
    frame = Image.new("RGB", (1024, 288), (15, 15, 15))
    frame.paste(gt, (0, 0))
    frame.paste(res, (512, 0))
    d = ImageDraw.Draw(frame)
    d.rectangle([0, 0, 34, 18], fill=(0, 0, 0))
    d.rectangle([512, 0, 586, 18], fill=(0, 0, 0))
    d.text((6, 4), "GT", fill=(255, 255, 0))
    d.text((518, 4), "E B+C", fill=(255, 255, 0))
    frame.save(os.path.join(frames_dir, f"f{i:03d}.png"))
print("frames", len(disp["pairs"]))
