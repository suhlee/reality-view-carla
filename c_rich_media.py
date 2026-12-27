#!/usr/bin/env python3
"""C 조건 강화 미디어: 집계 + contact sheet + GT|결과 영상 재료. 서버 실행.
열: GT | 조건 BEV+canny | C-rich cond0.6 | C직접 cond0.6 | B."""
import json, os, statistics as st
import numpy as np
from PIL import Image, ImageDraw

HOME = os.path.expanduser("~/carla-work")
OUT = os.path.join(HOME, "c-rich-media")
os.makedirs(OUT, exist_ok=True)

def load(p):
    with open(p) as f: return json.load(f)

def agg(metrics):
    ps = metrics["pairs"]
    def mean(k, group=None):
        rows = [p for p in ps if group is None or group(p)]
        return round(st.mean(p["after"][k] for p in rows), 4)
    groups = {"town15": lambda p: p["map"] == "Town15",
              "rain": lambda p: p["weather"] == "MidRainyNoon",
              "train3": lambda p: p["split"] == "train"}
    return {"n": len(ps), "ssim": mean("ssim_gt"), "psnr": mean("psnr_gt"),
            "edge_f1": mean("edge_f1_gt"), "hist_corr": mean("hist_corr_gt"),
            "infer_s": mean("infer_s") if "infer_s" in ps[0]["after"] else None,
            "groups_ssim": {g: mean("ssim_gt", f) for g, f in groups.items()
                            if any(f(p) for p in ps)},
            "per_pair_ssim": {p["id"]: p["after"]["ssim_gt"] for p in ps}}

summary = {}
for cs in ("0", "0.3", "0.6", "1.0"):
    summary[f"c_rich_cond{cs}"] = agg(load(os.path.join(
        HOME, f"c-rich-eval15-cond{cs}", "metrics.json")))
for name, path in [("c_direct_cond0.6", "c-direct-eval15-cond0.6"),
                   ("c_direct_cond0", "c-direct-eval15-cond0"),
                   ("b_depth_cond0.6", "b-depth-eval-depth"),
                   ("c_rich_disp50_cond0.6", "c-rich-eval-disp50"),
                   ("c_direct_disp50_cond0.6", "c-direct-eval-disp50"),
                   ("b_disp50_cond0.6", "b-depth-eval-depth-disp50")]:
    summary[name] = agg(load(os.path.join(HOME, path, "metrics.json")))
summary["cond_gain_rich"] = round(summary["c_rich_cond0.6"]["ssim"]
                                  - summary["c_rich_cond0"]["ssim"], 4)
r06 = summary["c_rich_cond0.6"]["per_pair_ssim"]
for ref in ("b_depth_cond0.6", "c_direct_cond0.6"):
    rp = summary[ref]["per_pair_ssim"]
    summary[f"pairs_rich_wins_vs_{ref}"] = \
        f"{sum(r06[k] > rp[k] for k in rp)}/{len(rp)}"
with open(os.path.join(OUT, "agg.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps({k: ({kk: vv for kk, vv in v.items()
                       if kk != "per_pair_ssim"} if isinstance(v, dict)
                      else v) for k, v in summary.items()},
                 ensure_ascii=False))

pairs = load(os.path.join(HOME, "c-rich-eval15-cond0.6",
                          "metrics.json"))["pairs"]
sel = [pairs[0], pairs[3], pairs[6], pairs[9], pairs[12], pairs[14]]
bp = summary["b_depth_cond0.6"]["per_pair_ssim"]
cp = summary["c_direct_cond0.6"]["per_pair_ssim"]
TW, TH = 384, 216
sheet = Image.new("RGB", (TW * 5, (TH + 22) * len(sel) + 26), (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for j, t in enumerate(["GT", "COND depth-BEV+canny", "C-rich cond0.6",
                       "C-direct cond0.6", "B depth"]):
    draw.text((j * TW + 6, 6), t, fill=(255, 255, 0))
for i, p in enumerate(sel):
    pid = p["id"]
    gt = Image.open(os.path.join(HOME, "c-rich-eval15-cond0.6",
                                 f"{pid}_gt.png")).resize((TW, TH))
    bev = np.asarray(Image.open(os.path.join(
        HOME, "c-rich-eval15-cond0.6", f"{pid}_bev.png"))
        .resize((TW, TH))).copy()
    canny = np.asarray(Image.open(os.path.join(
        HOME, "b-depth-dataset-depth", p["split"], "canny",
        f"{pid}.png")).convert("L").resize((TW, TH)))
    bev[canny > 60] = (255, 255, 0)
    r_img = Image.open(os.path.join(HOME, "c-rich-eval15-cond0.6",
                                    f"{pid}_after.png")).resize((TW, TH))
    c_img = Image.open(os.path.join(HOME, "c-direct-eval15-cond0.6",
                                    f"{pid}_after.png")).resize((TW, TH))
    b_img = Image.open(os.path.join(HOME, "b-depth-eval-depth",
                                    f"{pid}_after.png")).resize((TW, TH))
    y = 26 + i * (TH + 22)
    for j, img in enumerate([gt, Image.fromarray(bev), r_img, c_img, b_img]):
        sheet.paste(img, (j * TW, y + 22))
    draw.text((6, y + 5),
              f"{pid} rich={p['after']['ssim_gt']:.3f} "
              f"Cdirect={cp[pid]:.3f} B={bp[pid]:.3f}",
              fill=(255, 255, 255))
sheet.save(os.path.join(OUT, "contact_sheet.jpg"), quality=88)
print("sheet", sheet.size, os.path.getsize(
    os.path.join(OUT, "contact_sheet.jpg")))

disp = load(os.path.join(HOME, "c-rich-eval-disp50", "metrics.json"))
frames_dir = os.path.join(OUT, "frames")
os.makedirs(frames_dir, exist_ok=True)
for i, p in enumerate(disp["pairs"]):
    pid = p["id"]
    gt = Image.open(os.path.join(HOME, "c-rich-eval-disp50",
                                 f"{pid}_gt.png"))
    res = Image.open(os.path.join(HOME, "c-rich-eval-disp50",
                                  f"{pid}_after.png"))
    frame = Image.new("RGB", (1536, 432 + 28), (15, 15, 15))
    frame.paste(gt, (0, 28)); frame.paste(res, (768, 28))
    d = ImageDraw.Draw(frame)
    d.text((8, 7), "GT", fill=(255, 255, 0))
    d.text((776, 7), f"C-rich cond {pid}", fill=(255, 255, 0))
    frame.save(os.path.join(frames_dir, f"f{i:03d}.png"))
print("frames", len(disp["pairs"]))
