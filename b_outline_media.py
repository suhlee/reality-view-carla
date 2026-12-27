#!/usr/bin/env python3
"""(깊이센서) 메인 B안 깊이/의미 윤곽 미디어: 집계+contact sheet+영상 재료.
열: GT | 조건 | B 해당 윤곽 cond0.6 | B 윤곽만(canny) cond0.6. 메인 실행 전제.
사용: b_outline_media.py depth|semantic"""
import json, os, statistics as st, sys
from PIL import Image, ImageDraw

ARM = sys.argv[1]
assert ARM in ("depth", "semantic")
HOME = os.path.expanduser("~/carla-work")
OUT = os.path.join(HOME, f"b-{ARM}-outline-media")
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
for name, path in [(f"b_{ARM}_cond0.6_primary", f"b-{ARM}-outline-eval15-cond0.6"),
                   (f"b_{ARM}_cond0.3_secondary", f"b-{ARM}-outline-eval15-cond0.3"),
                   ("b_canny_depth_cond0.6", "b-depth-eval-depth"),
                   (f"b_{ARM}_disp50_cond0.6", f"b-{ARM}-outline-eval-disp50"),
                   ("b_canny_disp50_cond0.6", "b-depth-eval-depth-disp50")]:
    summary[name] = agg(load(os.path.join(HOME, path, "metrics.json")))
c = summary[f"b_{ARM}_cond0.6_primary"]["per_pair_ssim"]
b = summary["b_canny_depth_cond0.6"]["per_pair_ssim"]
summary[f"delta_ssim_{ARM}_vs_canny"] = round(
    summary[f"b_{ARM}_cond0.6_primary"]["ssim"]
    - summary["b_canny_depth_cond0.6"]["ssim"], 4)
summary[f"pairs_{ARM}_wins_vs_canny"] = f"{sum(c[k] > b[k] for k in b)}/{len(b)}"
summary["edge_retention_vs_canny"] = round(
    summary[f"b_{ARM}_cond0.6_primary"]["edge_f1"]
    / summary["b_canny_depth_cond0.6"]["edge_f1"], 4)
with open(os.path.join(OUT, "agg.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps({k: ({kk: vv for kk, vv in v.items()
                       if kk != "per_pair_ssim"} if isinstance(v, dict)
                      else v) for k, v in summary.items()},
                 ensure_ascii=False))

pairs = load(os.path.join(HOME, f"b-{ARM}-outline-eval15-cond0.6",
                          "metrics.json"))["pairs"]
sel = [pairs[i] for i in (0, 3, 6, 9, 12, 14) if i < len(pairs)]
TW, TH = 384, 216
sheet = Image.new("RGB", (TW * 4, (TH + 22) * len(sel) + 26), (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for j, t in enumerate(["GT", f"COND {ARM} outline",
                       f"B {ARM} cond0.6", "B canny cond0.6"]):
    draw.text((j * TW + 6, 6), t, fill=(255, 255, 0))
for i, p in enumerate(sel):
    pid = p["id"]
    gt = Image.open(os.path.join(HOME, f"b-{ARM}-outline-eval15-cond0.6",
                                 f"{pid}_gt.png")).resize((TW, TH))
    cond = Image.open(os.path.join(HOME, f"b-depth-dataset-cond{ARM}",
                                   p["split"], f"cond{ARM}",
                                   f"{pid}.png")).convert("RGB") \
        .resize((TW, TH))
    c_img = Image.open(os.path.join(HOME, f"b-{ARM}-outline-eval15-cond0.6",
                                    f"{pid}_after.png")).resize((TW, TH))
    b_img = Image.open(os.path.join(HOME, "b-depth-eval-depth",
                                    f"{pid}_after.png")).resize((TW, TH))
    y = 26 + i * (TH + 22)
    for j, img in enumerate([gt, cond, c_img, b_img]):
        sheet.paste(img, (j * TW, y + 22))
    draw.text((6, y + 5), f"{pid} {ARM}={c[pid]:.3f} canny={b[pid]:.3f}",
              fill=(255, 255, 255))
sheet.save(os.path.join(OUT, "contact_sheet.jpg"), quality=88)
print("sheet", sheet.size, os.path.getsize(os.path.join(OUT, "contact_sheet.jpg")))

disp = load(os.path.join(HOME, f"b-{ARM}-outline-eval-disp50", "metrics.json"))
frames_dir = os.path.join(OUT, "frames")
os.makedirs(frames_dir, exist_ok=True)
for i, p in enumerate(disp["pairs"]):
    pid = p["id"]
    gt = Image.open(os.path.join(HOME, f"b-{ARM}-outline-eval-disp50",
                                 f"{pid}_gt.png"))
    res = Image.open(os.path.join(HOME, f"b-{ARM}-outline-eval-disp50",
                                  f"{pid}_after.png"))
    frame = Image.new("RGB", (1536, 432 + 28), (15, 15, 15))
    frame.paste(gt, (0, 28)); frame.paste(res, (768, 28))
    d = ImageDraw.Draw(frame)
    d.text((8, 7), "GT", fill=(255, 255, 0))
    d.text((776, 7), f"B {ARM} outline cond0.6 {pid}", fill=(255, 255, 0))
    frame.save(os.path.join(frames_dir, f"f{i:03d}.png"))
print("frames", len(disp["pairs"]))
