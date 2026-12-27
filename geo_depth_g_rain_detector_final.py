#!/usr/bin/env python3
"""G안 비 감지 최종 검증: 채도+밝기 규칙, 시간 평활, 여유, 속도, 미디어."""
import json, os, time
import numpy as np
from PIL import Image, ImageDraw

OUT = "/mnt/data/suhlee/g-plan-20261227/out_g_rain_detector"
DATA = "/mnt/data/suhlee/g-plan-20261227/b-depth-data"
IMG = "/mnt/data/suhlee/g-plan-20261227/out_g_mix/img"
SUMMARY = "/mnt/data/suhlee/g-plan-20261227/out_g_mix/summary.json"
DEV_RUNS = ["town10_clear", "town10_cloudy", "town10_sunset",
            "town10_rain_tr", "town12_clear", "town12_cloudy",
            "town12_sunset", "town12_rain_tr"]
SAT_THR, LUM_THR = 0.04401169251650572, 0.3631
rows = json.load(open(os.path.join(OUT, "features.json")))
summary = json.load(open(SUMMARY))
held = {(r["run"], r["index"]) for sec in ("eval15_rows", "val_rows", "disp50_rows")
        for r in summary[sec]}
dev = [r for r in rows if r["run"] in DEV_RUNS and (r["run"], r["index"]) not in held]
by_key = {(r["run"], r["index"]): r for r in rows}


def pred(r, sat=SAT_THR, lum=LUM_THR):
    return r["feat"]["sat_p50"] <= sat and r["feat"]["lum_p50"] >= lum


def conf(yy, pp):
    yy = np.asarray(yy); pp = np.asarray(pp)
    tp = int(((pp == 1) & (yy == 1)).sum()); fn = int(((pp == 0) & (yy == 1)).sum())
    fp = int(((pp == 1) & (yy == 0)).sum()); tn = int(((pp == 0) & (yy == 0)).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / max(tp + fn, 1), "fp_rate": fp / max(fp + tn, 1)}


# 시간 평활: 과거 5개 표본 프레임 다수결 (현재 포함, 과거만)
run_rows = {}
for r in rows:
    run_rows.setdefault(r["run"], []).append(r)
for run in run_rows:
    run_rows[run].sort(key=lambda r: r["index"])
    preds = [int(pred(r)) for r in run_rows[run]]
    for i, r in enumerate(run_rows[run]):
        window = preds[max(0, i - 4):i + 1]
        r["pred_smooth"] = int(sum(window) * 2 > len(window))


def downstream(smooth=False):
    out = {}
    for name, sec in (("eval15", "eval15_rows"), ("val29", "val_rows"),
                      ("disp50", "disp50_rows")):
        ss, ee, cc, yy, pp = [], [], [], [], []
        for r in summary[sec]:
            d = by_key[(r["run"], r["index"])]
            p = d["pred_smooth"] if smooth else pred(d)
            src = "accum8_body" if p else "body"
            ss.append(r["arms"][src]["ssim_gt"]); ee.append(r["arms"][src]["edge_f1_gt"])
            cc.append(r["coverage"][src]); yy.append(d["rain"]); pp.append(int(p))
        base = np.mean([r["arms"]["body"]["ssim_gt"] for r in summary[sec]])
        be = np.mean([r["arms"]["body"]["edge_f1_gt"] for r in summary[sec]])
        out[name] = {"ssim": float(np.mean(ss)), "delta": float(np.mean(ss) - base),
                     "edge_retention": float(np.mean(ee) / be),
                     "coverage": float(np.mean(cc)), "conf": conf(yy, pp)}
        out[name]["gate"] = bool(out[name]["delta"] >= 0.01 and
                                 out[name]["edge_retention"] >= 0.8 and
                                 out[name]["coverage"] >= 0.85)
    return out


per_run = {}
for run in sorted(run_rows):
    sub = run_rows[run]
    per_run[run] = {"n": len(sub), "rain": int(sub[0]["rain"]),
                    "pred_rain": int(sum(pred(r) for r in sub)),
                    "pred_rain_smooth": int(sum(r["pred_smooth"] for r in sub))}

# 임계값 여유: 개발셋에서 recall 100% & FP<=7 유지 구간
sat_range = []
for sat in np.linspace(0.035, 0.055, 201):
    c = conf([r["rain"] for r in dev], [pred(r, sat=sat) for r in dev])
    if c["fn"] == 0 and c["fp"] <= 7:
        sat_range.append(float(sat))
lum_range = []
for lum in np.linspace(0.30, 0.42, 241):
    c = conf([r["rain"] for r in dev], [pred(r, lum=lum) for r in dev])
    if c["fn"] == 0 and c["fp"] <= 7:
        lum_range.append(float(lum))

# 속도: 어안4 320x180 특징 추출 실측 (대표 프레임 20장)
def feat_time(cams, size, n=20):
    sample = [r for r in rows if r["run"] == "town10_rain"][:n]
    t0 = time.time()
    for r in sample:
        for cam in cams:
            p = os.path.join(DATA, r["run"], f"frame_{r['index']:06d}", f"{cam}.png")
            im = Image.open(p).convert("RGB").resize(size, Image.BILINEAR)
            a = np.asarray(im).astype(np.float32) / 255.0
            lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
            mx, mn = a.max(2), a.min(2)
            sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
            _ = np.percentile(sat, 50), np.percentile(lum, 50)
    return (time.time() - t0) / n * 1000

speed = {"4cam_320x180_ms": feat_time(["front", "rear", "left", "right"], (320, 180)),
         "4cam_160x90_ms": feat_time(["front", "rear", "left", "right"], (160, 90)),
         "1cam_160x90_ms": feat_time(["front"], (160, 90))}

result = {"rule": f"sat_p50 <= {SAT_THR:.4f} AND lum_p50 >= {LUM_THR:.4f}",
          "dev_conf": conf([r["rain"] for r in dev], [pred(r) for r in dev]),
          "dev_conf_smooth": conf([r["rain"] for r in dev],
                                  [r["pred_smooth"] for r in dev]),
          "per_run": per_run, "downstream": downstream(),
          "downstream_smooth": downstream(True),
          "sat_range_recall100_fp_le7": [min(sat_range), max(sat_range)] if sat_range else None,
          "lum_range_recall100_fp_le7": [min(lum_range), max(lum_range)] if lum_range else None,
          "speed": speed}
json.dump(result, open(os.path.join(OUT, "metrics_final.json"), "w"), indent=1)
print(json.dumps(result, indent=1))

# 산점도: 채도 중앙값 x 밝기 중앙값
W, H = 900, 640
img = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(img)
x0, x1, y0, y1 = 90, 860, 40, 560
def px(sat, lum):
    return (x0 + (sat - 0.015) / (0.09 - 0.015) * (x1 - x0),
            y1 - (lum - 0.15) / (0.65 - 0.15) * (y1 - y0))
for r in rows:
    x, y = px(r["feat"]["sat_p50"], r["feat"]["lum_p50"])
    if x0 <= x <= x1 and y0 <= y <= y1:
        c = (220, 40, 40) if r["rain"] else (60, 90, 200)
        dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=c)
tx, ty = px(SAT_THR, LUM_THR)
dr.line([tx, y0, tx, y1], fill=(0, 0, 0), width=2)
dr.line([x0, ty, x1, ty], fill=(0, 0, 0), width=2)
dr.rectangle([x0, y0, tx, ty], outline=(0, 160, 0), width=3)
dr.text((x0, 575), "x: sat_p50 (median saturation, 4 fisheye)   "
        "y: lum_p50 (median brightness)", fill=(0, 0, 0))
dr.text((x0, 595), "red=rain  blue=non-rain  green box=detector ON "
        f"(sat<={SAT_THR:.4f}, lum>={LUM_THR:.4f})", fill=(0, 0, 0))
img.save(os.path.join(OUT, "scatter_sat_lum.jpg"), quality=90)

# 대표15 사진: GT | body | detector (비3 + 맑음2 + 흐림1)
sel = ["town10_rain_frame_000037", "town10_rain_frame_000064",
       "town10_rain_frame_000121", "town15_clear_frame_000082",
       "town15_clear_frame_000205", "town12_cloudy_frame_000199"]
eval_by_id = {r["id"]: r for r in summary["eval15_rows"]}
panels = []
for fid in sel:
    r = eval_by_id[fid]; d = by_key[(r["run"], r["index"])]
    src = "accum8_body" if pred(d) else "body"
    row = []
    for arm, label in (("gt", "GT"), ("body", "body"), (src, "detector")):
        p = os.path.join(IMG, f"{fid}_{arm}.png")
        im = Image.open(p).convert("RGB")
        im.thumbnail((512, 288))
        canvas = Image.new("RGB", (512, 312), "white")
        canvas.paste(im, (0, 24))
        ImageDraw.Draw(canvas).text(
            (6, 4), f"{fid} {label} rain={d['rain']} pred={int(pred(d))}",
            fill=(0, 0, 0))
        row.append(canvas)
    panels.append(row)
sheet = Image.new("RGB", (512 * 3, 312 * len(panels)), "white")
for i, row in enumerate(panels):
    for j, im in enumerate(row):
        sheet.paste(im, (512 * j, 312 * i))
sheet.save(os.path.join(OUT, "contact_sheet_detector.jpg"), quality=88)
print("media done")
