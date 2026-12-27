#!/usr/bin/env python3
"""G안 비 감지 v4: 두 특징 AND 규칙 격자 탐색 + 타운 교차 검증."""
import json, os, itertools
import numpy as np

OUT = "/mnt/data/suhlee/g-plan-20261227/out_g_rain_detector"
SUMMARY = "/mnt/data/suhlee/g-plan-20261227/out_g_mix/summary.json"
DEV_RUNS = ["town10_clear", "town10_cloudy", "town10_sunset",
            "town10_rain_tr", "town12_clear", "town12_cloudy",
            "town12_sunset", "town12_rain_tr"]
rows = json.load(open(os.path.join(OUT, "features.json")))
rows3 = json.load(open(os.path.join(OUT, "features_v3.json")))
for r, r3 in zip(rows, rows3):
    r["feat"].update(r3["feat"])
summary = json.load(open(SUMMARY))
held = {(r["run"], r["index"]) for sec in ("eval15_rows", "val_rows", "disp50_rows")
        for r in summary[sec]}
dev = [r for r in rows if r["run"] in DEV_RUNS and (r["run"], r["index"]) not in held]
by_key = {(r["run"], r["index"]): r for r in rows}
y = np.array([r["rain"] for r in dev])


def conf(yy, pred):
    yy = np.asarray(yy); pred = np.asarray(pred)
    tp = int(((pred == 1) & (yy == 1)).sum()); fn = int(((pred == 0) & (yy == 1)).sum())
    fp = int(((pred == 1) & (yy == 0)).sum()); tn = int(((pred == 0) & (yy == 0)).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / max(tp + fn, 1), "fp_rate": fp / max(fp + tn, 1)}


def downstream(pred_fn):
    out = {}
    for name, sec in (("eval15", "eval15_rows"), ("val29", "val_rows"),
                      ("disp50", "disp50_rows")):
        ss, ee, cc, yy, pp = [], [], [], [], []
        for r in summary[sec]:
            pred = pred_fn(by_key[(r["run"], r["index"])])
            src = "accum8_body" if pred else "body"
            ss.append(r["arms"][src]["ssim_gt"]); ee.append(r["arms"][src]["edge_f1_gt"])
            cc.append(r["coverage"][src]); yy.append(by_key[(r["run"], r["index"])]["rain"])
            pp.append(int(pred))
        base = np.mean([r["arms"]["body"]["ssim_gt"] for r in summary[sec]])
        be = np.mean([r["arms"]["body"]["edge_f1_gt"] for r in summary[sec]])
        out[name] = {"ssim": float(np.mean(ss)), "delta": float(np.mean(ss) - base),
                     "edge_retention": float(np.mean(ee) / be),
                     "coverage": float(np.mean(cc)), "conf": conf(yy, pp)}
        out[name]["gate"] = bool(out[name]["delta"] >= 0.01 and
                                 out[name]["edge_retention"] >= 0.8 and
                                 out[name]["coverage"] >= 0.85)
    return out


# 방향 고정: 비일수록 dark_frac 낮음, grad_mean 높음, sat_p50 낮음,
# flicker_top 낮음, blue_top 낮음, top_gray (타운마다 다름, 제외)
RULES = [
    ("dark_and_grad", [("dark_frac", -1), ("grad_mean", 1)]),
    ("sat_and_grad", [("sat_p50", -1), ("grad_mean", 1)]),
    ("dark_and_sat", [("dark_frac", -1), ("sat_p50", -1)]),
    ("dark_grad_flicker", [("dark_frac", -1), ("grad_mean", 1), ("flicker_top", -1)]),
    ("sat_grad_blue", [("sat_p50", -1), ("grad_mean", 1), ("blue_top", -1)]),
    ("dark_grad_blue", [("dark_frac", -1), ("grad_mean", 1), ("blue_top", -1)]),
]


def grid_best(subset_rows, spec, mode):
    yy = np.array([r["rain"] for r in subset_rows])
    cols = []
    for k, sign in spec:
        v = sign * np.array([r["feat"][k] for r in subset_rows])
        cols.append((k, sign, v, np.unique(np.percentile(v, np.linspace(5, 95, 19)))))
    best = None
    for thrs in itertools.product(*[c[3] for c in cols]):
        pred = np.ones(len(subset_rows), bool)
        for (_, _, v, _), t in zip(cols, thrs):
            pred &= v >= t
        c = conf(yy, pred)
        if mode == "balanced":
            key = (-(c["recall"] + 1 - c["fp_rate"]) / 2, c["fp"])
        elif mode == "cost":
            key = (c["fp"] * 0.0033 + c["fn"] * 0.0255, c["fp"])
        elif mode == "recall90":
            key = (0 if c["recall"] >= 0.9 else 1, c["fp_rate"], -c["recall"])
        if best is None or key < best[0]:
            best = (key, thrs, c)
    return best


results = {}
for name, spec in RULES:
    entry = {"spec": spec, "modes": {}}
    for mode in ("balanced", "cost", "recall90"):
        _, thrs, c = grid_best(dev, spec, mode)
        def pred_fn(r, spec=spec, thrs=thrs):
            return all(sign * r["feat"][k] >= t for (k, sign), t in zip(spec, thrs))
        # 타운 교차: 한 타운에서 격자 선택, 다른 타운 평가
        cv = {}
        for te_town in ("town10", "town12"):
            tr = [r for r in dev if not r["run"].startswith(te_town)]
            te = [r for r in dev if r["run"].startswith(te_town)]
            _, t2, _ = grid_best(tr, spec, mode)
            pred = [all(sign * r["feat"][k] >= t for (k, sign), t in zip(spec, t2))
                    for r in te]
            cv[te_town] = conf([r["rain"] for r in te], pred)
        entry["modes"][mode] = {
            "thresholds_signed": [float(t) for t in thrs], "dev_conf": c,
            "town_cv": cv, "downstream": downstream(pred_fn)}
        ds = entry["modes"][mode]["downstream"]
        print(name, mode, "dev", c, "cv", cv,
              "eval15", round(ds["eval15"]["delta"], 4), ds["eval15"]["conf"],
              "val", round(ds["val29"]["delta"], 4), "disp", round(ds["disp50"]["delta"], 4),
              flush=True)
    results[name] = entry

json.dump(results, open(os.path.join(OUT, "metrics_v4.json"), "w"), indent=1)
print("DONE v4")
