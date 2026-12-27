#!/usr/bin/env python3
"""G안 비 감지 v2: 단순 기준과 소수 특징 모델의 런/타운 일반화 검증."""
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OUT = "/mnt/data/suhlee/g-plan-20261227/out_g_rain_detector"
SUMMARY = "/mnt/data/suhlee/g-plan-20261227/out_g_mix/summary.json"
DEV_RUNS = ["town10_clear", "town10_cloudy", "town10_sunset",
            "town10_rain_tr", "town12_clear", "town12_cloudy",
            "town12_sunset", "town12_rain_tr"]
FN_COST, FP_COST = 0.0255, 0.0033
rows = json.load(open(os.path.join(OUT, "features.json")))
summary = json.load(open(SUMMARY))
held = {(r["run"], r["index"]) for sec in ("eval15_rows", "val_rows", "disp50_rows")
        for r in summary[sec]}
dev = [r for r in rows if r["run"] in DEV_RUNS and (r["run"], r["index"]) not in held]
feats = sorted(rows[0]["feat"].keys())
by_key = {(r["run"], r["index"]): r for r in rows}


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv); ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def conf(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / max(tp + fn, 1), "fp_rate": fp / max(fp + tn, 1)}


def pick_thr(y, s, mode):
    y = np.asarray(y); s = np.asarray(s, float)
    cand = np.unique(np.percentile(s, np.linspace(0, 100, 801)))
    best = None
    for t in cand:
        c = conf(y, s >= t)
        if mode == "cost":
            obj = c["fp"] * FP_COST + c["fn"] * FN_COST
            key = (obj, c["fp"])
        elif mode == "balanced":
            key = (-(c["recall"] + 1 - c["fp_rate"]) / 2, c["fp"])
        elif mode == "recall95":
            key = (0 if c["recall"] >= 0.95 else 1, c["fp_rate"], -c["recall"])
        elif mode == "fp10":
            key = (0 if c["fp_rate"] <= 0.10 else 1, -c["recall"], c["fp_rate"])
        if best is None or key < best[0]:
            best = (key, float(t), c)
    return best[1], best[2]


def downstream(score_fn, thr, smooth=False):
    # score_fn(run,index)->score ; smooth는 과거4 표본 중앙값
    run_idxs = {}
    for r in rows:
        run_idxs.setdefault(r["run"], []).append(r["index"])
    for k in run_idxs:
        run_idxs[k] = sorted(set(run_idxs[k]))
    cache = {}
    def sc(run, idx):
        if (run, idx) not in cache:
            if smooth:
                idxs = run_idxs[run]; pos = idxs.index(idx)
                cache[(run, idx)] = float(np.median(
                    [score_fn(run, idxs[max(0, pos - d)]) for d in range(5)]))
            else:
                cache[(run, idx)] = score_fn(run, idx)
        return cache[(run, idx)]
    out = {}
    for name, sec in (("eval15", "eval15_rows"), ("val29", "val_rows"),
                      ("disp50", "disp50_rows")):
        ss, ee, cc, yy, pp = [], [], [], [], []
        for r in summary[sec]:
            pred = sc(r["run"], r["index"]) >= thr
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


# 특징별 런 평균
run_means = {}
for run in sorted(set(r["run"] for r in rows)):
    sub = [r for r in rows if r["run"] == run]
    run_means[run] = {k: float(np.mean([r["feat"][k] for r in sub])) for k in feats}
print("run means dark/grad/sat/topgray/botbright/lum")
for run, m in run_means.items():
    print(run, [round(m[k], 4) for k in
                ("dark_frac", "grad_mean", "sat_mean", "top_gray", "bot_bright", "lum_mean")])

y_dev = np.array([r["rain"] for r in dev])
results = {}

# 1) 단일 특징: 개발 AUC, 타운 교차(한 타운 학습->다른 타운), 임계값 방식별 하류
for k in feats:
    for sign in (1, -1):
        s_dev = sign * np.array([r["feat"][k] for r in dev])
        a = auc(y_dev, s_dev)
        if a < 0.6:
            continue
        entry = {"sign": sign, "auc_dev": a, "modes": {}}
        # 타운 교차 AUC
        for tr_town, te_town in (("town10", "town12"), ("town12", "town10")):
            te = [r for r in dev if r["run"].startswith(te_town)]
            entry[f"auc_{te_town}"] = auc([r["rain"] for r in te],
                                          sign * np.array([r["feat"][k] for r in te]))
        for mode in ("cost", "balanced", "recall95", "fp10"):
            thr, c = pick_thr(y_dev, s_dev, mode)
            ds = downstream(lambda run, idx, k=k, sign=sign:
                            sign * by_key[(run, idx)]["feat"][k], thr)
            ds_s = downstream(lambda run, idx, k=k, sign=sign:
                              sign * by_key[(run, idx)]["feat"][k], thr, smooth=True)
            entry["modes"][mode] = {"thr_signed": thr, "dev_conf": c,
                                    "downstream": ds, "downstream_smooth": ds_s}
        results[f"single:{k}"] = entry
        print("single", k, sign, round(a, 4),
              {m: (round(v["downstream"]["eval15"]["delta"], 4),
                   v["downstream"]["eval15"]["conf"])
               for m, v in entry["modes"].items()})

# 2) 소수 특징 로지스틱 (강한 규제 + 클래스 균형)
subsets = {
    "logreg_dark_grad": ["dark_frac", "grad_mean"],
    "logreg_dark_grad_sat": ["dark_frac", "grad_mean", "sat_mean"],
    "logreg_top5": ["dark_frac", "grad_mean", "lum_p10", "lum_p50", "lum_mean"],
    "logreg_all_C001": feats,
    "logreg_all_C01": feats,
}
for name, cols in subsets.items():
    C = 0.01 if name.endswith("C001") else 0.1 if name.endswith("C01") else 0.1
    X = np.array([[r["feat"][k] for k in cols] for r in dev])
    # 타운 교차 점수
    oof = np.full(len(dev), np.nan)
    for te_town in ("town10", "town12"):
        tr = [i for i, r in enumerate(dev) if not r["run"].startswith(te_town)]
        te = [i for i, r in enumerate(dev) if r["run"].startswith(te_town)]
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, alpha=1.0 / C,
                                             class_weight="balanced"))
        m.fit(X[tr], y_dev[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, alpha=1.0 / C,
                                             class_weight="balanced"))
    model.fit(X, y_dev)
    def score_fn(run, idx, cols=cols, model=model):
        x = np.array([[by_key[(run, idx)]["feat"][k] for k in cols]])
        return float(model.predict_proba(x)[0, 1])
    entry = {"cols": cols, "auc_town_cv": auc(y_dev, oof), "modes": {}}
    for mode in ("cost", "balanced", "recall95", "fp10"):
        thr, c = pick_thr(y_dev, oof, mode)  # 임계값은 교차검증 점수에서
        entry["modes"][mode] = {"thr": thr, "dev_cv_conf": c,
                                "downstream": downstream(score_fn, thr),
                                "downstream_smooth": downstream(score_fn, thr, smooth=True)}
    results[name] = entry
    print(name, "townCV auc", round(entry["auc_town_cv"], 4),
          {m: (round(v["downstream"]["eval15"]["delta"], 4),
               v["downstream"]["eval15"]["conf"])
           for m, v in entry["modes"].items()})

json.dump({"run_means": run_means, "results": results},
          open(os.path.join(OUT, "metrics_v2.json"), "w"), indent=1)
print("DONE v2")
