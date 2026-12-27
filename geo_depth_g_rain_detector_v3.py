#!/usr/bin/env python3
"""G안 비 감지 v3: 빗줄기/젖은 노면 특화 특징 추가.

v1/v2 교훈: 전역 밝기/채도 통계는 타운·장면 차이와 섞인다.
v3는 비 자체의 신호를 노린다.
- 하늘 영역 고주파 에너지와 방향성(빗줄기는 세로 방향 경계가 많다)
- 연속 표본 프레임 간 고주파 시간 깜빡임(빗방울은 프레임마다 무작위)
- 노면 영역 반사 밝기/채도 저하
평가는 v2와 동일: 개발은 학습 런만, 대표15/검증29/표시50 제외,
타운 교차검증으로 임계값 선택, 하류 SSIM은 기존 수치 조합.
"""
import json, os, re
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

DATA = "/mnt/data/suhlee/g-plan-20261227/b-depth-data"
OUT = "/mnt/data/suhlee/g-plan-20261227/out_g_rain_detector"
SUMMARY = "/mnt/data/suhlee/g-plan-20261227/out_g_mix/summary.json"
CAMS = ["front", "rear", "left", "right"]
DEV_RUNS = ["town10_clear", "town10_cloudy", "town10_sunset",
            "town10_rain_tr", "town12_clear", "town12_cloudy",
            "town12_sunset", "town12_rain_tr"]
ALL_RUNS = DEV_RUNS + ["town10_rain", "town15_clear", "town10_disp"]
FN_COST, FP_COST = 0.0255, 0.0033


def frame_indices(run):
    out = []
    for name in os.listdir(os.path.join(DATA, run)):
        m = re.fullmatch(r"frame_(\d+)", name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def load_lum_sat(run, idx, cam):
    p = os.path.join(DATA, run, f"frame_{idx:06d}", f"{cam}.png")
    im = Image.open(p).convert("RGB").resize((320, 180), Image.BILINEAR)
    a = np.asarray(im).astype(np.float32) / 255.0
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return lum, sat, a


def hp(x):
    """고주파 성분: 원본 - 3x3 평균 (가장자리 패딩)."""
    p = np.pad(x, 1, mode="edge")
    blur = sum(p[i:i + x.shape[0], j:j + x.shape[1]]
               for i in range(3) for j in range(3)) / 9.0
    return x - blur


def cam_features(run, idx, prev_idx):
    lum, sat, a = load_lum_sat(run, idx, "front")  # 자리표시, 아래서 교체
    return lum, sat, a


def frame_features(run, idx, prev_idx):
    per = []
    for cam in CAMS:
        lum, sat, a = load_lum_sat(run, idx, cam)
        top, bot = slice(0, 60), slice(120, 180)
        h = hp(lum)
        gx = np.abs(np.diff(lum, axis=1)); gy = np.abs(np.diff(lum, axis=0))
        f = {
            "sat_p50": np.percentile(sat, 50),
            "sat_mean": sat.mean(),
            "dark_frac": (lum < 0.15).mean(),
            "top_gray": (sat[top] < 0.08).mean(),
            "top_sat": sat[top].mean(),
            "top_hp": np.abs(h[top]).mean(),
            "top_hp_p95": np.percentile(np.abs(h[top]), 95),
            "hp_mean": np.abs(h).mean(),
            "grad_aniso_top": gx[top].mean() / max(gy[:59].mean(), 1e-6),
            "bot_hp": np.abs(h[bot]).mean(),
            "bot_sat": sat[bot].mean(),
            "bot_bright": (lum[bot] > 0.7).mean(),
            "bot_lum_std": lum[bot].std(),
            "lum_std": lum.std(),
            "blue_top": (a[top, :, 2] - a[top, :, 0]).mean(),
        }
        if prev_idx is not None:
            plum, _, _ = load_lum_sat(run, prev_idx, cam)
            d = hp(lum - plum)
            f["flicker_top"] = np.abs(d[top]).mean()
            f["flicker_all"] = np.abs(d).mean()
            f["diff_top"] = np.abs(lum[top] - plum[top]).mean()
        else:
            f["flicker_top"] = 0.0; f["flicker_all"] = 0.0; f["diff_top"] = 0.0
        per.append(f)
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]}


def collect(cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    rows = []
    for run in ALL_RUNS:
        idxs = frame_indices(run)
        for i, idx in enumerate(idxs):
            prev = idxs[i - 1] if i > 0 else None
            rows.append({"run": run, "index": idx, "rain": int("rain" in run),
                         "feat": frame_features(run, idx, prev)})
        print(run, len(idxs), flush=True)
    json.dump(rows, open(cache, "w"))
    return rows


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg]); order = np.argsort(allv)
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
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
            key = (c["fp"] * FP_COST + c["fn"] * FN_COST, c["fp"])
        elif mode == "balanced":
            key = (-(c["recall"] + 1 - c["fp_rate"]) / 2, c["fp"])
        elif mode == "recall95":
            key = (0 if c["recall"] >= 0.95 else 1, c["fp_rate"], -c["recall"])
        if best is None or key < best[0]:
            best = (key, float(t), c)
    return best[1], best[2]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = collect(os.path.join(OUT, "features_v3.json"))
    summary = json.load(open(SUMMARY))
    held = {(r["run"], r["index"]) for sec in ("eval15_rows", "val_rows", "disp50_rows")
            for r in summary[sec]}
    dev = [r for r in rows if r["run"] in DEV_RUNS and (r["run"], r["index"]) not in held]
    by_key = {(r["run"], r["index"]): r for r in rows}
    feats = sorted(rows[0]["feat"].keys())
    y = np.array([r["rain"] for r in dev])
    run_idxs = {run: frame_indices(run) for run in ALL_RUNS}

    def downstream(score_fn, thr, smooth=False):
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

    results = {}
    for k in feats:
        for sign in (1, -1):
            s = sign * np.array([r["feat"][k] for r in dev])
            a = auc(y, s)
            if a < 0.62:
                continue
            entry = {"sign": sign, "auc_dev": a, "modes": {}}
            for mode in ("cost", "balanced", "recall95"):
                thr, c = pick_thr(y, s, mode)
                fn = lambda run, idx, k=k, sign=sign: sign * by_key[(run, idx)]["feat"][k]
                entry["modes"][mode] = {"thr_signed": thr, "dev_conf": c,
                                        "downstream": downstream(fn, thr),
                                        "downstream_smooth": downstream(fn, thr, True)}
            results[f"single:{k}"] = entry
            print("single", k, sign, round(a, 4),
                  {m: round(v["downstream"]["eval15"]["delta"], 4)
                   for m, v in entry["modes"].items()}, flush=True)

    subsets = {
        "logreg_rain_signals": ["sat_p50", "flicker_top", "top_hp", "dark_frac"],
        "logreg_rain_signals2": ["sat_p50", "flicker_top", "top_gray", "bot_bright"],
        "logreg_all_v3": feats,
    }
    for name, cols in subsets.items():
        X = np.array([[r["feat"][k] for k in cols] for r in dev])
        oof = np.full(len(dev), np.nan)
        for te_town in ("town10", "town12"):
            tr = [i for i, r in enumerate(dev) if not r["run"].startswith(te_town)]
            te = [i for i, r in enumerate(dev) if r["run"].startswith(te_town)]
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, alpha=10.0,
                                                 class_weight="balanced"))
            m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, alpha=10.0,
                                                 class_weight="balanced"))
        model.fit(X, y)
        def fn(run, idx, cols=cols, model=model):
            x = np.array([[by_key[(run, idx)]["feat"][k] for k in cols]])
            return float(model.predict_proba(x)[0, 1])
        entry = {"cols": cols, "auc_town_cv": auc(y, oof), "modes": {}}
        for mode in ("cost", "balanced", "recall95"):
            thr, c = pick_thr(y, oof, mode)
            entry["modes"][mode] = {"thr": thr, "dev_cv_conf": c,
                                    "downstream": downstream(fn, thr),
                                    "downstream_smooth": downstream(fn, thr, True)}
        results[name] = entry
        print(name, round(entry["auc_town_cv"], 4),
              {m: round(v["downstream"]["eval15"]["delta"], 4)
               for m, v in entry["modes"].items()}, flush=True)

    run_means = {}
    for run in ALL_RUNS:
        sub = [r for r in rows if r["run"] == run]
        run_means[run] = {k: float(np.mean([r["feat"][k] for r in sub])) for k in feats}
    json.dump({"run_means": run_means, "results": results},
              open(os.path.join(OUT, "metrics_v3.json"), "w"), indent=1)
    print("DONE v3")


if __name__ == "__main__":
    main()
