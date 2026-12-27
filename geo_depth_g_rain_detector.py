#!/usr/bin/env python3
"""G안 비 감지 기준 실험 (깊이센서, 서브1).

질문: 날씨 라벨(오라클) 없이 어안 RGB 통계만으로 비를 판정해
과거8장 지면 누적 스위치를 켜면, 오라클 비 조건부 누적의
대표15 게이트 통과(+0.0101)가 유지되는가? 오탐/미탐 비용은?

설계:
- 추론 입력은 어안4 RGB뿐이다. meta.json의 weather와 런 이름은
  학습/평가 라벨로만 쓰고 특징에 넣지 않는다. 깊이/시맨틱 GT 미사용.
- 탐지기 개발(학습+임계값 선택)은 학습 런(town10/12의
  clear/cloudy/sunset/rain_tr)에서만 한다. 대표15(town10_rain,
  town15_clear 포함)와 검증29, 표시50 프레임은 개발에서 제외한다.
- 후보: 단일 특징 임계값들, 로지스틱 회귀, 랜덤포레스트.
  임계값은 비용 가중 오차(미탐 1건 = 오탐 약 7.7건, 대표15
  비 이득 +0.0255/장 대 맑음 손해 -0.0033/장)로 고른다.
- 시간 평활: 현재+과거 4개 표본 프레임 점수의 중앙값(과거만 사용).
- 하류 SSIM은 기존 G안 2차 summary.json의 프레임별 body/accum8
  수치를 그대로 조합한다(재렌더 없음, 에고 Model3 동일).
"""
import argparse, json, math, os, re, time
import numpy as np
from PIL import Image

DATA = "/mnt/data/suhlee/g-plan-20261227/b-depth-data"
OUT = "/mnt/data/suhlee/g-plan-20261227/out_g_rain_detector"
SUMMARY = "/mnt/data/suhlee/g-plan-20261227/out_g_mix/summary.json"
CAMS = ["front", "rear", "left", "right"]
DEV_RUNS = ["town10_clear", "town10_cloudy", "town10_sunset",
            "town10_rain_tr", "town12_clear", "town12_cloudy",
            "town12_sunset", "town12_rain_tr"]
ALL_RUNS = DEV_RUNS + ["town10_rain", "town15_clear", "town10_disp"]
FN_COST = 0.0255   # 대표15 비 프레임 누적 이득/장
FP_COST = 0.0033   # 대표15 맑음 프레임 누적 손해/장


def frame_indices(run):
    d = os.path.join(DATA, run)
    out = []
    for name in os.listdir(d):
        m = re.fullmatch(r"frame_(\d+)", name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def img_features(path):
    im = Image.open(path).convert("RGB").resize((320, 180), Image.BILINEAR)
    a = np.asarray(im).astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    top = slice(0, 60)        # 하늘 쪽
    bot = slice(120, 180)     # 노면 쪽
    f = {
        "lum_mean": lum.mean(), "lum_std": lum.std(),
        "lum_p10": np.percentile(lum, 10), "lum_p50": np.percentile(lum, 50),
        "lum_p90": np.percentile(lum, 90),
        "sat_mean": sat.mean(), "sat_p50": np.percentile(sat, 50),
        "blue_ratio": (b - r).mean(), "gray_frac": (sat < 0.08).mean(),
        "dark_frac": (lum < 0.15).mean(), "bright_frac": (lum > 0.85).mean(),
        "grad_mean": (gx.mean() + gy.mean()) / 2,
        "grad_p95": np.percentile(np.concatenate([gx.ravel(), gy.ravel()]), 95),
        "top_lum": lum[top].mean(), "top_sat": sat[top].mean(),
        "top_gray": (sat[top] < 0.08).mean(),
        "bot_lum": lum[bot].mean(), "bot_sat": sat[bot].mean(),
        "bot_bright": (lum[bot] > 0.7).mean(),
        "bot_grad": (np.abs(np.diff(lum[bot], axis=1)).mean()),
        "colorfulness": np.sqrt(((r - g) ** 2).mean() +
                                ((0.5 * (r + g) - b) ** 2).mean()),
    }
    return f


def frame_features(run, idx):
    per = []
    for cam in CAMS:
        p = os.path.join(DATA, run, f"frame_{idx:06d}", f"{cam}.png")
        per.append(img_features(p))
    keys = per[0].keys()
    return {k: float(np.mean([p[k] for p in per])) for k in keys}


def collect(cache_path):
    if os.path.exists(cache_path):
        return json.load(open(cache_path))
    rows = []
    t0 = time.time()
    for run in ALL_RUNS:
        idxs = frame_indices(run)
        for i, idx in enumerate(idxs):
            rows.append({"run": run, "index": idx,
                         "rain": int("rain" in run),
                         "feat": frame_features(run, idx)})
        print(run, len(idxs), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(rows, open(cache_path, "w"))
    return rows


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    # 동점 평균 순위
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def best_threshold(y, s):
    """비용 가중 오차를 최소화하는 임계값. s>=t 이면 비."""
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    cand = np.unique(np.percentile(s, np.linspace(0, 100, 401)))
    best = None
    for t in cand:
        pred = s >= t
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        cost = fp * FP_COST + fn * FN_COST
        if best is None or cost < best[0]:
            best = (cost, float(t), fp, fn)
    return best  # cost, t, fp, fn


def confusion(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / max(tp + fn, 1), "fp_rate": fp / max(fp + tn, 1),
            "precision": tp / max(tp + fp, 1),
            "acc": (tp + tn) / max(tp + fn + fp + tn, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = collect(os.path.join(args.out, "features.json"))
    summary = json.load(open(SUMMARY))
    held = set()
    for sec in ("eval15_rows", "val_rows", "disp50_rows"):
        for r in summary[sec]:
            held.add((r["run"], r["index"]))
    feat_names = sorted(rows[0]["feat"].keys())
    dev = [r for r in rows if r["run"] in DEV_RUNS
           and (r["run"], r["index"]) not in held]
    print("dev", len(dev), "rain", sum(r["rain"] for r in dev))
    X = np.array([[r["feat"][k] for k in feat_names] for r in dev])
    y = np.array([r["rain"] for r in dev])

    # 런 단위 교차검증: 한 런을 빼고 학습해 그 런에서 평가
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    def make_model(kind):
        if kind == "logreg":
            return make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=2000, C=1.0))
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                      random_state=0, n_jobs=8)

    cv = {}
    for kind in ("logreg", "rf"):
        oof = np.full(len(dev), np.nan)
        for run in DEV_RUNS:
            tr = [i for i, r in enumerate(dev) if r["run"] != run]
            te = [i for i, r in enumerate(dev) if r["run"] == run]
            if len(set(y[tr])) < 2 or not te:
                continue
            m = make_model(kind).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        cost, t, fp, fn = best_threshold(y, oof)
        cv[kind] = {"auc_run_cv": auc(y, oof), "thr": t,
                    "conf_at_thr": confusion(y, oof >= t)}
        print(kind, cv[kind])

    # 단일 특징 기준 (방향 자동 선택)
    single = {}
    for j, k in enumerate(feat_names):
        for sign in (1, -1):
            s = sign * X[:, j]
            a = auc(y, s)
            if k not in single or a > single[k]["auc_dev"]:
                cost, t, fp, fn = best_threshold(y, s)
                single[k] = {"auc_dev": a, "sign": sign, "thr_signed": t,
                             "conf_dev": confusion(y, s >= t)}
    single_sorted = sorted(single.items(), key=lambda kv: -kv[1]["auc_dev"])
    print("single top", [(k, round(v["auc_dev"], 4)) for k, v in single_sorted[:5]])

    # 최종 모델: 개발 전체로 학습, 임계값은 런 교차검증 점수에서 선택
    kind = "logreg" if cv["logreg"]["auc_run_cv"] >= cv["rf"]["auc_run_cv"] else "rf"
    model = make_model(kind).fit(X, y)
    thr = cv[kind]["thr"]
    print("chosen", kind, "thr", thr)

    # 모든 프레임 점수 + 시간 평활(현재+과거4 표본 중앙값)
    by_key = {}
    Xall = np.array([[r["feat"][k] for k in feat_names] for r in rows])
    scores = model.predict_proba(Xall)[:, 1]
    for r, s in zip(rows, scores):
        r["score"] = float(s)
        by_key[(r["run"], r["index"])] = r
    run_idxs = {run: frame_indices(run) for run in ALL_RUNS}
    for r in rows:
        idxs = run_idxs[r["run"]]
        pos = idxs.index(r["index"])
        past = [by_key[(r["run"], idxs[max(0, pos - d)])]["score"]
                for d in range(0, 5)]
        r["score_smooth"] = float(np.median(past))
        r["pred"] = int(r["score"] >= thr)
        r["pred_smooth"] = int(r["score_smooth"] >= thr)

    # 탐지 성능: 런별 / 집합별
    det = {}
    for run in ALL_RUNS:
        sub = [r for r in rows if r["run"] == run]
        det[run] = {"n": len(sub), "rain": int(sub[0]["rain"]),
                    "score_mean": float(np.mean([r["score"] for r in sub])),
                    "conf": confusion([r["rain"] for r in sub],
                                      [r["pred"] for r in sub]),
                    "conf_smooth": confusion([r["rain"] for r in sub],
                                             [r["pred_smooth"] for r in sub])}
    for name, sec in (("eval15", "eval15_rows"), ("val29", "val_rows"),
                      ("disp50", "disp50_rows")):
        sub = [by_key[(r["run"], r["index"])] for r in summary[sec]]
        det[name] = {"n": len(sub),
                     "conf": confusion([r["rain"] for r in sub],
                                       [r["pred"] for r in sub]),
                     "conf_smooth": confusion([r["rain"] for r in sub],
                                              [r["pred_smooth"] for r in sub])}

    # 하류 SSIM: 탐지기 스위치 대 본체/오라클/상시 누적
    downstream = {}
    for name, sec in (("eval15", "eval15_rows"), ("val29", "val_rows"),
                      ("disp50", "disp50_rows")):
        arms = {}
        for arm in ("body", "accum8_body", "oracle", "detector",
                    "detector_smooth"):
            ss, ee, cc = [], [], []
            for r in summary[sec]:
                det_row = by_key[(r["run"], r["index"])]
                if arm == "body":
                    src = "body"
                elif arm == "accum8_body":
                    src = "accum8_body"
                elif arm == "oracle":
                    src = "accum8_body" if det_row["rain"] else "body"
                elif arm == "detector":
                    src = "accum8_body" if det_row["pred"] else "body"
                else:
                    src = "accum8_body" if det_row["pred_smooth"] else "body"
                ss.append(r["arms"][src]["ssim_gt"])
                ee.append(r["arms"][src]["edge_f1_gt"])
                cc.append(r["coverage"][src])
            arms[arm] = {"ssim": float(np.mean(ss)),
                         "edge": float(np.mean(ee)),
                         "coverage": float(np.mean(cc))}
        base = arms["body"]["ssim"]; be = arms["body"]["edge"]
        for arm in arms:
            arms[arm]["delta"] = arms[arm]["ssim"] - base
            arms[arm]["edge_retention"] = arms[arm]["edge"] / be
            arms[arm]["gate"] = bool(arms[arm]["delta"] >= 0.01 and
                                     arms[arm]["edge_retention"] >= 0.8 and
                                     arms[arm]["coverage"] >= 0.85)
        # 오탐/미탐 비용 분해 (오라클 대비)
        fp_cost = fn_cost = 0.0
        for r in summary[sec]:
            d = by_key[(r["run"], r["index"])]
            delta = (r["arms"]["accum8_body"]["ssim_gt"] -
                     r["arms"]["body"]["ssim_gt"])
            if d["pred"] and not d["rain"]:
                fp_cost += delta
            if not d["pred"] and d["rain"]:
                fn_cost += -delta
        arms["_cost"] = {"fp_total_delta": fp_cost / len(summary[sec]),
                         "fn_total_delta": fn_cost / len(summary[sec])}
        downstream[name] = arms
        print(name, {k: round(v["ssim"], 4) for k, v in arms.items()
                     if not k.startswith("_")})

    # 임계값 스윕: 대표15 게이트가 유지되는 임계값 구간
    sweep = []
    for t in np.linspace(0.05, 0.95, 19):
        ss = []
        for r in summary["eval15_rows"]:
            d = by_key[(r["run"], r["index"])]
            src = "accum8_body" if d["score_smooth"] >= t else "body"
            ss.append(r["arms"][src]["ssim_gt"])
        sweep.append({"thr": float(t), "eval15_ssim": float(np.mean(ss))})

    coef = None
    if kind == "logreg":
        lr = model.named_steps["logisticregression"]
        coef = {k: float(c) for k, c in zip(feat_names, lr.coef_[0])}
    result = {
        "condition": "fisheye4 RGB only for detector; depth sensor pipeline "
                     "unchanged; no semantic GT; ego Model3 (existing renders)",
        "dev_n": len(dev), "dev_rain": int(y.sum()),
        "feat_names": feat_names, "cv": cv,
        "single_top5": {k: v for k, v in single_sorted[:5]},
        "chosen": kind, "threshold": thr, "coef": coef,
        "fn_cost_per_frame": FN_COST, "fp_cost_per_frame": FP_COST,
        "detection": det, "downstream": downstream, "thr_sweep_smooth": sweep,
        "eval15_scores": [
            {"id": r["id"], "rain": by_key[(r["run"], r["index"])]["rain"],
             "score": by_key[(r["run"], r["index"])]["score"],
             "score_smooth": by_key[(r["run"], r["index"])]["score_smooth"],
             "body": r["arms"]["body"]["ssim_gt"],
             "accum8": r["arms"]["accum8_body"]["ssim_gt"]}
            for r in summary["eval15_rows"]],
    }
    json.dump(result, open(os.path.join(args.out, "metrics.json"), "w"),
              indent=1)
    json.dump(rows, open(os.path.join(args.out, "scores.json"), "w"))
    print("DONE", args.out)


if __name__ == "__main__":
    main()
