#!/usr/bin/env python3
"""rows_eval.json -> summary.json 집계 (서브2 L 밀도·렌더)."""
import json, os, statistics, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "rows_eval.json")))
meta = json.load(open(os.path.join(HERE, "eval_meta.json"))) \
    if os.path.exists(os.path.join(HERE, "eval_meta.json")) else {}
timing = json.load(open(os.path.join(HERE, "timing.json"))) \
    if os.path.exists(os.path.join(HERE, "timing.json")) else {}

EVAL15 = {("town15_clear", 10), ("town15_clear", 82), ("town15_clear", 124),
          ("town15_clear", 163), ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34), ("town12_cloudy", 199)}
SUBSETS = {
    "eval15": lambda r: (r["run"], r["index"]) in EVAL15,
    "clear9": lambda r: (r["run"], r["index"]) in EVAL15
    and r["run"] != "town10_rain",
    "rain6": lambda r: r["run"] == "town10_rain"
    and (r["run"], r["index"]) in EVAL15,
    "disp50": lambda r: r["run"] == "town10_disp",
    "val29": lambda r: (r["run"], r["index"]) not in EVAL15
    and r["run"] != "town10_disp",
}
arms = sorted({a for r in rows for a in r["arms"]})


def agg(sub_rows, arm, field, metric):
    vals = [r["arms"][arm][field][metric] for r in sub_rows
            if arm in r["arms"]]
    return round(float(np.mean(vals)), 4) if vals else None


summary = {"meta": meta, "timing": timing, "subsets": {}}
for key, pred in SUBSETS.items():
    sub = [r for r in rows if pred(r)]
    entry = {"n": len(sub), "arms": {}}
    for arm in arms:
        if not any(arm in r["arms"] for r in sub):
            continue
        entry["arms"][arm] = {
            f"{field}_{metric}": agg(sub, arm, field, metric)
            for field in ("native", "common768", "far_native",
                          "far_common768")
            for metric in ("ssim", "edge_f1")}
        entry["arms"][arm]["coverage"] = round(float(np.mean(
            [r["arms"][arm]["coverage"] for r in sub if arm in r["arms"]])), 4)
        entry["arms"][arm]["hole_frac"] = round(float(np.mean(
            [r["arms"][arm]["hole_frac"] for r in sub if arm in r["arms"]])), 4)
    summary["subsets"][key] = entry

# 씨앗 평균 그룹: arm 템플릿 {arm}_..._s{seed}_... -> seed mean/std
def seed_group(template):
    """template에 {s} 포함. subset별 common768 ssim 씨앗값/평균."""
    out = {}
    for key in SUBSETS:
        vals = []
        for s in (0, 1, 2):
            a = template.format(s=s)
            v = summary["subsets"][key]["arms"].get(a, {}).get(
                "common768_ssim")
            if v is not None:
                vals.append(v)
        if vals:
            out[key] = {"vals": vals,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4)}
    return out


GROUPS = {}
for arm in ("g_ctrl", "l_tan"):
    for cap in (75, 150, 300):
        GROUPS[f"{arm}_cap{cap}k_infer"] = f"{arm}_s{{s}}_cap{cap}k_r768"
    GROUPS[f"{arm}_cap150k_retrain"] = f"{arm}_cap150_s{{s}}_cap150k_r768"
    for w in (768, 1024, 1280):
        GROUPS[f"{arm}_render{w}"] = f"{arm}_s{{s}}_cap75k_r{w}"
        GROUPS[f"{arm}_train768_render{w}"] = \
            f"{arm}_r768_s{{s}}_cap75k_r{w}"
summary["seed_groups_common768_ssim"] = {
    k: seed_group(v) for k, v in GROUPS.items()}

# 핵심 대비: 밀도/렌더 개선량과 L-g 차이 (씨앗 평균, subset별)
def gm(group, subset):
    return summary["seed_groups_common768_ssim"].get(group, {}).get(
        subset, {}).get("mean")


contrasts = {}
for subset in SUBSETS:
    c = {}
    for arm in ("g_ctrl", "l_tan"):
        base = gm(f"{arm}_cap75k_infer", subset)
        for name, group in (
                ("cap150_infer", f"{arm}_cap150k_infer"),
                ("cap300_infer", f"{arm}_cap300k_infer"),
                ("cap150_retrain", f"{arm}_cap150k_retrain"),
                ("render1024", f"{arm}_render1024"),
                ("render1280", f"{arm}_render1280"),
                ("train768_render768", f"{arm}_train768_render768"),
                ("train768_render1024", f"{arm}_train768_render1024"),
                ("train768_render1280", f"{arm}_train768_render1280")):
            v = gm(group, subset)
            if base is not None and v is not None:
                c[f"{arm}_{name}_minus_base"] = round(v - base, 4)
    for cond in ("cap75k_infer", "cap150k_infer", "cap300k_infer",
                 "cap150k_retrain", "render1024", "render1280",
                 "train768_render768", "train768_render1024",
                 "train768_render1280"):
        lv, gv = gm(f"l_tan_{cond}", subset), gm(f"g_ctrl_{cond}", subset)
        if lv is not None and gv is not None:
            c[f"l_minus_g_{cond}"] = round(lv - gv, 4)
    body = summary["subsets"][subset]["arms"].get("body_r768", {}).get(
        "common768_ssim")
    if body is not None:
        c["body_r768"] = body
        for group in GROUPS:
            v = gm(group, subset)
            if v is not None:
                c[f"{group}_minus_body"] = round(v - body, 4)
    contrasts[subset] = c
summary["contrasts_common768_ssim"] = contrasts

# 점 개수 평균
pts = {}
for r in rows:
    for k, v in r.get("pts", {}).items():
        pts.setdefault(k, []).append(v)
summary["pts_mean"] = {k: int(np.mean(v)) for k, v in sorted(pts.items())}

with open(os.path.join(HERE, "summary.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps({"seed_groups": summary["seed_groups_common768_ssim"],
                  "contrasts": contrasts, "pts_mean": summary["pts_mean"]},
                 ensure_ascii=False, indent=1))
