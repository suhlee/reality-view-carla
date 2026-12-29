import json, os, statistics
OUT = "/mnt/data/suhlee/g-plan-20261227/out_g_depth1920"
ev = json.load(open(os.path.join(OUT, "summary_eval_depth_edge_loss.json")))
agg = ev["agg"]
segs = ["eval15", "clear9", "rain6", "disp50", "val29"]

def arm(seg, name):
    a = agg[seg]["arms"][name]
    return {k: a.get(k) for k in ("ssim_gt", "edge_f1", "coverage",
                                  "psnr_gt") if k in a}

res = {"condition": ev.get("condition"), "eval_sec": ev.get("eval_sec"),
       "design": "depth discontinuity pixel L1 weight x2 "
                 "(|dlogz|>0.10, 3x3 dilate), depth1920+alpha0, "
                 "single variable vs alpha0 seed confirmation",
       "gate": {"delta_ssim_min": 0.01, "edge_retention_min": 0.80,
                "coverage_min": 0.85},
       "segments": {}}
for seg in segs:
    entry = {}
    for scale in ("scale090", "scale08"):
        base = [arm(seg, f"depth1920_alpha0_s{s}_{scale}")
                for s in (0, 1, 2)]
        cand = [arm(seg, f"depth1920_alpha0_dedge2_s{s}_{scale}")
                for s in (0, 1, 2)]
        bm = statistics.mean(v["ssim_gt"] for v in base)
        cm = statistics.mean(v["ssim_gt"] for v in cand)
        e = {"baseline_seeds": base, "candidate_seeds": cand,
             "baseline_ssim_mean": round(bm, 4),
             "candidate_ssim_mean": round(cm, 4),
             "delta_ssim": round(cm - bm, 4),
             "candidate_ssim_range": round(
                 max(v["ssim_gt"] for v in cand)
                 - min(v["ssim_gt"] for v in cand), 4)}
        if all("edge_f1" in v for v in base + cand):
            be = statistics.mean(v["edge_f1"] for v in base)
            ce = statistics.mean(v["edge_f1"] for v in cand)
            e["baseline_edge_mean"] = round(be, 4)
            e["candidate_edge_mean"] = round(ce, 4)
            e["edge_retention"] = round(ce / be, 4) if be else None
        if all("coverage" in v for v in cand):
            e["candidate_coverage_mean"] = round(
                statistics.mean(v["coverage"] for v in cand), 4)
        entry[scale] = e
    res["segments"][seg] = entry
main = res["segments"]["eval15"]["scale090"]
res["gate_verdict"] = {
    "delta_ssim": main["delta_ssim"],
    "delta_pass": main["delta_ssim"] >= 0.01,
    "edge_retention": main.get("edge_retention"),
    "edge_pass": (main.get("edge_retention") or 0) >= 0.80,
    "coverage": main.get("candidate_coverage_mean"),
    "coverage_pass": (main.get("candidate_coverage_mean") or 0) >= 0.85}
res["gate_verdict"]["all_pass"] = all(
    res["gate_verdict"][k] for k in
    ("delta_pass", "edge_pass", "coverage_pass"))
try:
    res["timing"] = json.load(open(os.path.join(OUT, "timing.json")))
except Exception as exc:
    res["timing_error"] = str(exc)
for s in (0, 1, 2):
    p = os.path.join(OUT, f"train_info_depth1920_alpha0_dedge2_s{s}.json")
    if os.path.exists(p):
        res.setdefault("train_info", {})[f"s{s}"] = json.load(open(p))
json.dump(res, open(os.path.join(OUT, "summary_depth_edge_loss_final.json"),
                    "w"), ensure_ascii=False, indent=1)
lines = ["# G안 깊이 기반 엣지 가중 손실 (자동 생성, 판정 의견은 "
         "에이전트 보고 참조)", ""]
for seg in segs:
    e = res["segments"][seg]["scale090"]
    lines.append(
        f"- {seg} scale090: 기준선 씨앗평균 {e['baseline_ssim_mean']} -> "
        f"후보 {e['candidate_ssim_mean']} (Δ{e['delta_ssim']:+.4f}), "
        f"엣지 유지 {e.get('edge_retention')}, "
        f"커버리지 {e.get('candidate_coverage_mean')}")
lines.append(f"- 게이트: {json.dumps(res['gate_verdict'], ensure_ascii=False)}")
open(os.path.join(OUT, "report_depth_edge_loss_auto.md"), "w").write(
    "\n".join(lines) + "\n")
print(json.dumps(res["gate_verdict"], ensure_ascii=False))
print(json.dumps({s: res["segments"][s]["scale090"]["delta_ssim"]
                  for s in segs}, ensure_ascii=False))
