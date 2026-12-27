#!/usr/bin/env python3
"""B안 보강 4종 요약: 팔별 최고 ckpt 지표 + 게이트/쌍비교."""
import json, os
W = os.path.join(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["base", "color", "depth", "semantic", "expand"]
GATE = 0.4383; BASE_LOA = 0.4283

def load(p):
    return json.load(open(p)) if os.path.exists(p) else None

rows = {}
for arm in ARMS:
    best = open(os.path.join(W, f"best-{arm}.txt")).read().split()
    r = {"best_ckpt": int(best[0])}
    for tag in ("best-g2", "best-g3", "best-g7", "cond0-g2", "cond0.6-g2",
                "cond1.0-g2", "seed1-g2", "disp50-g2"):
        m = load(os.path.join(W, f"eval-{arm}-{tag}", "metrics.json"))
        r[tag] = m["mean_all"] if m else None
        if tag == "best-g2" and m:
            r["mean_town15_g2"] = m.get("mean_town15")
            r["mean_rain_g2"] = m.get("mean_rain")
    ts = load(os.path.join(W, f"out-{arm}", "train_summary.json"))
    r["train"] = ts
    if r["best-g2"] and r["cond0-g2"]:
        r["cond_contrib_g2"] = round(
            r["best-g2"]["ssim_gt"] - r["cond0-g2"]["ssim_gt"], 4)
    rows[arm] = r

base_ssim = rows["base"]["best-g2"]["ssim_gt"]
base_edge = rows["base"]["best-g2"]["edge_f1_gt"]
for arm, r in rows.items():
    m = r["best-g2"]
    r["delta_vs_base_g2"] = round(m["ssim_gt"] - base_ssim, 4)
    r["delta_vs_lora_base"] = round(m["ssim_gt"] - BASE_LOA, 4)
    r["edge_retention_vs_base"] = round(m["edge_f1_gt"] / base_edge, 4) \
        if base_edge else None
    r["gate_pass"] = bool(m["ssim_gt"] >= GATE
                          and r["edge_retention_vs_base"] >= 0.8
                          and m["coverage"] >= 0.85)

out = {"date": "2026-12-27", "server": "sub2 gru-System-Product-Name "
       "RTX PRO 6000", "gate_ssim": GATE, "lora_base_ssim": BASE_LOA,
       "recipe": "fresh-lowunet full-train 1600 steps batch4 lr_unet5e-6 "
                 "lr_cond2e-5 warmup50 seed0, ckpt select rep15 cond0.3 g2",
       "arms": rows}
json.dump(out, open(os.path.join(W, "summary.json"), "w"),
          ensure_ascii=False, indent=2)

print("| 팔 | best ck | SSIM g2 | PSNR | 엣지F1 | 커버리지 | cond0 | "
      "조건기여 | cond0.6 | cond1.0 | g3 | g7 | seed1 g2 | disp50 g2 | "
      "Δvs기준재학습 | 엣지유지 | 게이트 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
      "---:|---:|---:|---|")
for arm in ARMS:
    r = rows[arm]; m = r["best-g2"]
    def s(tag):
        return f"{r[tag]['ssim_gt']:.4f}" if r[tag] else "-"
    print(f"| {arm} | {r['best_ckpt']} | {m['ssim_gt']:.4f} | "
          f"{m['psnr_gt']:.2f} | {m['edge_f1_gt']:.4f} | "
          f"{m['coverage']:.4f} | {s('cond0-g2')} | "
          f"{r.get('cond_contrib_g2', float('nan')):+.4f} | "
          f"{s('cond0.6-g2')} | {s('cond1.0-g2')} | {s('best-g3')} | "
          f"{s('best-g7')} | {s('seed1-g2')} | {s('disp50-g2')} | "
          f"{r['delta_vs_base_g2']:+.4f} | "
          f"{r['edge_retention_vs_base']:.3f} | "
          f"{'통과' if r['gate_pass'] else '실패'} |")
print()
for arm in ARMS:
    ts = rows[arm]["train"]
    print(arm, "ckpt_scores", ts["ckpt_scores_g2_cond0.3"],
          "train_pairs", ts["train_pairs"], "epochs", ts["epochs"])
