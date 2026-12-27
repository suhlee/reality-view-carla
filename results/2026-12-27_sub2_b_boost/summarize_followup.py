#!/usr/bin/env python3
"""후속 요약: 가이던스x조건 표(최고 팔 vs 기준) + 시드 평균±흔들림."""
import json, os, statistics
W = os.path.dirname(os.path.abspath(__file__))
BEST = open(os.path.join(W, "best_arm.txt")).read().strip()

def load(p):
    return json.load(open(p))["mean_all"] if os.path.exists(p) else None

def ev(arm, tag):
    return load(os.path.join(W, f"eval-{arm}-{tag}", "metrics.json"))

# guidance x cond 표: 기존 평가 재사용
def cell(arm, g, cs):
    if g == 2 and cs == 0.3:
        return ev(arm, "best-g2")
    if g == 2 and cs == 0:
        return ev(arm, "cond0-g2")
    if g == 2 and cs == 0.6:
        return ev(arm, "cond0.6-g2")
    if cs == 0.3 and g in (3, 7):
        return ev(arm, f"best-g{g}")
    return ev(arm, f"g{g}-cond{cs}")

table = {}
for arm in ("base", BEST):
    table[arm] = {}
    for g in (1.5, 2, 3, 5, 7):
        for cs in (0, 0.3, 0.6):
            m = cell(arm, g, cs)
            if m:
                table[arm][f"g{g}_cond{cs}"] = m

seeds = []
for s in (0, 1, 2):
    if s == 0:
        m, m0, disp = ev(BEST, "best-g2"), ev(BEST, "cond0-g2"), \
            ev(BEST, "disp50-g2")
        ck = open(os.path.join(W, f"best-{BEST}.txt")).read().split()[0]
    else:
        m = ev(f"{BEST}-seed{s}", "best-g2")
        m0 = ev(f"{BEST}-seed{s}", "cond0-g2")
        disp = ev(f"{BEST}-seed{s}", "disp50-g2")
        ck = open(os.path.join(W, f"best-{BEST}-seed{s}.txt")).read() \
            .split()[0]
    seeds.append({"seed": s, "best_ckpt": int(ck), "rep15_g2": m,
                  "cond0_g2": m0, "disp50_g2": disp,
                  "cond_contrib": round(m["ssim_gt"] - m0["ssim_gt"], 4)})
ssims = [r["rep15_g2"]["ssim_gt"] for r in seeds]
seed_stats = {"mean": round(statistics.mean(ssims), 4),
              "stdev": round(statistics.stdev(ssims), 4) if len(ssims) > 1
              else 0.0,
              "min": min(ssims), "max": max(ssims),
              "range": round(max(ssims) - min(ssims), 4)}
out = {"best_arm": BEST, "guidance_cond_table": table, "seeds": seeds,
       "seed_stats": seed_stats, "gate_ssim": 0.4383}
json.dump(out, open(os.path.join(W, "summary_followup.json"), "w"),
          ensure_ascii=False, indent=2)

print(f"최고 팔: {BEST}")
for arm in ("base", BEST):
    print(f"\n[{arm}] SSIM (행 guidance, 열 cond)")
    print("| guidance | cond0 | cond0.3 | cond0.6 | 조건기여(0.3-0) |")
    print("|---:|---:|---:|---:|---:|")
    for g in (1.5, 2, 3, 5, 7):
        cells = [table[arm].get(f"g{g}_cond{cs}") for cs in (0, 0.3, 0.6)]
        vals = [f"{c['ssim_gt']:.4f}" if c else "-" for c in cells]
        contrib = (f"{cells[1]['ssim_gt'] - cells[0]['ssim_gt']:+.4f}"
                   if cells[0] and cells[1] else "-")
        print(f"| {g} | {vals[0]} | {vals[1]} | {vals[2]} | {contrib} |")
print(f"\n[{BEST} 시드 검증] 대표15 g2 cond0.3")
print("| seed | best ck | SSIM | PSNR | 엣지F1 | cond0 | 조건기여 | disp50 |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in seeds:
    m = r["rep15_g2"]
    print(f"| {r['seed']} | {r['best_ckpt']} | {m['ssim_gt']:.4f} | "
          f"{m['psnr_gt']:.2f} | {m['edge_f1_gt']:.4f} | "
          f"{r['cond0_g2']['ssim_gt']:.4f} | {r['cond_contrib']:+.4f} | "
          f"{r['disp50_g2']['ssim_gt']:.4f} |")
print(f"평균 {seed_stats['mean']:.4f} ± 표준편차 {seed_stats['stdev']:.4f} "
      f"(범위 {seed_stats['range']:.4f}, 게이트선 0.4383)")
