#!/usr/bin/env python3
"""B안 궁합 맞추기 요약. --pick-best: 전체 최고 팔 한 줄 출력."""
import glob, json, os, sys
W = os.path.join(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["fresh-lowunet", "fresh-condonly", "cont-low", "cont-condrand", "cont-freezeunet"]
BASE = 0.4283; GATE = 0.4383; PREV = 0.4207

def load(p):
    return json.load(open(p)) if os.path.exists(p) else None

def arm_rows(name):
    rows = []
    for p in sorted(glob.glob(f"{W}/eval-{name}-ck*-cond*/metrics.json")):
        m = load(p); d = os.path.basename(os.path.dirname(p))
        parts = d.split("-ck")[1].split("-cond")
        rows.append({"ck": parts[0], "cond": parts[1], **m["mean_all"]})
    return rows

def best_of(name):
    rows = arm_rows(name)
    return max(rows, key=lambda r: r["ssim_gt"]) if rows else None

if "--pick-best" in sys.argv:
    cands = [(best_of(a)["ssim_gt"], a, best_of(a)) for a in ARMS if best_of(a)]
    if not cands:
        print("none 0 0.3 0")
    else:
        ss, a, b = max(cands)
        print(a, b["ck"], b["cond"], ss)
    sys.exit(0)

summary = {"base_b": BASE, "gate": GATE, "prev_bfull_best": PREV, "arms": {}, "infer": {}}
for p in sorted(glob.glob(f"{W}/eval-infer-*/metrics.json")):
    name = os.path.basename(os.path.dirname(p)).replace("eval-infer-", "")
    summary["infer"][name] = load(p)["mean_all"]
lines = ["| 팔 | 최고 ck | cond | SSIM | PSNR | 엣지F1 | 커버리지 | cond0 | 조건 기여 | disp50 | 게이트 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for a in ARMS:
    b = best_of(a)
    summary["arms"][a] = {"rows": arm_rows(a), "best": b,
                          "train": load(f"{W}/out-{a}/train_summary.json")}
    if not b:
        lines.append(f"| {a} | - | - | 실패/미실행 | | | | | | | |"); continue
    cond0 = load(f"{W}/eval-{a}-best-cond0/metrics.json")
    disp = load(f"{W}/eval-{a}-disp50/metrics.json")
    c0 = cond0["mean_all"]["ssim_gt"] if cond0 else None
    summary["arms"][a]["cond0"] = c0
    summary["arms"][a]["disp50"] = disp["mean_all"] if disp else None
    lines.append(
        f"| {a} | {b['ck']} | {b['cond']} | {b['ssim_gt']:.4f} | {b.get('psnr_gt',0):.2f} "
        f"| {b.get('edge_f1_gt',0):.4f} | {b.get('coverage',0):.4f} "
        f"| {c0:.4f} | {b['ssim_gt']-c0:+.4f} | " if c0 else
        f"| {a} | {b['ck']} | {b['cond']} | {b['ssim_gt']:.4f} | {b.get('psnr_gt',0):.2f} "
        f"| {b.get('edge_f1_gt',0):.4f} | {b.get('coverage',0):.4f} | - | - | ")
    lines[-1] += (f"{disp['mean_all']['ssim_gt']:.4f} | " if disp else "- | ")
    lines[-1] += ("통과" if b["ssim_gt"] >= GATE else "실패") + " |"
json.dump(summary, open(f"{W}/summary.json", "w"), ensure_ascii=False, indent=2)
open(f"{W}/summary_table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print("SUMMARY_OK")
