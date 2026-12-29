#!/usr/bin/env python3
"""서브1 G안 깊이1920+alpha0+scale08 + 과거점 cap300k 조합 (2026-12-29 Lee 승인).

단일 변수: 과거 프레임당 점 상한 75k -> 300k (추론만, 재학습 없음).
기준선 현 기본값 cap75k 대표15 0.6665. 같은 실행 내 cap75k 팔 병행 평가.
"""
import argparse, os, sys

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_depth1920 as D

OUT = D.OUT


def stage_eval():
    specs = {}
    for s in (0, 1, 2):
        hk = f"depth1920_alpha0_s{s}"
        specs[hk + "_scale08_cap75k"] = {
            "head": hk, "n": 4, "scale": 0.8, "merge": {"cap": 75000}}
        specs[hk + "_scale08_cap300k"] = {
            "head": hk, "n": 4, "scale": 0.8, "merge": {"cap": 300000}}

    def extra(torch):
        return {f"depth1920_alpha0_s{s}": D.F.load36(
            torch, os.path.join(OUT, f"depth1920_alpha0_s{s}.pt"))
            for s in (0, 1, 2)}

    D.stage_eval([0], tag="eval_d1920_cap300k", specs=specs,
                 heads_extra=extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("eval",))
    args = ap.parse_args()
    stage_eval()
