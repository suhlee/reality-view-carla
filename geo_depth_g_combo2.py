#!/usr/bin/env python3
"""(깊이센서) 서브1 G안 greedy 조합 4·5단계 (2026-12-27).

Lee 확정 순서: 1) loss_edge8+input_feat36+ft_clear800
2) +scale08 3) +augment 4) +lr_high 5) 헤드 크기 가지.
1~3단계는 geo_depth_g_combo.py가 실행 중이며, 이 스크립트는
4단계 누적 팔(combo+증강+학습률높임)과 5단계 헤드 크기
가지(wide256/scratch128에 조합 적용)를 학습하고, 전 단계를
한 평가표로 다시 재서 단계별 증분을 본다.
조건: 어안4+깊이센서(깊이만, 시맨틱 GT 없음), ego Model3,
GT 뒤8m 위5m. 평가 대표15(비6)·맑음9·표시50·검증29.
게이트: body 대비 ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85.
표시50 연속 구간을 중요하게 보되 대표15·맑음9·비 회귀 병기.
"""
import argparse, json, os, sys, time
import numpy as np

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_clear_sweep as S
import geo_depth_ground_accum as GA
import geo_depth_head_div as DIV
from geo_depth_common import DISP, EVAL15

OUT = os.path.join(G_ROOT, "out_g_combo2")
IMG = os.path.join(OUT, "img")
S.OUT = OUT
S.IMG = IMG
SWEEP = os.path.join(G_ROOT, "out_g_clear_sweep")
COMBO = os.path.join(G_ROOT, "out_g_combo")

TRAIN_DEFS = [
    ("combo_edge_input_aug_lrhigh", dict(in_dim=36),
     dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4), True),
    ("combo_wide256", dict(width=256, in_dim=36),
     dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4), False),
    ("combo_scratch128", dict(in_dim=36),
     dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4), False),
]

def paired(rows, arm, pred):
    sub = [r for r in rows if pred(r) and arm in r["arms"]]
    if not sub:
        return None
    wins = sum(1 for r in sub
               if r["arms"][arm]["ssim_gt"] > r["arms"]["body"]["ssim_gt"])
    d = [r["arms"][arm]["ssim_gt"] - r["arms"]["body"]["ssim_gt"] for r in sub]
    return {"n": len(sub), "wins_vs_body": wins,
            "mean_delta": round(float(np.mean(d)), 4),
            "median_delta": round(float(np.median(d)), 4)}

def load36(torch, path):
    h = S.make_head(torch, in_dim=36)
    h.net.load_state_dict(torch.load(path))
    h.net.eval()
    return h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    from geo_gaussian_head2 import DinoFeaturizer
    S.DINO = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    _all, _v, _p = DIV.train_frames()
    if S.DINO.ok:
        S.DINO.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in _all[:20] if r == "town10_sunset"])
    body_w = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
    heads = {"body": S.make_head(torch, body_w)}
    heads["combo_edge_input"] = load36(
        torch, os.path.join(COMBO, "combo_edge_input.pt"))
    heads["combo_edge_input_aug"] = load36(
        torch, os.path.join(COMBO, "combo_edge_input_aug.pt"))
    heads["wide256_800"] = S.make_head(torch, width=256)
    heads["wide256_800"].net.load_state_dict(
        torch.load(os.path.join(SWEEP, "wide256_800.pt")))
    heads["scratch128_800"] = S.make_head(
        torch, os.path.join(SWEEP, "scratch128_800.pt"))
    heads["augment800"] = S.make_head(
        torch, os.path.join(SWEEP, "augment800.pt"))
    heads["lr_high"] = S.make_head(torch, os.path.join(SWEEP, "lr_high.pt"))
    for h in heads.values():
        h.net.eval()

    train_list, val_list, per_run = DIV.train_frames()
    excl = {}
    for r, i in EVAL15 + DISP:
        excl.setdefault(r, set()).add(i)
    def leak(f):
        r, i = f
        return any(abs(p - e) <= 6 for p in GA.past_indices(r, i, 8)
                   for e in excl.get(r, ()))
    pool_clear = [f for f in train_list if not leak(f)
                  and "rain" not in f[0] and "sunset" not in f[0]]
    print("pool_clear", len(pool_clear), "val", len(val_list), flush=True)
    summary = {"condition": "fisheye4+depth sensor, no semantic GT, "
                            "ego Model3, GT rear 8m up 5m, sub1",
               "greedy_order": ["combo_edge_input", "+scale08",
                                "+augment", "+lr_high",
                                "head_size_branch"],
               "pool_clear": len(pool_clear), "train": {}}
    def save(partial):
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump({**summary, "partial": partial}, f,
                      ensure_ascii=False, indent=1)
    for name, hkw, tkw, init_body in TRAIN_DEFS:
        t0 = time.time()
        head = S.make_head(torch, weights=body_w if init_body else None,
                           **hkw)
        summary["train"][name] = S.train_arm(
            name, head, pool_clear, torch, steps=args.steps, **tkw)
        heads[name] = head
        print(name, "done", round(time.time() - t0), "s", flush=True)
        save(f"train_{name}")

    specs = {"body": (0, {}, None, "body"),
             "body_scale08": (0, {}, "scale0.8", "body"),
             "body_accum8": (8, {"op": 0.3}, None, "body"),
             "augment800": (4, {}, None, "augment800"),
             "lr_high": (4, {}, None, "lr_high"),
             "wide256_800": (4, {}, None, "wide256_800"),
             "scratch128_800": (4, {}, None, "scratch128_800")}
    chain = ["combo_edge_input", "combo_edge_input_aug",
             "combo_edge_input_aug_lrhigh", "combo_wide256",
             "combo_scratch128"]
    for name in chain:
        specs[name] = (4, {}, None, name)
        specs[name + "_scale08"] = (4, {}, "scale0.8", name)
    specs["combo_edge_input_aug_lrhigh_accum8"] = (
        8, {"op": 0.3}, None, "combo_edge_input_aug_lrhigh")

    frames = EVAL15 + DISP + val_list
    rows, _ = S.evaluate(frames, specs, heads, torch,
                         save_arms=tuple(specs.keys()))
    val_keys = {(r, i) for r, i in val_list}
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
        "val29": lambda r: (r["run"], r["index"]) in val_keys,
    }
    for key, pred in subsets.items():
        agg = S.agg_subset(rows, pred)
        if agg:
            summary[key] = agg
            print(key, "body", agg["arms"]["body"]["ssim_gt"],
                  "delta", agg["delta_vs_body"], flush=True)
    summary["paired"] = {
        key: {a: paired(rows, a, pred) for a in specs if a != "body"}
        for key, pred in subsets.items()}
    summary["rows"] = rows
    save("eval")
    for arm in ("combo_edge_input_aug_lrhigh",
                "combo_edge_input_aug_lrhigh_scale08",
                "combo_wide256_scale08", "combo_scratch128_scale08"):
        print("media", arm, S.make_media(arm), flush=True)
    save("done")
    print("DONE g-combo2", flush=True)

if __name__ == "__main__":
    main()
