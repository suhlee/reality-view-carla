#!/usr/bin/env python3
"""(깊이센서) 서브1 G안 조합 검증 (2026-12-27).

24개 단독 스윕에서 전 집합 양수였던 팔들의 조합이 단독을
넘어 대표15·맑음9 게이트(+0.01)를 통과하는지 검증한다.
조합: 손실 엣지 가중치8 + 입력 특징36(높이·거리·방향) +
파인튜닝(맑음 풀 800스텝, 본체 초기화). 여기에 증강,
학습률 높임, 보정 지터를 각각 얹은 팔과, 입력 특징을 뺀
대조 팔을 같은 예산으로 학습한다. 단독 팔(loss_edge8,
input_feat36, ft_clear800)은 기존 가중치를 그대로 대조로 쓴다.
조건: 어안4+깊이센서(깊이만, 시맨틱 GT 없음), ego Model3,
GT 뒤8m 위5m. 평가 대표15(비6 포함)·맑음9·표시50·검증29.
게이트: body 대비 ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85.
"""
import argparse, json, os, sys, time
import numpy as np

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_clear_sweep as S
import geo_depth_g_mix_retrain as M
import geo_depth_ground_accum as GA
import geo_depth_head_div as DIV
from geo_depth_common import DISP, EVAL15

OUT = os.path.join(G_ROOT, "out_g_combo")
IMG = os.path.join(OUT, "img")
S.OUT = OUT
S.IMG = IMG

TRAIN_DEFS = [
    # (이름, head kwargs, train kwargs)
    ("combo_edge_input", dict(in_dim=36), dict(edge_w=8.0)),
    ("combo_edge_input_aug", dict(in_dim=36), dict(edge_w=8.0, augment=True)),
    ("combo_edge_input_lrhigh", dict(in_dim=36),
     dict(edge_w=8.0, lr0=1e-3, lr1=1e-4)),
    ("combo_edge_input_aug_calib", dict(in_dim=36),
     dict(edge_w=8.0, augment=True, calib=True)),
    ("combo_edge_aug", dict(), dict(edge_w=8.0, augment=True)),
    ("combo_input_aug", dict(in_dim=36), dict(augment=True)),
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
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
    # 단독 대조 팔 기존 가중치
    heads["loss_edge8"] = S.make_head(
        torch, os.path.join(S.__dict__.get("SWEEP_OUT", os.path.join(
            G_ROOT, "out_g_clear_sweep")), "loss_edge8.pt"))
    heads["input_feat36"] = S.make_head(torch, in_dim=36)
    heads["input_feat36"].net.load_state_dict(torch.load(
        os.path.join(G_ROOT, "out_g_clear_sweep", "input_feat36.pt")))
    heads["ft_clear800"] = S.make_head(
        torch, os.path.join(G_ROOT, "out_g_clear_sweep", "ft_clear800.pt"))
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
    pool_all = [f for f in train_list if not leak(f)]
    pool_clear = [f for f in pool_all
                  if "rain" not in f[0] and "sunset" not in f[0]]
    print("pool_clear", len(pool_clear), "val", len(val_list), flush=True)

    summary = {"condition": "fisheye4+depth sensor, no semantic GT, "
                            "ego Model3, GT rear 8m up 5m, sub1",
               "question": "loss_edge8+input_feat36+finetune combo vs singles",
               "pool_clear": len(pool_clear), "train": {}}
    def save(partial):
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump({**summary, "partial": partial}, f,
                      ensure_ascii=False, indent=1)

    defs = TRAIN_DEFS[:1] if args.smoke else TRAIN_DEFS
    steps = 20 if args.smoke else args.steps
    for name, hkw, tkw in defs:
        t0 = time.time()
        head = S.make_head(torch, weights=body_w, **hkw)
        summary["train"][name] = S.train_arm(
            name, head, pool_clear, torch, steps=steps, **tkw)
        heads[name] = head
        print(name, "done", round(time.time() - t0), "s", flush=True)
        save(f"train_{name}")

    specs = {"body": (0, {}, None, "body"),
             "loss_edge8": (4, {}, None, "loss_edge8"),
             "input_feat36": (4, {}, None, "input_feat36"),
             "ft_clear800": (4, {}, None, "ft_clear800")}
    for name, _h, _t in defs:
        specs[name] = (4, {}, None, name)
    if not args.smoke:
        # 크기 0.8배(학습 없는 양수 팔) 얹기 + 비 누적8 얹기
        specs["combo_edge_input_scale08"] = (
            4, {}, "scale0.8", "combo_edge_input")
        specs["combo_edge_input_aug_scale08"] = (
            4, {}, "scale0.8", "combo_edge_input_aug")
        specs["combo_edge_input_aug_accum8"] = (
            8, {"op": 0.3}, None, "combo_edge_input_aug")
        specs["body_accum8"] = (8, {"op": 0.3}, None, "body")

    frames = EVAL15 + DISP + val_list
    if args.smoke:
        frames = EVAL15[:2]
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
    if args.smoke:
        print("SMOKE OK", flush=True)
        return
    # 미디어: 맑음9+표시50 합산 상위 2 조합 팔
    cd = summary["clear9"]["delta_vs_body"]
    dd = summary["disp50"]["delta_vs_body"]
    combo_arms = [a for a in cd if a.startswith("combo")]
    ranked = sorted(combo_arms, key=lambda a: -(cd[a] + dd.get(a, -9)))[:2]
    summary["media_arms"] = ranked
    for arm in ranked:
        print("media", arm, S.make_media(arm), flush=True)
    save("done")
    print("DONE g-combo ranked", ranked, flush=True)

if __name__ == "__main__":
    main()
