#!/usr/bin/env python3
"""(깊이센서) 서브1 G안 데이터 확장 후속 (2026-12-27).

질문: 데이터 확장을 더 크게 하면 맑음이 좋아지는가.
data_all800(전체 531장·800스텝, 맑음9 -0.0017)과 구분해,
새 경로/스폰/교통 시드로 수집한 맑음·흐림 4런과 비·노을
2런을 더한 큰 풀을 쓴다. 같은 800스텝 팔(데이터 효과)과
풀 비율만큼 스텝을 늘린 팔(데이터+학습량)을 분리한다.
레시피는 greedy 최적 후보인 조합(edge8+input36+증강+lr높임)
기준이며, 맑음 큰 풀과 전체 날씨 큰 풀을 구분한다.
평가 대표15·맑음9·표시50·검증29와 겹치는 프레임은 제외하고,
Town15(미학습 평가 맵)는 수집하지 않는다.
조건: 어안4+깊이센서(깊이만, 시맨틱 GT 없음), ego Model3,
GT 뒤8m 위5m. 게이트 ΔSSIM>=+0.01, 엣지>=80%, 커버리지>=0.85.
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

OUT = os.path.join(G_ROOT, "out_g_data_big")
IMG = os.path.join(OUT, "img")
S.OUT = OUT
S.IMG = IMG
SWEEP = os.path.join(G_ROOT, "out_g_clear_sweep")
COMBO2 = os.path.join(G_ROOT, "out_g_combo2")
DATA = os.path.join(G_ROOT, "b-depth-data")
BIG_CLEAR = ["big_town10_clear_s20", "big_town12_clear_s150",
             "big_town10_cloudy_s40", "big_town12_cloudy_s200"]
BIG_ALL_EXTRA = ["big_town10_rain_s60", "big_town12_sunset_s300"]

def run_frames(run):
    d = os.path.join(DATA, run)
    if not os.path.isdir(d):
        print("missing run", run, flush=True)
        return []
    # 수집은 전 프레임 저장(구버전 collect), 기존 런과 같은
    # 3장 간격·앞 10장 제외로 솎아 시간 간격을 맞춘다
    return [(run, int(x.split("_")[1])) for x in sorted(os.listdir(d))
            if x.startswith("frame_")
            and int(x.split("_")[1]) >= 10
            and int(x.split("_")[1]) % 3 == 1]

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
    heads["combo_best"] = load36(
        torch, os.path.join(COMBO2, "combo_edge_input_aug_lrhigh.pt"))
    heads["data_all800"] = S.make_head(
        torch, os.path.join(SWEEP, "data_all800.pt"))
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
    # 표시 구간 미사용 맑음 프레임(평가 30-79와 ±6 제외)
    disp_unused = [f for f in run_frames("town10_disp") if not leak(f)]
    big_clear_new = [f for run in BIG_CLEAR for f in run_frames(run)]
    big_all_new = [f for run in BIG_ALL_EXTRA for f in run_frames(run)]
    pool_clear_big = pool_clear + disp_unused + big_clear_new
    pool_all_big = pool_all + disp_unused + big_clear_new + big_all_new
    print("pool_clear", len(pool_clear), "disp_unused", len(disp_unused),
          "big_clear_new", len(big_clear_new),
          "pool_clear_big", len(pool_clear_big),
          "pool_all", len(pool_all), "big_all_new", len(big_all_new),
          "pool_all_big", len(pool_all_big), flush=True)
    steps_clear_big = int(round(800 * len(pool_clear_big)
                                / max(len(pool_clear), 1) / 100.0) * 100)
    steps_all_big = int(round(800 * len(pool_all_big)
                              / max(len(pool_all), 1) / 100.0) * 100)
    summary = {"condition": "fisheye4+depth sensor, no semantic GT, "
                            "ego Model3, GT rear 8m up 5m, sub1",
               "pools": {"clear": len(pool_clear),
                         "clear_big": len(pool_clear_big),
                         "all": len(pool_all),
                         "all_big": len(pool_all_big),
                         "disp_unused": len(disp_unused),
                         "big_clear_new": len(big_clear_new),
                         "big_all_new": len(big_all_new)},
               "steps_proportional": {"clear_big": steps_clear_big,
                                      "all_big": steps_all_big},
               "train": {}}
    def save(partial):
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump({**summary, "partial": partial}, f,
                      ensure_ascii=False, indent=1)
    recipe = dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4)
    defs = [
        ("data_clear_big800", pool_clear_big, 800),
        ("data_clear_big_prop", pool_clear_big, steps_clear_big),
        ("data_all_big800", pool_all_big, 800),
        ("data_all_big_prop", pool_all_big, steps_all_big),
    ]
    for name, pool, steps in defs:
        t0 = time.time()
        head = S.make_head(torch, weights=body_w, in_dim=36)
        summary["train"][name] = S.train_arm(
            name, head, pool, torch, steps=steps, **recipe)
        heads[name] = head
        print(name, "steps", steps, "done", round(time.time() - t0),
              "s", flush=True)
        save(f"train_{name}")

    specs = {"body": (0, {}, None, "body"),
             "body_scale08": (0, {}, "scale0.8", "body"),
             "body_accum8": (8, {"op": 0.3}, None, "body"),
             "data_all800": (4, {}, None, "data_all800"),
             "combo_best": (4, {}, None, "combo_best"),
             "combo_best_scale08": (4, {}, "scale0.8", "combo_best")}
    for name, _p, _s in defs:
        specs[name] = (4, {}, None, name)
        specs[name + "_scale08"] = (4, {}, "scale0.8", name)
    specs["data_clear_big_prop_accum8"] = (
        8, {"op": 0.3}, None, "data_clear_big_prop")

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
    for arm in ("data_clear_big800", "data_clear_big_prop",
                "data_clear_big_prop_scale08", "data_all_big_prop"):
        print("media", arm, S.make_media(arm), flush=True)
    save("done")
    print("DONE g-data-big", flush=True)

if __name__ == "__main__":
    main()
