#!/usr/bin/env python3
"""(깊이센서) 서브1 G안 맑음 데이터 추가 확장 (2026-12-27).

Lee 결정: 맑음 데이터 더 모아줘.
기존 맑음 큰 풀 605장(맑음9 +0.0075, +scale08 +0.0084)에
새 타운/경로 맑음·흐림 8런을 더해 풀을 키우고, 같은 800스텝
학습으로 비교한다. 스텝 비례 증가는 이전에 나빴으므로 하지 않는다.
씨앗 0/1/2 재학습으로 흔들림을 확인하고, scale08 적용 여부도
함께 평가한다. 평가 대표15·맑음9·비6·표시50·검증29와 겹치는
프레임 제외, Town15 수집 안 함.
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

OUT = os.path.join(G_ROOT, "out_g_clear_more")
IMG = os.path.join(OUT, "img")
S.OUT = OUT
S.IMG = IMG
DATA = os.path.join(G_ROOT, "b-depth-data")
BIG_CLEAR = ["big_town10_clear_s20", "big_town12_clear_s150",
             "big_town10_cloudy_s40", "big_town12_cloudy_s200"]
# 설치 맵은 Town10HD_Opt/Town12/Town15뿐이라(2026-12-27 확인)
# Town15 제외, 스폰·교통 시드·날씨로 다양성을 만든다
MORE_CLEAR = ["more_town10_clear_s80", "more_town12_clear_s350",
              "more_town10_cloudy_s100", "more_town12_clear_s10",
              "more_town10_clear_s140", "more_town12_cloudy_s80",
              "more_town10_cloudy_s20", "more_town12_clear_s220"]

def run_frames(run):
    d = os.path.join(DATA, run)
    if not os.path.isdir(d):
        print("missing run", run, flush=True)
        return []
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

def train_with_seed(name, head, pool, torch, seed, **kw):
    # train_arm 내부 rng(default_rng(1))를 씨앗별로 바꿔
    # 스케줄·증강 무작위성만 달라지게 한다
    orig = np.random.default_rng
    np.random.default_rng = lambda s=None: orig(1000 + seed)
    try:
        return S.train_arm(name, head, pool, torch, **kw)
    finally:
        np.random.default_rng = orig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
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
    heads["prev_clear_big800"] = load36(
        torch, os.path.join(G_ROOT, "out_g_data_big",
                            "data_clear_big800.pt"))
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
    disp_unused = [f for f in run_frames("town10_disp") if not leak(f)]
    big_clear_new = [f for run in BIG_CLEAR for f in run_frames(run)]
    more_new = [f for run in MORE_CLEAR for f in run_frames(run)]
    pool_prev = pool_clear + disp_unused + big_clear_new
    pool_more = pool_prev + more_new
    print("pool_clear", len(pool_clear), "pool_prev605", len(pool_prev),
          "more_new", len(more_new), "pool_more", len(pool_more),
          flush=True)
    assert len(pool_prev) == 605, len(pool_prev)
    assert len(more_new) >= 500, len(more_new)
    summary = {"condition": "fisheye4+depth sensor, no semantic GT, "
                            "ego Model3, GT rear 8m up 5m, sub1",
               "pools": {"clear": len(pool_clear), "prev": len(pool_prev),
                         "more_new": len(more_new),
                         "more": len(pool_more)},
               "more_runs": MORE_CLEAR, "train": {}}
    def save(partial):
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump({**summary, "partial": partial}, f,
                      ensure_ascii=False, indent=1)
    recipe = dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4)
    defs = [(f"clear_more800_s{seed}", seed) for seed in (0, 1, 2)]
    for name, seed in defs:
        if args.eval_only:
            heads[name] = load36(torch, os.path.join(OUT, name + ".pt"))
            summary["train"][name] = {"steps": 800, "loaded": True,
                                      "seed": seed}
            continue
        t0 = time.time()
        head = S.make_head(torch, weights=body_w, in_dim=36)
        info = train_with_seed(name, head, pool_more, torch, seed,
                               steps=800, **recipe)
        info["seed"] = seed
        summary["train"][name] = info
        heads[name] = head
        print(name, "done", round(time.time() - t0), "s", flush=True)
        save(f"train_{name}")

    specs = {"body": (0, {}, None, "body"),
             "prev_clear_big800": (4, {}, None, "prev_clear_big800"),
             "prev_clear_big800_scale08": (4, {}, "scale0.8",
                                           "prev_clear_big800")}
    for name, _seed in defs:
        specs[name] = (4, {}, None, name)
        specs[name + "_scale08"] = (4, {}, "scale0.8", name)

    rows = []
    for frames in (EVAL15 + val_list, DISP):
        part, _ = S.evaluate(frames, specs, heads, torch,
                             save_arms=tuple(specs.keys()))
        rows += part
        save(f"eval_part_{len(rows)}")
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
    # 씨앗 평균/흔들림
    seed_stats = {}
    for key in subsets:
        if key not in summary:
            continue
        for suffix in ("", "_scale08"):
            vals = [summary[key]["delta_vs_body"][f"clear_more800_s{s}{suffix}"]
                    for s in (0, 1, 2)]
            seed_stats[f"{key}{suffix}"] = {
                "vals": vals, "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "range": round(float(max(vals) - min(vals)), 4)}
    summary["seed_stats"] = seed_stats
    print("seed_stats", json.dumps(seed_stats), flush=True)
    summary["rows"] = rows
    save("eval")
    for arm in ("clear_more800_s0", "clear_more800_s0_scale08"):
        print("media", arm, S.make_media(arm), flush=True)
    save("done")
    print("DONE g-clear-more", flush=True)

if __name__ == "__main__":
    main()
