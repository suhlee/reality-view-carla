#!/usr/bin/env python3
"""서브1 G안 점 밀도 상향 검증 (2026-12-28, Lee 지시).

깊이센서 조건: 어안4 RGB 1920x1080 + 깊이센서 960x540(깊이만,
시맨틱 GT 없음), Model3 에고, GT 뒤8m 위5m, 과거4장 누적.
기준(현 최고): loss_alpha0 헤드(커버리지 손실 가중치 0 학습,
맑음1,301장 800스텝) + scale090(가우시안 크기 0.9배 추론),
과거점 상한 프레임당 75,000. 대표15 씨앗평균 0.6605.

한 번에 한 변수:
  audit   : 현재점/과거점 선택 수 감사 (상한이 실제로 묶이는지)
  infer   : 과거 상한 75k/150k/300k/600k 추론만 (alpha0 씨앗0/1/2)
  train   : 과거 상한 150k/300k로 alpha0 레시피 재학습 씨앗0/1/2
            (--cap --seed 단위, 래퍼가 씨앗 병렬 실행)
  evaltrain: 재학습 헤드를 맞춘 상한/75k 양쪽 평가 (학습·추론 분리)
  curcap  : 현재 프레임 상한 150만->300만 캐시 재구축 + 추론만 평가
            (깊이960 원본 최대 4x960x540=2,073,600점이라 300만이면
             복셀 축소 사실상 해제)
  media   : GT|기준|150k추론|300k추론|최고재학습 사진 + GT|최고재학습 영상
평가: 대표15/맑음9/비6/표시50/검증29, 엣지/커버리지/원경/점수/속도/VRAM.
게이트: 기준 씨앗평균 대비 ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_reverify as R
import geo_depth_g_clear_sweep as S
import geo_depth_g_fisheye1080 as F
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP, label
from geo_reproject import EGO_HALF

OUT = os.path.join(G_ROOT, "out_g_density")
IMG = os.path.join(OUT, "img")
CURCACHE = os.path.join(OUT, "cache_cur3m")
os.makedirs(IMG, exist_ok=True)
R.IMG = IMG
SUMMARY = os.path.join(OUT, "summary.json")
CAPS = (75000, 150000, 300000, 600000)


def load_summary():
    if os.path.exists(SUMMARY):
        return json.load(open(SUMMARY))
    return {"condition": "fisheye4 RGB1920x1080+depth960 sensor, depth only, "
                         "no semantic GT, ego Model3, GT rear8m up5m, sub1",
            "baseline": "loss_alpha0 head + scale090 + past cap75000/frame, "
                        "eval15 seed-mean 0.6605",
            "stages": {}}


def save_summary(s):
    with open(SUMMARY, "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)


def alpha0_heads(torch):
    return {f"alpha0_s{s}": R.load_head(torch, f"loss_alpha0_s{s}")
            for s in (0, 1, 2)}


def seed_agg(agg, groups):
    """groups: {group: [arm_s0, arm_s1, arm_s2]} 씨앗평균/산포/기준대비."""
    out = {}
    for k in ("eval15", "clear9", "rain6", "disp50", "val29"):
        arms = agg[k]["arms"]
        out[k] = {}
        for g, names in groups.items():
            vals = [arms[n]["ssim_gt"] for n in names]
            out[k][g] = {
                "per_seed": [round(v, 4) for v in vals],
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "edge_f1_mean": round(float(np.mean(
                    [arms[n]["edge_f1_gt"] for n in names])), 4),
                "coverage_mean": round(float(np.mean(
                    [arms[n]["coverage"] for n in names])), 4),
                "far_top_ssim_mean": round(float(np.mean(
                    [agg[k]["bands"][n]["far_top"]["ssim"]
                     for n in names])), 4),
                "pts_mean": int(np.mean([agg[k]["pts_mean"][n]
                                         for n in names])),
                "ms_median_mean": round(float(np.mean(
                    [agg[k]["ms_median"][n] for n in names])), 1),
            }
        base = out[k]["base75"]["mean"]
        base_edge = out[k]["base75"]["edge_f1_mean"]
        for g in groups:
            d = round(out[k][g]["mean"] - base, 4)
            out[k][g]["delta_vs_base75"] = d
            out[k][g]["edge_retention"] = round(
                out[k][g]["edge_f1_mean"] / max(base_edge, 1e-9), 4)
            out[k][g]["gate_pass"] = bool(
                d >= 0.01 and out[k][g]["edge_retention"] >= 0.80
                and out[k][g]["coverage_mean"] >= 0.85)
    return out


def stage_audit(summary):
    if "audit" in summary["stages"]:
        print("skip audit", flush=True)
        return
    R.setup1080()
    rows = []
    for run, idx in EVAL15 + DISP:
        cur = F.load_frame_lru(run, idx)
        past_sel, past_raw = [], []
        for item, Rrel, trel in S.past_list(run, idx, 4):
            m_new = (item["means"].astype(np.float64) @ Rrel.T
                     + trel).astype(np.float32)
            sel = item["means"][:, 2] < 0.3
            sel &= np.linalg.norm(m_new[:, :2], axis=1) <= 30.0
            in_box = ((np.abs(m_new[:, 0]) < EGO_HALF[0] + 0.25)
                      & (np.abs(m_new[:, 1]) < EGO_HALF[1] + 0.25)
                      & (m_new[:, 2] >= 0.3) & (m_new[:, 2] < EGO_HALF[2]))
            sel &= ~in_box
            past_sel.append(int(sel.sum()))
            past_raw.append(int(len(item["means"])))
        rows.append({"id": f"{run}_frame_{idx:06d}",
                     "cur_pts": int(len(cur["means"])),
                     "past_raw_pts": past_raw,
                     "past_selected_pre_cap": past_sel,
                     "merged_pts": {str(c): int(len(cur["means"]) + sum(
                         min(v, c) for v in past_sel)) for c in CAPS}})
        print(rows[-1]["id"], rows[-1]["cur_pts"], past_sel, flush=True)
    def mean(key, sub):
        return round(float(np.mean([r[key] for r in sub])), 1)
    res = {"rows": rows}
    for name, sub in (("eval15", rows[:15]), ("disp50", rows[15:])):
        res[name] = {
            "cur_pts_mean": mean("cur_pts", sub),
            "cur_pts_max": max(r["cur_pts"] for r in sub),
            "cur_at_cap1500000_frac": round(float(np.mean(
                [r["cur_pts"] >= 1490000 for r in sub])), 3),
            "past_selected_pre_cap_per_frame_mean": round(float(np.mean(
                [v for r in sub for v in r["past_selected_pre_cap"]])), 1),
            "past_selected_pre_cap_per_frame_max": max(
                v for r in sub for v in r["past_selected_pre_cap"]),
            "merged_pts_mean": {str(c): round(float(np.mean(
                [r["merged_pts"][str(c)] for r in sub])), 1) for c in CAPS},
        }
    summary["stages"]["audit"] = res
    save_summary(summary)
    print("audit", json.dumps({k: res[k] for k in ("eval15", "disp50")}),
          flush=True)


def stage_infer(summary):
    if "infer" in summary["stages"]:
        print("skip infer", flush=True)
        return
    data = R.setup1080()
    torch = R.init_dino(data)
    heads = alpha0_heads(torch)
    specs, groups = {}, {"base75": []}
    for cap in CAPS:
        g = "base75" if cap == 75000 else f"infer_cap{cap // 1000}k"
        groups[g] = []
        for s in (0, 1, 2):
            arm = f"{g}_s{s}"
            specs[arm] = {"head": f"alpha0_s{s}", "n": 4, "scale": 0.9,
                          "merge": {"cap": cap}}
            groups[g].append(arm)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows = R.evaluate(R.all_frames(), specs, heads, torch,
                      save_arms=tuple(groups["base75"][:1]
                                      + groups["infer_cap150k"][:1]
                                      + groups["infer_cap300k"][:1]))
    agg = R.aggregate_all(rows, baseline="base75_s0", body="base75_s0")
    res = {"eval_sec": round(time.time() - t0, 1),
           "eval_peak_vram_gb": round(
               torch.cuda.max_memory_allocated() / 1e9, 2),
           "agg": agg, "seed_stats": seed_agg(agg, groups), "rows": rows}
    summary["stages"]["infer"] = res
    save_summary(summary)
    print("infer seed_stats", json.dumps(
        {k: {g: (v["mean"], v["delta_vs_base75"])
             for g, v in res["seed_stats"][k].items()}
         for k in res["seed_stats"]}), flush=True)


def stage_train(cap, seed):
    name = f"density_cap{cap // 1000}k_s{seed}"
    if os.path.exists(os.path.join(OUT, name + ".pt")):
        print("skip trained", name, flush=True)
        return
    data = R.setup1080()
    torch = R.init_dino(data)
    pool = R.pool1301()
    head = S.make_head(torch, weights=R.BODY_W, in_dim=36)
    orig_merge = S.merge_var

    def capped(cur, past, **kw):
        kw["cap"] = cap
        return orig_merge(cur, past, **kw)

    S.merge_var = capped
    S.OUT = OUT
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        info = F.train_with_seed(
            name, head, pool, torch, seed, steps=800,
            edge_w=8.0, alpha_w=0.0, augment=True, lr0=1e-3, lr1=1e-4)
    finally:
        S.merge_var = orig_merge
    info.update({"seed": seed, "past_cap": cap,
                 "peak_vram_gb": round(
                     torch.cuda.max_memory_allocated() / 1e9, 2),
                 "wall_sec": round(time.time() - t0, 1)})
    with open(os.path.join(OUT, f"train_info_{name}.json"), "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(name, "trained", json.dumps(info), flush=True)


def load_density_head(torch, name):
    h = S.make_head(torch, in_dim=36)
    h.net.load_state_dict(torch.load(os.path.join(OUT, name + ".pt")))
    h.net.eval()
    return h


def stage_evaltrain(summary):
    if "evaltrain" in summary["stages"]:
        print("skip evaltrain", flush=True)
        return
    data = R.setup1080()
    torch = R.init_dino(data)
    heads = alpha0_heads(torch)
    specs, groups = {}, {"base75": []}
    for s in (0, 1, 2):
        arm = f"base75_s{s}"
        specs[arm] = {"head": f"alpha0_s{s}", "n": 4, "scale": 0.9,
                      "merge": {"cap": 75000}}
        groups["base75"].append(arm)
    for cap in (150000, 300000):
        for eval_cap, tag in ((cap, "matched"), (75000, "at75k")):
            g = f"train_cap{cap // 1000}k_{tag}"
            groups[g] = []
            for s in (0, 1, 2):
                hk = f"density_cap{cap // 1000}k_s{s}"
                if hk not in heads:
                    heads[hk] = load_density_head(torch, hk)
                arm = f"{g}_s{s}"
                specs[arm] = {"head": hk, "n": 4, "scale": 0.9,
                              "merge": {"cap": eval_cap}}
                groups[g].append(arm)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows = R.evaluate(R.all_frames(), specs, heads, torch,
                      save_arms=("train_cap150k_matched_s0",
                                 "train_cap300k_matched_s0"))
    agg = R.aggregate_all(rows, baseline="base75_s0", body="base75_s0")
    train_info = {}
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith("train_info_density_"):
            train_info[fn[11:-5]] = json.load(open(os.path.join(OUT, fn)))
    res = {"eval_sec": round(time.time() - t0, 1),
           "eval_peak_vram_gb": round(
               torch.cuda.max_memory_allocated() / 1e9, 2),
           "train_info": train_info, "agg": agg,
           "seed_stats": seed_agg(agg, groups), "rows": rows}
    summary["stages"]["evaltrain"] = res
    save_summary(summary)
    print("evaltrain seed_stats", json.dumps(
        {k: {g: (v["mean"], v["delta_vs_base75"])
             for g, v in res["seed_stats"][k].items()}
         for k in res["seed_stats"]}), flush=True)


def stage_curcap(summary):
    if "curcap" in summary["stages"]:
        print("skip curcap", flush=True)
        return
    data = R.setup1080()
    torch = R.init_dino(data)
    # 평가+과거 프레임 캐시를 현재 상한 300만으로 재구축
    needed = {}
    for run, idx in R.all_frames():
        needed.setdefault(run, set()).add(idx)
        for pi in GA.past_indices(run, idx, 4):
            needed[run].add(pi)
    os.makedirs(CURCACHE, exist_ok=True)
    orig_build = H.build_gaussians

    def build3m(pts, cols, **kw):
        kw["max_gaussians"] = 3000000
        return orig_build(pts, cols, **kw)

    H.build_gaussians = build3m
    built, cur_pts = 0, []
    try:
        for run, idxs in needed.items():
            for idx in sorted(idxs):
                path = os.path.join(CURCACHE, f"{run}_{idx:06d}.npz")
                if os.path.exists(path):
                    z = np.load(path)
                    cur_pts.append(int(len(z["means"])))
                    continue
                t = M.trim(H.collect([(run, idx)], S.DINO, "c")[0])
                np.savez(path, means=t["means"], colors_u8=t["colors_u8"],
                         scale=t["scale"], feat_tail=t["feat_tail"],
                         gt=t["gt"])
                cur_pts.append(int(len(t["means"])))
                built += 1
                if built % 25 == 0:
                    print("cur3m built", built, flush=True)
    finally:
        H.build_gaussians = orig_build
    print("cur3m cache frames", len(cur_pts), "built", built,
          "cur_pts_mean", int(np.mean(cur_pts)),
          "cur_pts_max", max(cur_pts), flush=True)
    # 캐시 교체 후 추론만 평가 (과거 상한 75k 유지, 한 변수)
    heads = alpha0_heads(torch)
    specs, groups = {}, {"base75": [], "cur3m": []}
    for s in (0, 1, 2):
        arm = f"cur3m_s{s}"
        specs[arm] = {"head": f"alpha0_s{s}", "n": 4, "scale": 0.9,
                      "merge": {"cap": 75000}}
        groups["cur3m"].append(arm)
    S.CACHE_DIR = CURCACHE
    F._lru.clear()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows = R.evaluate(R.all_frames(), specs, heads, torch,
                      save_arms=("cur3m_s0",))
    agg = R.aggregate_all(rows, baseline="cur3m_s0", body="cur3m_s0")
    # 기준(base75)은 infer 단계 같은 세션 설계값 재사용
    infer = summary["stages"]["infer"]["seed_stats"]
    stats = {}
    for k in ("eval15", "clear9", "rain6", "disp50", "val29"):
        vals = [agg[k]["arms"][f"cur3m_s{s}"]["ssim_gt"] for s in (0, 1, 2)]
        stats[k] = {
            "base75": infer[k]["base75"],
            "cur3m": {
                "per_seed": [round(v, 4) for v in vals],
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "delta_vs_base75": round(
                    float(np.mean(vals)) - infer[k]["base75"]["mean"], 4),
                "edge_f1_mean": round(float(np.mean(
                    [agg[k]["arms"][f"cur3m_s{s}"]["edge_f1_gt"]
                     for s in (0, 1, 2)])), 4),
                "coverage_mean": round(float(np.mean(
                    [agg[k]["arms"][f"cur3m_s{s}"]["coverage"]
                     for s in (0, 1, 2)])), 4),
                "far_top_ssim_mean": round(float(np.mean(
                    [agg[k]["bands"][f"cur3m_s{s}"]["far_top"]["ssim"]
                     for s in (0, 1, 2)])), 4),
                "pts_mean": int(np.mean(
                    [agg[k]["pts_mean"][f"cur3m_s{s}"] for s in (0, 1, 2)])),
                "ms_median_mean": round(float(np.mean(
                    [agg[k]["ms_median"][f"cur3m_s{s}"]
                     for s in (0, 1, 2)])), 1),
            }}
    res = {"cache_frames": len(cur_pts), "built": built,
           "cur_pts_mean": int(np.mean(cur_pts)),
           "cur_pts_max": max(cur_pts),
           "eval_sec": round(time.time() - t0, 1),
           "eval_peak_vram_gb": round(
               torch.cuda.max_memory_allocated() / 1e9, 2),
           "agg": agg, "seed_stats": stats, "rows": rows}
    summary["stages"]["curcap"] = res
    save_summary(summary)
    print("curcap seed_stats", json.dumps(
        {k: (v["cur3m"]["mean"], v["cur3m"]["delta_vs_base75"])
         for k, v in stats.items()}), flush=True)


def stage_media(summary):
    # 최고 재학습 팔(맞춘 상한, 대표15 씨앗평균) 선택
    et = summary["stages"]["evaltrain"]["seed_stats"]["eval15"]
    best = max(("train_cap150k_matched", "train_cap300k_matched"),
               key=lambda g: et[g]["mean"])
    best_arm = best + "_s0"
    arms = [("GT", None), ("base75_s0", "base75_s0"),
            ("infer_cap150k_s0", "infer_cap150k_s0"),
            ("infer_cap300k_s0", "infer_cap300k_s0"),
            (best_arm, best_arm)]
    sheet_rows = []
    for pid in REP:
        run, idx = pid.rsplit("_frame_", 1)
        z = np.load(os.path.join(F.OUT, "cache1080",
                                 f"{run}_{int(idx):06d}.npz"))
        cells = []
        for tag, arm in arms:
            if arm is None:
                im = z["gt"]
            else:
                im = np.asarray(Image.open(os.path.join(
                    IMG, f"{pid}_{arm}.png")).convert("RGB"))
            cells.append(label(np.asarray(Image.fromarray(im).resize(
                (512, 288), Image.LANCZOS)), f"{pid} {tag}"))
        sheet_rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, "contact_density.jpg")
    Image.fromarray(np.vstack(sheet_rows)).save(sheet, quality=88)
    frames_dir = os.path.join(OUT, "frames_best")
    os.makedirs(frames_dir, exist_ok=True)
    for nn, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        z = np.load(os.path.join(F.OUT, "cache1080",
                                 f"{run}_{idx:06d}.npz"))
        gt = np.asarray(Image.fromarray(z["gt"]).resize(
            (512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            IMG, f"{pid}_{best_arm}.png")).convert("RGB").resize(
            (512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{best_arm} {pid}")])
                        ).save(os.path.join(frames_dir, f"{nn:03d}.png"))
    video = os.path.join(OUT, "gt_vs_density_best.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    summary["stages"]["media"] = {"best_retrain_group": best,
                                  "contact": sheet, "video": video}
    save_summary(summary)
    print("media", best, sheet, video, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("audit", "infer", "train", "evaltrain",
                             "curcap", "media"))
    ap.add_argument("--cap", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    summary = load_summary()
    if args.stage == "train":
        stage_train(args.cap, args.seed)
    elif args.stage == "audit":
        stage_audit(summary)
    elif args.stage == "infer":
        stage_infer(summary)
    elif args.stage == "evaltrain":
        stage_evaltrain(summary)
    elif args.stage == "curcap":
        stage_curcap(summary)
    elif args.stage == "media":
        stage_media(summary)
    print("DONE", args.stage, flush=True)


if __name__ == "__main__":
    main()
