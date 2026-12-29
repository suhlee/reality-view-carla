#!/usr/bin/env python3
"""서브1 G안 요소별 재검증 (2026-12-28).

깊이센서 조건(어안4+깊이센서, 시맨틱 GT 없음), ego Model3,
GT 뒤8m 위5m. 기준은 1920x1080 후보(fisheye1080, 맑음 1,301장,
edge8+입력특징36+증강+lr, 800스텝, 과거4 병합, scale08 동시평가).

단계:
  same_scene : 1080 원본을 같은 장면 그대로 1280x720으로 낮춘
               데이터와 비교해 궤적 차이 영향을 분리
  infer      : 추론 요소 하나씩 (scale/과거상한/밀도/크기·불투명도/
               누적/지면/특징 제거)
  train      : 학습 요소 하나씩 (손실/헤드입력/DINO·기하 특징 제거)
  confirm    : 최고 팔 씨앗 확인
평가는 대표15·맑음9·비6·표시50·검증29·원경띠·엣지·커버리지·속도/VRAM.
게이트는 본체1080 대비 Δ+0.01/엣지80%/커버리지0.85와
후보1080 대비 Δ를 함께 보고한다.
"""
import argparse, copy, json, os, shutil, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_fisheye1080 as F
import geo_depth_g_clear_sweep as S
import geo_depth_common as C
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_head_div as DIV
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP, finish_eval, label
from geo_3dgs_render import render_gsplat
from sdxl_lora_train import ssim_gray, edge_f1

OUT = os.path.join(G_ROOT, "out_g_reverify")
IMG = os.path.join(OUT, "img")
DATA1080 = F.DATA1080
DATA720 = F.DATA720
DATADOWN = os.path.join(G_ROOT, "b-depth-data-1080down720")
BODY_W = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
BANDS = F.BANDS
SUMMARY = os.path.join(OUT, "summary.json")


def load_summary():
    if os.path.exists(SUMMARY):
        return json.load(open(SUMMARY))
    return {"condition": "fisheye4+depth sensor, no semantic GT, ego Model3, GT rear 8m up 5m, sub1",
            "stages": {}}


def save_summary(s):
    os.makedirs(OUT, exist_ok=True)
    with open(SUMMARY, "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)


def setup(data, cache):
    for mod in (C, H, GA, DIV):
        mod.DATA = data
    S.OUT = OUT
    S.IMG = IMG
    S.CACHE_DIR = cache
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    GA._pose_cache.clear()
    F._lru.clear()
    return data


def setup1080():
    return setup(DATA1080, os.path.join(F.OUT, "cache1080"))


def setup_down():
    return setup(DATADOWN, os.path.join(OUT, "cache_down720"))


def init_dino(data):
    import torch
    from geo_gaussian_head2 import DinoFeaturizer
    from dinov2_lss import dino_features
    from da3_depth import CAMERAS
    S.DINO = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    pca = {"on": False}

    def patch_maps(run, index):
        if pca["on"]:
            base = os.path.join(G_ROOT, run)
        else:
            base = os.path.join(data, os.path.basename(run))
        imgs = [np.asarray(Image.open(os.path.join(
            base, f"frame_{index:06d}", f"{cam}.png")).convert("RGB"))
            for cam in CAMERAS]
        return dino_features(S.DINO.model, imgs)

    S.DINO.patch_maps = patch_maps
    _all, _v, _p = DIV.train_frames()
    if S.DINO.ok:
        pca["on"] = True
        S.DINO.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in _all[:20] if r == "town10_sunset"])
        pca["on"] = False
    return torch


def val_frames():
    return F.val_from720()


def all_frames():
    return EVAL15 + DISP + val_frames()


def pool1301():
    train_list, _val, _per = DIV.train_frames()
    excl = {}
    for r, i in EVAL15 + DISP:
        excl.setdefault(r, set()).add(i)

    def leak(f):
        r, i = f
        return any(abs(p - e) <= 6 for p in GA.past_indices(r, i, 8)
                   for e in excl.get(r, ()))

    def in720(f):
        return os.path.isdir(os.path.join(DATA720, f[0], f"frame_{f[1]:06d}"))

    pool_all = [f for f in train_list if not leak(f) and in720(f)]
    pool_clear = [f for f in pool_all
                  if "rain" not in f[0] and "sunset" not in f[0]]
    disp_unused = [f for f in F.run_frames(DATA1080, "town10_disp")
                   if not leak(f)]
    big_new = [f for run in F.BIG_CLEAR
               for f in F.run_frames(DATA1080, run)]
    more_new = [f for run in F.MORE_CLEAR
                for f in F.run_frames(DATA1080, run)]
    pool = pool_clear + disp_unused + big_new + more_new
    print("pool", len(pool), len(pool_clear), len(disp_unused),
          len(big_new), len(more_new), flush=True)
    return pool


def load_head(torch, name, in_dim=36):
    if name == "body":
        h = S.make_head(torch, BODY_W)
    elif name.startswith("clear_more800"):
        h = F.load36(torch, os.path.join(G_ROOT, "out_g_clear_more",
                                         name + ".pt"))
    elif name.startswith("fisheye1080"):
        h = F.load36(torch, os.path.join(F.OUT, name + ".pt"))
    else:
        h = S.make_head(torch, in_dim=in_dim)
        h.net.load_state_dict(torch.load(os.path.join(OUT, name + ".pt")))
    h.net.eval()
    return h


def head_gaussians(item, head, torch, feat_mask=None, extra_zero=False):
    gs, feat = H.make_gs(item, "offset", torch)
    if feat_mask:
        feat = feat.clone()
        for a, b in feat_mask:
            feat[:, a:b] = 0
    if getattr(head, "in_dim", 32) == 36:
        extra = torch.tensor(S.extra_feat(item["g"]["means"]), device="cuda")
        if extra_zero:
            extra = torch.zeros_like(extra)
        feat = torch.cat([feat, extra], dim=1)
    with torch.no_grad():
        ds = []
        for s in range(0, len(feat), M.CHUNK):
            ds.append(head.net(feat[s:s + M.CHUNK]))
        d = torch.cat(ds)
        gs.log_scales = gs.log_scales0 + torch.tanh(d[:, 0:1]) * head.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
        gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * head.offset_amp
        gs.col_logit = gs.col_logit0 + torch.tanh(d[:, 5:8]) * head.color_amp
        g = {"means": gs.means.detach().cpu().numpy().astype(np.float32),
             "scales": torch.exp(gs.log_scales).detach().cpu().numpy().astype(np.float32),
             "quats": item["g"]["quats"],
             "opacities": torch.sigmoid(gs.op_logit).detach().cpu().numpy().astype(np.float32),
             "colors": torch.sigmoid(gs.col_logit).detach().cpu().numpy().astype(np.float32)}
    del gs, feat
    torch.cuda.empty_cache()
    return g


# arm spec keys: head, n, merge{}, scale, cap_scale, opacity_mul,
# stride, feat_mask, extra_zero
def render_arm(run, idx, spec, heads, torch, item_cache):
    n = spec.get("n", 4)
    mkw = spec.get("merge", {})
    key = (run, idx, n, json.dumps(mkw, sort_keys=True))
    if key not in item_cache:
        cur = F.load_frame_lru(run, idx)
        item_cache[key] = S.merge_var(cur, S.past_list(run, idx, n), **mkw)
    item = item_cache[key]
    stride = spec.get("stride", 1)
    if stride > 1:
        item = copy.deepcopy(item)
        sel = np.arange(0, len(item["g"]["means"]), stride)
        for k in item["g"]:
            item["g"][k] = item["g"][k][sel]
        item["feat"] = item["feat"][sel]
    t0 = time.perf_counter()
    g = head_gaussians(item, heads[spec["head"]], torch,
                       feat_mask=spec.get("feat_mask"),
                       extra_zero=spec.get("extra_zero", False))
    if spec.get("scale"):
        g["scales"] = g["scales"] * spec["scale"]
    if spec.get("cap_scale"):
        g["scales"] = np.minimum(g["scales"], spec["cap_scale"])
    if spec.get("opacity_mul"):
        g["opacities"] = np.clip(g["opacities"] * spec["opacity_mul"],
                                 0.001, 0.999).astype(np.float32)
    raw, _h, _z, alpha = render_gsplat(g, alpha_threshold=0.05,
                                       normalize=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    final, m, cov = finish_eval(raw, alpha < 0.05,
                                F.load_frame_lru(run, idx)["gt"])
    return final, m, cov, ms, len(item["g"]["means"])


def evaluate(frames, specs, heads, torch, save_arms=()):
    rows = []
    rep_ids = set(REP)
    for run, idx in frames:
        item_cache = {}
        res, cov, ms, pts, bands = {}, {}, {}, {}, {}
        gt = F.load_frame_lru(run, idx)["gt"]
        for arm, spec in specs.items():
            final, m, c, t, p = render_arm(run, idx, spec, heads, torch,
                                           item_cache)
            res[arm], cov[arm], ms[arm], pts[arm] = m, c, round(t, 1), p
            bands[arm] = {}
            for b, (y0, y1) in BANDS.items():
                bands[arm][b] = {
                    "ssim": float(ssim_gray(final[y0:y1].mean(-1),
                                            gt[y0:y1].mean(-1))),
                    "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
            pid = f"{run}_frame_{idx:06d}"
            if arm in save_arms and (pid in rep_ids or run == "town10_disp"):
                Image.fromarray(final).save(os.path.join(
                    IMG, f"{pid}_{arm}.png"))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": res, "coverage": cov,
                     "ms": ms, "pts": pts, "bands": bands})
        print(rows[-1]["id"],
              {a: round(res[a]["ssim_gt"], 4) for a in list(res)[:8]},
              "arms", len(res), flush=True)
        del item_cache
    return rows


def aggregate_all(rows, baseline="cand_s0", body="body"):
    if rows and body not in rows[0]["arms"]:
        body = baseline if baseline in rows[0]["arms"] else next(iter(rows[0]["arms"]))
    val_keys = {(r, i) for r, i in val_frames()}
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
        "val29": lambda r: (r["run"], r["index"]) in val_keys,
    }
    out = {}
    for key, pred in subsets.items():
        agg = S.agg_subset(rows, pred, body=body)
        if not agg:
            continue
        sub = [r for r in rows if pred(r)]
        if baseline in agg["arms"]:
            base = agg["arms"][baseline]["ssim_gt"]
            agg["delta_vs_candidate"] = {
                a: round(x["ssim_gt"] - base, 4)
                for a, x in agg["arms"].items()}
        agg["ms_median"] = {a: round(float(np.median(
            [r["ms"][a] for r in sub])), 1) for a in agg["arms"]}
        agg["pts_mean"] = {a: int(np.mean([r["pts"][a] for r in sub]))
                           for a in agg["arms"]}
        agg["bands"] = {}
        for a in agg["arms"]:
            agg["bands"][a] = {
                b: {"ssim": round(float(np.mean(
                        [r["bands"][a][b]["ssim"] for r in sub])), 4),
                    "edge_f1": round(float(np.mean(
                        [r["bands"][a][b]["edge_f1"] for r in sub])), 4)}
                for b in BANDS}
        out[key] = agg
    return out


def _prep_one(job):
    run, idx = job
    src = os.path.join(DATA1080, run, f"frame_{idx:06d}")
    dst = os.path.join(DATADOWN, run, f"frame_{idx:06d}")
    if os.path.isdir(dst) and len(os.listdir(dst)) >= 9:
        return 0
    os.makedirs(dst, exist_ok=True)
    for cam in ("front", "rear", "left", "right"):
        Image.open(os.path.join(src, cam + ".png")).convert(
            "RGB").resize((1280, 720), Image.LANCZOS).save(
            os.path.join(dst, cam + ".png"), compress_level=1)
        Image.open(os.path.join(src, cam + "_depth.png")).resize(
            (640, 360), Image.NEAREST).save(
            os.path.join(dst, cam + "_depth.png"), compress_level=1)
    shutil.copy(os.path.join(src, "gt.png"), os.path.join(dst, "gt.png"))
    shutil.copy(os.path.join(src, "meta.json"),
                os.path.join(dst, "meta.json"))
    return 1


def prep_down():
    """1080 평가 장면을 같은 장면 그대로 720으로 낮춘 데이터 생성."""
    setup1080()
    needed = {}
    for run, idx in all_frames():
        needed.setdefault(run, set()).add(idx)
        for pi in GA.past_indices(run, idx, 12):
            needed[run].add(pi)
    jobs = [(run, idx) for run, idxs in needed.items()
            for idx in sorted(idxs)]

    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=16) as ex:
        n = sum(ex.map(_prep_one, jobs))
    print("prep_down created", n, "of", len(jobs), "frames", flush=True)
    return n


def stage_same_scene(summary):
    prep_down()
    frames = all_frames()
    result = {}
    for tag, setup_fn in (("down720_same_scene", setup_down),
                          ("orig1080", setup1080)):
        data = setup_fn()
        torch = init_dino(data)
        heads = {"body": load_head(torch, "body"),
                 "cand_s0": load_head(torch, "fisheye1080_s0"),
                 "clear720_s0": load_head(torch, "clear_more800_s0")}
        specs = {"body": {"head": "body", "n": 0},
                 "cand_s0": {"head": "cand_s0", "n": 4},
                 "cand_s0_scale08": {"head": "cand_s0", "n": 4,
                                     "scale": 0.8},
                 "clear720_s0": {"head": "clear720_s0", "n": 4},
                 "clear720_s0_scale08": {"head": "clear720_s0", "n": 4,
                                         "scale": 0.8}}
        torch.cuda.reset_peak_memory_stats()
        rows = evaluate(frames, specs, heads, torch,
                        save_arms=("cand_s0_scale08", "clear720_s0_scale08"))
        result[tag] = aggregate_all(rows)
        result[tag]["eval_peak_vram_gb"] = round(
            torch.cuda.max_memory_allocated() / 1e9, 2)
        result[tag + "_rows"] = rows
        summary["stages"]["same_scene"] = result
        save_summary(summary)
        print(tag, {k: result[tag][k]["arms"]["cand_s0_scale08"]["ssim_gt"]
                    for k in ("eval15", "clear9", "rain6", "disp50",
                              "val29")}, flush=True)
    # 같은 장면 해상도 차이 (1080 - down720)
    diff = {}
    for key in ("eval15", "clear9", "rain6", "disp50", "val29"):
        diff[key] = {}
        for arm in ("body", "cand_s0", "cand_s0_scale08", "clear720_s0",
                    "clear720_s0_scale08"):
            a = result["orig1080"][key]["arms"][arm]["ssim_gt"]
            b = result["down720_same_scene"][key]["arms"][arm]["ssim_gt"]
            diff[key][arm] = round(a - b, 4)
        diff[key]["far_top_cand_scale08"] = round(
            result["orig1080"][key]["bands"]["cand_s0_scale08"]
            ["far_top"]["ssim"]
            - result["down720_same_scene"][key]["bands"]
            ["cand_s0_scale08"]["far_top"]["ssim"], 4)
    result["diff_1080_minus_down720"] = diff
    summary["stages"]["same_scene"] = result
    save_summary(summary)
    print("diff", json.dumps(diff), flush=True)


def infer_specs():
    h = "cand_s0"
    return {
        "body": {"head": "body", "n": 0},
        "cand_s0": {"head": h, "n": 4},
        "cand_s0_scale08": {"head": h, "n": 4, "scale": 0.8},
        # scale 탐색
        "scale065": {"head": h, "n": 4, "scale": 0.65},
        "scale070": {"head": h, "n": 4, "scale": 0.70},
        "scale090": {"head": h, "n": 4, "scale": 0.90},
        # 과거 점 상한
        "pastcap37500": {"head": h, "n": 4, "merge": {"cap": 37500}},
        "pastcap150000": {"head": h, "n": 4, "merge": {"cap": 150000}},
        "pastcap300000": {"head": h, "n": 4, "merge": {"cap": 300000}},
        # 점 밀도/병합
        "density_half": {"head": h, "n": 4, "stride": 2},
        "density_quarter": {"head": h, "n": 4, "stride": 4},
        "merge_radius20": {"head": h, "n": 4, "merge": {"radius": 20.0}},
        "merge_radius45": {"head": h, "n": 4, "merge": {"radius": 45.0}},
        # 가우시안 크기/불투명도
        "capscale003": {"head": h, "n": 4, "cap_scale": 0.03},
        "capscale006": {"head": h, "n": 4, "cap_scale": 0.06},
        "opacity07": {"head": h, "n": 4, "opacity_mul": 0.7},
        "opacity14": {"head": h, "n": 4, "opacity_mul": 1.4},
        # 시간 누적
        "accum0": {"head": h, "n": 0},
        "accum2": {"head": h, "n": 2},
        "accum8": {"head": h, "n": 8, "merge": {"op": 0.3}},
        "accum8_op05": {"head": h, "n": 8, "merge": {"op": 0.5}},
        "accum12": {"head": h, "n": 12, "merge": {"op": 0.3}},
        # 지면 처리
        "ground_z015": {"head": h, "n": 4, "merge": {"ground_z": 0.15}},
        "ground_z05": {"head": h, "n": 4, "merge": {"ground_z": 0.5}},
        "ground_fill_only": {"head": h, "n": 4,
                             "merge": {"fill_only": True}},
        # 특징 제거 (추론)
        "feat_dino_zero": {"head": h, "n": 4, "feat_mask": [(16, 32)]},
        "feat_geom_zero": {"head": h, "n": 4, "feat_mask": [(11, 16)]},
        "feat_extra_zero": {"head": h, "n": 4, "extra_zero": True},
        "feat_base_zero": {"head": h, "n": 4, "feat_mask": [(0, 11)]},
    }


def stage_infer(summary):
    data = setup1080()
    torch = init_dino(data)
    heads = {"body": load_head(torch, "body"),
             "cand_s0": load_head(torch, "fisheye1080_s0")}
    specs = infer_specs()
    torch.cuda.reset_peak_memory_stats()
    rows = evaluate(all_frames(), specs, heads, torch,
                    save_arms=tuple(specs.keys()))
    result = aggregate_all(rows)
    result["eval_peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1e9, 2)
    result["rows"] = rows
    summary["stages"]["infer"] = result
    save_summary(summary)
    for key in ("eval15", "clear9", "disp50"):
        print(key, result[key]["delta_vs_candidate"], flush=True)


TRAIN_ARMS = {
    # name: (head kwargs, train kwargs, feat_mask)
    "loss_edge4": (dict(in_dim=36), dict(edge_w=4.0), None),
    "loss_edge12": (dict(in_dim=36), dict(edge_w=12.0), None),
    "loss_alpha02": (dict(in_dim=36), dict(edge_w=8.0, alpha_w=0.2), None),
    "loss_alpha0": (dict(in_dim=36), dict(edge_w=8.0, alpha_w=0.0), None),
    "input32_noextra": (dict(in_dim=32), dict(edge_w=8.0), None),
    "train_dino_zero": (dict(in_dim=36), dict(edge_w=8.0), [(16, 32)]),
    "train_geom_zero": (dict(in_dim=36), dict(edge_w=8.0), [(11, 16)]),
}


def train_one(name, seed, torch, pool):
    hkw, tkw, mask = TRAIN_ARMS[name]
    recipe = dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4)
    recipe.update(tkw)
    head = S.make_head(torch, weights=BODY_W, **hkw)
    orig_merge = S.merge_var
    if mask:
        def masked(cur, past, **kw):
            item = orig_merge(cur, past, **kw)
            item = dict(item)
            feat = item["feat"].copy()
            for a, b in mask:
                feat[:, a:b] = 0
            item["feat"] = feat
            return item
        S.merge_var = masked
    # S.train_arm은 S.OUT에 저장
    S.OUT = OUT
    try:
        torch.cuda.reset_peak_memory_stats()
        info = F.train_with_seed(f"{name}_s{seed}", head, pool, torch,
                                 seed, steps=800, **recipe)
    finally:
        S.merge_var = orig_merge
    info["seed"] = seed
    info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    head.net.eval()
    return head, info


def stage_train(summary, arms=None, seeds=(0,), train_only=False):
    data = setup1080()
    torch = init_dino(data)
    pool = pool1301()
    result = summary["stages"].get("train", {"train": {}})
    heads = {"body": load_head(torch, "body"),
             "cand_s0": load_head(torch, "fisheye1080_s0")}
    specs = {"body": {"head": "body", "n": 0},
             "cand_s0": {"head": "cand_s0", "n": 4},
             "cand_s0_scale08": {"head": "cand_s0", "n": 4, "scale": 0.8}}
    for name in (arms or list(TRAIN_ARMS)):
        for seed in seeds:
            key = f"{name}_s{seed}"
            if os.path.exists(os.path.join(OUT, key + ".pt")):
                print("skip trained", key, flush=True)
                head = load_head(torch, key,
                                 in_dim=TRAIN_ARMS[name][0]["in_dim"])
            else:
                t0 = time.time()
                head, info = train_one(name, seed, torch, pool)
                result["train"][key] = info
                print(key, "trained", round(time.time() - t0), "s",
                      flush=True)
                with open(os.path.join(OUT, f"train_info_{key}.json"), "w") as f:
                    json.dump(info, f, ensure_ascii=False, indent=1)
                if not train_only:
                    summary["stages"]["train"] = result
                    save_summary(summary)
            heads[key] = head
            mask = TRAIN_ARMS[name][2]
            specs[key] = {"head": key, "n": 4, "feat_mask": mask}
            specs[key + "_scale08"] = {"head": key, "n": 4, "scale": 0.8,
                                       "feat_mask": mask}
    if train_only:
        print("TRAIN_ONLY DONE", flush=True)
        return
    # 병렬 학습 정보 파일 병합
    for fn in os.listdir(OUT):
        if fn.startswith("train_info_") and fn.endswith(".json"):
            result["train"][fn[len("train_info_"):-5]] = json.load(
                open(os.path.join(OUT, fn)))
    torch.cuda.reset_peak_memory_stats()
    rows = evaluate(all_frames(), specs, heads, torch,
                    save_arms=tuple(specs.keys()))
    agg = aggregate_all(rows)
    result.update(agg)
    result["eval_peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1e9, 2)
    result["rows"] = rows
    summary["stages"]["train"] = result
    save_summary(summary)
    for key in ("eval15", "clear9", "disp50"):
        print(key, result[key]["delta_vs_candidate"], flush=True)


def stage_confirm(summary):
    """최고 추론 팔을 씨앗1/2 헤드로, 최고 학습 팔을 씨앗1/2 재학습으로 확인."""
    data = setup1080()
    torch = init_dino(data)
    infer = summary["stages"]["infer"]
    # 후보 대비 대표15+맑음9+표시50 평균 증가분이 가장 큰 추론 팔
    best_arm, best_score = None, -9
    for arm in infer["eval15"]["arms"]:
        if arm in ("body", "cand_s0"):
            continue
        score = np.mean([infer[k]["delta_vs_candidate"][arm]
                         for k in ("eval15", "clear9", "disp50")])
        if score > best_score:
            best_arm, best_score = arm, float(score)
    print("best infer arm", best_arm, best_score, flush=True)
    heads = {"body": load_head(torch, "body")}
    specs = {"body": {"head": "body", "n": 0}}
    base_spec = infer_specs()[best_arm]
    for seed in (0, 1, 2):
        hk = f"cand_s{seed}"
        heads[hk] = load_head(torch, f"fisheye1080_s{seed}")
        specs[hk] = {"head": hk, "n": 4}
        sp = dict(base_spec)
        sp["head"] = hk
        specs[f"{best_arm}_s{seed}"] = sp
        specs[f"{hk}_scale08"] = {"head": hk, "n": 4, "scale": 0.8}
    rows = evaluate(all_frames(), specs, heads, torch,
                    save_arms=tuple(specs.keys()))
    result = {"best_infer_arm": best_arm,
              "best_infer_score": round(best_score, 4)}
    result.update(aggregate_all(rows, baseline="cand_s0"))
    result["rows"] = rows
    # 씨앗별 증가분
    seed_delta = {}
    for key in ("eval15", "clear9", "rain6", "disp50", "val29"):
        seed_delta[key] = {}
        for seed in (0, 1, 2):
            a = result[key]["arms"][f"{best_arm}_s{seed}"]["ssim_gt"]
            b = result[key]["arms"][f"cand_s{seed}"]["ssim_gt"]
            seed_delta[key][f"s{seed}"] = round(a - b, 4)
        vals = list(seed_delta[key].values())
        seed_delta[key]["mean"] = round(float(np.mean(vals)), 4)
        seed_delta[key]["std"] = round(float(np.std(vals)), 4)
    result["seed_delta_vs_candidate"] = seed_delta
    summary["stages"]["confirm_infer"] = result
    save_summary(summary)
    print("seed_delta", json.dumps(seed_delta), flush=True)
    # 최고 학습 팔 씨앗1/2
    train = summary["stages"].get("train", {})
    if train.get("eval15"):
        best_train, bs = None, -9
        for name in TRAIN_ARMS:
            arm = name + "_s0"
            if arm not in train["eval15"]["arms"]:
                continue
            score = np.mean([train[k]["delta_vs_candidate"][arm]
                             for k in ("eval15", "clear9", "disp50")])
            if score > bs:
                best_train, bs = name, float(score)
        print("best train arm", best_train, bs, flush=True)
        result["best_train_arm"] = best_train
        result["best_train_score"] = round(bs, 4)
        summary["stages"]["confirm_infer"] = result
        save_summary(summary)
        import copy
        train_backup = copy.deepcopy(summary["stages"]["train"])
        stage_train(summary, arms=[best_train], seeds=(1, 2))
        # 씨앗 확인 평가는 별도 보관, 원래 train 단계 결과 복원
        summary["stages"]["confirm_train"] = summary["stages"]["train"]
        summary["stages"]["train"] = train_backup
        save_summary(summary)


def make_media(summary):
    """요소 그룹 대표 팔 사진(GT|후보|팔)+영상(GT|팔)."""
    groups = {
        "same_scene": "clear720_s0_scale08",
        "scale065": "scale065",
        "pastcap150000": "pastcap150000",
        "density_half": "density_half",
        "opacity14": "opacity14",
        "accum8": "accum8",
        "ground_fill_only": "ground_fill_only",
        "feat_dino_zero": "feat_dino_zero",
    }
    train = summary["stages"].get("train", {})
    if train.get("eval15"):
        for name in TRAIN_ARMS:
            if name + "_s0" in train["eval15"]["arms"]:
                groups[name] = name + "_s0"
    made = []
    for tag, arm in groups.items():
        rows = []
        ok = True
        for pid in REP:
            run, idx = pid.rsplit("_frame_", 1)
            z = np.load(os.path.join(F.OUT, "cache1080",
                                     f"{run}_{int(idx):06d}.npz"))
            cells = []
            for im, t in ((z["gt"], "GT"), (None, "cand_s0"),
                          (None, arm)):
                if im is None:
                    p = os.path.join(IMG, f"{pid}_{t}.png")
                    if not os.path.exists(p):
                        # 후보 이미지는 infer 단계에서 저장됨
                        ok = False
                        break
                    im = np.asarray(Image.open(p).convert("RGB"))
                cells.append(label(np.asarray(Image.fromarray(im).resize(
                    (512, 288), Image.LANCZOS)), f"{pid} {t}"))
            if not ok:
                break
            rows.append(np.hstack(cells))
        if not ok:
            print("media skip", tag, arm, flush=True)
            continue
        sheet = os.path.join(OUT, f"contact_{tag}.jpg")
        Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
        frames_dir = os.path.join(OUT, f"frames_{tag}")
        os.makedirs(frames_dir, exist_ok=True)
        vok = True
        for nn, (run, idx) in enumerate(DISP):
            pid = f"{run}_frame_{idx:06d}"
            p = os.path.join(IMG, f"{pid}_{arm}.png")
            if not os.path.exists(p):
                vok = False
                break
            z = np.load(os.path.join(F.OUT, "cache1080",
                                     f"{run}_{idx:06d}.npz"))
            gt = np.asarray(Image.fromarray(z["gt"]).resize(
                (512, 288), Image.LANCZOS))
            im = np.asarray(Image.open(p).convert("RGB").resize(
                (512, 288), Image.LANCZOS))
            Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                       label(im, f"{arm} {pid}")])
                            ).save(os.path.join(frames_dir, f"{nn:03d}.png"))
        video = None
        if vok:
            video = os.path.join(OUT, f"gt_vs_{tag}.mp4")
            subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                            os.path.join(frames_dir, "%03d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "18", "-movflags", "+faststart", video],
                           check=True, capture_output=True)
        made.append({"tag": tag, "arm": arm, "sheet": sheet,
                     "video": video})
        print("media", tag, sheet, video, flush=True)
    summary["media"] = made
    save_summary(summary)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("same_scene", "infer", "train", "confirm",
                             "media", "all"))
    ap.add_argument("--arms", default=None)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    summary = load_summary()
    if args.stage in ("same_scene", "all"):
        stage_same_scene(summary)
    if args.stage in ("infer", "all"):
        stage_infer(summary)
    if args.stage in ("train", "all"):
        stage_train(summary,
                    arms=args.arms.split(",") if args.arms else None,
                    seeds=tuple(int(x) for x in args.seeds.split(",")),
                    train_only=args.train_only)
    if args.stage in ("confirm", "all"):
        stage_confirm(summary)
    if args.stage in ("media", "all"):
        make_media(summary)
    print("DONE reverify", args.stage, flush=True)


if __name__ == "__main__":
    main()
