#!/usr/bin/env python3
"""서브1 G안 깊이 해상도 960x540 -> 1920x1080 검증 (2026-12-28).

조건: 어안4 RGB 1920x1080 + 깊이센서 1920x1080 (깊이만, 시맨틱 GT 없음),
ego Model3, GT 뒤8m 위5m, 서브1. Lee 지시.
기존 후보: RGB1920 + 깊이960, 맑음 1,301장 풀, edge8+입력특징36+증강
+lr 1e-3->1e-4, 800스텝, 과거4 누적, scale08 맑음9 0.6938 /
대표15 0.6562 / 표시50 0.6411 (씨앗 평균).

공정 설계 (한 변수 = 깊이 격자):
- 같은 23런을 RGB1920(face768) + 깊이1920(face768)으로 재수집.
  기존은 깊이960(face384). face_size는 이미지 폭 비례(0.4배) 유지.
- 학습 풀·레시피·800스텝·평가 프레임(대표15/맑음9/비6/표시50/검증29)
  동일. DINO PCA 기저 동일 고정. 가우시안 크기식(dist_coef 0.009,
  scale_min 0.03)·과거 상한 75,000·누적4 등 파이프라인 상수 동일.
- 단, 점 상한 max_gaussians=1,500,000은 기존 깊이960에서 비구속
  (점 1.09M)이었으나 깊이1920 점 ~4.4M에서는 복셀 병합을 강제해
  깊이 효과가 아닌 상한 효과를 재게 된다. 그래서 주 팔은 상한을
  비례 확대한 6,000,000(사실상 비구속)으로 두고, 기존 상한
  1,500,000 팔을 별도 평가해 상한 효과를 분리한다.
- 궤적 차이 분리: 수집한 깊이1920을 같은 프레임 그대로 깊이960으로
  낮춘(최근접) 같은-장면 대조를 평가 프레임에서 함께 잰다.
- 전이 팔: 본체(body)·기존 후보(fisheye1080_s0, 깊이960 학습)를
  재학습 없이 깊이1920에 적용해 센서 단독 효과와 재학습 효과를 분리.
- scale 팔: 깊이1920 재학습 헤드에 scale 1.0/0.9/0.8/0.65/0.5.
  점 간격이 절반이므로 크기 축소가 원리적으로 맞는지 확인한다.

캐시: 점 4배라 기존 float32 캐시(프레임당 ~340MB, 전체 ~590GB)는
300GB 규칙을 넘는다. 양자화 캐시(프레임당 ~150MB)를 쓴다:
means int16 1cm, colors u8(기존 동일), scale float16,
법선/DINO tanh int8, 밀도 float16. 양자화 영향은 깊이960 기존
캐시 프레임으로 동등성 검증을 먼저 한다(--stage equiv).
DINO 점 부착은 패치 단위 PCA16 선계산으로 바꿔 384차원 점 배열
(4.4M x 384)을 만들지 않는다. 수학적으로 동일(패치 벡터 변환)하며
equiv 단계에서 원본 경로와 최대 차이를 잰다.
"""
import argparse, collections, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_fisheye1080 as F
import geo_depth_g_reverify as R
import geo_depth_g_clear_sweep as S
import geo_depth_common as C
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_head_div as DIV
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP, label
from geo_3dgs_render import build_gaussians, render_gsplat
from geo_gaussian_head import features as base_features
from geo_gaussian_head2 import geom_features, project_fisheye
from da3_depth import CAMERAS

OUT = os.path.join(G_ROOT, "out_g_depth1920")
IMG = os.path.join(OUT, "img")
DATA_D1920 = os.path.join(G_ROOT, "b-depth-data-rgb1920-depth1920")
DATA_DOWN960 = os.path.join(G_ROOT, "b-depth-data-depth1920down960")
# 캐시는 NVMe 임시 (HDD 로드가 학습 병목이었던 기존 사례). 실험 후 삭제 가능.
CACHE = os.environ.get("D1920_CACHE",
                       os.path.expanduser("~/d1920-cache"))
CACHE_CAP15 = os.path.join(CACHE, "cap15")
CACHE_DOWN960 = os.path.join(CACHE, "down960")
BODY_W = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
CAP_MAIN = 6000000
CAP_OLD = 1500000


def setup(data, cache):
    for mod in (C, H, GA, DIV):
        mod.DATA = data
    S.OUT = OUT
    S.IMG = IMG
    R.IMG = IMG
    S.CACHE_DIR = cache
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    GA._pose_cache.clear()
    _lru.clear()
    return data


def setup_main():
    return setup(DATA_D1920, CACHE)


# ---------- 양자화 캐시 ----------
def quantize(t):
    """trim dict -> 양자화 dict. feat_tail = [법선3, 밀도2, DINO16]."""
    ft = t["feat_tail"]
    return {
        "means_q": np.rint(np.clip(t["means"], -327.67, 327.67)
                           * 100).astype(np.int16),
        "colors_u8": t["colors_u8"],
        "scale_h": t["scale"].astype(np.float16),
        "normal_q": np.rint(np.clip(ft[:, 0:3], -1, 1)
                            * 127).astype(np.int8),
        "density_h": ft[:, 3:5].astype(np.float16),
        "dino_q": np.rint(np.clip(ft[:, 5:21], -1, 1)
                          * 127).astype(np.int8),
        "gt": t["gt"],
    }


def dequantize(run, idx, z):
    feat_tail = np.concatenate([
        z["normal_q"].astype(np.float32) / 127.0,
        z["density_h"].astype(np.float32),
        z["dino_q"].astype(np.float32) / 127.0], axis=1)
    return {"run": run, "index": idx,
            "means": z["means_q"].astype(np.float32) / 100.0,
            "colors_u8": z["colors_u8"],
            "scale": z["scale_h"].astype(np.float32),
            "feat_tail": feat_tail, "gt": z["gt"]}


_lru = collections.OrderedDict()
LRU_MAX = 4


def load_frame(run, idx):
    key = (run, idx)
    if key in _lru:
        _lru.move_to_end(key)
        return _lru[key]
    path = os.path.join(S.CACHE_DIR, f"{run}_{idx:06d}.npz")
    z = np.load(path)
    item = dequantize(run, idx, z)
    _lru[key] = item
    while len(_lru) > LRU_MAX:
        _lru.popitem(last=False)
    return item


S.load_frame = load_frame
F.load_frame_lru = load_frame


# ---------- DINO16 점 부착 (원본과 수학 동일, 메모리 절약) ----------
def dino16_points(run, idx, pts):
    maps = S.DINO.patch_maps(run, idx)  # cam별 (27,36,384)
    mean = S.DINO.mean.astype(np.float32)
    comp = S.DINO.comp.astype(np.float32)
    maps16 = [np.tanh(((m.astype(np.float32) - mean) @ comp)
                      / 5.0).astype(np.float32) for m in maps]
    zero16 = np.tanh(((-mean) @ comp) / 5.0).astype(np.float32)
    best = np.repeat(zero16[None, :], len(pts), axis=0)
    best_theta = np.full(len(pts), 1e9, np.float64)
    for cam, fmap in zip(CAMERAS, maps16):
        gh, gw = fmap.shape[:2]
        for s in range(0, len(pts), 500000):
            p = pts[s:s + 500000]
            uv, valid, theta = project_fisheye(p, cam)
            gx = np.clip((uv[:, 0] / 1280.0 * gw).astype(int), 0, gw - 1)
            gy = np.clip((uv[:, 1] / 720.0 * gh).astype(int), 0, gh - 1)
            take = valid & (theta < best_theta[s:s + 500000])
            if take.any():
                best[s:s + 500000][take] = fmap[gy[take], gx[take]]
                bt = best_theta[s:s + 500000]
                bt[take] = theta[take]
    return best


def collect_one(run, idx, cap=CAP_MAIN):
    """H.collect와 동일 규약, 상한만 cap으로 교체 + DINO16 경로."""
    pts, cols = C.frame_points(run, idx)
    g = build_gaussians(pts, cols, scale_mode="iso_dist",
                        opacity=0.15, dist_coef=0.009,
                        max_gaussians=cap)
    base = base_features(g["means"], g["colors"] * 255, g["scales"])
    geom = geom_features(g["means"])
    draw = dino16_points(run, idx, g["means"])
    feat = np.concatenate([base, geom, draw], axis=1).astype(np.float32)
    item = {"run": run, "index": idx, "g": g, "feat": feat,
            "gt": C.load_gt(run, idx)}
    return M.trim(item), g["stats"]


# ---------- 풀·스케줄·필요 프레임 ----------
def pool1301(data):
    """기존 후보와 동일 구성. big/more는 현재 데이터 기준 프레임 목록,
    pool_clear/disp는 기존과 같은 규칙(720 원본 존재 제한 포함)."""
    train_list, _val, _per = DIV.train_frames()
    excl = {}
    for r, i in EVAL15 + DISP:
        excl.setdefault(r, set()).add(i)

    def leak(f):
        r, i = f
        return any(abs(p - e) <= 6 for p in GA.past_indices(r, i, 8)
                   for e in excl.get(r, ()))

    def in720(f):
        return os.path.isdir(os.path.join(F.DATA720, f[0],
                                          f"frame_{f[1]:06d}"))

    pool_all = [f for f in train_list if not leak(f) and in720(f)]
    pool_clear = [f for f in pool_all
                  if "rain" not in f[0] and "sunset" not in f[0]]
    disp_unused = [f for f in F.run_frames(data, "town10_disp")
                   if not leak(f)]
    big_new = [f for run in F.BIG_CLEAR
               for f in F.run_frames(data, run)]
    more_new = [f for run in F.MORE_CLEAR
                for f in F.run_frames(data, run)]
    pool = pool_clear + disp_unused + big_new + more_new
    print("pool", len(pool), len(pool_clear), len(disp_unused),
          len(big_new), len(more_new), flush=True)
    return pool


def train_schedule(pool_len, seed, steps=800):
    """S.train_arm의 스케줄 생성과 동일 rng 소비 순서 재현.
    train_with_seed가 default_rng를 1000+seed로 고정한다."""
    rng = np.random.default_rng(1000 + seed)
    schedule = [(int(rng.integers(pool_len)),
                 int(rng.choice(M.PAST_CHOICES, p=M.PAST_PROBS)))
                for _ in range(steps)]
    return schedule


def needed_frames(pool, seeds):
    needed = set()
    for seed in seeds:
        for fi, n in train_schedule(len(pool), seed):
            run, idx = pool[fi]
            needed.add((run, idx))
            for pi in GA.past_indices(run, idx, n):
                needed.add((run, pi))
    for run, idx in R.all_frames():
        needed.add((run, idx))
        for pi in GA.past_indices(run, idx, 4):
            needed.add((run, pi))
    return sorted(needed)


def eval_needed():
    needed = set()
    for run, idx in R.all_frames():
        needed.add((run, idx))
        for pi in GA.past_indices(run, idx, 4):
            needed.add((run, pi))
    return sorted(needed)


# ---------- 단계 ----------
def stage_equiv():
    """양자화+DINO16 경로 동등성: 깊이960 기존 캐시 프레임 1장으로
    원본 feat와 양자화 복원 feat, 원본 DINO 경로와 DINO16 경로 비교."""
    data = setup(F.DATA1080, os.path.join(F.OUT, "cache1080"))
    torch = R.init_dino(data)
    run, idx = "town10_disp", 40
    z = np.load(os.path.join(S.CACHE_DIR, f"{run}_{idx:06d}.npz"))
    t = {"means": z["means"], "colors_u8": z["colors_u8"],
         "scale": z["scale"], "feat_tail": z["feat_tail"],
         "gt": z["gt"]}
    q = quantize(t)
    back = dequantize(run, idx, q)
    print("points", len(t["means"]), flush=True)
    print("means max err m", float(np.abs(back["means"]
                                          - t["means"]).max()), flush=True)
    print("scale max err", float(np.abs(back["scale"]
                                        - t["scale"]).max()), flush=True)
    print("feat_tail max err", float(np.abs(back["feat_tail"]
                                            - t["feat_tail"]).max()),
          flush=True)
    print("feat_tail mean err", float(np.abs(back["feat_tail"]
                                             - t["feat_tail"]).mean()),
          flush=True)
    # DINO16 vs 원본 384 경로
    pts = t["means"]
    raw = S.DINO.point_features_raw(run, idx, pts)
    orig = S.DINO.transform(raw)
    fast = dino16_points(run, idx, pts)
    print("dino16 max err", float(np.abs(fast - orig).max()), flush=True)
    print("dino16 mean err", float(np.abs(fast - orig).mean()),
          flush=True)
    # 렌더 동등성: 후보 헤드, 과거4 병합, 원본 캐시 vs 양자화 캐시
    heads = {"cand": R.load_head(torch, "fisheye1080_s0")}
    spec = {"head": "cand", "n": 4, "scale": 0.8}
    # 원본: F.load_frame_lru를 임시로 원본 캐시 로더로
    orig_lru = collections.OrderedDict()

    def orig_load(r, i):
        if (r, i) not in orig_lru:
            zz = np.load(os.path.join(F.OUT, "cache1080",
                                      f"{r}_{i:06d}.npz"))
            orig_lru[(r, i)] = {"run": r, "index": i,
                                "means": zz["means"],
                                "colors_u8": zz["colors_u8"],
                                "scale": zz["scale"],
                                "feat_tail": zz["feat_tail"],
                                "gt": zz["gt"]}
        return orig_lru[(r, i)]

    S.load_frame = orig_load
    F.load_frame_lru = orig_load
    _lru.clear()
    fin1, m1, c1, ms1, p1 = R.render_arm(run, idx, spec, heads,
                                         torch, {})
    # 양자화: 같은 프레임들을 양자화해 임시 캐시에 쓰고 로드
    tmp = os.path.join(OUT, "equiv_cache")
    os.makedirs(tmp, exist_ok=True)
    frames = [(run, idx)] + [(run, pi)
                             for pi in GA.past_indices(run, idx, 4)]
    for r, i in frames:
        zz = np.load(os.path.join(F.OUT, "cache1080",
                                  f"{r}_{i:06d}.npz"))
        tt = {"means": zz["means"], "colors_u8": zz["colors_u8"],
              "scale": zz["scale"], "feat_tail": zz["feat_tail"],
              "gt": zz["gt"]}
        np.savez(os.path.join(tmp, f"{r}_{i:06d}.npz"), **quantize(tt))
    S.CACHE_DIR = tmp
    S.load_frame = load_frame
    F.load_frame_lru = load_frame
    _lru.clear()
    fin2, m2, c2, ms2, p2 = R.render_arm(run, idx, spec, heads,
                                         torch, {})
    print("render orig ssim", m1["ssim_gt"], "edge", m1["edge_f1_gt"],
          "cov", c1, "pts", p1, flush=True)
    print("render quant ssim", m2["ssim_gt"], "edge", m2["edge_f1_gt"],
          "cov", c2, "pts", p2, flush=True)
    print("img mean abs diff", float(np.abs(fin1.astype(float)
                                            - fin2.astype(float)).mean()),
          flush=True)
    print("DONE equiv", flush=True)


def build_cache(frames, cache, cap, wid, nworkers, tag):
    os.makedirs(cache, exist_ok=True)
    mine = [f for k, f in enumerate(frames) if k % nworkers == wid]
    built = skipped = 0
    t0 = time.time()
    stats = []
    for run, idx in mine:
        path = os.path.join(cache, f"{run}_{idx:06d}.npz")
        if os.path.exists(path):
            skipped += 1
            continue
        t, st = collect_one(run, idx, cap=cap)
        stats.append(st)
        tmp = path + f".tmp{wid}"
        np.savez(tmp, **quantize(t))
        os.rename(tmp + ".npz" if os.path.exists(tmp + ".npz") else tmp,
                  path)
        built += 1
        if built % 10 == 0:
            print(f"{tag} worker {wid} built {built} skipped {skipped} "
                  f"{round(time.time()-t0)}s pts {st['gaussians']} "
                  f"voxel {st['voxel']}", flush=True)
    print(f"{tag} worker {wid} DONE built {built} skipped {skipped} "
          f"{round(time.time()-t0)}s", flush=True)
    if stats:
        print(f"{tag} worker {wid} pts mean "
              f"{int(np.mean([s['gaussians'] for s in stats]))} "
              f"max {max(s['gaussians'] for s in stats)} "
              f"voxel_any {any(s['voxel'] for s in stats)}", flush=True)


def stage_cache(wid, nworkers, seeds):
    data = setup_main()
    R.init_dino(data)
    pool = pool1301(data)
    frames = needed_frames(pool, seeds)
    print(f"cache worker {wid}/{nworkers} needed {len(frames)} "
          f"pool {len(pool)} seeds {seeds}", flush=True)
    build_cache(frames, CACHE, CAP_MAIN, wid, nworkers, "d1920")


def stage_cache_cap15(wid, nworkers):
    data = setup(DATA_D1920, CACHE_CAP15)
    R.init_dino(data)
    frames = eval_needed()
    print(f"cap15 worker {wid}/{nworkers} needed {len(frames)}",
          flush=True)
    build_cache(frames, CACHE_CAP15, CAP_OLD, wid, nworkers, "cap15")


def prep_down960():
    """깊이1920 수집본을 같은 장면 그대로 깊이960으로 낮춘 평가 데이터.
    RGB1920·GT·meta는 하드링크/복사, 깊이만 최근접 축소."""
    import shutil
    setup_main()
    needed = eval_needed()
    made = 0
    for run, idx in needed:
        src = os.path.join(DATA_D1920, run, f"frame_{idx:06d}")
        dst = os.path.join(DATA_DOWN960, run, f"frame_{idx:06d}")
        if os.path.isdir(dst) and len(os.listdir(dst)) >= 9:
            continue
        os.makedirs(dst, exist_ok=True)
        for cam in CAMERAS:
            for suf in (".png",):
                s = os.path.join(src, cam + suf)
                d = os.path.join(dst, cam + suf)
                if not os.path.exists(d):
                    try:
                        os.link(s, d)
                    except FileExistsError:
                        pass
                    except OSError:
                        try:
                            shutil.copy(s, d)
                        except (FileExistsError, shutil.SameFileError):
                            pass
            dp = os.path.join(dst, cam + "_depth.png")
            if not os.path.exists(dp):
                tmp = dp + f".tmp{os.getpid()}"
                Image.open(os.path.join(src, cam + "_depth.png")).resize(
                    (960, 540), Image.NEAREST).save(tmp, compress_level=1)
                try:
                    os.rename(tmp, dp)
                except FileExistsError:
                    os.remove(tmp)
        for fn in ("gt.png", "meta.json"):
            s = os.path.join(src, fn)
            d = os.path.join(dst, fn)
            if not os.path.exists(d):
                try:
                    os.link(s, d)
                except FileExistsError:
                    pass
                except OSError:
                    try:
                        shutil.copy(s, d)
                    except (FileExistsError, shutil.SameFileError):
                        pass
        made += 1
    # profile 복사 (pose/indices용은 아니지만 기록용)
    for run in set(r for r, _ in needed):
        s = os.path.join(DATA_D1920, run, "profile.json")
        d = os.path.join(DATA_DOWN960, run, "profile.json")
        if os.path.exists(s) and not os.path.exists(d):
            shutil.copy(s, d)
    print("prep_down960 made", made, "of", len(needed), flush=True)


def stage_cache_down960(wid, nworkers):
    prep_down960()
    data = setup(DATA_DOWN960, CACHE_DOWN960)
    R.init_dino(data)
    frames = eval_needed()
    print(f"down960 worker {wid}/{nworkers} needed {len(frames)}",
          flush=True)
    build_cache(frames, CACHE_DOWN960, CAP_OLD, wid, nworkers, "down960")


def stage_train(seed, alpha_w=0.05):
    data = setup_main()
    torch = R.init_dino(data)
    pool = pool1301(data)
    name = (f"depth1920_s{seed}" if alpha_w == 0.05
            else f"depth1920_alpha0_s{seed}")
    if os.path.exists(os.path.join(OUT, name + ".pt")):
        print("skip trained", name, flush=True)
        return
    S.OUT = OUT
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    head = S.make_head(torch, weights=BODY_W, in_dim=36)
    recipe = dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4,
                  alpha_w=alpha_w)
    info = F.train_with_seed(name, head, pool, torch, seed,
                             steps=800, **recipe)
    info["seed"] = seed
    info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated()
                                 / 1e9, 2)
    info["wall_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, f"train_info_{name}.json"), "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(name, "done", json.dumps(info), flush=True)


def load_depth_head(torch, seed):
    return F.load36(torch, os.path.join(OUT, f"depth1920_s{seed}.pt"))


def eval_specs(seeds):
    specs = {"body": {"head": "body", "n": 0},
             "body_scale08": {"head": "body", "n": 0, "scale": 0.8},
             "cand960_s0": {"head": "cand960_s0", "n": 4},
             "cand960_s0_scale08": {"head": "cand960_s0", "n": 4,
                                    "scale": 0.8},
             "cand960_s0_scale090": {"head": "cand960_s0", "n": 4,
                                     "scale": 0.9},
             # 조합 검증 완료 후 현 최고(loss_alpha0+scale090, 깊이960 학습)
             # 전이 팔: 깊이1920 재학습(원 레시피)과 현 최고를 같은 화면에서 비교
             "alpha0_s0": {"head": "alpha0_s0", "n": 4},
             "alpha0_s0_scale08": {"head": "alpha0_s0", "n": 4,
                                   "scale": 0.8},
             "alpha0_s0_scale090": {"head": "alpha0_s0", "n": 4,
                                    "scale": 0.9}}
    for s in seeds:
        hk = f"depth1920_s{s}"
        specs[hk] = {"head": hk, "n": 4}
        specs[hk + "_scale090"] = {"head": hk, "n": 4, "scale": 0.9}
        specs[hk + "_scale08"] = {"head": hk, "n": 4, "scale": 0.8}
        specs[hk + "_scale065"] = {"head": hk, "n": 4, "scale": 0.65}
        specs[hk + "_scale05"] = {"head": hk, "n": 4, "scale": 0.5}
    if os.path.exists(os.path.join(OUT, "depth1920_alpha0_s0.pt")):
        hk = "depth1920_alpha0_s0"
        specs[hk] = {"head": hk, "n": 4}
        specs[hk + "_scale090"] = {"head": hk, "n": 4, "scale": 0.9}
        specs[hk + "_scale08"] = {"head": hk, "n": 4, "scale": 0.8}
    return specs


def stage_eval(seeds, tag="eval", data=None, cache=None, specs=None,
               heads_extra=None):
    data = setup(data or DATA_D1920, cache or CACHE)
    # 태그별 이미지 폴더 분리 (팔 이름이 같아 덮어쓰는 것 방지)
    img_dir = os.path.join(OUT, f"img_{tag}")
    os.makedirs(img_dir, exist_ok=True)
    S.IMG = img_dir
    R.IMG = img_dir
    torch = R.init_dino(data)
    heads = {"body": R.load_head(torch, "body"),
             "cand960_s0": R.load_head(torch, "fisheye1080_s0"),
             "alpha0_s0": R.load_head(torch, "loss_alpha0_s0")}
    for s in seeds:
        heads[f"depth1920_s{s}"] = load_depth_head(torch, s)
    if os.path.exists(os.path.join(OUT, "depth1920_alpha0_s0.pt")):
        heads["depth1920_alpha0_s0"] = F.load36(
            torch, os.path.join(OUT, "depth1920_alpha0_s0.pt"))
    if heads_extra:
        heads.update(heads_extra(torch))
    specs = specs or eval_specs(seeds)
    frames = R.all_frames()
    print(tag, "frames", len(frames), "arms", len(specs), flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows = R.evaluate(frames, specs, heads, torch,
                      save_arms=tuple(specs.keys()))
    agg = R.aggregate_all(rows, baseline="cand960_s0_scale08")
    summary = {
        "condition": "fisheye4 RGB1920x1080 + depth sensor, depth only, "
                     "no semantic GT, ego Model3, GT rear 8m up 5m, sub1",
        "tag": tag, "data": data, "cache": S.CACHE_DIR,
        "eval_sec": round(time.time() - t0, 1),
        "eval_peak_vram_gb": round(torch.cuda.max_memory_allocated()
                                   / 1e9, 2),
        "agg": agg, "rows": rows}
    with open(os.path.join(OUT, f"summary_{tag}.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for k in ("eval15", "clear9", "rain6", "disp50", "val29"):
        print(tag, k, {a: agg[k]["arms"][a]["ssim_gt"]
                       for a in agg[k]["arms"]}, flush=True)
    print("DONE", tag, flush=True)
    return summary


def stage_eval_cap15(seeds):
    specs = {"body": {"head": "body", "n": 0},
             "cand960_s0_scale08": {"head": "cand960_s0", "n": 4,
                                    "scale": 0.8}}
    for s in seeds:
        hk = f"depth1920_s{s}"
        specs[hk] = {"head": hk, "n": 4}
        specs[hk + "_scale08"] = {"head": hk, "n": 4, "scale": 0.8}
        specs[hk + "_scale090"] = {"head": hk, "n": 4, "scale": 0.9}
    return stage_eval(seeds, tag="eval_cap15", data=DATA_D1920,
                      cache=CACHE_CAP15, specs=specs)


def stage_eval_down960(seeds):
    return stage_eval(seeds, tag="eval_down960", data=DATA_DOWN960,
                      cache=CACHE_DOWN960)


def stage_timing():
    """단계별 속도: 깊이1920(신규 수집) vs 깊이960(기존 1080 수집),
    같은 표시 프레임 인덱스, 캐시 없이 점 구성부터. 장면은 궤적이
    같은 town10_disp 사용."""
    results = {}
    for tag, data, cache, head_name in (
            ("depth1920", DATA_D1920, CACHE, "depth1920_s0"),
            ("depth960", F.DATA1080, os.path.join(F.OUT, "cache1080"),
             "fisheye1080_s0")):
        setup(data, cache)
        torch = R.init_dino(data)
        if tag == "depth1920":
            head = load_depth_head(torch, 0)
            # 캐시 로드는 양자화 로더, 점 구성은 collect_one 경로로 측정
        else:
            head = R.load_head(torch, head_name)
        frames = DISP[10:15]
        stages = collections.defaultdict(list)
        pts_cur, pts_merged, dist_bins = [], [], []
        for run, idx in frames:
            t0 = time.perf_counter()
            pts, cols = C.frame_points(run, idx)
            t1 = time.perf_counter()
            cap = CAP_MAIN if tag == "depth1920" else CAP_OLD
            g = build_gaussians(pts, cols, scale_mode="iso_dist",
                                opacity=0.15, dist_coef=0.009,
                                max_gaussians=cap)
            t2 = time.perf_counter()
            base = base_features(g["means"], g["colors"] * 255,
                                 g["scales"])
            geom = geom_features(g["means"])
            t3 = time.perf_counter()
            if tag == "depth1920":
                draw = dino16_points(run, idx, g["means"])
            else:
                draw = S.DINO.transform(S.DINO.point_features_raw(
                    run, idx, g["means"]))
            t4 = time.perf_counter()
            # 병합+헤드+렌더는 캐시 아이템으로 (기존 timing과 동일 방식)
            if tag == "depth1920":
                cur = load_frame(run, idx)
            else:
                z = np.load(os.path.join(cache, f"{run}_{idx:06d}.npz"))
                cur = {"run": run, "index": idx, "means": z["means"],
                       "colors_u8": z["colors_u8"], "scale": z["scale"],
                       "feat_tail": z["feat_tail"], "gt": z["gt"]}
                S.load_frame = lambda r, i, _c=cache: _orig_cache_load(
                    _c, r, i)
            item = S.merge_var(cur, S.past_list(run, idx, 4))
            t5 = time.perf_counter()
            gg = R.head_gaussians(item, head, torch)
            gg["scales"] = gg["scales"] * 0.8
            torch.cuda.synchronize()
            t6 = time.perf_counter()
            raw, _h, _z, alpha = render_gsplat(
                gg, alpha_threshold=0.05, normalize=True)
            torch.cuda.synchronize()
            t7 = time.perf_counter()
            C.finish_eval(raw, alpha < 0.05, cur["gt"])
            t8 = time.perf_counter()
            for nm, a, b in (("frame_points", t0, t1),
                             ("build_gaussians", t1, t2),
                             ("base_geom_feat", t2, t3),
                             ("dino_feat", t3, t4),
                             ("merge_past4_cached", t4, t5),
                             ("head", t5, t6),
                             ("render", t6, t7),
                             ("finish_eval", t7, t8),
                             ("total", t0, t8)):
                stages[nm].append((b - a) * 1000)
            pts_cur.append(len(cur["means"]))
            pts_merged.append(len(item["g"]["means"]))
            r = np.linalg.norm(cur["means"][:, :2], axis=1)
            dist_bins.append([int(((r >= lo) & (r < hi)).sum())
                              for lo, hi in ((0, 10), (10, 20), (20, 30),
                                             (30, 50), (50, 80))])
            print(tag, run, idx, "pts", len(cur["means"]),
                  "merged", len(item["g"]["means"]),
                  "total_ms", round((t8 - t0) * 1000), flush=True)
        results[tag] = {
            "frames": [f"{r}_{i}" for r, i in frames],
            "ms_median": {k: round(float(np.median(v)), 1)
                          for k, v in stages.items()},
            "ms_mean": {k: round(float(np.mean(v)), 1)
                        for k, v in stages.items()},
            "pts_current_mean": int(np.mean(pts_cur)),
            "pts_merged_past4_mean": int(np.mean(pts_merged)),
            "pts_dist_bins_mean": [int(np.mean([d[i]
                                                for d in dist_bins]))
                                   for i in range(5)],
            "dist_bins_m": [[0, 10], [10, 20], [20, 30], [30, 50],
                            [50, 80]],
            "peak_vram_gb": round(torch.cuda.max_memory_allocated()
                                  / 1e9, 2)}
        S.load_frame = load_frame
        F.load_frame_lru = load_frame
    with open(os.path.join(OUT, "timing.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps(results, ensure_ascii=False), flush=True)
    print("DONE timing", flush=True)


def _orig_cache_load(cache, run, idx):
    z = np.load(os.path.join(cache, f"{run}_{idx:06d}.npz"))
    return {"run": run, "index": idx, "means": z["means"],
            "colors_u8": z["colors_u8"], "scale": z["scale"],
            "feat_tail": z["feat_tail"], "gt": z["gt"]}


def pose_check():
    """깊이1920 재수집 궤적 vs 기존 RGB1920/깊이960 수집 meta 대조."""
    out = {}
    for run in sorted(os.listdir(DATA_D1920)):
        d_old = os.path.join(F.DATA1080, run)
        d_new = os.path.join(DATA_D1920, run)
        if not os.path.isdir(d_old):
            continue
        diffs, common = [], 0
        for x in sorted(os.listdir(d_new)):
            if not x.startswith("frame_"):
                continue
            p_old = os.path.join(d_old, x, "meta.json")
            p_new = os.path.join(d_new, x, "meta.json")
            if not os.path.exists(p_old):
                continue
            a = json.load(open(p_old))["ego_location"]
            b = json.load(open(p_new))["ego_location"]
            diffs.append(float(np.sqrt(sum((a[k] - b[k]) ** 2
                                           for k in "xyz"))))
            common += 1
        if common:
            out[run] = {"common_frames": common,
                        "pose_diff_m_mean": round(float(np.mean(diffs)), 4),
                        "pose_diff_m_max": round(float(np.max(diffs)), 4)}
    with open(os.path.join(OUT, "pose_check.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("pose_check", json.dumps(out), flush=True)
    return out


def stage_media():
    """사진 GT|깊이960후보scale08(기존 수집 장면 주의)|깊이1920 scale08,
    영상 GT|깊이1920 scale08 (표시50). 이미지는 eval 단계 저장본 사용.
    깊이960 열은 같은-장면 down960 평가 저장본이 있으면 그것을 쓴다
    (파일명에 down960 접미사로 구분해 저장했는지 확인 후 사용)."""
    setup_main()
    # GT는 깊이1920 캐시에서. 깊이960 열은 같은-장면 down960 평가본,
    # 깊이1920 열은 본 평가본 (태그별 img 폴더).
    arms = [("img_eval_down960", "cand960_s0_scale08",
             "depth960 cand scale08 same-scene"),
            ("img_eval", "depth1920_s0_scale08",
             "depth1920 s0 scale08")]
    rows = []
    for pid in REP:
        run, idx = pid.rsplit("_frame_", 1)
        gt = load_frame(run, int(idx))["gt"]
        cells = [label(np.asarray(Image.fromarray(gt).resize(
            (512, 288), Image.LANCZOS)), f"{pid} GT")]
        for img_sub, arm, tag in arms:
            p = os.path.join(OUT, img_sub, f"{pid}_{arm}.png")
            im = np.asarray(Image.open(p).convert("RGB").resize(
                (512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, "contact_gt_depth960_depth1920.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    print("sheet", sheet, flush=True)
    for arm in ("depth1920_s0_scale08", "depth1920_s0"):
        frames_dir = os.path.join(OUT, f"frames_{arm}")
        os.makedirs(frames_dir, exist_ok=True)
        ok = True
        for nn, (run, idx) in enumerate(DISP):
            pid = f"{run}_frame_{idx:06d}"
            p = os.path.join(OUT, "img_eval", f"{pid}_{arm}.png")
            if not os.path.exists(p):
                ok = False
                break
            gt = load_frame(run, idx)["gt"]
            gt = np.asarray(Image.fromarray(gt).resize(
                (512, 288), Image.LANCZOS))
            im = np.asarray(Image.open(p).convert("RGB").resize(
                (512, 288), Image.LANCZOS))
            Image.fromarray(np.hstack([
                label(gt, f"GT {pid}"),
                label(im, f"{arm} {pid}")])).save(
                os.path.join(frames_dir, f"{nn:03d}.png"))
        if not ok:
            print("video skip", arm, flush=True)
            continue
        video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(frames_dir, "%03d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18", "-movflags", "+faststart", video],
                       check=True, capture_output=True)
        print("video", video, flush=True)
    print("DONE media", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("equiv", "cache", "cache_cap15",
                             "cache_down960", "train", "eval",
                             "eval_cap15", "eval_down960", "timing",
                             "pose", "media", "needed"))
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--alpha-w", type=float, default=0.05)
    ap.add_argument("--tag", default="eval")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seeds = tuple(int(x) for x in args.seeds.split(","))
    if args.stage == "equiv":
        stage_equiv()
    elif args.stage == "needed":
        data = setup_main()
        pool = pool1301(data)
        for sd in ((0,), (0, 1, 2)):
            fr = needed_frames(pool, sd)
            print("seeds", sd, "needed", len(fr), flush=True)
        print("eval_needed", len(eval_needed()), flush=True)
    elif args.stage == "cache":
        stage_cache(args.wid, args.nworkers, seeds)
    elif args.stage == "cache_cap15":
        stage_cache_cap15(args.wid, args.nworkers)
    elif args.stage == "cache_down960":
        stage_cache_down960(args.wid, args.nworkers)
    elif args.stage == "train":
        stage_train(args.seed, alpha_w=args.alpha_w)
    elif args.stage == "eval":
        stage_eval(seeds, tag=args.tag)
    elif args.stage == "eval_cap15":
        stage_eval_cap15(seeds)
    elif args.stage == "eval_down960":
        stage_eval_down960(seeds)
    elif args.stage == "timing":
        stage_timing()
    elif args.stage == "pose":
        pose_check()
    elif args.stage == "media":
        stage_media()


if __name__ == "__main__":
    main()
