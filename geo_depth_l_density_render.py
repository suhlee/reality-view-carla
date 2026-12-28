#!/usr/bin/env python3
"""(깊이센서) 서브2 L안 점구름 밀도·렌더 해상도 각각 상향 검증.

Lee 지시(2026-12-28): L안 점구름 밀도와 렌더 해상도를 각각 올려서
검증. 기준 조건은 진행 중인 카메라·깊이 해상도 상향판과 동일하게
맞춘다: 어안4 RGB 1920x1080 + 깊이센서 960x540(깊이만, 시맨틱
GT 없음), 에고 CARLA Model3 자산(로컬 개인연구용), GT 뒤8m·위5m,
과거4 누적, 학습 풀 맑음 251장, 800스텝, edge8+입력특징36+증강.

현황 분리(핵심):
- 점구름 밀도: 현재 프레임 점은 깊이 픽셀 전부(약 100만+)를 쓰고,
  과거 프레임 지면 점만 프레임당 75,000개 상한(cap)으로 줄인다.
  따라서 밀도 상향은 cap 75k -> 150k / 300k로 분리한다.
  기존 헤드 추론만 cap을 바꾼 팔(분포 불일치 진단)과 cap150k로
  재학습한 팔(채택 후보)을 나눈다.
- 렌더 해상도: 헤드 학습 렌더 512x288, 평가 렌더 768x432가
  기본이었다. 기존 헤드 추론 렌더 768/1024/1280과 학습 렌더
  768 재학습 후 768/1024/1280 교차 평가를 나눈다.
- 두 변수 모두 자유 오프셋(g_ctrl, G 대조)과 L 핵심 접선 구속
  (l_tan, 깊이 거리 고정·접선만 허용)을 씨앗 0/1/2로 쌍비교해
  "본체가 좋아지는 것"과 "L 구속 효과가 살아나는 것"을 분리한다.

구멍 채움은 harmonic(라플라스) 방정식을 GPU 켤레기울기법으로
푼다. 기존 희소 직접해법(spsolve)은 화면 가장자리 구멍에서
방정식과 다른 해를 내는 것을 작은 합성 케이스로 확인했다
(조밀 직접해법과 CG가 일치, spsolve만 가장자리에서 다름).
따라서 이 실험의 절대 SSIM은 이전 spsolve 기반 수치와 직접
비교하지 않고, 같은 채움을 쓴 팔끼리의 차이로 판정한다.

지표: 대표15·맑음9·비6·표시50·검증29. 렌더 팔은 네이티브 지표와
공통768 다운스케일 지표를 함께 낸다(해상도 착시 분리, 판정은
공통768 우선 + 네이티브 엣지/원경). 게이트: 본체 대비
ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85.
"""
import argparse, copy, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/hdd/suhlee/l-plan-20261228")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
sys.path.insert(0, os.path.expanduser("~/carla-work"))
os.chdir(G_ROOT)
import geo_depth_l_bound_hires as L
import geo_depth_g_clear_sweep as S
import geo_depth_head as H
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP, label
from geo_3dgs_render import gt_camera, render_gsplat
from geo_ego_separated import composite_ego_opaque, ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch
from geo_inpaint import fill_holes
from sdxl_lora_train import ssim_gray, edge_f1

OUT = os.path.join(G_ROOT, "out_l_density_render")
IMG = os.path.join(OUT, "img")
HIRES_OUT = os.path.join(G_ROOT, "out_l_bound_hires")
os.makedirs(IMG, exist_ok=True)
ARMS_K = {"g_ctrl": (1.0, 1.0), "l_tan": (0.0, 1.0)}
RENDERS = [(768, 432), (1024, 576), (1280, 720)]

_gt_cache = {}
_gt_size = None

# 캐시 로딩 가속: HDD npz(프레임당 약 95MB)를 매 스텝 읽는 것이
# 병목이라, NVMe에 풀어 둔 .npy를 mmap으로 읽는다(OS 페이지 캐시
# 공유). 수치·내용은 npz와 동일하다.
CACHE_NPY = os.environ.get("L_CACHE_NPY", "/home/suhlee/l-cache-npy")
_fast_lru = {}


def load_frame_fast(run, idx):
    key = (run, idx)
    if key in _fast_lru:
        return _fast_lru[key]
    d = os.path.join(CACHE_NPY, f"{run}_{idx:06d}")
    if os.path.isdir(d):
        item = {"run": run, "index": idx,
                "means": np.load(os.path.join(d, "means.npy"),
                                 mmap_mode="r"),
                "colors_u8": np.load(os.path.join(d, "colors_u8.npy"),
                                     mmap_mode="r"),
                "scale": np.load(os.path.join(d, "scale.npy"),
                                 mmap_mode="r"),
                "feat_tail": np.load(os.path.join(d, "feat_tail.npy"),
                                     mmap_mode="r"),
                "gt": np.load(os.path.join(d, "gt.npy"))}
    else:
        item = L.load_frame_lru(run, idx)
    if len(_fast_lru) > 24:
        _fast_lru.clear()
    _fast_lru[key] = item
    return item


L.load_frame_lru = load_frame_fast
S.load_frame = load_frame_fast


def gt_at(run, idx, w, h):
    """GT 원본(gt.png)에서 해당 해상도로 직접 축소."""
    global _gt_size
    key = (run, idx, w, h)
    if key not in _gt_cache:
        p = os.path.join(L.DATA, run, f"frame_{idx:06d}", "gt.png")
        im = Image.open(p).convert("RGB")
        _gt_size = im.size
        _gt_cache[key] = np.asarray(im.resize((w, h), Image.LANCZOS))
        if len(_gt_cache) > 80:
            _gt_cache.pop(next(iter(_gt_cache)))
    return _gt_cache[key]


def metrics_at(final, gt):
    return {"ssim": round(float(ssim_gray(final.mean(-1), gt.mean(-1))), 4),
            "edge_f1": round(float(edge_f1(final, gt)), 4),
            "psnr": round(float(20 * np.log10(255.0 / max(
                np.sqrt(np.mean((final.astype(np.float64)
                                 - gt.astype(np.float64)) ** 2)), 1e-9))), 2)}


def down(img, w, h):
    return np.asarray(Image.fromarray(img).resize((w, h), Image.LANCZOS))


def fill_harmonic_cg(img, hole, tol=1e-8, max_iter=10000):
    """harmonic_fast와 같은 라플라스 방정식을 GPU 켤레기울기법으로 푼다.

    구멍이 화면의 6~15%라 희소 직접해법(spsolve)이 팔당 수 초씩
    걸린다. 방정식·경계조건은 동일하고 해법만 바꾸므로 수렴하면
    같은 채움이다. 채널 3개를 같은 행렬로 동시 풀이한다.
    """
    import torch
    if not hole.any() or hole.all():
        return img.copy()
    dev = "cuda"
    hm = torch.tensor(hole, device=dev)
    im = torch.tensor(img.astype(np.float64), device=dev).permute(2, 0, 1)
    # 이웃 이동은 0 패딩 슬라이스로 한다(가장자리 없는 이웃 제외).
    def neighbors(t):
        # t: (C,H,W) 또는 (H,W) -> 상/하/좌/우 이웃 (같은 모양)
        if t.dim() == 3:
            p = torch.nn.functional.pad(t, (1, 1, 1, 1))
            return (p[:, :-2, 1:-1], p[:, 2:, 1:-1],
                    p[:, 1:-1, :-2], p[:, 1:-1, 2:])
        p = torch.nn.functional.pad(t, (1, 1, 1, 1))
        return (p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:])

    inside = neighbors(torch.ones_like(im[:1]))
    diag = sum(inside)
    rhs = torch.zeros_like(im)
    for nb_i, nb_h, nb_in in zip(neighbors(im), neighbors(hm), inside):
        obs = (nb_in > 0) & ~nb_h
        rhs += torch.where(obs, nb_i, torch.zeros_like(im))
    rhs = torch.where(hm, rhs, torch.zeros_like(im))
    hole_nb = [(nb_in > 0) & nb_h
               for nb_h, nb_in in zip(neighbors(hm), inside)]

    def apply_a(x):
        y = diag * x
        for nb_x, is_hole_nb in zip(neighbors(x), hole_nb):
            y = y - torch.where(is_hole_nb, nb_x, torch.zeros_like(x))
        return torch.where(hm, y, torch.zeros_like(x))

    obs_mean = (im * ~hm).sum((1, 2), keepdim=True) / (~hm).sum()
    x = torch.where(hm, obs_mean.expand_as(im), torch.zeros_like(im))
    r = rhs - apply_a(x)
    p = r.clone()
    rs = (r * r).sum()
    rhs_norm = float((rhs * rhs).sum().sqrt()) or 1.0
    for _ in range(max_iter):
        ap = apply_a(p)
        denom = (p * ap).sum()
        if float(denom) <= 0:
            break
        alpha = rs / denom
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = (r * r).sum()
        if float(rs_new.sqrt()) / rhs_norm < tol:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    out = img.copy()
    sol = x.permute(1, 2, 0).cpu().numpy()
    out[hole] = np.clip(np.rint(sol[hole]), 0, 255).astype(np.uint8)
    return out


def render_final(g, run, idx, w, h):
    import torch
    t0 = time.perf_counter()
    raw, _hh, _z, alpha = render_gsplat(
        g, width=w, height=h, alpha_threshold=0.05, normalize=True)
    torch.cuda.synchronize()
    render_ms = (time.perf_counter() - t0) * 1000
    hole = alpha < 0.05
    t1 = time.perf_counter()
    img = fill_harmonic_cg(raw, hole) if hole.any() else raw
    final = composite_ego_opaque(img)
    finish_ms = (time.perf_counter() - t1) * 1000
    gt = gt_at(run, idx, w, h)
    ego_frac = float(ego_pixel_mask(w, h).mean())
    cov = float((~hole).mean()) * (1 - ego_frac) + ego_frac
    far = slice(0, h // 3)
    final768 = down(final, 768, 432)
    gt768 = gt_at(run, idx, 768, 432)
    out = {"native": metrics_at(final, gt),
           "common768": metrics_at(final768, gt768),
           "far_native": metrics_at(final[far], gt[far]),
           "far_common768": metrics_at(final768[:144], gt768[:144]),
           "coverage": round(cov, 4),
           "hole_frac": round(float(hole.mean()), 4),
           "render_ms": round(render_ms, 1),
           "finish_ms": round(finish_ms, 1)}
    return final, out


def setup_dino(torch):
    from geo_gaussian_head2 import DinoFeaturizer
    S.DINO = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    from dinov2_lss import dino_features
    from da3_depth import CAMERAS
    _pca = {"on": False}

    def patch_maps(run, index):
        if _pca["on"]:
            base = os.path.join(G_ROOT, run)
        else:
            base = os.path.join(L.DATA, os.path.basename(run))
        imgs = [np.asarray(Image.open(os.path.join(
            base, f"frame_{index:06d}", f"{cam}.png")).convert("RGB"))
            for cam in CAMERAS]
        return dino_features(S.DINO.model, imgs)

    S.DINO.patch_maps = patch_maps
    train_list, _v, _p = L.DIV.train_frames()
    if S.DINO.ok:
        _pca["on"] = True
        S.DINO.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
        _pca["on"] = False
    return torch


def train_variant(name, head, pool, torch, seed, k_r, k_t,
                  merge_cap=75000, tw=512, th=288, steps=800):
    """L.train_l과 동일 레시피/스케줄, merge cap과 학습 렌더만 교체."""
    orig = np.random.default_rng
    np.random.default_rng = lambda s=None: orig(1000 + seed)
    try:
        rng = np.random.default_rng(1)
        schedule = [(int(rng.integers(len(pool))),
                     int(rng.choice(M.PAST_CHOICES, p=M.PAST_PROBS)))
                    for _ in range(steps)]
        lr0, lr1, edge_w, alpha_w = 1e-3, 1e-4, 8.0, 0.05
        opt = torch.optim.Adam(head.net.parameters(), lr=lr0)
        viewmat, k = gt_camera(tw, th)
        vm = torch.tensor(viewmat[None], device="cuda")
        kk = torch.tensor(k[None], device="cuda")
        mask = torch.tensor((~ego_pixel_mask(tw, th)).astype(np.float32),
                            device="cuda")[None]
        head.net.train()
        losses, off_mag, pts = [], [], []
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        for step, (fi, n) in enumerate(schedule, 1):
            lr = lr1 + 0.5 * (lr0 - lr1) * (
                1 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
            for gp in opt.param_groups:
                gp["lr"] = lr
            run, idx = pool[fi]
            cur = L.load_frame_lru(run, idx)
            item = S.merge_var(cur, S.past_list(run, idx, n),
                               op=0.3 if n == 8 else 1.0, cap=merge_cap)
            pts.append(len(item["g"]["means"]))
            item = copy.deepcopy(item)
            g = item["g"]
            gain = rng.uniform(0.85, 1.15, 3).astype(np.float32)
            g["colors"] = np.clip(g["colors"] * gain, 0, 1)
            keep = rng.random(len(g["means"])) > 0.15
            for key in g:
                g[key] = g[key][keep]
            item["feat"] = item["feat"][keep]
            gs, d = L.apply_head(item, head, torch, k_r, k_t, grad=True)
            rgb, alpha = render_torch(gs, vm, kk, tw, th)
            tgt = torch.tensor(
                np.asarray(Image.fromarray(item["gt"]).resize((tw, th)))
                .astype(np.float32) / 255.0, device="cuda")[None]
            l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
            l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
            loss = l1 + edge_w * grad_loss(rgb, tgt, mask) + alpha_w * l_alpha
            loss = loss + 0.01 * (torch.tanh(d[:, 2:5]) ** 2).mean()
            loss = loss + 0.01 * (torch.tanh(d[:, 5:8]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
            losses.append(float(loss.detach()))
            with torch.no_grad():
                off = L.bound_offset(d, gs.means0, head, k_r, k_t, torch)
                off_mag.append(float(torch.linalg.norm(off, dim=1).mean()))
            if step % 200 == 0:
                print(name, "step", step,
                      round(statistics.mean(losses[-100:]), 5),
                      round(time.time() - t0), "s", flush=True)
            del item, gs, rgb, alpha, d
            torch.cuda.empty_cache()
    finally:
        np.random.default_rng = orig
    head.net.eval()
    torch.save(head.net.state_dict(), os.path.join(OUT, f"{name}.pt"))
    return {"steps": steps, "seed": seed, "k_r": k_r, "k_t": k_t,
            "pool": len(pool), "lr": "1e-3->1e-4", "edge_w": 8.0,
            "merge_cap": merge_cap, "train_res": [tw, th],
            "pts_merged_mean": int(np.mean(pts)),
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "offset_mag_mean_m": round(statistics.mean(off_mag[-100:]), 4),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "train_sec": round(time.time() - t0, 1)}


def phase_train(kind, arm, seed):
    import torch
    setup_dino(torch)
    pool, _all, _per = L.pools()
    body_w = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
    k_r, k_t = ARMS_K[arm]
    if kind == "base":
        # hires 기준 헤드(cap75k·학습렌더512)를 자체 NVMe 캐시로 동일 레시피 재학습.
        # 형제 hires 실험과 파일 충돌을 피하려 OUT에 저장한다.
        name = f"{arm}_s{seed}"
        kw = dict(merge_cap=75000, tw=512, th=288)
    elif kind == "cap150":
        name = f"{arm}_cap150_s{seed}"
        kw = dict(merge_cap=150000, tw=512, th=288)
    elif kind == "r768":
        name = f"{arm}_r768_s{seed}"
        kw = dict(merge_cap=75000, tw=768, th=432)
    else:
        raise ValueError(kind)
    if os.path.exists(os.path.join(OUT, name + ".pt")):
        print("skip trained", name, flush=True)
        return
    head = S.make_head(torch, weights=body_w, in_dim=36)
    info = train_variant(name, head, pool, torch, seed, k_r, k_t, **kw)
    info.update({"kind": kind, "arm": arm})
    with open(os.path.join(OUT, f"train_{name}.json"), "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print("TRAIN_DONE", name, info, flush=True)


def load_heads(torch):
    body_w = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
    heads = {"body": S.make_head(torch, body_w)}
    heads["body"].net.eval()
    for arm in ARMS_K:
        for seed in (0, 1, 2):
            for prefix, base in (("", OUT), ("cap150_", OUT),
                                 ("r768_", OUT)):
                name = f"{arm}_{prefix}s{seed}" if prefix else f"{arm}_s{seed}"
                p = os.path.join(base, name + ".pt")
                if not os.path.exists(p) and not prefix:
                    p = os.path.join(HIRES_OUT, name + ".pt")
                if os.path.exists(p):
                    heads[name] = L.load36(torch, p)
                else:
                    print("missing head", name, p, flush=True)
    return heads


def eval_specs():
    """arm -> (past_n, head_key, k_r, k_t, merge_cap, render_w)"""
    specs = {}
    for w, _h in RENDERS:
        specs[f"body_r{w}"] = (0, "body", 1.0, 1.0, 75000, w)
    for arm, (k_r, k_t) in ARMS_K.items():
        for seed in (0, 1, 2):
            # 밀도: 기존 헤드 추론만 cap 교체
            for cap in (75000, 150000, 300000):
                specs[f"{arm}_s{seed}_cap{cap // 1000}k_r768"] = (
                    4, f"{arm}_s{seed}", k_r, k_t, cap, 768)
            # 렌더: 기존 헤드 추론 렌더 상향 (r768은 위 cap75k와 동일)
            for w in (1024, 1280):
                specs[f"{arm}_s{seed}_cap75k_r{w}"] = (
                    4, f"{arm}_s{seed}", k_r, k_t, 75000, w)
            # 밀도 재학습 cap150k, 같은 cap으로 평가
            specs[f"{arm}_cap150_s{seed}_cap150k_r768"] = (
                4, f"{arm}_cap150_s{seed}", k_r, k_t, 150000, 768)
            # 렌더 재학습 train768, 교차 렌더 평가
            for w in (768, 1024, 1280):
                specs[f"{arm}_r768_s{seed}_cap75k_r{w}"] = (
                    4, f"{arm}_r768_s{seed}", k_r, k_t, 75000, w)
        # 학습/추론 cap 분리 진단 (씨앗0만)
        specs[f"{arm}_cap150_s0_cap75k_r768"] = (
            4, f"{arm}_cap150_s0", k_r, k_t, 75000, 768)
    return specs


def phase_eval():
    import torch
    setup_dino(torch)
    heads = load_heads(torch)
    specs = {a: s for a, s in eval_specs().items() if s[1] in heads}
    val = L.val_frames()
    frames = EVAL15 + val + DISP
    # 중복 제거(순서 유지)
    seen, uniq = set(), []
    for f in frames:
        if f not in seen:
            seen.add(f); uniq.append(f)
    frames = uniq
    shard = os.environ.get("EVAL_SHARD", "")
    if shard:
        si, sn = (int(x) for x in shard.split("/"))
        frames = frames[si::sn]
    limit = int(os.environ.get("EVAL_LIMIT", "0"))
    if limit:
        frames = frames[:limit]
    print("frames", len(frames), "val", len(val), "specs", len(specs),
          "shard", shard, flush=True)
    rep_ids = set(REP)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for run, idx in frames:
        cur = L.load_frame_lru(run, idx)
        pid = f"{run}_frame_{idx:06d}"
        items, gaussians = {}, {}
        row = {"id": pid, "run": run, "index": idx, "arms": {},
               "pts": {}, "head_ms": {}}
        for arm, (n, hk, k_r, k_t, cap, w) in specs.items():
            ikey = (n, cap)
            if ikey not in items:
                items[ikey] = (S.merge_var(cur, S.past_list(run, idx, n),
                                           cap=cap) if n else
                               S.merge_var(cur, []))
            gkey = (hk, n, cap)
            if gkey not in gaussians:
                th = time.perf_counter()
                gaussians[gkey] = L.head_gaussians_l(
                    items[ikey], heads[hk], torch, k_r, k_t)
                row["head_ms"][f"{hk}_cap{cap // 1000}k"] = round(
                    (time.perf_counter() - th) * 1000, 1)
                row["pts"][f"past{n}_cap{cap // 1000}k"] = int(
                    len(items[ikey]["g"]["means"]))
            h = w * 9 // 16
            final, m = render_final(gaussians[gkey], run, idx, w, h)
            row["arms"][arm] = m
            if (pid in rep_ids or run == "town10_disp") and (
                    arm in ("body_r768", "body_r1280",
                            "g_ctrl_s0_cap75k_r768", "l_tan_s0_cap75k_r768",
                            "l_tan_s0_cap150k_r768", "l_tan_s0_cap300k_r768",
                            "l_tan_cap150_s0_cap150k_r768",
                            "g_ctrl_cap150_s0_cap150k_r768",
                            "l_tan_s0_cap75k_r1024", "l_tan_s0_cap75k_r1280",
                            "l_tan_r768_s0_cap75k_r768",
                            "l_tan_r768_s0_cap75k_r1024",
                            "l_tan_r768_s0_cap75k_r1280",
                            "g_ctrl_r768_s0_cap75k_r1024")):
                Image.fromarray(final).save(
                    os.path.join(IMG, f"{pid}_{arm}.png"))
        rows.append(row)
        print(pid, "l_base", row["arms"].get(
            "l_tan_s0_cap75k_r768", {}).get("common768", {}).get("ssim"),
            "l_cap150rt", row["arms"].get(
            "l_tan_cap150_s0_cap150k_r768", {}).get("common768", {}).get("ssim"),
            "l_r1024", row["arms"].get(
            "l_tan_s0_cap75k_r1024", {}).get("common768", {}).get("ssim"),
            flush=True)
        rows_name = (f"rows_eval_shard{shard.split('/')[0]}.json"
                     if shard else "rows_eval.json")
        with open(os.path.join(OUT, rows_name), "w") as f:
            json.dump(rows, f, ensure_ascii=False)
        del items, gaussians
    meta = {"eval_sec": round(time.time() - t0, 1),
            "eval_peak_vram_gb": round(
                torch.cuda.max_memory_allocated() / 1e9, 2),
            "frames": len(frames), "val_n": len(val),
            "specs": {a: list(s) for a, s in specs.items()},
            "heads": sorted(heads), "gt_native_size": _gt_size}
    meta_name = (f"eval_meta_shard{shard.split('/')[0]}.json"
                 if shard else "eval_meta.json")
    with open(os.path.join(OUT, meta_name), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("EVAL_DONE", meta["eval_sec"], meta["eval_peak_vram_gb"],
          flush=True)


def phase_timing():
    import torch
    setup_dino(torch)
    heads = load_heads(torch)
    keys = [("l_tan_s0", 75000, 768), ("l_tan_s0", 150000, 768),
            ("l_tan_s0", 300000, 768),
            ("l_tan_cap150_s0", 150000, 768),
            ("l_tan_s0", 75000, 1024), ("l_tan_s0", 75000, 1280),
            ("l_tan_r768_s0", 75000, 1024)]
    res = {}
    for hk, cap, w in keys:
        if hk not in heads:
            continue
        merge_ms, head_ms, render_ms, finish_ms, pts = [], [], [], [], []
        for run, idx in DISP[10:20]:
            cur = L.load_frame_lru(run, idx)
            t1 = time.perf_counter()
            item = S.merge_var(cur, S.past_list(run, idx, 4), cap=cap)
            t2 = time.perf_counter()
            g = L.head_gaussians_l(item, heads[hk], torch, 0.0, 1.0)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            _f, m = render_final(g, run, idx, w, w * 9 // 16)
            merge_ms.append((t2 - t1) * 1000)
            head_ms.append((t3 - t2) * 1000)
            render_ms.append(m["render_ms"]); finish_ms.append(m["finish_ms"])
            pts.append(len(item["g"]["means"]))
            del item, g
        res[f"{hk}_cap{cap // 1000}k_r{w}"] = {
            "pts_mean": int(np.mean(pts)),
            "merge_ms_median": round(float(np.median(merge_ms[2:])), 1),
            "head_ms_median": round(float(np.median(head_ms[2:])), 1),
            "render_ms_median": round(float(np.median(render_ms[2:])), 1),
            "finish_ms_median": round(float(np.median(finish_ms[2:])), 1),
            "n": len(pts) - 2}
        print("timing", hk, cap, w, res[f"{hk}_cap{cap // 1000}k_r{w}"],
              flush=True)
    with open(os.path.join(OUT, "timing.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def make_media():
    sheets = {
        "contact_density.jpg": [
            ("gt", "GT"), ("body_r768", "body"),
            ("g_ctrl_s0_cap75k_r768", "g cap75k"),
            ("l_tan_s0_cap75k_r768", "L cap75k"),
            ("l_tan_s0_cap150k_r768", "L cap150k infer"),
            ("l_tan_cap150_s0_cap150k_r768", "L cap150k retrain")],
        "contact_render.jpg": [
            ("gt", "GT"), ("l_tan_s0_cap75k_r768", "L r768"),
            ("l_tan_s0_cap75k_r1024", "L r1024"),
            ("l_tan_s0_cap75k_r1280", "L r1280"),
            ("l_tan_r768_s0_cap75k_r1024", "L train768 r1024"),
            ("g_ctrl_r768_s0_cap75k_r1024", "g train768 r1024")],
    }
    for fname, cols in sheets.items():
        rows = []
        for pid in REP:
            run, idx = pid.rsplit("_frame_", 1)
            cells = []
            for suffix, tag in cols:
                if suffix == "gt":
                    im = gt_at(run, int(idx), 768, 432)
                else:
                    im = np.asarray(Image.open(os.path.join(
                        IMG, f"{pid}_{suffix}.png")).convert("RGB"))
                cells.append(label(np.asarray(Image.fromarray(im).resize(
                    (512, 288), Image.LANCZOS)), f"{pid} {tag}"))
            rows.append(np.hstack(cells))
        Image.fromarray(np.vstack(rows)).save(
            os.path.join(OUT, fname), quality=88)
        print("sheet", fname, flush=True)
    for arm in ("l_tan_cap150_s0_cap150k_r768", "l_tan_s0_cap75k_r1024",
                "l_tan_r768_s0_cap75k_r1024"):
        frames_dir = os.path.join(OUT, f"frames_{arm}")
        os.makedirs(frames_dir, exist_ok=True)
        for nn, (run, idx) in enumerate(DISP):
            pid = f"{run}_frame_{idx:06d}"
            gt = down(gt_at(run, idx, 768, 432), 512, 288)
            im = down(np.asarray(Image.open(os.path.join(
                IMG, f"{pid}_{arm}.png")).convert("RGB")), 512, 288)
            canvas = np.hstack([label(gt, f"GT {pid}"),
                                label(im, f"{arm} {pid}")])
            Image.fromarray(canvas).save(
                os.path.join(frames_dir, f"{nn:03d}.png"))
        video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(frames_dir, "%03d.png"), "-c:v",
                        "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", video],
                       check=True, capture_output=True)
        print("video", video, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("train", "eval", "timing", "media"),
                    required=True)
    ap.add_argument("--kind", default="cap150")
    ap.add_argument("--arm", default="l_tan")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.phase == "train":
        phase_train(args.kind, args.arm, args.seed)
    elif args.phase == "eval":
        phase_eval()
    elif args.phase == "timing":
        phase_timing()
    else:
        make_media()


if __name__ == "__main__":
    main()
