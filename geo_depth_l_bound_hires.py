#!/usr/bin/env python3
"""(깊이센서) 서브2 L안 마지막 검증: 카메라·깊이 해상도 상향 (2026-12-28).

Lee 지시: 해상도 올린 것만 해보고 L안 종료. RGB 1280x720->1920x1080,
깊이 640x360->960x540. 기존 F안 고해상도 재수집 데이터 재사용
(같은 런/스폰/교통 씨앗, GT 1280 고정). 학습 풀·평가 프레임·과거
프레임 인덱스는 720 원본에 있던 것만으로 제한해 해상도만 분리한다.

Lee 결정: 서브2에서 L안 실행, F안 종료.
조건: 어안4+깊이센서(깊이만, 시맨틱 GT 없음), 에고 CARLA Model3
자산(로컬 개인연구용, finish_eval 합성), GT 뒤8m·위5m.

L안 정의: 가우시안 중심을 깊이 점에 묶는다. 기존 G 헤드는 중심
오프셋을 ±0.15m 자유 3D로 예측해 위치 이탈/번짐이 생긴다.
L안은 예측 오프셋을 깊이 광선(자차 원점->점) 방향 성분(방사)과
그에 수직인 접선 성분으로 나눠 각각 계수 k_r, k_t로 구속한다.
  g_ctrl   k_r=1,    k_t=1    (G 레시피 대조, 자유 오프셋)
  l_anchor k_r=0,    k_t=0    (깊이 점 완전 앵커)
  l_tan    k_r=0,    k_t=1    (깊이 거리 고정, 접선만 허용)
  l_ray    k_r=1,    k_t=0    (광선 방향만 허용)
  l_tight  k_r=0.25, k_t=0.25 (전방향 강하게 묶음)
광선 방향은 자차 원점 기준 근사다(카메라별 원점 오프셋 ~2m,
병합된 과거 점은 촬영 카메라 원점을 잃음). 이 근사는 한계로 기록.

공정 비교: 전 팔 동일 데이터 풀(서브2 보유 런의 맑음 풀,
G 스윕 pool_clear와 동일 구성; 서브1 big/more 확장 런은 서브2에
없어 1,301장 풀은 재현 불가 — 차이를 명시), 동일 레시피
(edge8+입력특징36+증강+학습률 1e-3->1e-4, 본체 가중치 초기화,
800스텝, 과거장수 스케줄 동일), 씨앗 0 스크리닝 후 대조와
L 대표 팔 씨앗 1/2 추가. 본체(body, 과거0)도 같은 평가로 재현.
게이트: 본체 대비 ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85.
평가: 대표15·맑음9·비6·표시50·검증(held-out)·원경 띠·속도/VRAM.
"""
import argparse, collections, copy, json, math, os, statistics
import subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/hdd/suhlee/l-plan-20261228")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
sys.path.insert(0, os.path.expanduser("~/carla-work"))
os.chdir(G_ROOT)
import geo_depth_g_clear_sweep as S
import geo_depth_common as C
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_head_div as DIV
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP, finish_eval, label
from geo_3dgs_render import gt_camera, render_gsplat
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch
from sdxl_lora_train import ssim_gray, edge_f1

OUT = os.path.join(G_ROOT, "out_l_bound_hires")
IMG = os.path.join(OUT, "img")
DATA720 = os.path.join(G_ROOT, "b-depth-data")
DATA = "/mnt/hdd/suhlee/f-fill-hires/b-depth-data-hires"
TW, TH = 512, 288
BANDS = {"far_top": (0, 144), "mid": (144, 288), "near_bottom": (288, 432)}
ARMS = {  # name: (k_r, k_t)
    "g_ctrl": (1.0, 1.0),
    "l_anchor": (0.0, 0.0),
    "l_tan": (0.0, 1.0),
    "l_ray": (1.0, 0.0),
    "l_tight": (0.25, 0.25),
    # 2단계: L 원정의(방향·크기·투명도 깊이 고정) — 크기/투명도
    # 예측을 끄고 규칙값(iso_dist 크기, 불투명도 0.15) 고정
    "l_tan_fixso": (0.0, 1.0),
    "l_anchor_fixso": (0.0, 0.0),
}
FIXSO = {"l_tan_fixso", "l_anchor_fixso"}

S.OUT = OUT
S.IMG = IMG
S.CACHE_DIR = os.path.join(OUT, "cache")
for mod in (C, H, GA):
    mod.DATA = DATA
DIV.DATA = DATA720  # train/val 분할을 720과 동일하게 고정

_lru = collections.OrderedDict()
LRU_MAX = 48


def load_frame_lru(run, idx):
    key = (run, idx)
    if key in _lru:
        _lru.move_to_end(key)
        return _lru[key]
    path = os.path.join(S.CACHE_DIR, f"{run}_{idx:06d}.npz")
    if not os.path.exists(path) and S.DINO is not None:
        t = M.trim(H.collect([(run, idx)], S.DINO, "c")[0])
        np.savez(path, means=t["means"], colors_u8=t["colors_u8"],
                 scale=t["scale"], feat_tail=t["feat_tail"], gt=t["gt"])
        print("built cache", run, idx, len(t["means"]), flush=True)
    z = np.load(path)
    item = {"run": run, "index": idx, "means": z["means"],
            "colors_u8": z["colors_u8"], "scale": z["scale"],
            "feat_tail": z["feat_tail"], "gt": z["gt"]}
    _lru[key] = item
    while len(_lru) > LRU_MAX:
        _lru.popitem(last=False)
    return item


S.load_frame = load_frame_lru


def _indices720(run):
    d = os.path.join(DATA720, run)
    if not os.path.isdir(d):
        return []
    return sorted(int(x.split("_")[1]) for x in os.listdir(d)
                  if x.startswith("frame_"))


GA.indices = _indices720  # 과거 프레임 선택을 720과 동일하게 고정


def in720(f):
    return os.path.isdir(os.path.join(DATA720, f[0], f"frame_{f[1]:06d}"))


def bound_offset(d, means0, head, k_r, k_t, torch):
    """예측 오프셋을 광선/접선 성분으로 나눠 구속."""
    off = torch.tanh(d[:, 2:5]) * head.offset_amp
    if k_r == 1.0 and k_t == 1.0:
        return off
    ray = means0 / torch.clamp(
        torch.linalg.norm(means0, dim=1, keepdim=True), min=1e-6)
    radial = (off * ray).sum(1, keepdim=True) * ray
    return k_r * radial + k_t * (off - radial)


def apply_head(item, head, torch, k_r, k_t, grad=False, fixso=False):
    gs, feat = H.make_gs(item, "offset", torch)
    if getattr(head, "in_dim", 32) == 36:
        feat = torch.cat([feat, torch.tensor(
            S.extra_feat(item["g"]["means"]), device="cuda")], dim=1)
    ds = []
    for s in range(0, len(feat), M.CHUNK):
        f = feat[s:s + M.CHUNK]
        if grad:
            ds.append(torch.utils.checkpoint.checkpoint(
                lambda x: head.net(x), f, use_reentrant=False))
        else:
            ds.append(head.net(f))
    d = torch.cat(ds)
    if fixso:
        gs.log_scales = gs.log_scales0
        gs.op_logit = gs.op_logit0
    else:
        gs.log_scales = gs.log_scales0 + torch.tanh(d[:, 0:1]) * head.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
    gs.means = gs.means0 + bound_offset(d, gs.means0, head, k_r, k_t, torch)
    gs.col_logit = gs.col_logit0 + torch.tanh(d[:, 5:8]) * head.color_amp
    return gs, d


def head_gaussians_l(item, head, torch, k_r, k_t, fixso=False):
    with torch.no_grad():
        gs, _d = apply_head(item, head, torch, k_r, k_t, fixso=fixso)
        g = {"means": gs.means.detach().cpu().numpy().astype(np.float32),
             "scales": torch.exp(gs.log_scales).detach().cpu().numpy().astype(np.float32),
             "quats": item["g"]["quats"],
             "opacities": torch.sigmoid(gs.op_logit).detach().cpu().numpy().astype(np.float32),
             "colors": torch.sigmoid(gs.col_logit).detach().cpu().numpy().astype(np.float32)}
    del gs
    torch.cuda.empty_cache()
    return g


def train_l(name, head, pool, torch, seed, k_r, k_t, steps=800,
            fixso=False):
    """S.train_arm과 동일 레시피/스케줄, 오프셋 구속만 다름.
    씨앗은 스케줄 rng와 증강 rng를 함께 바꾼다(G 1080 방식과 동일:
    default_rng를 1000+seed로 고정해 스케줄·증강이 씨앗별로 달라짐)."""
    orig = np.random.default_rng
    np.random.default_rng = lambda s=None: orig(1000 + seed)
    try:
        rng = np.random.default_rng(1)
        schedule = [(int(rng.integers(len(pool))),
                     int(rng.choice(M.PAST_CHOICES, p=M.PAST_PROBS)))
                    for _ in range(steps)]
        lr0, lr1, edge_w, alpha_w = 1e-3, 1e-4, 8.0, 0.05
        opt = torch.optim.Adam(head.net.parameters(), lr=lr0)
        viewmat, k = gt_camera(TW, TH)
        vm = torch.tensor(viewmat[None], device="cuda")
        kk = torch.tensor(k[None], device="cuda")
        mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                            device="cuda")[None]
        head.net.train()
        losses, off_mag = [], []
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        for step, (fi, n) in enumerate(schedule, 1):
            lr = lr1 + 0.5 * (lr0 - lr1) * (
                1 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
            for gp in opt.param_groups:
                gp["lr"] = lr
            run, idx = pool[fi]
            cur = load_frame_lru(run, idx)
            item = S.merge_var(cur, S.past_list(run, idx, n),
                               op=0.3 if n == 8 else 1.0)
            # merge_var 결과는 새 배열이라 deepcopy 불필요 (수학 동일)
            g = item["g"]
            gain = rng.uniform(0.85, 1.15, 3).astype(np.float32)
            g["colors"] = np.clip(g["colors"] * gain, 0, 1)
            keep = rng.random(len(g["means"])) > 0.15
            for key in g:
                g[key] = g[key][keep]
            item["feat"] = item["feat"][keep]
            gs, d = apply_head(item, head, torch, k_r, k_t, grad=True,
                               fixso=fixso)
            rgb, alpha = render_torch(gs, vm, kk, TW, TH)
            tgt = torch.tensor(
                np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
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
                off = bound_offset(d, gs.means0, head, k_r, k_t, torch)
                off_mag.append(float(torch.linalg.norm(off, dim=1).mean()))
            if step % 100 == 0:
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
            "fixso": fixso,
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "offset_mag_mean_m": round(statistics.mean(off_mag[-100:]), 4),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "train_sec": round(time.time() - t0, 1)}


def evaluate_l(frames, specs, heads, torch):
    """specs: {arm: (past_n, head_key, k_r, k_t, scale_mult)}"""
    rows = []
    for run, idx in frames:
        cur = load_frame_lru(run, idx)
        items = {}
        res, cov = {}, {}
        for arm, (n, hk, k_r, k_t, sm) in specs.items():
            if n not in items:
                items[n] = S.merge_var(cur, S.past_list(run, idx, n))
            g = head_gaussians_l(items[n], heads[hk], torch, k_r, k_t,
                                 fixso=arm.rsplit('_s', 1)[0] in FIXSO)
            if sm:
                g["scales"] = g["scales"] * sm
            raw, _h, _z, alpha = render_gsplat(
                g, alpha_threshold=0.05, normalize=True)
            final, m, c = finish_eval(raw, alpha < 0.05, cur["gt"])
            res[arm], cov[arm] = m, c
            Image.fromarray(final).save(os.path.join(
                IMG, f"{run}_frame_{idx:06d}_{arm}.png"))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": res, "coverage": cov,
                     "ms": {a: 0 for a in res}, "pts": {a: 0 for a in res}})
        print(rows[-1]["id"],
              {a: round(res[a]["ssim_gt"], 4) for a in res}, flush=True)
        del items
    return rows


def band_metrics(arms, frames):
    out = {}
    for arm in arms:
        per = {b: {"ssim": [], "edge": []} for b in BANDS}
        for run, idx in frames:
            p = os.path.join(IMG, f"{run}_frame_{idx:06d}_{arm}.png")
            if not os.path.exists(p):
                continue
            img = np.asarray(Image.open(p).convert("RGB"))
            gt = load_frame_lru(run, idx)["gt"]
            for b, (y0, y1) in BANDS.items():
                per[b]["ssim"].append(float(ssim_gray(
                    img[y0:y1].mean(-1), gt[y0:y1].mean(-1))))
                per[b]["edge"].append(float(edge_f1(img[y0:y1], gt[y0:y1])))
        out[arm] = {b: {"ssim": round(float(np.mean(v["ssim"])), 4),
                        "edge_f1": round(float(np.mean(v["edge"])), 4),
                        "n": len(v["ssim"])} for b, v in per.items()}
    return out


def val_frames():
    excluded = {}
    for run, idx in EVAL15 + DISP:
        excluded.setdefault(run, set()).add(idx)
    frames = []
    for run in DIV.TRAIN_RUNS:
        run_dir = os.path.join(DATA, run)
        if not os.path.isdir(run_dir):
            continue
        for d in sorted(os.listdir(run_dir)):
            if not d.startswith("frame_"):
                continue
            idx = int(d.split("_")[1])
            if any(abs(idx - e) <= 6 for e in excluded.get(run, ())):
                continue
            if in720((run, idx)):
                frames.append((run, idx))
    return frames[::20]


def pools():
    train_list, _val, per_run = DIV.train_frames()
    excl = {}
    for r, i in EVAL15 + DISP:
        excl.setdefault(r, set()).add(i)

    def leak(f):
        r, i = f
        return any(abs(p - e) <= 6 for p in GA.past_indices(r, i, 8)
                   for e in excl.get(r, ()))

    pool_all = [f for f in train_list if not leak(f) and in720(f)]
    pool_clear = [f for f in pool_all
                  if "rain" not in f[0] and "sunset" not in f[0]]
    return pool_clear, pool_all, per_run


def needed_frames(pool, val):
    need = set(pool) | set(EVAL15) | set(DISP) | set(val)
    for run, idx in list(need):
        for pi in GA.past_indices(run, idx, 8):
            need.add((run, pi))
    return sorted(need)


def build_cache(frames):
    missing = [f for f in frames if not os.path.exists(
        os.path.join(S.CACHE_DIR, f"{f[0]}_{f[1]:06d}.npz"))]
    shard = os.environ.get("CACHE_SHARD", "")
    if shard:
        wid, nw = (int(x) for x in shard.split("/"))
        missing = [f for k, f in enumerate(missing) if k % nw == wid]
        print("shard", shard, "mine", len(missing), flush=True)
    print("cache need", len(frames), "missing", len(missing), flush=True)
    t0 = time.time()
    for i, (run, idx) in enumerate(missing):
        load_frame_lru(run, idx)
        if (i + 1) % 50 == 0:
            print("cache", i + 1, "/", len(missing),
                  round(time.time() - t0), "s", flush=True)
    print("cache done", round(time.time() - t0), "s", flush=True)


def load36(torch, path):
    h = S.make_head(torch, in_dim=36)
    h.net.load_state_dict(torch.load(path))
    h.net.eval()
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("cache", "train", "eval", "media"),
                    required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--eval-arms", default="")
    ap.add_argument("--summary-name", default="summary.json")
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(S.CACHE_DIR, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    from geo_gaussian_head2 import DinoFeaturizer
    S.DINO = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    from dinov2_lss import dino_features
    from da3_depth import CAMERAS
    _pca = {"on": False}

    def patch_maps(run, index):
        # PCA 기저 맞춤 때만 720 원본, 그 외에는 1920 RGB를 읽는다
        if _pca["on"]:
            base = os.path.join(G_ROOT, run)
        else:
            base = os.path.join(DATA, os.path.basename(run))
        imgs = [np.asarray(Image.open(os.path.join(
            base, f"frame_{index:06d}", f"{cam}.png")).convert("RGB"))
            for cam in CAMERAS]
        return dino_features(S.DINO.model, imgs)

    S.DINO.patch_maps = patch_maps
    train_list, _v, _p = DIV.train_frames()
    if S.DINO.ok:
        _pca["on"] = True
        S.DINO.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
        _pca["on"] = False
    pool, pool_all, per_run = pools()
    val = val_frames()
    print("pool_clear", len(pool), "pool_all", len(pool_all),
          "val", len(val), "per_run", per_run, flush=True)
    summary_path = os.path.join(OUT, args.summary_name)
    summary = json.load(open(summary_path)) if os.path.exists(
        summary_path) else {}
    summary.update({
        "condition": "fisheye4+depth sensor, depth only, no semantic GT, "
                     "ego CARLA Model3 (local research only), "
                     "GT rear 8m up 5m, sub2, RGB 1920x1080, "
                     "depth 960x540, L final resolution check",
        "pool_clear": len(pool), "pool_all": len(pool_all),
        "val_n": len(val), "per_run": per_run,
        "arms_def": {k: {"k_r": v[0], "k_t": v[1]} for k, v in ARMS.items()},
        "note_pool": "same 720 frame indices only (pool/val/past), "
                     "resolution is the only change vs L 720 run",
    })
    summary.setdefault("train", {})

    def save(partial):
        with open(summary_path, "w") as f:
            json.dump({**summary, "partial": partial}, f,
                      ensure_ascii=False, indent=1)

    if args.phase == "cache":
        build_cache(needed_frames(pool, val))
        save("cache")
        return

    body_w = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
    if args.phase == "train":
        for arm in args.arms.split(","):
            k_r, k_t = ARMS[arm]
            for seed in [int(s) for s in args.seeds.split(",")]:
                name = f"{arm}_s{seed}"
                if os.path.exists(os.path.join(OUT, name + ".pt")):
                    print("skip trained", name, flush=True)
                    continue
                head = S.make_head(torch, weights=body_w, in_dim=36)
                info = train_l(name, head, pool, torch, seed, k_r, k_t,
                               fixso=arm in FIXSO)
                summary["train"][name] = info
                print(name, info, flush=True)
                # 병렬 학습 시 summary.json 경합 방지: 팔별 파일로 기록
                with open(os.path.join(OUT, f"train_{name}.json"), "w") as f:
                    json.dump(info, f, ensure_ascii=False, indent=1)
        return

    if args.phase == "eval":
        import glob
        for p in glob.glob(os.path.join(OUT, "train_*.json")):
            name = os.path.basename(p)[6:-5]
            summary["train"][name] = json.load(open(p))
        heads = {"body": S.make_head(torch, body_w)}
        heads["body"].net.eval()
        specs = {"body": (0, "body", 1.0, 1.0, None)}
        eval_arms = (args.eval_arms.split(",") if args.eval_arms
                     else list(ARMS))
        for arm in eval_arms:
            for seed in (0, 1, 2):
                name = f"{arm}_s{seed}"
                p = os.path.join(OUT, name + ".pt")
                if not os.path.exists(p):
                    continue
                heads[name] = load36(torch, p)
                k_r, k_t = ARMS[arm]
                specs[name] = (4, name, k_r, k_t, None)
        # 추론 시점에만 구속한 대조 (학습은 자유 오프셋)
        if "g_ctrl_s0" in heads:
            specs["g_ctrl_s0_infertan"] = (4, "g_ctrl_s0", 0.0, 1.0, None)
            specs["g_ctrl_s0_inferanchor"] = (4, "g_ctrl_s0", 0.0, 0.0, None)
            specs["g_ctrl_s0_scale08"] = (4, "g_ctrl_s0", 1.0, 1.0, 0.8)
        if "l_tan_s0" in heads:
            specs["l_tan_s0_scale08"] = (4, "l_tan_s0", 0.0, 1.0, 0.8)
        if "l_tan_fixso_s0" in heads:
            specs["l_tan_fixso_s0_scale08"] = (4, "l_tan_fixso_s0", 0.0, 1.0, 0.8)
        print("specs", list(specs), flush=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rows = []
        for frames in (EVAL15 + val, DISP):
            rows += evaluate_l(frames, specs, heads, torch)
            save(f"eval_part_{len(rows)}")
        summary["eval_sec"] = round(time.time() - t0, 1)
        summary["eval_peak_vram_gb"] = round(
            torch.cuda.max_memory_allocated() / 1e9, 2)
        val_keys = set(val)
        subsets = {
            "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
            "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                                and r["run"] != "town10_rain",
            "rain6": lambda r: r["run"] == "town10_rain"
                               and (r["run"], r["index"]) in set(EVAL15),
            "disp50": lambda r: r["run"] == "town10_disp",
            "val": lambda r: (r["run"], r["index"]) in val_keys,
        }
        for key, pred in subsets.items():
            agg = S.agg_subset(rows, pred)
            if agg:
                summary[key] = agg
                print(key, "body", agg["arms"]["body"]["ssim_gt"],
                      "delta", agg["delta_vs_body"], flush=True)
        seed_stats = {}
        for key in subsets:
            if key not in summary:
                continue
            for arm in ARMS:
                vals = [summary[key]["delta_vs_body"][f"{arm}_s{s}"]
                        for s in (0, 1, 2)
                        if f"{arm}_s{s}" in summary[key]["delta_vs_body"]]
                if vals:
                    seed_stats[f"{key}:{arm}"] = {
                        "vals": vals,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "range": round(float(max(vals) - min(vals)), 4)}
        summary["seed_stats"] = seed_stats
        clear9 = [f for f in EVAL15 if f[0] != "town10_rain"]
        summary["bands_eval15"] = band_metrics(list(specs), EVAL15)
        summary["bands_clear9"] = band_metrics(list(specs), clear9)
        summary["bands_disp50"] = band_metrics(list(specs), DISP)
        # 속도: 표시 5장, 헤드+렌더만 (캐시 병합 포함/제외 분리)
        head = heads.get("l_tan_s0") or heads["body"]
        k_r, k_t = (0.0, 1.0) if "l_tan_s0" in heads else (1.0, 1.0)
        ms_merge, ms_head, ms_render, pts = [], [], [], []
        for run, idx in DISP[10:15] + clear9[:5]:
            cur = load_frame_lru(run, idx)
            t1 = time.perf_counter()
            item = S.merge_var(cur, S.past_list(run, idx, 4))
            t2 = time.perf_counter()
            g = head_gaussians_l(item, head, torch, k_r, k_t)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            render_gsplat(g, alpha_threshold=0.05, normalize=True)
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            ms_merge.append((t2 - t1) * 1000)
            ms_head.append((t3 - t2) * 1000)
            ms_render.append((t4 - t3) * 1000)
            pts.append(len(item["g"]["means"]))
        summary["timing"] = {
            "frames": 10,
            "merge_ms_median": round(float(np.median(ms_merge)), 1),
            "head_ms_median": round(float(np.median(ms_head)), 1),
            "render_ms_median": round(float(np.median(ms_render)), 1),
            "pts_merged_mean": int(np.mean(pts)),
        }
        print("timing", summary["timing"], flush=True)
        summary["rows"] = rows
        save("done")
        print("DONE eval", flush=True)
        return

    if args.phase == "media":
        make_media(args.arms.split(","))
        return


def make_media(arms):
    """GT|body|g_ctrl_s0|L대표 사진 + GT|L대표, GT|g_ctrl 영상."""
    cols = [("gt", "GT"), ("body", "body")] + [(a, a) for a in arms]
    rows = []
    for pid in REP:
        run, idx = pid.rsplit("_frame_", 1)
        gt = load_frame_lru(run, int(idx))["gt"]
        cells = []
        for suffix, tag in cols:
            if suffix == "gt":
                im = gt
            else:
                im = np.asarray(Image.open(os.path.join(
                    IMG, f"{pid}_{suffix}.png")).convert("RGB"))
            cells.append(label(np.asarray(Image.fromarray(im).resize(
                (512, 288), Image.LANCZOS)), f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, "contact_sheet_gt_body_g_l.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    print("sheet", sheet, flush=True)
    for arm in arms:
        frames = os.path.join(OUT, f"frames_{arm}")
        os.makedirs(frames, exist_ok=True)
        for nn, (run, idx) in enumerate(DISP):
            pid = f"{run}_frame_{idx:06d}"
            gt = np.asarray(Image.fromarray(
                load_frame_lru(run, idx)["gt"]).resize(
                (512, 288), Image.LANCZOS))
            im = np.asarray(Image.open(os.path.join(
                IMG, f"{pid}_{arm}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            canvas = np.hstack([label(gt, f"GT {pid}"),
                                label(im, f"{arm} {pid}")])
            Image.fromarray(canvas).save(os.path.join(frames, f"{nn:03d}.png"))
        video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", video],
                       check=True, capture_output=True)
        print("video", video, flush=True)


if __name__ == "__main__":
    main()
