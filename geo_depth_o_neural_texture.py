#!/usr/bin/env python3
"""서브2 O안 신경 텍스처 (2026-12-28, Lee 승인).

질문: 픽셀 텍스처(트라이리니어, 대표15 0.6746)까지 해도 화면에 블러가
남는다. 관측 영역의 색을 작은 신경망(CNN)이 학습해 보정하면
(신경 텍스처 = 학습한 색 입히기) 더 선명해지는가?

설계:
- 메시 기하·구멍·채움(하이브리드 G + 포아송 ±30)·자차 합성은 기존
  픽셀 텍스처 실험과 전부 동일. 바꾸는 것은 관측 영역 색뿐이다.
- 입력 특징 지도: 트라이리니어 색, 최근접 색, 둘의 차이, 꼭짓점 색,
  구멍 마스크, LOD(밉맵 단계), 조각 깊이, 카메라 번호(원-핫).
- 신경망은 잔차(보정량)만 예측한다. 출력층 0 초기화라 학습 전에는
  픽셀 텍스처와 동일하다. 보정량은 tanh로 +-0.20(255 기준 +-51) 제한.
- 학습 데이터는 평가와 겹치지 않는 _tr 런 6개에서 48장. 그중 12장은
  내부 검증(조기 종료·진폭·언샤프 계수 선택)용으로 분리한다.
  평가 런(town15_clear 등)과 검증29에 들어간 rain_tr 런은 학습에서 제외.
- 손실은 관측 영역만: L1 + 기울기(엣지) L1. 구멍은 학습하지 않는다
  (구멍 채움은 기존 하이브리드 G가 담당, F안 학습 채움 실패와 분리).
- 대조 팔로 고전 언샤프 마스크(선명화 필터)도 같은 조건으로 평가해
  "학습이 단순 선명화보다 나은가"를 분리한다.
- 씨앗 2개 학습 + 앙상블(평균) 팔로 씨앗 안정성을 본다.
- 서브2 GPU는 다른 사용자 작업으로 VRAM 여유가 50% 미만이라 CPU만 쓴다.

조건: 깊이센서 모드, 어안4 RGB 1920x1080 + 깊이센서 960x540(깊이만,
의미 정답 없음), Model3 자차, 정답 뒤8m·위5m, 평가 768x432,
대표15/맑음9/비6/표시50/검증29 총 94장.
판정: 픽셀 텍스처 기준선(0.6746) 대비 ΔSSIM, 윤곽, 관측 PSNR, 구간별.
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw
import cv2

ROOT = "/mnt/hdd/suhlee/o-neural-texture-20261228"
PIX = "/mnt/hdd/suhlee/o-pixel-texture-20261228"
PREV = "/mnt/hdd/suhlee/o-mesh-fill-20261228"
BOUND = "/mnt/hdd/suhlee/o-mesh-boundary-20261228"
HOLE = "/mnt/hdd/suhlee/o-hole-reduce-20261228"
OUT = os.path.join(ROOT, "out")
IMG = os.path.join(OUT, "img")
CACHE = os.path.join(ROOT, "cache")
os.environ["G_ROOT"] = PREV
for p in (os.path.join(PIX, "code"), os.path.join(PREV, "code"),
          os.path.join(BOUND, "code"), os.path.join(HOLE, "code"),
          os.path.expanduser("~/carla-work")):
    sys.path.insert(0, p)
from geo_depth_o_boundary_color import (  # noqa: E402
    EVAL15, DISP, VAL29, REP, BANDS, load, apply_ego, metrics,
    boundary_gap, PREV_HARMONIC, DATA)
from geo_depth_o_hole_reduce import hybrid_poisson  # noqa: E402
from geo_depth_o_pixel_texture import (  # noqa: E402
    build_mesh_uv, FragRenderer, frag_uv_cam, make_mips, sample_nearest,
    sample_trilinear, shade_pixtex, shade_vertex, obs_metrics, SPECS)
from sdxl_lora_train import ssim_gray, edge_f1  # noqa: E402

BASE = "pixtex_trilinear"
ARMS = [BASE, "unsharp", "neural_s0", "neural_s1", "neural_ens",
        "neural_ens_a05", "neural_ens_hp"]
TRAIN_RUNS = ["town10_fog_tr", "town10_hardrain_tr", "town12_clear2_tr",
              "town15_cloudy_tr", "town15_rain_tr", "town15_sunset_tr"]
# clean 변형: 노출 차이가 큰 hardrain/sunset 런 제외 (밝기 보정이 아닌
# 선명화만 배우는지 분리). 1차 학습 감사에서 발견한 분포 차이 대응.
CLEAN_RUNS = ["town10_fog_tr", "town12_clear2_tr", "town15_cloudy_tr",
              "town15_rain_tr"]
VARIANT = "all"
TRAIN_IDX = [10, 46, 82, 118, 154, 190, 226, 262]
VAL_IDX = {118, 262}  # 내부 검증 프레임 (런마다 2장, 총 12장)
IN_CH = 19


def render_features(run, idx):
    """메시 렌더 + 특징 지도. 반환 dict (uint8 색 3종, hole, lod, depth, cam)."""
    import geo_depth_o_mesh as mesh_mod
    rain_spec = mesh_mod.rain_detect(run, idx)
    spec = SPECS[1 if rain_spec else 0]
    verts, tris, cols, uvs, tri_cam, textures = build_mesh_uv(
        mesh_mod, run, idx, spec)
    frag = FragRenderer().fragments(verts, tris, uvs)
    raw_v, hole = shade_vertex(frag, tris, cols)
    uv, cam = frag_uv_cam(frag, uvs, tri_cam)
    levels = make_mips(textures)
    raw_tri, _ = shade_pixtex(
        frag, hole, sample_trilinear(levels, uv, cam, frag["lod"]))
    raw_near, _ = shade_pixtex(frag, hole, sample_nearest(levels[0], uv, cam))
    import torch
    lod_map = np.zeros(432 * 768, np.float32)
    lod_map[frag["pix"].numpy()] = frag["lod"].numpy()
    cam_map = np.zeros(432 * 768, np.uint8)
    cam_map[frag["pix"].numpy()] = cam.numpy().astype(np.uint8)
    # 조각 3D 위치 보간 -> 눈까지 거리
    v = torch.as_tensor(verts, dtype=torch.float32)
    pts = (frag["pw"].unsqueeze(-1) * v[frag["t_kept"]]).sum(1)
    eye = torch.tensor([-8.0, 0.0, 5.0])
    dist = torch.linalg.norm(pts - eye, dim=1).numpy()
    depth_map = np.zeros(432 * 768, np.float32)
    depth_map[frag["pix"].numpy()] = dist
    return {"tri": raw_tri, "near": raw_near, "vertex": raw_v,
            "hole": hole, "lod": lod_map.reshape(432, 768),
            "depth": depth_map.reshape(432, 768),
            "cam": cam_map.reshape(432, 768),
            "rain_spec": bool(rain_spec), "tris": int(len(tris))}


def load_gt(run, idx):
    return np.asarray(Image.open(os.path.join(
        DATA, run, f"frame_{idx:06d}", "gt.png")).convert("RGB")
        .resize((768, 432), Image.LANCZOS))


def feat_tensor(f):
    """특징 dict -> (19,H,W) float32 텐서 (numpy)."""
    tri = f["tri"].astype(np.float32) / 255.0
    near = f["near"].astype(np.float32) / 255.0
    vert = f["vertex"].astype(np.float32) / 255.0
    hole = f["hole"].astype(np.float32)[..., None]
    lod = (f["lod"] / 3.0)[..., None].astype(np.float32)
    dep = (np.log1p(f["depth"]) / np.log1p(80.0))[..., None].astype(np.float32)
    cam_oh = np.zeros(f["cam"].shape + (4,), np.float32)
    for c in range(4):
        cam_oh[..., c] = (f["cam"] == c) & (~f["hole"])
    x = np.concatenate([tri, near, near - tri, vert, hole, lod, dep,
                        cam_oh], -1)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


# ---------------- 신경망 ----------------
def build_model():
    import torch
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(4, cout),
            nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(4, cout), nn.SiLU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = block(IN_CH, 24)
            self.e2 = block(24, 48)
            self.e3 = block(48, 96)
            self.d2 = block(96 + 48, 48)
            self.d1 = block(48 + 24, 24)
            self.out = nn.Conv2d(24, 3, 3, padding=1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            import torch.nn.functional as F
            a = self.e1(x)
            b = self.e2(F.avg_pool2d(a, 2))
            c = self.e3(F.avg_pool2d(b, 2))
            u = F.interpolate(c, size=b.shape[-2:], mode="bilinear",
                              align_corners=False)
            d = self.d2(torch.cat([u, b], 1))
            u = F.interpolate(d, size=a.shape[-2:], mode="bilinear",
                              align_corners=False)
            e = self.d1(torch.cat([u, a], 1))
            return torch.tanh(self.out(e)) * 0.20

    return Net()


def apply_residual(raw_tri, hole, resid):
    """잔차(3,H,W) float 0..1 단위 -> 보정된 raw uint8. 구멍은 그대로."""
    out = raw_tri.astype(np.float32) / 255.0 + resid.transpose(1, 2, 0)
    out = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    out[hole] = raw_tri[hole]
    return out


def highpass_residual(resid, hole):
    """잔차에서 저주파(밝기 이동)를 제거해 선명화 성분만 남긴다.
    학습 런의 노출 차이로 배운 밝기 보정이 평가 구간을 해치는지 분리용."""
    r = resid.transpose(1, 2, 0).astype(np.float32)
    obs = (~hole).astype(np.float32)[..., None]
    blur = cv2.GaussianBlur(r * obs, (0, 0), 8.0)
    w = cv2.GaussianBlur(obs, (0, 0), 8.0)
    low = blur / np.maximum(w[..., None], 1e-6)
    return (r - low).transpose(2, 0, 1)


def unsharp(raw, hole, k):
    blur = cv2.GaussianBlur(raw, (0, 0), 1.0)
    out = np.clip(np.rint(raw.astype(np.float32)
                          + k * (raw.astype(np.float32)
                                 - blur.astype(np.float32))),
                  0, 255).astype(np.uint8)
    out[hole] = raw[hole]
    return out


# ---------------- 학습 데이터 준비 ----------------
def prep_one(job):
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    path = os.path.join(CACHE, f"{pid}.npz")
    if os.path.exists(path):
        return pid + " cached"
    f = render_features(run, idx)
    gt = load_gt(run, idx)
    np.savez(path, tri=f["tri"], near=f["near"], vertex=f["vertex"],
             hole=f["hole"], lod=f["lod"], depth=f["depth"], cam=f["cam"],
             gt=gt, rain_spec=f["rain_spec"])
    return f"{pid} rain_spec={f['rain_spec']} hole={f['hole'].mean():.3f}"


def load_cache(run, idx):
    d = np.load(os.path.join(CACHE, f"{run}_frame_{idx:06d}.npz"))
    f = {k: d[k] for k in ("tri", "near", "vertex", "hole", "lod",
                           "depth", "cam")}
    return f, d["gt"]


# ---------------- 학습 ----------------
def train_seed(seed, steps, log):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(24)
    train_frames, val_frames = [], []
    for run in TRAIN_RUNS:
        for idx in TRAIN_IDX:
            f, gt = load_cache(run, idx)
            item = (feat_tensor(f), f["tri"].astype(np.float32) / 255.0,
                    gt.astype(np.float32) / 255.0, ~f["hole"])
            (val_frames if idx in VAL_IDX else train_frames).append(item)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(seed)
    P, B = 160, 8
    best = (1e9, None, -1)

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for x, tri, gt, obs in val_frames:
                xt = torch.as_tensor(x)[None]
                r = model(xt)[0].numpy().transpose(1, 2, 0)
                pred = np.clip(tri + r, 0, 1)
                tot += float(np.abs(pred[obs] - gt[obs]).mean()) * obs.sum()
                n += obs.sum()
        model.train()
        return tot / n

    t0 = time.time()
    for step in range(1, steps + 1):
        xs, tris, gts, obss = [], [], [], []
        for _ in range(B):
            x, tri, gt, obs = train_frames[rng.integers(len(train_frames))]
            y = rng.integers(0, 432 - P)
            xx = rng.integers(0, 768 - P)
            sl = (slice(y, y + P), slice(xx, xx + P))
            xp = x[:, sl[0], sl[1]]
            tp, gp, op = tri[sl], gt[sl], obs[sl]
            if rng.random() < 0.5:  # 좌우 뒤집기
                xp = xp[:, :, ::-1]
                tp, gp, op = tp[:, ::-1], gp[:, ::-1], op[:, ::-1]
            xs.append(np.ascontiguousarray(xp))
            tris.append(np.ascontiguousarray(tp.transpose(2, 0, 1)))
            gts.append(np.ascontiguousarray(gp.transpose(2, 0, 1)))
            obss.append(np.ascontiguousarray(op))
        xt = torch.as_tensor(np.stack(xs))
        tt = torch.as_tensor(np.stack(tris))
        gt_t = torch.as_tensor(np.stack(gts))
        obs_t = torch.as_tensor(np.stack(obss)).unsqueeze(1).float()
        pred = (tt + model(xt)).clamp(0, 1)
        denom = obs_t.sum() * 3 + 1e-6
        l1 = ((pred - gt_t).abs() * obs_t).sum() / denom
        gx = ((pred[..., :, 1:] - pred[..., :, :-1])
              - (gt_t[..., :, 1:] - gt_t[..., :, :-1])).abs()
        gy = ((pred[..., 1:, :] - pred[..., :-1, :])
              - (gt_t[..., 1:, :] - gt_t[..., :-1, :])).abs()
        gl = ((gx * obs_t[..., :, 1:]).sum()
              + (gy * obs_t[..., 1:, :]).sum()) / (2 * denom)
        loss = l1 + 0.5 * gl
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            vl = val_loss()
            log(f"seed{seed} step {step}/{steps} train_l1 {float(l1):.5f} "
                f"val_mae {vl:.5f} elapsed {time.time()-t0:.0f}s")
            if vl < best[0]:
                best = (vl, {k: v.clone() for k, v in
                             model.state_dict().items()}, step)
    model.load_state_dict(best[1])
    path = os.path.join(ROOT, f"neural_{VARIANT}_s{seed}.pt")
    torch.save({"state": best[1], "val_mae": best[0], "best_step": best[2],
                "seed": seed, "steps": steps}, path)
    log(f"seed{seed} best val_mae {best[0]:.5f} at step {best[2]} -> {path}")
    return best[0], best[2]


def choose_hyper(log):
    """내부 검증 12장에서 언샤프 계수와 신경 진폭 선택 (평가 구간 미사용)."""
    import torch
    torch.set_num_threads(12)
    models = []
    for seed in (0, 1):
        m = build_model()
        m.load_state_dict(torch.load(os.path.join(
            ROOT, f"neural_{VARIANT}_s{seed}.pt"), weights_only=False)["state"])
        m.eval()
        models.append(m)
    rows = []
    for run in TRAIN_RUNS:
        for idx in sorted(VAL_IDX):
            f, gt = load_cache(run, idx)
            with torch.no_grad():
                xt = torch.as_tensor(feat_tensor(f))[None]
                resid = np.mean([m(xt)[0].numpy() for m in models], 0)
            rows.append((f, gt, resid))
    out = {}
    for name, fn in [("base", lambda f, r: f["tri"])] + \
            [(f"unsharp{k}", (lambda k: lambda f, r: unsharp(
                f["tri"], f["hole"], k))(k)) for k in (0.5, 1.0, 1.5)] + \
            [(f"neural_a{a}", (lambda a: lambda f, r: apply_residual(
                f["tri"], f["hole"], r * a))(a)) for a in (0.5, 0.75, 1.0, 1.25)]:
        maes, psnrs = [], []
        for f, gt, resid in rows:
            raw = fn(f, resid)
            om = obs_metrics(raw, gt, f["hole"])
            maes.append(om["obs_mae"]); psnrs.append(om["obs_psnr"])
        out[name] = {"obs_mae": round(float(np.mean(maes)), 3),
                     "obs_psnr": round(float(np.mean(psnrs)), 3)}
        log(f"internal-val {name} {out[name]}")
    best_k = max((0.5, 1.0, 1.5),
                 key=lambda k: out[f"unsharp{k}"]["obs_psnr"])
    best_a = max((0.5, 0.75, 1.0, 1.25),
                 key=lambda a: out[f"neural_a{a}"]["obs_psnr"])
    log(f"chosen unsharp k={best_k} neural amp={best_a}")
    return {"internal_val": out, "unsharp_k": best_k, "neural_amp": best_a}


# ---------------- 평가 ----------------
_MODELS = None
_HYPER = None


def eval_one(job):
    global _MODELS, _HYPER
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    raw0, hole0, gt, g = load(pid, run, idx)
    import torch
    torch.set_num_threads(2)
    if _MODELS is None:
        _MODELS = []
        for seed in (0, 1):
            m = build_model()
            m.load_state_dict(torch.load(os.path.join(
                ROOT, f"neural_{VARIANT}_s{seed}.pt"), weights_only=False)["state"])
            m.eval()
            _MODELS.append(m)
        _HYPER = json.load(open(os.path.join(ROOT, f"hyper_{VARIANT}.json")))
    t0 = time.perf_counter()
    f = render_features(run, idx)
    hole = f["hole"]
    hole_diff = float((hole != hole0).mean())
    with torch.no_grad():
        xt = torch.as_tensor(feat_tensor(f))[None]
        resids = [m(xt)[0].numpy() for m in _MODELS]
    amp = _HYPER["neural_amp"]
    raws = {BASE: f["tri"],
            "unsharp": unsharp(f["tri"], hole, _HYPER["unsharp_k"]),
            "neural_s0": apply_residual(f["tri"], hole, resids[0] * amp),
            "neural_s1": apply_residual(f["tri"], hole, resids[1] * amp),
            "neural_ens": apply_residual(
                f["tri"], hole, np.mean(resids, 0) * amp),
            "neural_ens_a05": apply_residual(
                f["tri"], hole, np.mean(resids, 0) * amp * 0.5),
            "neural_ens_hp": apply_residual(
                f["tri"], hole, highpass_residual(
                    np.mean(resids, 0) * amp, hole))}
    ms_render = (time.perf_counter() - t0) * 1000
    res, bands, gaps, obs, ms = {}, {}, {}, {}, {}
    for arm in ARMS:
        t0 = time.perf_counter()
        raw = raws[arm]
        final = apply_ego(hybrid_poisson(raw, hole, g))
        res[arm] = metrics(final, gt, hole0)
        gaps[arm] = round(boundary_gap(final, raw, hole), 3) \
            if hole.any() else 0.0
        obs[arm] = obs_metrics(raw, gt, hole)
        bands[arm] = {b: {"ssim": float(ssim_gray(
            final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
            "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
            for b, (y0, y1) in BANDS.items()}
        ms[arm] = round((time.perf_counter() - t0) * 1000, 1)
        if pid in REP or run == "town10_disp":
            os.makedirs(IMG, exist_ok=True)
            Image.fromarray(final).save(os.path.join(IMG, f"{pid}_{arm}.png"))
            Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
            Image.fromarray(raw).save(os.path.join(IMG, f"{pid}_{arm}_raw.png"))
    row = {"id": pid, "run": run, "index": idx,
           "rain": run == "town10_rain", "rain_spec": f["rain_spec"],
           "arms": res, "bands": bands, "boundary_gap": gaps, "obs": obs,
           "ms_fill_ego": ms, "ms_render": round(ms_render, 1),
           "tris": f["tris"], "hole_frac": round(float(hole0.mean()), 4),
           "hole_diff_rebuild": round(hole_diff, 6)}
    print(pid, {a: res[a]["ssim_gt"] for a in ARMS},
          "obs_psnr", {a: obs[a]["obs_psnr"] for a in ARMS},
          "hole_diff", row["hole_diff_rebuild"], flush=True)
    return row


def aggregate(rows):
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
        "val29": lambda r: (r["run"], r["index"]) in set(VAL29),
    }
    out = {}
    for key, pred in subsets.items():
        sub = [r for r in rows if pred(r)]
        if not sub:
            continue
        a_out = {}
        for a in ARMS:
            a_out[a] = {k: round(float(np.mean(
                [r["arms"][a][k] for r in sub])), 4)
                for k in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                          "hist_corr_gt", "hole_psnr", "hole_mae")}
            a_out[a]["obs_psnr"] = round(float(np.mean(
                [r["obs"][a]["obs_psnr"] for r in sub])), 3)
            a_out[a]["obs_mae"] = round(float(np.mean(
                [r["obs"][a]["obs_mae"] for r in sub])), 3)
            a_out[a]["boundary_gap"] = round(float(np.mean(
                [r["boundary_gap"][a] for r in sub])), 3)
            a_out[a]["bands"] = {b: {
                "ssim": round(float(np.mean(
                    [r["bands"][a][b]["ssim"] for r in sub])), 4),
                "edge_f1": round(float(np.mean(
                    [r["bands"][a][b]["edge_f1"] for r in sub])), 4)}
                for b in BANDS}
            a_out[a]["wins_vs_base"] = int(sum(
                1 for r in sub
                if r["arms"][a]["ssim_gt"] > r["arms"][BASE]["ssim_gt"]))
        base = a_out[BASE]["ssim_gt"]
        for a in ARMS:
            a_out[a]["delta_vs_base"] = round(a_out[a]["ssim_gt"] - base, 4)
            a_out[a]["delta_vs_prev_harmonic"] = round(
                a_out[a]["ssim_gt"] - PREV_HARMONIC[key], 4)
        out[key] = {"n": len(sub), "arms": a_out}
    return out


def label(im, text):
    pil = Image.fromarray(im.copy())
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, min(len(text) * 7 + 8, im.shape[1]), 16], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def make_contact(best):
    rows = []
    for pid in REP:
        cells = []
        for suffix in ["gt", BASE, best]:
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{suffix}.png"))
                            .convert("RGB").resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {suffix}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_{VARIANT}_gt_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    return sheet


def make_zoom_contact(best):
    rows = []
    for pid in REP:
        cells = []
        for suffix in ["gt", BASE, best]:
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{suffix}.png"))
                            .convert("RGB"))[264:432, 192:576]
            im = np.asarray(Image.fromarray(im).resize(
                (512, 224), Image.NEAREST))
            cells.append(label(im, f"{pid} {suffix} zoom"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_{VARIANT}_zoom_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=90)
    return sheet


def make_video(arm):
    fdir = os.path.join(OUT, f"frames_{VARIANT}_{arm}")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{arm}.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{arm} {pid}")])
                        ).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{VARIANT}_{arm}.mp4")
    subprocess.run(["/usr/bin/ffmpeg", "-y", "-framerate", "10",
                    "-i", os.path.join(fdir, "%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prep", "train", "hyper", "smoke",
                                        "full", "all"), required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--variant", choices=("all", "clean"), default="all")
    args = ap.parse_args()
    global VARIANT, TRAIN_RUNS
    VARIANT = args.variant
    if VARIANT == "clean":
        TRAIN_RUNS = CLEAN_RUNS
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)

    def log(m):
        print(m, flush=True)

    if args.stage in ("prep", "all"):
        jobs = [(r, i) for r in TRAIN_RUNS for i in TRAIN_IDX]
        import multiprocessing as mp
        with mp.Pool(args.workers) as pool:
            for s in pool.map(prep_one, jobs):
                log("prep " + s)
    if args.stage in ("train", "all"):
        info = {}
        for seed in (0, 1):
            vl, bs = train_seed(seed, args.steps, log)
            info[f"seed{seed}"] = {"val_mae": vl, "best_step": bs}
        json.dump(info, open(os.path.join(ROOT, f"train_info_{VARIANT}.json"), "w"))
    if args.stage in ("hyper", "all"):
        hyper = choose_hyper(log)
        json.dump(hyper, open(os.path.join(ROOT, f"hyper_{VARIANT}.json"),
                              "w"), ensure_ascii=False, indent=1)
    if args.stage in ("smoke", "full", "all"):
        frames = [EVAL15[0], EVAL15[6]] if args.stage == "smoke" \
            else EVAL15 + DISP + VAL29
        t_start = time.time()
        if args.workers > 1 and len(frames) > 2:
            import multiprocessing as mp
            with mp.Pool(args.workers) as pool:
                rows = pool.map(eval_one, frames)
        else:
            rows = [eval_one(f) for f in frames]
        agg = aggregate(rows)
        summary = {
            "condition": "fisheye4 RGB1920x1080+depth960x540 sensor, no "
                         "semantic GT, ego Model3, GT rear8m up5m, sub2 "
                         "hires recollected data; CPU only (sub2 GPU VRAM "
                         "free <50%); same mesh geometry/hole/fill all "
                         "arms, only observed-region color differs "
                         "(pixel trilinear vs unsharp vs neural residual CNN)",
            "experiment": "O mesh neural texture on sub2",
            "stage": args.stage, "arms": ARMS,
            "train_runs": TRAIN_RUNS, "train_idx": TRAIN_IDX,
            "internal_val_idx": sorted(VAL_IDX),
            "hyper": json.load(open(os.path.join(ROOT, f"hyper_{VARIANT}.json"))),
            "train_info": json.load(open(os.path.join(
                ROOT, f"train_info_{VARIANT}.json"))),
            "variant": VARIANT,
            "prev_harmonic": PREV_HARMONIC,
            "eval_sec": round(time.time() - t_start, 1),
            "agg": agg, "rows": rows}
        path = os.path.join(OUT, f"summary_{VARIANT}_{args.stage}.json")
        with open(path, "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        print(json.dumps({k: {a: (v["arms"][a]["ssim_gt"],
                                  v["arms"][a]["delta_vs_base"],
                                  v["arms"][a]["edge_f1_gt"],
                                  v["arms"][a]["obs_psnr"])
                              for a in ARMS} for k, v in agg.items()},
                         ensure_ascii=False), flush=True)
        if args.stage in ("full", "all"):
            best = max(("neural_s0", "neural_s1", "neural_ens",
                        "neural_ens_a05", "neural_ens_hp"),
                       key=lambda a: agg["eval15"]["arms"][a]["ssim_gt"])
            print("best_neural", best, flush=True)
            print("media", make_contact(best), make_zoom_contact(best),
                  make_video(best), make_video(BASE), flush=True)
        print("DONE", args.stage, path, flush=True)


if __name__ == "__main__":
    main()
