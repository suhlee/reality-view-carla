#!/usr/bin/env python3
"""T안 4단계 T-G: 구멍 가우시안 생성 헤드 (서브1, Lee 2026-12-30 14:20 지시).

G 기본값(depth1920+alpha0+scale08+cap300k, 대표15 0.6747)의 관측
가우시안은 얼리고, 자차 중심 +-15m 지면 격자(192x192, 셀 15.625cm)의
미관측 셀마다 추가 가우시안(위치 오프셋·색·투명도·크기)을 작은 CNN이
예측한다. 팔은 둘로 나눈다.
  tg_atlas   : 조화 채움 아틀라스 색을 입력 조건+초기 색으로 사용
  tg_noatlas : 채움 색 조건 없음(관측 평균색 초기화), 관측 지도만 입력
학습 신호는 GT 후방 화면 렌더 손실(L1+8*윤곽, alpha 가중 0)이며
시맨틱 GT는 쓰지 않는다. 학습 풀/과거장수 스케줄/평가는 G 기본값과
같은 pool1301·대표15/맑음9/비6/표시50/검증29를 쓴다.
"""
import argparse, copy, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
T_ROOT = os.environ.get("T_ROOT", "/mnt/data/suhlee/t-3d-space-20261230")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_depth1920 as D
import geo_depth_g_reverify as R
import geo_depth_g_clear_sweep as S
import geo_depth_g_fisheye1080 as F
import geo_depth_head as H
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP, finish_eval, label
from geo_3dgs_render import gt_camera, render_gsplat
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import Gaussians, grad_loss, render_torch
from geo_reproject import EGO_HALF
from sdxl_lora_train import ssim_gray, edge_f1

OUT = os.path.join(T_ROOT, "out_stage4_tg")
IMG = os.path.join(OUT, "img")
TW, TH = 512, 288
GRID = 192
RANGE = 15.0
CELL = 2 * RANGE / GRID
ARMS = ("tg_atlas", "tg_noatlas")
BASELINE = {"eval15": 0.6747, "clear9": 0.7109, "rain6": 0.6205,
            "disp50": 0.6509, "val29": 0.7068}

# 격자 좌표(셀 중심). 축0=x(전방), 축1=y(좌우)로 둔다.
_centers = -RANGE + (np.arange(GRID) + 0.5) * CELL
GX, GY = np.meshgrid(_centers, _centers, indexing="ij")
GR = np.sqrt(GX ** 2 + GY ** 2)
EGO_CELL = ((np.abs(GX) < EGO_HALF[0] + 0.25)
            & (np.abs(GY) < EGO_HALF[1] + 0.25))


def harmonic_fill(obs_color, obs_mask, torch, iters=240):
    """관측 셀 고정, 미관측 셀은 이웃 평균 반복(조화 채움)."""
    x = torch.tensor(np.moveaxis(obs_color, -1, 0)[None],
                     dtype=torch.float32, device="cuda")
    m = torch.tensor(obs_mask[None, None].astype(np.float32),
                     device="cuda")
    mean = (x * m).sum((2, 3), keepdim=True) / m.sum((2, 3),
                                                     keepdim=True).clamp_min(1)
    x = torch.where(m > 0, x, mean.expand_as(x))
    kernel = torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]],
                          device="cuda").view(1, 1, 3, 3)
    kernel = kernel.repeat(3, 1, 1, 1)
    for _ in range(iters):
        avg = torch.nn.functional.conv2d(
            torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"),
            kernel, groups=3) / 4.0
        x = torch.where(m > 0, x, avg)
    return np.moveaxis(x[0].detach().cpu().numpy(), 0, -1).astype(np.float32)


def atlas_features(item, arm, torch):
    """병합 점군 -> 격자 입력 텐서, 후보 셀, 초기 색."""
    means = item["g"]["means"]
    colors = item["g"]["colors"]
    inside = ((np.abs(means[:, 0]) < RANGE) & (np.abs(means[:, 1]) < RANGE))
    ix = np.clip(((means[:, 0] + RANGE) / CELL).astype(int), 0, GRID - 1)
    iy = np.clip(((means[:, 1] + RANGE) / CELL).astype(int), 0, GRID - 1)
    flat = ix * GRID + iy
    ground = inside & (means[:, 2] > -0.5) & (means[:, 2] < 0.3)
    nonground = inside & (means[:, 2] >= 0.3) & (means[:, 2] < 3.0)
    count = np.bincount(flat[ground], minlength=GRID * GRID).reshape(GRID, GRID)
    ng_count = np.bincount(flat[nonground],
                           minlength=GRID * GRID).reshape(GRID, GRID)
    color_sum = np.zeros((GRID, GRID, 3), np.float64)
    z_sum = np.zeros((GRID, GRID), np.float64)
    for c in range(3):
        color_sum[:, :, c] = np.bincount(
            flat[ground], weights=colors[ground, c],
            minlength=GRID * GRID).reshape(GRID, GRID)
    z_sum = np.bincount(flat[ground], weights=means[ground, 2],
                        minlength=GRID * GRID).reshape(GRID, GRID)
    obs = count > 0
    obs_color = np.zeros((GRID, GRID, 3), np.float32)
    obs_color[obs] = (color_sum[obs] / count[obs, None]).astype(np.float32)
    height = np.zeros((GRID, GRID), np.float32)
    height[obs] = (z_sum[obs] / count[obs]).astype(np.float32)
    fill = harmonic_fill(obs_color, obs, torch)
    mean_color = (obs_color[obs].mean(0) if obs.any()
                  else np.array([0.4, 0.4, 0.4], np.float32))
    rain = 1.0 if "rain" in item["run"] else 0.0
    chans = [
        obs.astype(np.float32),
        np.clip(np.log1p(count) / 8.0, 0, 1).astype(np.float32),
        obs_color[:, :, 0], obs_color[:, :, 1], obs_color[:, :, 2],
    ]
    if arm == "tg_atlas":
        chans += [fill[:, :, 0], fill[:, :, 1], fill[:, :, 2]]
        init_color = fill
    else:
        chans += [np.zeros((GRID, GRID), np.float32)] * 3
        init_color = np.broadcast_to(mean_color, (GRID, GRID, 3)).copy()
    chans += [
        np.clip(height, -0.5, 0.5).astype(np.float32),
        (GX / RANGE).astype(np.float32),
        (GY / RANGE).astype(np.float32),
        np.clip(GR / RANGE, 0, 1).astype(np.float32),
        EGO_CELL.astype(np.float32),
        np.full((GRID, GRID), rain, np.float32),
        np.clip(np.log1p(ng_count) / 8.0, 0, 1).astype(np.float32),
    ]
    x = torch.tensor(np.stack(chans)[None], dtype=torch.float32,
                     device="cuda")
    cand = (~obs) & (~EGO_CELL) & (GR <= RANGE) & (ng_count <= 50)
    cand_ix, cand_iy = np.nonzero(cand)
    stats = {"obs_frac": float(obs.mean()),
             "cand": int(cand.sum()),
             "ng_blocked": int(((~obs) & (ng_count > 50)).sum())}
    return x, cand_ix, cand_iy, init_color, stats


class HoleHead:
    def __init__(self, torch, seed=0, width=64):
        torch.manual_seed(4000 + seed)
        nn = torch.nn

        def block(dil):
            return nn.Sequential(
                nn.Conv2d(width, width, 3, padding=dil, dilation=dil),
                nn.GroupNorm(8, width), nn.SiLU(),
                nn.Conv2d(width, width, 3, padding=dil, dilation=dil),
                nn.GroupNorm(8, width), nn.SiLU())

        self.torch = torch
        self.stem = nn.Sequential(nn.Conv2d(15, width, 3, padding=1),
                                  nn.GroupNorm(8, width), nn.SiLU()).cuda()
        self.blocks = nn.ModuleList([block(d) for d in (1, 2, 4, 8, 2, 1)]).cuda()
        self.out = nn.Conv2d(width, 8, 1).cuda()
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def parameters(self):
        return (list(self.stem.parameters())
                + list(self.blocks.parameters())
                + list(self.out.parameters()))

    def train(self):
        self.stem.train(); self.blocks.train(); self.out.train()

    def eval(self):
        self.stem.eval(); self.blocks.eval(); self.out.eval()

    def state_dict(self):
        return {"stem": self.stem.state_dict(),
                "blocks": self.blocks.state_dict(),
                "out": self.out.state_dict()}

    def load_state_dict(self, sd):
        self.stem.load_state_dict(sd["stem"])
        self.blocks.load_state_dict(sd["blocks"])
        self.out.load_state_dict(sd["out"])

    def forward(self, x):
        h = self.stem(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)[0]  # (8,GRID,GRID)


def base_tensors(item, base_head, torch):
    """얼린 G 헤드 적용 결과 텐서(미분 없음, scale08 포함)."""
    gs, feat = H.make_gs(item, "offset", torch)
    feat = torch.cat([feat, torch.tensor(
        S.extra_feat(item["g"]["means"]), device="cuda")], dim=1)
    with torch.no_grad():
        ds = []
        for s in range(0, len(feat), M.CHUNK):
            ds.append(base_head.net(feat[s:s + M.CHUNK]))
        d = torch.cat(ds)
        means = gs.means0 + torch.tanh(d[:, 2:5]) * base_head.offset_amp
        log_scales = (gs.log_scales0 + torch.tanh(d[:, 0:1])
                      * base_head.scale_amp + math.log(0.8))
        op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * base_head.op_amp
        col_logit = gs.col_logit0 + torch.tanh(d[:, 5:8]) * base_head.color_amp
    del gs, feat, d
    return means.detach(), log_scales.detach(), op_logit.detach(), col_logit.detach()


def combined_gs(item, base_head, hole_head, arm, torch):
    means, log_scales, op_logit, col_logit = base_tensors(
        item, base_head, torch)
    x, cix, ciy, init_color, stats = atlas_features(item, arm, torch)
    pred = hole_head.forward(x)[:, cix, ciy].T  # (cand,8)
    t = torch.tanh(pred)
    cand_means = torch.stack([
        torch.tensor(GX[cix, ciy], dtype=torch.float32, device="cuda")
        + t[:, 5] * CELL,
        torch.tensor(GY[cix, ciy], dtype=torch.float32, device="cuda")
        + t[:, 6] * CELL,
        t[:, 7] * 0.15,
    ], dim=1)
    init = torch.tensor(init_color[cix, ciy], dtype=torch.float32,
                        device="cuda").clamp(1e-4, 1 - 1e-4)
    cand_col_logit = torch.log(init / (1 - init)) + t[:, 0:3] * 1.0
    cand_op_logit = math.log(0.15 / 0.85) + t[:, 3] * 2.0
    cand_log_scale = math.log(0.09) + t[:, 4:5] * 0.7
    gs = Gaussians.__new__(Gaussians)
    gs.torch = torch
    gs.means = torch.cat([means, cand_means])
    gs.log_scales = torch.cat([
        log_scales,
        cand_log_scale.repeat(1, 3)])
    gs.quats = torch.zeros((len(gs.means), 4), device="cuda")
    gs.quats[:, 0] = 1.0
    gs.op_logit = torch.cat([op_logit, cand_op_logit])
    gs.col_logit = torch.cat([col_logit, cand_col_logit])
    gs.n = len(gs.means)
    return gs, pred, stats


def gs_to_dict(gs, torch):
    return {
        "means": gs.means.detach().cpu().numpy().astype(np.float32),
        "scales": torch.exp(gs.log_scales).clamp(0.005, 1.0)
        .detach().cpu().numpy().astype(np.float32),
        "quats": gs.quats.detach().cpu().numpy().astype(np.float32),
        "opacities": torch.sigmoid(gs.op_logit).detach().cpu()
        .numpy().astype(np.float32),
        "colors": torch.sigmoid(gs.col_logit).detach().cpu()
        .numpy().astype(np.float32),
    }


def load_base(torch, seed):
    return F.load36(torch, os.path.join(
        D.OUT, f"depth1920_alpha0_s{seed}.pt"))


def train_one(arm, seed, steps, torch):
    name = f"{arm}_s{seed}"
    path = os.path.join(OUT, name + ".pt")
    if os.path.exists(path):
        print("skip trained", name, flush=True)
        return json.load(open(os.path.join(OUT, f"train_info_{name}.json")))
    pool = D.pool1301(D.DATA_D1920)
    rng = np.random.default_rng(1000 + seed)
    schedule = [(int(rng.integers(len(pool))),
                 int(rng.choice(M.PAST_CHOICES, p=M.PAST_PROBS)))
                for _ in range(steps)]
    base_head = load_base(torch, seed)
    for p in base_head.net.parameters():
        p.requires_grad_(False)
    hole = HoleHead(torch, seed=seed)
    hole.train()
    opt = torch.optim.Adam(hole.parameters(), lr=1e-3)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    losses, cand_counts, obs_fracs = [], [], []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for step, (fi, n) in enumerate(schedule, 1):
        lr = 1e-4 + 0.5 * (1e-3 - 1e-4) * (
            1 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
        for gp in opt.param_groups:
            gp["lr"] = lr
        run, idx = pool[fi]
        cur = D.load_frame(run, idx)
        item = S.merge_var(cur, S.past_list(run, idx, n),
                           op=0.3 if n == 8 else 1.0)
        gs, pred, stats = combined_gs(item, base_head, hole, arm, torch)
        cand_counts.append(stats["cand"])
        obs_fracs.append(stats["obs_frac"])
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        loss = l1 + 8.0 * grad_loss(rgb, tgt, mask)
        loss = loss + 0.01 * (torch.tanh(pred) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == 1:
            print(name, "step", step, "/", steps,
                  "loss100", round(statistics.mean(losses[-100:]), 5),
                  "cand", stats["cand"],
                  "sec", round(time.time() - t0), flush=True)
        del item, gs, pred, rgb, alpha
        torch.cuda.empty_cache()
    hole.eval()
    torch.save(hole.state_dict(), path)
    info = {"arm": arm, "seed": seed, "steps": steps,
            "pool": len(pool), "grid": GRID, "cell_m": CELL,
            "lr": "0.001->0.0001", "edge_w": 8.0, "alpha_w": 0.0,
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "cand_mean": round(float(np.mean(cand_counts)), 1),
            "obs_frac_mean": round(float(np.mean(obs_fracs)), 4),
            "train_sec": round(time.time() - t0, 1),
            "peak_vram_gb": round(
                torch.cuda.max_memory_allocated() / 1e9, 2)}
    json.dump(info, open(os.path.join(OUT, f"train_info_{name}.json"), "w"),
              ensure_ascii=False, indent=1)
    print(name, "done", json.dumps(info), flush=True)
    return info


def render_final(item, base_head, hole, arm, torch):
    t0 = time.perf_counter()
    if hole is None:
        means, log_scales, op_logit, col_logit = base_tensors(
            item, base_head, torch)
        gs = Gaussians.__new__(Gaussians)
        gs.torch = torch
        gs.means, gs.log_scales = means, log_scales
        gs.op_logit, gs.col_logit = op_logit, col_logit
        gs.quats = torch.zeros((len(means), 4), device="cuda")
        gs.quats[:, 0] = 1.0
        gs.n = len(means)
        stats = {"cand": 0, "obs_frac": None}
    else:
        with torch.no_grad():
            gs, _pred, stats = combined_gs(item, base_head, hole, arm, torch)
    g = gs_to_dict(gs, torch)
    raw, _h, _z, alpha = render_gsplat(
        g, alpha_threshold=0.05, normalize=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    final, m, cov = finish_eval(raw, alpha < 0.05, item["gt"])
    del gs, g
    torch.cuda.empty_cache()
    return final, m, cov, ms, stats


def stage_smoke():
    D.setup_main()
    torch = R.init_dino(D.DATA_D1920)
    os.makedirs(OUT, exist_ok=True)
    run, idx = EVAL15[0]
    cur = D.load_frame(run, idx)
    item = S.merge_var(cur, S.past_list(run, idx, 4), cap=300000)
    base = load_base(torch, 1)
    out = {"frame": f"{run}_{idx}", "pts": int(len(item["g"]["means"]))}
    final, m, cov, ms, _ = render_final(item, base, None, "base", torch)
    out["base"] = {"ssim": m["ssim_gt"], "edge": m["edge_f1_gt"],
                   "cov": cov, "ms": ms}
    for arm in ARMS:
        hole = HoleHead(torch, seed=1)
        hole.eval()
        final, m, cov, ms, stats = render_final(
            item, base, hole, arm, torch)
        out[arm + "_untrained"] = {
            "ssim": m["ssim_gt"], "edge": m["edge_f1_gt"],
            "cov": cov, "ms": ms, **stats}
        Image.fromarray(final).save(os.path.join(IMG, f"smoke_{arm}.png"))
    json.dump(out, open(os.path.join(OUT, "smoke.json"), "w"),
              ensure_ascii=False, indent=1)
    print("SMOKE", json.dumps(out), flush=True)


def stage_train(arm, seed, steps):
    D.setup_main()
    torch = R.init_dino(D.DATA_D1920)
    os.makedirs(OUT, exist_ok=True)
    train_one(arm, seed, steps, torch)


def stage_eval():
    D.setup_main()
    torch = R.init_dino(D.DATA_D1920)
    os.makedirs(IMG, exist_ok=True)
    bases = {s: load_base(torch, s) for s in (0, 1, 2)}
    holes = {}
    for arm in ARMS:
        for s in (0, 1, 2):
            h = HoleHead(torch, seed=s)
            h.load_state_dict(torch.load(os.path.join(OUT, f"{arm}_s{s}.pt")))
            h.eval()
            holes[(arm, s)] = h
    frames = R.all_frames()
    rows = []
    t0 = time.time()
    for run, idx in frames:
        cur = D.load_frame(run, idx)
        item = S.merge_var(cur, S.past_list(run, idx, 4), cap=300000)
        arms, cov, ms, cand, bands = {}, {}, {}, {}, {}

        def add_bands(key, final):
            bands[key] = {}
            for b, (y0, y1) in R.BANDS.items():
                bands[key][b] = {
                    "ssim": float(ssim_gray(final[y0:y1].mean(-1),
                                            item["gt"][y0:y1].mean(-1))),
                    "edge_f1": float(edge_f1(final[y0:y1],
                                             item["gt"][y0:y1]))}

        for s in (0, 1, 2):
            final, m, c, t, _ = render_final(
                item, bases[s], None, "base", torch)
            arms[f"base_s{s}"], cov[f"base_s{s}"], ms[f"base_s{s}"] = m, c, round(t, 1)
            add_bands(f"base_s{s}", final)
            if s == 1 and (f"{run}_frame_{idx:06d}" in REP or run == "town10_disp"):
                Image.fromarray(final).save(os.path.join(
                    IMG, f"{run}_frame_{idx:06d}_base_s1.png"))
                Image.fromarray(item["gt"]).save(os.path.join(
                    IMG, f"{run}_frame_{idx:06d}_gt.png"))
            for arm in ARMS:
                final, m, c, t, stats = render_final(
                    item, bases[s], holes[(arm, s)], arm, torch)
                key = f"{arm}_s{s}"
                arms[key], cov[key], ms[key] = m, c, round(t, 1)
                cand[key] = stats["cand"]
                add_bands(key, final)
                if s == 1 and (f"{run}_frame_{idx:06d}" in REP
                               or run == "town10_disp"):
                    Image.fromarray(final).save(os.path.join(
                        IMG, f"{run}_frame_{idx:06d}_{key}.png"))
        npts = int(len(item["g"]["means"]))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": arms, "coverage": cov,
                     "ms": ms, "cand": cand, "bands": bands,
                     "pts": {k: npts + int(cand.get(k, 0)) for k in arms}})
        json.dump(rows, open(os.path.join(OUT, "eval_rows.json"), "w"),
                  ensure_ascii=False)
        print(rows[-1]["id"],
              {a: round(arms[a]["ssim_gt"], 4) for a in arms},
              "sec", round(time.time() - t0), flush=True)
        del item
    agg = R.aggregate_all(rows, baseline="base_s0")
    # 씨앗 평균 요약
    seed_avg = {}
    for seg in ("eval15", "clear9", "rain6", "disp50", "val29"):
        if seg not in agg:
            continue
        seed_avg[seg] = {}
        for group in ("base",) + ARMS:
            keys = [f"{group}_s{s}" for s in (0, 1, 2)]
            seed_avg[seg][group] = {
                "ssim_gt": round(float(np.mean(
                    [agg[seg]["arms"][k]["ssim_gt"] for k in keys])), 4),
                "edge_f1_gt": round(float(np.mean(
                    [agg[seg]["arms"][k]["edge_f1_gt"] for k in keys])), 4),
                "coverage": round(float(np.mean(
                    [agg[seg]["arms"][k]["coverage"] for k in keys])), 4),
                "psnr_gt": round(float(np.mean(
                    [agg[seg]["arms"][k]["psnr_gt"] for k in keys])), 3),
                "ssim_per_seed": [agg[seg]["arms"][k]["ssim_gt"]
                                  for k in keys],
                "ms_median": round(float(np.median(
                    [agg[seg]["ms_median"][k] for k in keys])), 1),
            }
        for arm in ARMS:
            seed_avg[seg][arm]["delta_ssim"] = round(
                seed_avg[seg][arm]["ssim_gt"]
                - seed_avg[seg]["base"]["ssim_gt"], 4)
            seed_avg[seg][arm]["edge_retention"] = round(
                seed_avg[seg][arm]["edge_f1_gt"]
                / max(seed_avg[seg]["base"]["edge_f1_gt"], 1e-9), 4)
    gate = {}
    for arm in ARMS:
        gate[arm] = {
            "delta_ssim": seed_avg["eval15"][arm]["delta_ssim"],
            "edge_retention": seed_avg["eval15"][arm]["edge_retention"],
            "coverage": seed_avg["eval15"][arm]["coverage"],
            "disp50_delta": seed_avg["disp50"][arm]["delta_ssim"],
            "pass": bool(seed_avg["eval15"][arm]["delta_ssim"] >= 0.01
                         and seed_avg["eval15"][arm]["edge_retention"] >= 0.8
                         and seed_avg["eval15"][arm]["coverage"] >= 0.85
                         and seed_avg["disp50"][arm]["delta_ssim"] >= 0)}
    # 표시50 배경 움직임(GT 대비 프레임 간 변화)
    disp_rows = [r for r in rows if r["run"] == "town10_disp"]
    motion = {}
    for key in ["base_s1", "tg_atlas_s1", "tg_noatlas_s1"]:
        imgs, gts = [], []
        for r in disp_rows:
            imgs.append(np.asarray(Image.open(os.path.join(
                IMG, f"{r['id']}_{key}.png")).convert("RGB")).astype(np.float32))
            gts.append(np.asarray(Image.open(os.path.join(
                IMG, f"{r['id']}_gt.png")).convert("RGB")).astype(np.float32))
        def frame_change(seq):
            return float(np.mean([np.abs(seq[i + 1] - seq[i]).mean()
                                  for i in range(len(seq) - 1)]))
        def first_last(seq):
            return float(np.abs(seq[-1] - seq[0]).mean())
        motion[key] = {
            "frame_change_ratio_gt": round(
                frame_change(imgs) / max(frame_change(gts), 1e-9), 4),
            "first_last_ratio_gt": round(
                first_last(imgs) / max(first_last(gts), 1e-9), 4)}
    summary = {
        "condition": "fisheye4 RGB1920 + depth1920 sensor, depth only, "
                     "no semantic GT, ego Model3, GT rear 8m up 5m, "
                     "eval768x432, past4 cap300k scale0.8, sub1, "
                     f"T-G grid{GRID} cell{CELL:.4f}m range+-15m",
        "baseline_default": BASELINE,
        "eval_sec": round(time.time() - t0, 1),
        "seed_avg": seed_avg, "gate": gate, "motion_disp50": motion,
        "agg": agg, "rows": rows}
    json.dump(summary, open(os.path.join(OUT, "summary_stage4_tg.json"), "w"),
              ensure_ascii=False, indent=1)
    print("SEED_AVG", json.dumps(seed_avg), flush=True)
    print("GATE", json.dumps(gate), flush=True)
    print("MOTION", json.dumps(motion), flush=True)
    make_media(summary)
    print("DONE eval", flush=True)


def make_media(summary):
    # 대표6: GT | base_s1 | tg_atlas_s1 | tg_noatlas_s1
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("base_s1", "G base s1"),
                            ("tg_atlas_s1", "T-G atlas s1"),
                            ("tg_noatlas_s1", "T-G noatlas s1")):
            im = np.asarray(Image.open(os.path.join(
                IMG, f"{pid}_{suffix}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(OUT, "contact_tg.jpg"), quality=88)
    best = max(ARMS, key=lambda a: summary["seed_avg"]["eval15"][a]["ssim_gt"])
    frames = os.path.join(OUT, "frames_video")
    os.makedirs(frames, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            IMG, f"{pid}_{best}_s1.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([
            label(gt, f"GT {pid}"), label(im, f"{best} s1 {pid}")
        ])).save(os.path.join(frames, f"{n:03d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(frames, "%03d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
         os.path.join(OUT, f"gt_vs_{best}.mp4")],
        check=True, capture_output=True)
    print("media best", best, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("smoke", "train", "eval"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(IMG, exist_ok=True)
    if args.stage == "smoke":
        stage_smoke()
    elif args.stage == "train":
        assert args.arm
        stage_train(args.arm, args.seed, args.steps)
    else:
        stage_eval()


if __name__ == "__main__":
    main()
