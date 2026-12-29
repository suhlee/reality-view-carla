#!/usr/bin/env python3
"""서브1 G안 헤드 특징 추가 + 데이터 확장 (2026-12-29 16:46 Lee 승인).

기준선(새 기본값): 깊이1920+alpha0+scale08+과거점 cap300k
대표15 0.6747 (맑음9 0.7109, 비6 0.6205, 표시50 0.6509, 검증29 0.7068).
조건: 깊이센서 모드 어안4 RGB1920+깊이1920, 깊이만, 시맨틱 GT 금지,
Model3 에고, 후방8m·상방5m, 평가768x432.

현재 헤드 입력 36차원: 기본 0-10, 기하 11-15(법선3+밀도2),
DINO PCA 16-31, extra 32-35(z/5, r/30, sin/cos yaw).
법선·밀도는 이미 있으므로 추가 특징은 기존에 없는 것만 쓴다.

단일 변수 팔 (각 씨앗0/1/2, 학습 레시피·평가 동일):
  feat_age          36->39: is_past, age_frames/24, ego_disp/10
  feat_view         36->40: 어안 theta, 법선-센서 입사 cos,
                            법선-표시시점 cos, 표시시점 거리/30
  data_weather800   풀1301 + 노을/비 학습런, 800스텝 (데이터 효과)
  data_weather_prop 같은 풀, 풀 비율 비례 스텝 (데이터+학습량)
학습: edge8+alpha0+증강+lr1e-3->1e-4, 과거장수 스케줄 동일,
학습 병합 cap75k(기존 그대로). 평가: 과거4+cap300k+scale0.8.
게이트: 대표15 ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85
(씨앗 평균, 같은 평가 단계 내 기준선 씨앗 평균 대비).
"""
import argparse, copy, json, math, os, statistics, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_depth1920 as D
import geo_depth_g_reverify as R
import geo_depth_g_clear_sweep as S
import geo_depth_g_fisheye1080 as F
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_head_div as DIV
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP
from da3_depth import CAMERAS, RIG, camera_axes
from geo_3dgs_render import gt_camera
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch
from geo_gaussian_head import features as base_features
from geo_reproject import EGO_HALF

OUT = os.path.join(G_ROOT, "out_g_headfeat_data")
BODY_W = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
TW, TH = 512, 288
GT_POS = np.array([-8.0, 0.0, 5.0], np.float32)
WEATHER_RUNS = ("town10_sunset", "town12_sunset",
                "town10_rain_tr", "town12_rain_tr")
ARMS = {
    # name: (feat_kind, in_dim, pool_kind, steps_mode)
    "feat_age": ("age", 39, "pool1301", "fixed800"),
    "feat_view": ("view", 40, "pool1301", "fixed800"),
    "data_weather800": ("none", 36, "pool_weather", "fixed800"),
    "data_weather_prop": ("none", 36, "pool_weather", "prop"),
}
BASELINE = {"eval15": 0.6747, "clear9": 0.7109, "rain6": 0.6205,
            "disp50": 0.6509, "val29": 0.7068}
_orig_merge_var = S.merge_var
_orig_head_gaussians = R.head_gaussians


# ---------- 병합: 기존 merge_var와 동일 + 나이 특징 추적 ----------
def merge_new(cur, past, op=1.0, ground_z=0.3, cap=75000, radius=30.0,
              fill_only=False, conf=None):
    """S.merge_var 복사본. 점 선택·순서·특징은 동일하고 age_feat만 추가.
    equiv 단계에서 원본과 완전 일치를 검증한다."""
    if not past:
        item = M.full_item(cur)
        item["age_feat"] = np.zeros((len(item["g"]["means"]), 3),
                                     np.float32)
        return item
    means = [cur["means"]]
    colors = [cur["colors_u8"].astype(np.float32) / 255.0]
    scales = [np.repeat(cur["scale"][:, None], 3, axis=1)]
    opac = [np.full(len(cur["means"]), 0.15, np.float32)]
    geom = [cur["feat_tail"][:, 0:5]]
    dino = [cur["feat_tail"][:, 5:21]]
    age = [np.zeros((len(cur["means"]), 3), np.float32)]
    cur_cells = None
    if fill_only:
        cell = np.floor(cur["means"][:, :2] / 0.2).astype(np.int64)
        cur_cells = set((cell[:, 0] * 100003 + cell[:, 1]).tolist())
    for age_k, (item, Rrel, trel) in enumerate(past):
        m_new = (item["means"].astype(np.float64) @ Rrel.T
                 + trel).astype(np.float32)
        sel = item["means"][:, 2] < ground_z
        sel &= np.linalg.norm(m_new[:, :2], axis=1) <= radius
        in_box = ((np.abs(m_new[:, 0]) < EGO_HALF[0] + 0.25)
                  & (np.abs(m_new[:, 1]) < EGO_HALF[1] + 0.25)
                  & (m_new[:, 2] >= 0.3) & (m_new[:, 2] < EGO_HALF[2]))
        sel &= ~in_box
        if fill_only:
            cell = np.floor(m_new[:, :2] / 0.2).astype(np.int64)
            keys = cell[:, 0] * 100003 + cell[:, 1]
            sel &= np.array([k not in cur_cells for k in keys.tolist()])
        idx = np.nonzero(sel)[0]
        if len(idx) > cap:
            idx = idx[::int(np.ceil(len(idx) / cap))][:cap]
        o = 0.15 * op
        if conf == "age":
            o = o * (0.7 ** age_k)
            op_arr = np.full(len(idx), o, np.float32)
        elif conf == "dist":
            d = np.linalg.norm(m_new[idx, :2], axis=1)
            op_arr = (o * np.clip(1.2 - d / 30.0, 0.2, 1.0)).astype(
                np.float32)
        else:
            op_arr = np.full(len(idx), o, np.float32)
        means.append(m_new[idx])
        colors.append(item["colors_u8"][idx].astype(np.float32) / 255.0)
        scales.append(np.repeat(item["scale"][idx][:, None], 3, axis=1))
        opac.append(op_arr)
        normals = (item["feat_tail"][idx, 0:3].astype(np.float64)
                   @ Rrel.T).astype(np.float32)
        geom.append(np.concatenate(
            [normals, item["feat_tail"][idx, 3:5]], axis=1))
        dino.append(item["feat_tail"][idx, 5:21])
        age_frames = float(cur["index"] - item["index"])
        ego_disp = float(np.linalg.norm(trel))
        a = np.empty((len(idx), 3), np.float32)
        a[:, 0] = 1.0
        a[:, 1] = min(age_frames / 24.0, 1.0)
        a[:, 2] = min(ego_disp / 10.0, 1.0)
        age.append(a)
    means = np.concatenate(means)
    colors = np.concatenate(colors)
    scales = np.concatenate(scales)
    quats = np.zeros((len(means), 4), np.float32)
    quats[:, 0] = 1.0
    g = {"means": means, "colors": colors, "scales": scales,
         "quats": quats, "opacities": np.concatenate(opac)}
    feat = np.concatenate(
        [base_features(means, colors * 255, scales),
         np.concatenate(geom), np.concatenate(dino)], axis=1
    ).astype(np.float32)
    return {"run": cur["run"], "index": cur["index"], "g": g,
            "feat": feat, "gt": cur["gt"],
            "age_feat": np.concatenate(age)}


def view_feat(item):
    """센서/표시 시점 특징 4차원. 병합된 ego 좌표 점·법선에서 계산.
    theta_best: 가장 중심에 가까운 어안 카메라와의 각도/(95도)
    cos_inc: 법선 · (점->그 카메라 방향)
    cos_gt: 법선 · (점->표시 시점(-8,0,5) 방향)  [표시 시점은
            알려진 렌더 시점이며 시맨틱 GT가 아니다]
    dist_gt: 표시 시점까지 거리/30"""
    means = item["g"]["means"].astype(np.float32)
    normals = item["feat"][:, 11:14].astype(np.float32)
    n = len(means)
    best_theta = np.full(n, 1e9, np.float32)
    best_dir = np.zeros((n, 3), np.float32)
    for cam in CAMERAS:
        pos = np.array(RIG[cam]["pos"], np.float32)
        axis, _r, _u = camera_axes(RIG[cam]["pitch"], RIG[cam]["yaw"])
        axis = axis.astype(np.float32)
        for s in range(0, n, 500000):
            d = means[s:s + 500000] - pos
            dist = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            dn = d / dist[:, None]
            cos_t = np.clip(dn @ axis, -1.0, 1.0)
            theta = np.arccos(cos_t).astype(np.float32)
            take = theta < best_theta[s:s + 500000]
            if take.any():
                bt = best_theta[s:s + 500000]
                bt[take] = theta[take]
                bd = best_dir[s:s + 500000]
                bd[take] = (-dn[take]).astype(np.float32)
    cos_inc = np.sum(normals * best_dir, axis=1)
    d_gt = GT_POS[None, :] - means
    dist_gt = np.maximum(np.linalg.norm(d_gt, axis=1), 1e-9)
    cos_gt = np.sum(normals * (d_gt / dist_gt[:, None]), axis=1)
    out = np.stack([
        np.clip(best_theta / math.radians(95.0), 0.0, 1.0),
        np.clip(cos_inc, -1.0, 1.0),
        np.clip(cos_gt, -1.0, 1.0),
        np.clip(dist_gt / 30.0, 0.0, 1.0)], axis=1)
    return out.astype(np.float32)


def feat_for(item, kind):
    """32(기본+기하+DINO) + extra4 + 팔별 추가 특징."""
    parts = [item["feat"], S.extra_feat(item["g"]["means"])]
    if kind == "age":
        parts.append(item["age_feat"])
    elif kind == "view":
        parts.append(view_feat(item))
    return np.concatenate(parts, axis=1).astype(np.float32)


# ---------- 헤드 ----------
def make_head_new(torch, in_dim, kind):
    """본체 가중치에서 시작. 앞 32열은 본체, extra+신규 열은 0으로
    초기화해 시작 함수가 본체 헤드와 정확히 같게 한다(신규 특징
    효과만 학습으로 들어간다)."""
    h = S.make_head(torch, in_dim=in_dim)
    sd = torch.load(BODY_W)
    own = h.net.state_dict()
    for k, v in sd.items():
        if k == "0.weight":
            own[k][:, :32] = v
            own[k][:, 32:] = 0
        else:
            own[k] = v
    h.net.load_state_dict(own)
    h.in_dim = in_dim
    h.feat_kind = kind
    return h


def load_arm_head(torch, name, kind, in_dim):
    h = S.make_head(torch, in_dim=in_dim)
    h.net.load_state_dict(torch.load(os.path.join(OUT, name + ".pt")))
    h.net.eval()
    h.in_dim = in_dim
    h.feat_kind = kind
    return h


def head_gaussians_new(item, head, torch, feat_mask=None,
                       extra_zero=False):
    gs, _feat32 = H.make_gs(item, "offset", torch)
    feat_np = feat_for(item, getattr(head, "feat_kind", "none"))
    if feat_mask:
        feat_np = feat_np.copy()
        for a, b in feat_mask:
            feat_np[:, a:b] = 0
    if extra_zero:
        feat_np = feat_np.copy()
        feat_np[:, 32:36] = 0
    feat = torch.tensor(feat_np, device="cuda")
    with torch.no_grad():
        ds = []
        for s in range(0, len(feat), M.CHUNK):
            ds.append(head.net(feat[s:s + M.CHUNK]))
        d = torch.cat(ds)
        gs.log_scales = gs.log_scales0 + torch.tanh(d[:, 0:1]) \
            * head.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
        gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * head.offset_amp
        gs.col_logit = gs.col_logit0 + torch.tanh(d[:, 5:8]) \
            * head.color_amp
        g = {"means": gs.means.detach().cpu().numpy().astype(np.float32),
             "scales": torch.exp(gs.log_scales).detach().cpu().numpy(
             ).astype(np.float32),
             "quats": item["g"]["quats"],
             "opacities": torch.sigmoid(gs.op_logit).detach().cpu(
             ).numpy().astype(np.float32),
             "colors": torch.sigmoid(gs.col_logit).detach().cpu(
             ).numpy().astype(np.float32)}
    del gs, feat
    torch.cuda.empty_cache()
    return g


# ---------- 풀 ----------
def pools(data):
    pool_base = D.pool1301(data)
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

    weather = [f for f in train_list if f[0] in WEATHER_RUNS
               and not leak(f) and in720(f)]
    # Town15·평가 런은 WEATHER_RUNS에 없어 자동 제외된다.
    pool_weather = pool_base + weather
    per_run = {}
    for r, _i in weather:
        per_run[r] = per_run.get(r, 0) + 1
    prop_steps = int(round(800 * len(pool_weather)
                           / max(len(pool_base), 1) / 100.0) * 100)
    info = {"pool1301": len(pool_base), "weather_extra": len(weather),
            "weather_per_run": per_run,
            "pool_weather": len(pool_weather),
            "prop_steps": prop_steps}
    print("pools", json.dumps(info), flush=True)
    return pool_base, pool_weather, prop_steps, info


def needed_weather(pool_weather, prop_steps):
    needed = set()
    for steps in (800, prop_steps):
        for seed in (0, 1, 2):
            for fi, n in D.train_schedule(len(pool_weather), seed,
                                          steps=steps):
                run, idx = pool_weather[fi]
                needed.add((run, idx))
                for pi in GA.past_indices(run, idx, n):
                    needed.add((run, pi))
    for run, idx in R.all_frames():
        needed.add((run, idx))
        for pi in GA.past_indices(run, idx, 4):
            needed.add((run, pi))
    return sorted(needed)


# ---------- 단계: 동등성 ----------
def stage_equiv():
    data = D.setup_main()
    torch = R.init_dino(data)
    os.makedirs(OUT, exist_ok=True)
    result = {}
    for run, idx, n, cap, op in (("town10_disp", DISP[10][1], 4,
                                  300000, 1.0),
                                 (EVAL15[0][0], EVAL15[0][1], 8,
                                  75000, 0.3)):
        cur = D.load_frame(run, idx)
        past = S.past_list(run, idx, n)
        a = _orig_merge_var(cur, past, op=op, cap=cap)
        b = merge_new(cur, past, op=op, cap=cap)
        diffs = {}
        for k in ("means", "colors", "scales", "opacities"):
            diffs[k] = float(np.abs(a["g"][k] - b["g"][k]).max())
        diffs["feat"] = float(np.abs(a["feat"] - b["feat"]).max())
        assert max(diffs.values()) == 0.0, diffs
        vf = view_feat(b)
        assert np.isfinite(vf).all() and np.isfinite(
            b["age_feat"]).all()
        result[f"{run}_{idx}_n{n}"] = {
            "pts": int(len(b["g"]["means"])), "diffs": diffs,
            "past_frac": round(float(b["age_feat"][:, 0].mean()), 4),
            "age_frames_max": round(float(
                b["age_feat"][:, 1].max() * 24), 1),
            "view_mean": [round(float(x), 4) for x in vf.mean(0)],
            "view_min": [round(float(x), 4) for x in vf.min(0)],
            "view_max": [round(float(x), 4) for x in vf.max(0)]}
        print("equiv", run, idx, result[f"{run}_{idx}_n{n}"],
              flush=True)
    # 신규 열 0 초기화: 시작 출력이 본체 헤드와 같은지
    body = S.make_head(torch, weights=BODY_W)
    body.net.eval()
    rng = np.random.default_rng(0)
    x32 = rng.normal(size=(4096, 32)).astype(np.float32)
    with torch.no_grad():
        y_body = body.net(torch.tensor(x32, device="cuda")).cpu().numpy()
        for kind, in_dim in (("age", 39), ("view", 40)):
            h = make_head_new(torch, in_dim, kind)
            h.net.eval()
            x = np.concatenate(
                [x32, rng.normal(size=(4096, in_dim - 32)).astype(
                    np.float32)], axis=1)
            y = h.net(torch.tensor(x, device="cuda")).cpu().numpy()
            result[f"init_eq_{kind}"] = float(np.abs(y - y_body).max())
            assert result[f"init_eq_{kind}"] == 0.0
    _pb, _pw, _ps, info = pools(data)
    result["pools"] = info
    result["baseline_default"] = BASELINE
    with open(os.path.join(OUT, "equiv.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("DONE equiv", flush=True)


# ---------- 단계: 날씨 풀 캐시 ----------
def stage_cache_weather(wid, nworkers):
    data = D.setup_main()
    R.init_dino(data)
    _pb, pool_weather, prop_steps, _info = pools(data)
    frames = needed_weather(pool_weather, prop_steps)
    missing = [f for f in frames if not os.path.exists(
        os.path.join(D.CACHE, f"{f[0]}_{f[1]:06d}.npz"))]
    print(f"cache_weather worker {wid}/{nworkers} needed {len(frames)}"
          f" missing {len(missing)}", flush=True)
    D.build_cache(frames, D.CACHE, D.CAP_MAIN, wid, nworkers,
                  "weather")


# ---------- 학습 ----------
def train_feat_arm(name, kind, in_dim, pool, seed, steps, torch):
    """S.train_arm과 같은 레시피·rng 소비 순서. 특징 조립만 다르다."""
    rng = np.random.default_rng(1000 + seed)
    schedule = [(int(rng.integers(len(pool))),
                 int(rng.choice(M.PAST_CHOICES, p=M.PAST_PROBS)))
                for _ in range(steps)]
    head = make_head_new(torch, in_dim, kind)
    opt = torch.optim.Adam(head.net.parameters(), lr=1e-3)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    head.net.train()
    losses = []
    t0 = time.time()
    for step, (fi, n) in enumerate(schedule, 1):
        lr = 1e-4 + 0.5 * (1e-3 - 1e-4) * (
            1 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
        for gp in opt.param_groups:
            gp["lr"] = lr
        run, idx = pool[fi]
        cur = D.load_frame(run, idx)
        item = merge_new(cur, S.past_list(run, idx, n),
                         op=0.3 if n == 8 else 1.0)
        item = copy.deepcopy(item)
        g = item["g"]
        gain = rng.uniform(0.85, 1.15, 3).astype(np.float32)
        g["colors"] = np.clip(g["colors"] * gain, 0, 1)
        keep = rng.random(len(g["means"])) > 0.15
        for key in g:
            g[key] = g[key][keep]
        item["feat"] = item["feat"][keep]
        item["age_feat"] = item["age_feat"][keep]
        gs, _f32 = H.make_gs(item, "offset", torch)
        feat = torch.tensor(feat_for(item, kind), device="cuda")
        ds = []
        for s in range(0, len(feat), M.CHUNK):
            f = feat[s:s + M.CHUNK]
            ds.append(torch.utils.checkpoint.checkpoint(
                lambda x: head.net(x), f, use_reentrant=False))
        d = torch.cat(ds)
        gs.log_scales = gs.log_scales0 + torch.tanh(d[:, 0:1]) \
            * head.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
        gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * head.offset_amp
        gs.col_logit = gs.col_logit0 + torch.tanh(d[:, 5:8]) \
            * head.color_amp
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        loss = l1 + 8.0 * grad_loss(rgb, tgt, mask)  # alpha_w=0
        loss = loss + 0.01 * (torch.tanh(d[:, 2:5]) ** 2).mean()
        loss = loss + 0.01 * (torch.tanh(d[:, 5:8]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print(name, "step", step,
                  round(statistics.mean(losses[-100:]), 5),
                  round(time.time() - t0), "s", flush=True)
        del item, gs, feat, rgb, alpha, d
        torch.cuda.empty_cache()
    head.net.eval()
    torch.save(head.net.state_dict(), os.path.join(OUT, f"{name}.pt"))
    return {"steps": steps, "lr": "0.001->0.0001", "edge_w": 8.0,
            "alpha_w": 0.0, "pool": len(pool), "feat_kind": kind,
            "in_dim": in_dim,
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "train_sec": round(time.time() - t0, 1)}


def stage_train(arm):
    kind, in_dim, pool_kind, steps_mode = ARMS[arm]
    data = D.setup_main()
    torch = R.init_dino(data)
    os.makedirs(OUT, exist_ok=True)
    pool_base, pool_weather, prop_steps, _info = pools(data)
    pool = pool_base if pool_kind == "pool1301" else pool_weather
    steps = 800 if steps_mode == "fixed800" else prop_steps
    for seed in (0, 1, 2):
        name = f"{arm}_s{seed}"
        if os.path.exists(os.path.join(OUT, name + ".pt")):
            print("skip trained", name, flush=True)
            continue
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        if kind == "none":
            # 데이터 팔은 기존 학습 경로 그대로 (특징 변수 없음)
            S.OUT = OUT
            head = S.make_head(torch, weights=BODY_W, in_dim=36)
            recipe = dict(edge_w=8.0, augment=True, lr0=1e-3,
                          lr1=1e-4, alpha_w=0.0)
            info = F.train_with_seed(name, head, pool, torch, seed,
                                     steps=steps, **recipe)
        else:
            info = train_feat_arm(name, kind, in_dim, pool, seed,
                                  steps, torch)
        info["seed"] = seed
        info["arm"] = arm
        info["peak_vram_gb"] = round(
            torch.cuda.max_memory_allocated() / 1e9, 2)
        info["wall_sec"] = round(time.time() - t0, 1)
        with open(os.path.join(OUT, f"train_info_{name}.json"),
                  "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        print(name, "done", json.dumps(info), flush=True)
    print("DONE train", arm, flush=True)


# ---------- 평가 ----------
def stage_eval(arm, force=False):
    kind, in_dim, _pk, _sm = ARMS[arm]
    out_json = os.path.join(OUT, f"summary_eval_{arm}.json")
    if os.path.exists(out_json) and not force:
        print("skip eval (exists)", arm, flush=True)
        return
    data = D.setup_main()
    img_dir = os.path.join(OUT, f"img_eval_{arm}")
    os.makedirs(img_dir, exist_ok=True)
    S.IMG = img_dir
    R.IMG = img_dir
    torch = R.init_dino(data)
    heads, specs = {}, {}
    for s in (0, 1, 2):
        bk = f"base_s{s}"
        heads[bk] = F.load36(torch, os.path.join(
            D.OUT, f"depth1920_alpha0_s{s}.pt"))
        heads[bk].feat_kind = "none"
        specs[bk] = {"head": bk, "n": 4, "scale": 0.8,
                     "merge": {"cap": 300000}}
        ak = f"{arm}_s{s}"
        heads[ak] = load_arm_head(torch, ak, kind, in_dim)
        specs[ak] = {"head": ak, "n": 4, "scale": 0.8,
                     "merge": {"cap": 300000}}
    S.merge_var = merge_new
    R.head_gaussians = head_gaussians_new
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rows = R.evaluate(R.all_frames(), specs, heads, torch,
                          save_arms=tuple(specs.keys()))
    finally:
        S.merge_var = _orig_merge_var
        R.head_gaussians = _orig_head_gaussians
    agg = R.aggregate_all(rows, baseline="base_s0")
    summary = {
        "condition": "fisheye4 RGB1920 + depth1920 sensor, depth only,"
                     " no semantic GT, ego Model3, GT rear 8m up 5m,"
                     " eval768x432, past4 cap300k scale0.8, sub1",
        "arm": arm, "feat_kind": kind, "in_dim": in_dim,
        "baseline_default": BASELINE,
        "eval_sec": round(time.time() - t0, 1),
        "eval_peak_vram_gb": round(
            torch.cuda.max_memory_allocated() / 1e9, 2),
        "agg": agg, "rows": rows}
    with open(out_json, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for seg in ("eval15", "clear9", "rain6", "disp50", "val29"):
        print(arm, seg, {a: agg[seg]["arms"][a]["ssim_gt"]
                          for a in agg[seg]["arms"]}, flush=True)
    print("DONE eval", arm, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("equiv", "cache_weather", "train", "eval"))
    ap.add_argument("--arm", default=None, choices=tuple(ARMS))
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.stage == "equiv":
        stage_equiv()
    elif args.stage == "cache_weather":
        stage_cache_weather(args.wid, args.nworkers)
    elif args.stage == "train":
        assert args.arm
        stage_train(args.arm)
    elif args.stage == "eval":
        assert args.arm
        stage_eval(args.arm, force=args.force)


if __name__ == "__main__":
    main()
