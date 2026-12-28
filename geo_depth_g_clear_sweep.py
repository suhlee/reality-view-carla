#!/usr/bin/env python3
"""(깊이센서) 서브1 G안 맑음 개선 후보 전수 스윕 (2026-12-27).

Lee 지시 후보 24종을 각각 실행한다: 누적 장수, 투명도,
파인튜닝, 데이터 확장, 헤드 크기, 손실 가중치, 색 보정,
동적 제거, 지면 분리, 신뢰도 가중, 시간 평활, 해상도,
앙상블, 증강, 학습률, 입력 특징, 샤프닝, 크기 상한,
점 밀도, 깊이 노이즈, 보정 오차, 노출, 그림자, 하늘 처리.

조건: 어안4+깊이센서(깊이만, 시맨틱 GT 미사용), ego CARLA
Model3 합성(기존 finish_eval 경로), GT 뒤8m 위5m.
스크리닝 평가: 대표15 중 맑음9장 + 표시50 앞20장.
확정 평가: 범주별 최고+전체 상위 팔을 표시50 전체+대표15
전체(비 포함, 손해 확인)로 재평가.
게이트: body 대비 ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85.
학습 팔은 동일 800스텝·동일 과거장수 스케줄 쌍비교.
기존 out_g_mix 축소 캐시 재사용(재수집 없음).
"""
import argparse, copy, json, math, os, statistics, subprocess
import sys, time
import numpy as np
from PIL import Image, ImageFilter

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_mix_retrain as M
import geo_depth_common as C
import geo_depth_head as H
import geo_depth_ground_accum as GA
from geo_depth_common import DISP, EVAL15, REP, aggregate, finish_eval, label
from geo_depth_head_color2 import HeadC
from geo_3dgs_render import gt_camera, render_gsplat
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch
from geo_gaussian_head import features as base_features
from geo_reproject import EGO_HALF
import geo_depth_head_div as DIV

OUT = os.path.join(G_ROOT, "out_g_clear_sweep")
IMG = os.path.join(OUT, "img")
CACHE_DIR = os.path.join(M.OUT, "cache")
TW, TH = 512, 288

CATEGORIES = {
    "accum_n": ["accum1", "accum2", "accum4", "accum8", "accum12"],
    "opacity": ["op015_n4", "op05_n4", "op10_n4"],
    "finetune": ["ft_clear800"],
    "data_expand": ["data_all800"],
    "head_size": ["scratch128_800", "wide256_800"],
    "loss_weight": ["loss_edge8", "loss_alpha02"],
    "color": ["color_gamma09", "color_gamma11", "color_sat11"],
    "dynamic": ["dyn_z015"],
    "ground_sep": ["ground_z05", "ground_fill_only"],
    "confidence": ["conf_age_decay", "conf_dist"],
    "temporal_smooth": ["temporal_ema03"],
    "resolution": ["res_1024", "res_512"],
    "ensemble": ["ens_img3", "ens_ckpt_avg"],
    "augment": ["augment800"],
    "lr": ["lr_low", "lr_high"],
    "input_feat": ["input_feat36"],
    "sharpen": ["sharpen"],
    "size_cap": ["cap003", "cap006", "scale08", "scale125"],
    "density": ["density_half", "density_cap25k", "density_cap150k"],
    "depth_noise": ["depth_noise800"],
    "calib": ["calib_jitter800"],
    "exposure": ["exp095", "exp105"],
    "shadow": ["shadow_lift"],
    "sky": ["sky_fill"],
}

_cache = {}
DINO = None
def load_frame(run, idx):
    key = (run, idx)
    if key not in _cache:
        path = os.path.join(CACHE_DIR, f"{run}_{idx:06d}.npz")
        if not os.path.exists(path) and DINO is not None:
            t = M.trim(H.collect([(run, idx)], DINO, "c")[0])
            np.savez(path, means=t["means"], colors_u8=t["colors_u8"],
                     scale=t["scale"], feat_tail=t["feat_tail"], gt=t["gt"])
            print("collected missing cache", run, idx, flush=True)
        z = np.load(path)
        _cache[key] = {"run": run, "index": idx, "means": z["means"],
                       "colors_u8": z["colors_u8"], "scale": z["scale"],
                       "feat_tail": z["feat_tail"], "gt": z["gt"]}
    return _cache[key]

def merge_var(cur, past, op=1.0, ground_z=0.3, cap=75000, radius=30.0,
              fill_only=False, conf=None):
    """past: [(trim,Rrel,trel)] age순. conf: None|'age'|'dist'"""
    if not past:
        return M.full_item(cur)
    means = [cur["means"]]
    colors = [cur["colors_u8"].astype(np.float32) / 255.0]
    scales = [np.repeat(cur["scale"][:, None], 3, axis=1)]
    opac = [np.full(len(cur["means"]), 0.15, np.float32)]
    geom = [cur["feat_tail"][:, 0:5]]; dino = [cur["feat_tail"][:, 5:21]]
    cur_cells = None
    if fill_only:
        cell = np.floor(cur["means"][:, :2] / 0.2).astype(np.int64)
        cur_cells = set((cell[:, 0] * 100003 + cell[:, 1]).tolist())
    for age, (item, Rrel, trel) in enumerate(past):
        m_new = (item["means"].astype(np.float64) @ Rrel.T + trel).astype(np.float32)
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
            o = o * (0.7 ** age)
            op_arr = np.full(len(idx), o, np.float32)
        elif conf == "dist":
            d = np.linalg.norm(m_new[idx, :2], axis=1)
            op_arr = (o * np.clip(1.2 - d / 30.0, 0.2, 1.0)).astype(np.float32)
        else:
            op_arr = np.full(len(idx), o, np.float32)
        means.append(m_new[idx])
        colors.append(item["colors_u8"][idx].astype(np.float32) / 255.0)
        scales.append(np.repeat(item["scale"][idx][:, None], 3, axis=1))
        opac.append(op_arr)
        normals = (item["feat_tail"][idx, 0:3].astype(np.float64) @ Rrel.T).astype(np.float32)
        geom.append(np.concatenate([normals, item["feat_tail"][idx, 3:5]], axis=1))
        dino.append(item["feat_tail"][idx, 5:21])
    means = np.concatenate(means); colors = np.concatenate(colors)
    scales = np.concatenate(scales)
    quats = np.zeros((len(means), 4), np.float32); quats[:, 0] = 1.0
    g = {"means": means, "colors": colors, "scales": scales, "quats": quats,
         "opacities": np.concatenate(opac)}
    feat = np.concatenate([base_features(means, colors * 255, scales),
                           np.concatenate(geom), np.concatenate(dino)],
                          axis=1).astype(np.float32)
    return {"run": cur["run"], "index": cur["index"], "g": g, "feat": feat,
            "gt": cur["gt"]}

def past_list(run, idx, n):
    R_cur, t_cur = GA.pose(run, idx)
    out = []
    for pi in GA.past_indices(run, idx, n):
        R_p, t_p = GA.pose(run, pi)
        out.append((load_frame(run, pi), R_cur.T @ R_p, R_cur.T @ (t_p - t_cur)))
    return out

def extra_feat(means):
    r = np.linalg.norm(means[:, :2], axis=1, keepdims=True)
    yaw = np.arctan2(means[:, 1:2], means[:, 0:1])
    return np.concatenate([means[:, 2:3] / 5.0, r / 30.0,
                           np.sin(yaw), np.cos(yaw)], axis=1).astype(np.float32)

def head_gaussians(item, head, torch):
    gs, feat = H.make_gs(item, "offset", torch)
    if getattr(head, "in_dim", 32) == 36:
        feat = torch.cat([feat, torch.tensor(
            extra_feat(item["g"]["means"]), device="cuda")], dim=1)
    with torch.no_grad():
        # chunked apply (apply_chunked는 feat 차원 그대로 사용)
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

def post_image(raw, hole, arm):
    img = raw.astype(np.float32)
    if arm == "color_gamma09":
        img = np.clip(img / 255.0, 0, 1) ** 0.9 * 255
    elif arm == "color_gamma11":
        img = np.clip(img / 255.0, 0, 1) ** 1.1 * 255
    elif arm == "color_sat11":
        gray = img.mean(-1, keepdims=True)
        img = gray + (img - gray) * 1.1
    elif arm == "exp095":
        img = img * 0.95
    elif arm == "exp105":
        img = img * 1.05
    elif arm == "shadow_lift":
        x = np.clip(img / 255.0, 0, 1)
        img = (x + 0.25 * x * (1 - x) ** 2) * 255
    elif arm == "sharpen":
        base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        blur = base.filter(ImageFilter.GaussianBlur(1.2))
        img = np.asarray(base).astype(np.float32) * 1.6 \
            - np.asarray(blur).astype(np.float32) * 0.6
    elif arm == "sky_fill":
        top = img[:int(img.shape[0] * 0.35)]
        valid = ~hole[:int(img.shape[0] * 0.35)]
        sky = np.median(top[valid], axis=0) if valid.any() else np.array([170, 190, 210])
        rows = np.arange(img.shape[0])[:, None] < img.shape[0] * 0.45
        fill = hole & rows
        img[fill] = sky
        hole = hole & ~fill
    return np.clip(img, 0, 255).astype(np.uint8), hole

# 추론 팔 정의: (past_n, merge_kwargs, gauss_transform, head_key)
def infer_arms():
    A = {}
    A["body"] = (0, {}, None, "body")
    for n in (1, 2, 4, 8, 12):
        A[f"accum{n}"] = (n, {"op": 0.3 if n >= 8 else 1.0}, None, "body")
    A["op015_n4"] = (4, {"op": 0.15}, None, "body")
    A["op05_n4"] = (4, {"op": 0.5}, None, "body")
    A["op10_n4"] = (4, {"op": 1.0}, None, "body")
    A["dyn_z015"] = (8, {"op": 0.3, "ground_z": 0.15}, None, "body")
    A["ground_z05"] = (8, {"op": 0.3, "ground_z": 0.5}, None, "body")
    A["ground_fill_only"] = (8, {"op": 0.3, "fill_only": True}, None, "body")
    A["conf_age_decay"] = (8, {"op": 0.5, "conf": "age"}, None, "body")
    A["conf_dist"] = (8, {"op": 0.3, "conf": "dist"}, None, "body")
    for arm in ("color_gamma09", "color_gamma11", "color_sat11",
                "exp095", "exp105", "shadow_lift", "sharpen", "sky_fill"):
        A[arm] = (0, {}, arm, "body")
    A["res_1024"] = (0, {}, "res1024", "body")
    A["res_512"] = (0, {}, "res512", "body")
    A["cap003"] = (0, {}, "cap0.03", "body")
    A["cap006"] = (0, {}, "cap0.06", "body")
    A["scale08"] = (0, {}, "scale0.8", "body")
    A["scale125"] = (0, {}, "scale1.25", "body")
    A["density_half"] = (0, {}, "half", "body")
    A["density_cap25k"] = (8, {"op": 0.3, "cap": 25000}, None, "body")
    A["density_cap150k"] = (8, {"op": 0.3, "cap": 150000}, None, "body")
    A["ens_ckpt_avg"] = (0, {}, None, "ckpt_avg")
    return A

def render_arm(run, idx, arm, spec, heads, torch, item_cache):
    n, mkw, trans, head_key = spec
    key = (run, idx, n, json.dumps(mkw, sort_keys=True))
    if key not in item_cache:
        cur = load_frame(run, idx)
        item_cache[key] = merge_var(cur, past_list(run, idx, n), **mkw)
    item = item_cache[key]
    if trans == "half":
        item = copy.deepcopy(item)
        sel = np.arange(0, len(item["g"]["means"]), 2)
        for k in item["g"]:
            item["g"][k] = item["g"][k][sel]
        item["feat"] = item["feat"][sel]
    g = head_gaussians(item, heads[head_key], torch)
    if trans and trans.startswith("cap"):
        g["scales"] = np.minimum(g["scales"], float(trans[3:]))
    elif trans and trans.startswith("scale"):
        g["scales"] = g["scales"] * float(trans[5:])
    if trans == "res1024":
        raw, _h, _z, alpha = render_gsplat(g, width=1024, height=576,
                                           alpha_threshold=0.05, normalize=True)
        raw = np.asarray(Image.fromarray(raw).resize((768, 432), Image.LANCZOS))
        alpha = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8))
                           .resize((768, 432), Image.BILINEAR)).astype(np.float32) / 255
    elif trans == "res512":
        raw, _h, _z, alpha = render_gsplat(g, width=512, height=288,
                                           alpha_threshold=0.05, normalize=True)
        raw = np.asarray(Image.fromarray(raw).resize((768, 432), Image.LANCZOS))
        alpha = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8))
                           .resize((768, 432), Image.BILINEAR)).astype(np.float32) / 255
    else:
        raw, _h, _z, alpha = render_gsplat(g, alpha_threshold=0.05, normalize=True)
    hole = alpha < 0.05
    if trans and trans not in ("res1024", "res512", "half") \
            and not trans.startswith(("cap", "scale")):
        raw, hole = post_image(raw, hole, arm)
    final, m, cov = finish_eval(raw, hole, load_frame(run, idx)["gt"])
    return final, m, cov

def evaluate(frames, arm_specs, heads, torch, save_arms=()):
    rows, images = [], {}
    for run, idx in frames:
        item_cache = {}
        res, cov = {}, {}
        for arm, spec in arm_specs.items():
            final, m, c = render_arm(run, idx, arm, spec, heads, torch, item_cache)
            res[arm], cov[arm] = m, c
            if arm in save_arms or arm in ("body", "mix_ft", "mix_scratch1500"):
                images[(run, idx, arm)] = final
                Image.fromarray(final).save(os.path.join(
                    IMG, f"{run}_frame_{idx:06d}_{arm}.png"))
        # 앙상블 이미지 평균 (body+mix_ft+mix_scratch1500)
        if all((run, idx, a) in images for a in ("body", "mix_ft", "mix_scratch1500")):
            ens = np.mean([images[(run, idx, a)].astype(np.float32)
                           for a in ("body", "mix_ft", "mix_scratch1500")], axis=0)
            ens = np.clip(ens, 0, 255).astype(np.uint8)
            from sdxl_lora_train import image_metrics
            gt = load_frame(run, idx)["gt"]
            mm = image_metrics(ens, gt, gt); mm.pop("ssim_bev", None)
            res["ens_img3"] = mm
            cov["ens_img3"] = cov["body"]
            images[(run, idx, "ens_img3")] = ens
            Image.fromarray(ens).save(os.path.join(
                IMG, f"{run}_frame_{idx:06d}_ens_img3.png"))
        # 시간 평활은 표시 연속 구간에서만 (이전 프레임 body와 EMA)
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run, "index": idx,
                     "arms": res, "coverage": cov, "ms": {a: 0 for a in res},
                     "pts": {a: 0 for a in res}})
        print(rows[-1]["id"], {a: round(res[a]["ssim_gt"], 4) for a in list(res)[:6]},
              "... arms", len(res), flush=True)
        del item_cache
    # temporal_ema03: disp 연속 프레임 body 이미지 EMA 0.3
    prev = None
    from sdxl_lora_train import image_metrics
    for r in rows:
        key = (r["run"], r["index"], "body")
        if r["run"] == "town10_disp" and prev is not None and key in images:
            ema = np.clip(0.7 * images[key].astype(np.float32)
                          + 0.3 * prev.astype(np.float32), 0, 255).astype(np.uint8)
            gt = load_frame(r["run"], r["index"])["gt"]
            mm = image_metrics(ema, gt, gt); mm.pop("ssim_bev", None)
            r["arms"]["temporal_ema03"] = mm
            r["coverage"]["temporal_ema03"] = r["coverage"]["body"]
            images[(r["run"], r["index"], "temporal_ema03")] = ema
            Image.fromarray(ema).save(os.path.join(
                IMG, f"{r['id']}_temporal_ema03.png"))
        if key in images:
            prev = images[key]
    return rows, images

def enrich(agg, rows, body="body"):
    base = agg["arms"][body]
    agg["delta_vs_body"] = {a: round(agg["arms"][a]["ssim_gt"] - base["ssim_gt"], 4)
                            for a in agg["arms"]}
    agg["gate_vs_body"] = {}
    for a, x in agg["arms"].items():
        agg["gate_vs_body"][a] = {
            "delta_ssim": agg["delta_vs_body"][a],
            "edge_retention": round(x["edge_f1_gt"] / max(base["edge_f1_gt"], 1e-9), 4),
            "coverage": x["coverage"],
            "pass": bool(agg["delta_vs_body"][a] >= 0.01
                         and x["edge_f1_gt"] >= 0.8 * base["edge_f1_gt"]
                         and x["coverage"] >= 0.85)}
    return agg

def agg_subset(rows, pred, body="body"):
    sub = [r for r in rows if pred(r)]
    if not sub:
        return None
    # 모든 행에 있는 팔만
    common = set(sub[0]["arms"])
    for r in sub[1:]:
        common &= set(r["arms"])
    sub2 = []
    for r in sub:
        r2 = dict(r); r2["arms"] = {a: r["arms"][a] for a in common}
        r2["coverage"] = {a: r["coverage"][a] for a in common}
        sub2.append(r2)
    return enrich(aggregate(sub2), sub2, body=body)

# ---------- 학습 ----------
def make_head(torch, weights=None, width=128, in_dim=32):
    torch.manual_seed(0)
    h = HeadC(torch, in_dim, offset_amp=0.15, color=True, color_amp=0.25)
    h.in_dim = in_dim
    if width != 128 or in_dim != 32:
        h.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, width), torch.nn.ReLU(),
            torch.nn.Linear(width, width), torch.nn.ReLU(),
            torch.nn.Linear(width, 8)).cuda()
        with torch.no_grad():
            h.net[-1].weight.zero_(); h.net[-1].bias.zero_()
    if weights:
        sd = torch.load(weights)
        if in_dim == 36 and width == 128:
            own = h.net.state_dict()
            for k, v in sd.items():
                if k == "0.weight":
                    own[k][:, :32] = v
                else:
                    own[k] = v
            h.net.load_state_dict(own)
        else:
            h.net.load_state_dict(sd)
    return h

def train_arm(name, head, pool, torch, steps=800, lr0=5e-4, lr1=5e-5,
              edge_w=4.0, alpha_w=0.05, augment=False, depth_noise=False,
              calib=False):
    rng = np.random.default_rng(1)
    schedule = [(int(rng.integers(len(pool))),
                 int(rng.choice(M.PAST_CHOICES, p=M.PAST_PROBS)))
                for _ in range(steps)]
    opt = torch.optim.Adam(head.net.parameters(), lr=lr0)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    head.net.train()
    losses = []
    t0 = time.time()
    for step, (fi, n) in enumerate(schedule, 1):
        lr = lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
        for gp in opt.param_groups:
            gp["lr"] = lr
        run, idx = pool[fi]
        cur = load_frame(run, idx)
        item = merge_var(cur, past_list(run, idx, n), op=0.3 if n == 8 else 1.0)
        if augment or depth_noise or calib:
            item = copy.deepcopy(item)
            g = item["g"]
            if augment:
                gain = rng.uniform(0.85, 1.15, 3).astype(np.float32)
                g["colors"] = np.clip(g["colors"] * gain, 0, 1)
                keep = rng.random(len(g["means"])) > 0.15
                for key in g:
                    g[key] = g[key][keep]
                item["feat"] = item["feat"][keep]
            if depth_noise:
                scale = 1.0 + rng.normal(0, 0.01, (len(g["means"]), 1)).astype(np.float32)
                g["means"] = g["means"] * scale
            if calib:
                yaw = math.radians(rng.uniform(-0.3, 0.3))
                pitch = math.radians(rng.uniform(-0.2, 0.2))
                Ry = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                               [math.sin(yaw), math.cos(yaw), 0],
                               [0, 0, 1]], np.float32)
                Rp = np.array([[math.cos(pitch), 0, math.sin(pitch)],
                               [0, 1, 0],
                               [-math.sin(pitch), 0, math.cos(pitch)]], np.float32)
                g["means"] = g["means"] @ (Ry @ Rp).T
        gs, feat = H.make_gs(item, "offset", torch)
        if getattr(head, "in_dim", 32) == 36:
            feat = torch.cat([feat, torch.tensor(
                extra_feat(item["g"]["means"]), device="cuda")], dim=1)
        ds = []
        for s in range(0, len(feat), M.CHUNK):
            f = feat[s:s + M.CHUNK]
            ds.append(torch.utils.checkpoint.checkpoint(
                lambda x: head.net(x), f, use_reentrant=False))
        d = torch.cat(ds)
        gs.log_scales = gs.log_scales0 + torch.tanh(d[:, 0:1]) * head.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
        gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * head.offset_amp
        gs.col_logit = gs.col_logit0 + torch.tanh(d[:, 5:8]) * head.color_amp
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
                           .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
        loss = l1 + edge_w * grad_loss(rgb, tgt, mask) + alpha_w * l_alpha
        loss = loss + 0.01 * (torch.tanh(d[:, 2:5]) ** 2).mean()
        loss = loss + 0.01 * (torch.tanh(d[:, 5:8]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print(name, "step", step, round(statistics.mean(losses[-100:]), 5),
                  round(time.time() - t0), "s", flush=True)
        del item, gs, feat, rgb, alpha, d
        torch.cuda.empty_cache()
    head.net.eval()
    torch.save(head.net.state_dict(), os.path.join(OUT, f"{name}.pt"))
    return {"steps": steps, "lr": f"{lr0}->{lr1}", "edge_w": edge_w,
            "alpha_w": alpha_w, "pool": len(pool),
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "train_sec": round(time.time() - t0, 1)}

def make_media(arm):
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("body", "body"), (arm, arm)):
            p = os.path.join(IMG, f"{pid}_{suffix}.png")
            if suffix == "gt" and not os.path.exists(p):
                run, idx = pid.rsplit("_frame_", 1)
                Image.fromarray(load_frame(run, int(idx))["gt"]).save(p)
            im = np.asarray(Image.open(p).convert("RGB").resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_sheet_{arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    frames = os.path.join(OUT, f"frames_{arm}")
    os.makedirs(frames, exist_ok=True)
    for nn, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        cells = []
        for suffix, tag in (("gt", "GT"), (arm, arm)):
            p = os.path.join(IMG, f"{pid}_{suffix}.png")
            if suffix == "gt" and not os.path.exists(p):
                Image.fromarray(load_frame(run, idx)["gt"]).save(p)
            im = np.asarray(Image.open(p).convert("RGB").resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{tag} {pid}"))
        Image.fromarray(np.hstack(cells)).save(os.path.join(frames, f"{nn:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return sheet, video

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=800)
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    global DINO
    from geo_gaussian_head2 import DinoFeaturizer
    DINO = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    _all, _v, _p = DIV.train_frames()
    if DINO.ok:
        DINO.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in _all[:20] if r == "town10_sunset"])
    body_w = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
    heads = {"body": make_head(torch, body_w),
             "mix_ft": make_head(torch, os.path.join(M.OUT, "mix_ft2000.pt")),
             "mix_scratch1500": make_head(torch, os.path.join(M.OUT, "mix_scratch1500.pt"))}
    for h in heads.values():
        h.net.eval()
    # 체크포인트 평균 앙상블
    avg = make_head(torch, body_w)
    sd_b = torch.load(body_w); sd_f = torch.load(os.path.join(M.OUT, "mix_ft2000.pt"))
    avg.net.load_state_dict({k: (sd_b[k] + sd_f[k]) / 2 for k in sd_b})
    avg.net.eval(); heads["ckpt_avg"] = avg

    clear9 = [f for f in EVAL15 if f[0] != "town10_rain"]
    screen = clear9 + DISP[:20]
    if args.smoke:
        screen = clear9[:2]
    # 학습 풀
    train_list, val_list, per_run = DIV.train_frames()
    excl = {}
    for r, i in EVAL15 + DISP:
        excl.setdefault(r, set()).add(i)
    def leak(f):
        r, i = f
        return any(abs(p - e) <= 6 for p in GA.past_indices(r, i, 8)
                   for e in excl.get(r, ()))
    pool_all = [f for f in train_list if not leak(f)]
    pool_clear = [f for f in pool_all if "rain" not in f[0] and "sunset" not in f[0]]
    print("pool_all", len(pool_all), "pool_clear", len(pool_clear),
          "val", len(val_list), flush=True)
    summary = {"condition": "fisheye4+depth sensor, no semantic GT, ego Model3, "
                            "GT rear 8m up 5m, sub1",
               "screen_frames": [f"{r}_{i}" for r, i in screen],
               "pool_all": len(pool_all), "pool_clear": len(pool_clear),
               "categories": CATEGORIES, "train": {}}
    def save(partial):
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump({**summary, "partial": partial}, f, ensure_ascii=False, indent=1)

    # 1) 추론 스윕
    specs = infer_arms()
    specs["mix_ft"] = (4, {}, None, "mix_ft")
    specs["mix_scratch1500"] = (4, {}, None, "mix_scratch1500")
    rows, _ = evaluate(screen, specs, heads, torch)
    summary["screen"] = agg_subset(rows, lambda r: True)
    summary["screen_clear9"] = agg_subset(rows, lambda r: r["run"] != "town10_disp")
    summary["screen_disp20"] = agg_subset(rows, lambda r: r["run"] == "town10_disp")
    summary["screen_rows"] = rows
    print("SCREEN delta", summary["screen"]["delta_vs_body"], flush=True)
    save("infer")

    # 2) 학습 팔
    train_defs = [
        ("ft_clear800", dict(weights=body_w), pool_clear, {}),
        ("data_all800", dict(weights=body_w), pool_all, {}),
        ("scratch128_800", dict(), pool_clear, dict(lr0=1e-3, lr1=1e-4)),
        ("wide256_800", dict(width=256), pool_clear, dict(lr0=1e-3, lr1=1e-4)),
        ("loss_edge8", dict(weights=body_w), pool_clear, dict(edge_w=8.0)),
        ("loss_alpha02", dict(weights=body_w), pool_clear, dict(alpha_w=0.2)),
        ("augment800", dict(weights=body_w), pool_clear, dict(augment=True)),
        ("lr_low", dict(weights=body_w), pool_clear, dict(lr0=1e-4, lr1=1e-5)),
        ("lr_high", dict(weights=body_w), pool_clear, dict(lr0=1e-3, lr1=1e-4)),
        ("input_feat36", dict(weights=body_w, in_dim=36), pool_clear, {}),
        ("depth_noise800", dict(weights=body_w), pool_clear, dict(depth_noise=True)),
        ("calib_jitter800", dict(weights=body_w), pool_clear, dict(calib=True)),
    ]
    if args.smoke:
        train_defs = train_defs[:1]
    steps = 20 if args.smoke else args.steps
    for name, hkw, pool, tkw in train_defs:
        head = make_head(torch, **hkw)
        summary["train"][name] = train_arm(name, head, pool, torch,
                                           steps=steps, **tkw)
        heads[name] = head
        save(f"train_{name}")
    # 학습 팔 평가 (과거4 입력, 본체와 같은 조건)
    tspecs = {"body": (0, {}, None, "body"),
              "mix_ft": (4, {}, None, "mix_ft"),
              "mix_scratch1500": (4, {}, None, "mix_scratch1500")}
    for name, _h, _p, _t in train_defs:
        tspecs[name] = (4, {}, None, name)
    rows2, _ = evaluate(screen, tspecs, heads, torch)
    summary["train_screen"] = agg_subset(rows2, lambda r: True)
    summary["train_screen_clear9"] = agg_subset(rows2, lambda r: r["run"] != "town10_disp")
    summary["train_screen_disp20"] = agg_subset(rows2, lambda r: r["run"] == "town10_disp")
    summary["train_screen_rows"] = rows2
    print("TRAIN SCREEN delta", summary["train_screen"]["delta_vs_body"], flush=True)
    save("train_eval")

    if args.smoke:
        print("SMOKE OK", flush=True)
        return

    # 3) 확정 평가: 범주별 최고 + 전체 상위 8
    deltas = {}
    for src in (summary["screen"], summary["train_screen"]):
        deltas.update(src["delta_vs_body"])
    confirm = {"body", "mix_ft", "mix_scratch1500"}
    for cat, arms in CATEGORIES.items():
        cand = [a for a in arms if a in deltas]
        if cand:
            confirm.add(max(cand, key=lambda a: deltas[a]))
    confirm.update(sorted(deltas, key=lambda a: -deltas[a])[:8])
    confirm.discard("temporal_ema03")  # disp에서 행 조합으로 재생성
    print("confirm arms", sorted(confirm), flush=True)
    cspecs = {}
    all_specs = {**specs, **tspecs}
    for a in confirm:
        if a in all_specs:
            cspecs[a] = all_specs[a]
    # ens_img3는 evaluate 내부 생성
    frames = EVAL15 + DISP
    rows3, _ = evaluate(frames, cspecs, heads, torch,
                        save_arms=tuple(cspecs.keys()))
    summary["confirm_eval15"] = agg_subset(rows3, lambda r: r["run"] != "town10_disp")
    summary["confirm_clear9"] = agg_subset(
        rows3, lambda r: r["run"] not in ("town10_disp", "town10_rain"))
    summary["confirm_disp50"] = agg_subset(rows3, lambda r: r["run"] == "town10_disp")
    summary["confirm_rows"] = rows3
    print("CONFIRM clear9 delta", summary["confirm_clear9"]["delta_vs_body"], flush=True)
    print("CONFIRM disp50 delta", summary["confirm_disp50"]["delta_vs_body"], flush=True)
    save("confirm")
    # 미디어: 확정 맑음 최고 2팔
    cd = summary["confirm_clear9"]["delta_vs_body"]
    dd = summary["confirm_disp50"]["delta_vs_body"]
    ranked = sorted([a for a in cd if a != "body"],
                    key=lambda a: -(cd[a] + dd.get(a, -9)))[:2]
    summary["media_arms"] = ranked
    for arm in ranked:
        if arm in ("ens_img3", "temporal_ema03"):
            continue
        print("media", arm, make_media(arm), flush=True)
    save("done")
    print("DONE g-clear-sweep ranked", ranked, flush=True)

if __name__ == "__main__":
    main()
