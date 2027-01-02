#!/usr/bin/env python3
"""메인 F2 injection 후속 (2027-01-02, Lee 지시 05:16/11:04 큐 1순위).
조건: injection RMS sweep/cap(effective gate*inj/hidden 상한, raw도 기록),
prev_hint 제거(geometry-only) 팔과 prev_hint 자기 롤아웃 학습 팔 분리,
geometry-only dense residual, 구멍 보간 제거, 층 주입 ON/OFF,
branch remove/far-shuffle/counterfactual, 토큰 cosine 게이트>=0.99 금지.
원본 F2 redo 설계:


F2 adapter(2027-01-01, ON 0.6209/OFF 0.6225, 게이트 0.6330 미달,
prev_hint 입력 사용 증거 없음) 다음 큐.
반영 조건:
- 구멍 보간 제거 유지: geometry/base 입력 구멍 픽셀 0, 생성만으로 채움.
- 판정 중심: 구멍 L1 + remove/far-shuffle gap (전체 SSIM 보조).
- dense residual/공간 강제: geometry/prev_hint 전용 인코더 dense 특징을
  출력 정렬(108x192) 후 e1(432x768)+e2(216x384)에 dense residual 주입,
  xy 채널 입력, 내용 토큰 LayerNorm->centering->xy 임베딩 순서,
  branch dropout 0.25, 주입 RMS/hidden RMS 기록.
- 본학습 전 토큰 진단 + adapter 출력 cosine 게이트:
  branch/fused cosine(centering 전/후), branch gradient 비율,
  attention entropy proxy(공간 softmax), 8장면 overfit probe,
  far-shuffle gap. cosine>=0.99면 인코더 재초기화 최대 3회 재측정,
  그래도 >=0.99면 진단 json 쓰고 exit 44 (본학습 금지).
- 층 주입 ON/OFF 팔 분리 (OFF는 구조상 어댑터 무효임을 명시 기록).
- 대조: branch별(geometry/prev_hint/all) remove, far-shuffle(먼 장면),
  counterfactual(일관된 다른 장면 조건). 입력 증거는 fusion이
  remove와 far-shuffle을 모두 이길 때만 (SSIM과 구멍 L1 양쪽 기록).
- raw 생성본(관측 고정 합성 전) 대표15/표시50 SSIM·구멍 L1 분리 평가.
- 대조 손실 hinge margin 0.01 weight 1.0, prev_hint far shuffle.
- 해상도 768x432 감독/평가 (native 1920 아님, 메인 8GB 제한 표기).
- 게이트: 대표15 >=0.6330, edge >=0.1657, 표시50 >=0.5883.
"""
import argparse, copy, json, os, sys, time
import numpy as np

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
os.environ["HOLE_NOINTERP"] = "1"
GROUP_CH = {"geometry": 5, "prev_hint": 4}
ACTIVE = ["geometry", "prev_hint"]  # main()에서 --branches로 설정
INJ_CAP = None  # effective injection RMS/hidden RMS 상한
GATE = {"rep15": 0.6330, "edge_min": 0.1657, "disp50": 0.5883}


def build_model(torch, layer_inject=True, active=None, inj_cap=None):
    active = list(active or ACTIVE)
    inj_cap = INJ_CAP if inj_cap is None else inj_cap
    import torch.nn as nn
    import f_list_experiment as F
    unet = F.build_unet(torch, 5)

    def enc(cin):
        return nn.Sequential(
            nn.Conv2d(cin + 2, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32), nn.SiLU())

    class RedoModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.unet = unet
            self.active = active
            self.inj_cap = inj_cap
            self.encoders = nn.ModuleDict(
                {n: enc(GROUP_CH[n]) for n in active})
            self.branch_ln = nn.ModuleDict(
                {n: nn.LayerNorm(32) for n in active})
            self.xy_emb = nn.Parameter(
                torch.randn(1, 32, 108, 192) * 0.02)
            self.fuse = nn.Conv2d(32 * (1 + len(active)), 32, 1)
            self.motion_mlp = nn.Sequential(
                nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32))
            self.inj_e1 = nn.Conv2d(32, 32, 3, padding=1)
            self.inj_e2 = nn.Conv2d(32, 64, 3, padding=1)
            self.gate_e1 = nn.Parameter(torch.tensor(0.1))
            self.gate_e2 = nn.Parameter(torch.tensor(0.1))
            self.layer_inject = layer_inject
            self.branch_dropout = 0.25
            yy, xx = np.meshgrid(
                np.linspace(-1, 1, 432), np.linspace(-1, 1, 768),
                indexing="ij")
            self.register_buffer(
                "xy_full", torch.tensor(
                    np.stack([xx, yy]).astype(np.float32))[None])
            self.last_aux = {}

        def branch_feat(self, name, x):
            xy = self.xy_full.expand(x.shape[0], 2, 432, 768)
            feat = self.encoders[name](torch.cat([x, xy], 1))  # 108x192
            pre = feat
            tok = feat.permute(0, 2, 3, 1)          # B,H,W,C
            tok = self.branch_ln[name](tok)          # LayerNorm
            tok = tok - tok.mean(dim=(1, 2), keepdim=True)  # centering
            post = tok.permute(0, 3, 1, 2) + self.xy_emb    # +xy
            return pre, post

        def forward(self, x, group_inputs, motion=None,
                    drop_branches=()):
            e1 = self.unet.e1(x)
            e1_small = nn.functional.interpolate(
                e1, size=(108, 192), mode="bilinear",
                align_corners=False)
            feats, pres = [e1_small], {}
            for name in self.active:
                pre, post = self.branch_feat(name, group_inputs[name])
                pres[name] = pre
                if name in drop_branches:
                    post = torch.zeros_like(post)
                feats.append(post)
            fused = self.fuse(torch.cat(feats, 1))
            if motion is not None:
                fused = fused + self.motion_mlp(motion)[:, :, None, None]
            self.last_aux = {"pre": pres, "fused": fused,
                             "post": {n: feats[i + 1] for i, n
                                      in enumerate(self.active)}}
            if self.layer_inject:
                inj1 = nn.functional.interpolate(
                    self.inj_e1(fused), size=(432, 768),
                    mode="bilinear", align_corners=False)
                raw1 = float(inj1.detach().pow(2).mean().sqrt()
                             / (e1.detach().pow(2).mean().sqrt() + 1e-9))
                eff1 = abs(float(self.gate_e1.detach())) * raw1
                scale1 = 1.0
                if self.inj_cap and eff1 > self.inj_cap:
                    scale1 = self.inj_cap / (eff1 + 1e-9)
                self.last_aux["inj_rms_ratio_e1"] = raw1
                self.last_aux["inj_eff_ratio_e1"] = eff1 * scale1
                e1 = e1 + self.gate_e1 * scale1 * inj1
            e2 = self.unet.e2(self.unet.pool(e1))
            if self.layer_inject:
                inj2 = nn.functional.interpolate(
                    self.inj_e2(fused), size=e2.shape[2:],
                    mode="bilinear", align_corners=False)
                raw2 = float(inj2.detach().pow(2).mean().sqrt()
                             / (e2.detach().pow(2).mean().sqrt() + 1e-9))
                eff2 = abs(float(self.gate_e2.detach())) * raw2
                scale2 = 1.0
                if self.inj_cap and eff2 > self.inj_cap:
                    scale2 = self.inj_cap / (eff2 + 1e-9)
                self.last_aux["inj_rms_ratio_e2"] = raw2
                self.last_aux["inj_eff_ratio_e2"] = eff2 * scale2
                e2 = e2 + self.gate_e2 * scale2 * inj2
            e3 = self.unet.e3(self.unet.pool(e2))
            mid = self.unet.mid(self.unet.pool(e3))
            up = lambda t, s=2: nn.functional.interpolate(
                t, scale_factor=s, mode="bilinear", align_corners=False)
            d3 = self.unet.d3(torch.cat([up(mid), e3], 1))
            d2 = self.unet.d2(torch.cat([up(d3), e2], 1))
            d1 = self.unet.d1(torch.cat([up(d2), e1], 1))
            return torch.tanh(self.unet.out(d1)) * 0.5

    return RedoModel().cuda()


def make_x(torch, frame):
    import f2_experiment as F2
    x = F2.make_x_hint(frame, np.zeros((432, 768, 3), np.uint8),
                       np.zeros((432, 768), bool))[:5].copy()
    x[:3] *= (1.0 - frame["hole"][None].astype(np.float32))
    return torch.tensor(x[None]).cuda()


def forward_out(torch, model, frame, groups, motion,
                drop_branches=()):
    xt = make_x(torch, frame)
    gi = {k: torch.tensor(v[None]).cuda() for k, v in groups.items()}
    mt = torch.tensor(motion[None]).cuda() if motion is not None else None
    resid = model(xt, gi, mt, drop_branches=drop_branches)
    inp = xt[:, :3]
    cand = (inp + resid).clamp(0, 1)
    hole = torch.tensor(frame["hole"][None, None].astype(np.float32)).cuda()
    md = torch.nn.functional.max_pool2d(hole, 3, stride=1, padding=1)
    out = inp * (1 - md) + cand * md
    return out, cand, hole, md


def loss_of(torch, model, frame, groups, motion, drop_branches=()):
    out, cand, hole, md = forward_out(
        torch, model, frame, groups, motion, drop_branches)
    y = torch.tensor(frame["gt"].transpose(2, 0, 1)[None]
                     .astype(np.float32) / 255.0).cuda()
    denom = md.sum() * 3 + 1e-6
    l1 = ((out - y).abs() * md).sum() / denom
    hole_l1 = ((out - y).abs() * hole).sum() / (hole.sum() * 3 + 1e-6)
    gx = ((out[..., 1:] - out[..., :-1])
          - (y[..., 1:] - y[..., :-1])).abs()
    gy = ((out[..., 1:, :] - out[..., :-1, :])
          - (y[..., 1:, :] - y[..., :-1, :])).abs()
    edge = (gx * md[..., 1:]).sum() / (md[..., 1:].sum() * 3 + 1e-6) \
        + (gy * md[..., 1:, :]).sum() / (md[..., 1:, :].sum() * 3 + 1e-6)
    return l1 + 2.0 * edge + 2.0 * hole_l1, hole_l1


def predict_img(torch, model, frame, groups, motion):
    with torch.no_grad():
        out, cand, hole, md = forward_out(torch, model, frame, groups,
                                          motion)
    img = np.clip((out[0].cpu().numpy().transpose(1, 2, 0) * 255).round(),
                  0, 255).astype(np.uint8)
    raw = np.clip((cand[0].cpu().numpy().transpose(1, 2, 0) * 255).round(),
                  0, 255).astype(np.uint8)
    m = md[0, 0].cpu().numpy() > 0.5
    img[~m] = frame["inp"][~m]
    from geo_ego_separated import composite_ego_opaque
    return composite_ego_opaque(img), raw


def hole_metrics(img, frame):
    gt = frame["gt"].astype(np.float32) / 255.0
    im = img.astype(np.float32) / 255.0
    hole = frame["hole"].astype(bool)
    import scipy.ndimage as ndi
    band = ndi.binary_dilation(hole, iterations=2) & ~hole
    def mae(mask):
        return round(float(np.abs(im - gt)[mask].mean()), 5) \
            if mask.sum() else None
    return {"hole_l1": mae(hole), "boundary_l1": mae(band),
            "observed_l1": mae(~ndi.binary_dilation(hole, iterations=2))}


def cos_flat(a, b):
    a = a.detach().float().flatten()
    b = b.detach().float().flatten()
    return float((a @ b) / (a.norm() * b.norm() + 1e-9))


def diagnostics(torch, model, train_data, loss_fn):
    """본학습 전 진단: correct vs far(다른 run) cosine 등."""
    runs = {}
    for i, d in enumerate(train_data):
        runs.setdefault(d[0].rsplit("_frame_", 1)[0], []).append(i)
    run_names = sorted(runs)
    pairs = []
    for r in run_names:
        other = [x for x in run_names if x != r]
        if other and runs[r] and runs[other[0]]:
            pairs.append((runs[r][0], runs[other[0]][0]))
    pairs = pairs[:8]
    model.eval()
    cos_pre = {n: [] for n in ACTIVE}
    cos_post = {n: [] for n in ACTIVE}
    cos_fused, gaps, entropies = [], [], []
    with torch.no_grad():
        for i, j in pairs:
            aux = []
            for k in (i, j):
                fid_str, frame, groups, motion = train_data[k]
                forward_out(torch, model, frame, groups, motion)
                aux.append({n: (model.last_aux["pre"][n].clone(),
                                model.last_aux["post"][n].clone())
                            for n in ACTIVE})
                aux[-1]["fused"] = model.last_aux["fused"].clone()
            for n in ACTIVE:
                cos_pre[n].append(cos_flat(aux[0][n][0], aux[1][n][0]))
                cos_post[n].append(cos_flat(aux[0][n][1], aux[1][n][1]))
            cos_fused.append(cos_flat(aux[0]["fused"], aux[1]["fused"]))
            fmap = aux[0]["fused"][0].abs().mean(0).flatten()
            p = torch.softmax(fmap / (fmap.mean() + 1e-9), 0)
            entropies.append(float(
                -(p * (p + 1e-12).log()).sum() / np.log(len(p))))
    # 8장면 overfit probe (복제본, 본모델 불변)
    model.last_aux = {}
    probe = build_model(torch, layer_inject=model.layer_inject)
    probe.load_state_dict(model.state_dict())
    probe.train()
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3,
                            weight_decay=1e-4, foreach=False)
    sel = [train_data[i] for i, _ in pairs] or train_data[:8]
    first = last = None
    for step in range(150):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for fid_str, frame, groups, motion in sel:
            l, _ = loss_of(torch, probe, frame, groups, motion)
            (l / len(sel)).backward()
            tot += float(l) / len(sel)
        opt.step()
        if step == 0:
            first = tot
        last = tot
    # gradient 비율·far gap은 zero-init 출력층 때문에 초기화 시점엔
    # 구조상 0이라, overfit probe 학습 후 probe 모델에서 측정한다.
    probe.eval()
    with torch.no_grad():
        for i, j in pairs:
            fid_str, frame, groups, motion = train_data[i]
            _, _, g2, m2 = train_data[j]
            far_groups = dict(groups)
            for _n in ACTIVE:
                far_groups[_n] = g2[_n]
            _, hl_ok = loss_of(torch, probe, frame, groups, motion)
            _, hl_far = loss_of(torch, probe, frame, far_groups, m2)
            gaps.append(float(hl_far - hl_ok))
    probe.train()
    probe.zero_grad(set_to_none=True)
    fid_str, frame, groups, motion = train_data[pairs[0][0]]
    loss, _ = loss_of(torch, probe, frame, groups, motion)
    loss.backward()
    def gnorm(params):
        t = 0.0
        for p in params:
            if p.grad is not None:
                t += float(p.grad.pow(2).sum())
        return t ** 0.5
    base_g = gnorm(probe.unet.e1.parameters()) + 1e-9
    grad_ratio = {n: round(gnorm(probe.encoders[n].parameters()) / base_g, 5)
                  for n in ACTIVE}
    del probe
    torch.cuda.empty_cache()
    diag = {
        "pairs": len(pairs),
        "cosine_pre": {n: round(float(np.mean(v)), 5)
                       for n, v in cos_pre.items()},
        "cosine_post": {n: round(float(np.mean(v)), 5)
                        for n, v in cos_post.items()},
        "adapter_fused_cosine": round(float(np.mean(cos_fused)), 5),
        "branch_grad_ratio": grad_ratio,
        "attention_entropy_proxy": round(float(np.mean(entropies)), 5),
        "far_shuffle_hole_gap": round(float(np.mean(gaps)), 5),
        "overfit8_loss_first": round(first, 5),
        "overfit8_loss_last": round(last, 5),
        "overfit8_drop_pct": round(100.0 * (first - last) / first, 2),
    }
    diag["cosine_gate_pass"] = bool(
        max(list(diag["cosine_post"].values())
            + [diag["adapter_fused_cosine"]]) < 0.99)
    return diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--layer-inject", choices=["on", "off"], required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--inj-cap", type=float, default=0.25)
    ap.add_argument("--branches", choices=["geo", "geo_prev"],
                    default="geo")
    ap.add_argument("--self-rollout", action="store_true")
    args = ap.parse_args()
    global ACTIVE, INJ_CAP
    ACTIVE = ["geometry"] if args.branches == "geo" else \
        ["geometry", "prev_hint"]
    INJ_CAP = args.inj_cap
    import torch
    import f2_experiment as F2
    import f_list_experiment as F
    from ceff_contrastive_experiment import adapter_groups, hinge_stats
    os.makedirs(args.outdir, exist_ok=True)
    F2.OUT = args.outdir
    sets = F.frame_sets()
    ids = {k: [F.fid(r, i) for r, i in v] for k, v in sets.items()}
    base_model = F2.load_model(torch, 5,
                               "/mnt/data/f-list-20261230/out/base768.pt")

    def groups_for(fid_str, frame, prev_img, prev_frame, prev_idx):
        return adapter_groups("f2_adapter", fid_str, frame, prev_img,
                              prev_frame, prev_idx, base_model, torch)

    def build(id_list):
        data = []
        for fid_str in id_list:
            run, idx = fid_str.rsplit("_frame_", 1)
            idx = int(idx)
            frame = F.load_frame(fid_str, "768")
            p = F.prev_of(run, idx)
            if p is None:
                groups, motion = groups_for(fid_str, frame, None, None,
                                            None)
            else:
                prev_frame = F.load_frame(F.fid(run, p), "768")
                prev_img = F.predict(torch, base_model, prev_frame,
                                     "base768")
                groups, motion = groups_for(fid_str, frame, prev_img,
                                            prev_frame, p)
            data.append((fid_str, frame, groups, motion))
        return data

    train_data = build(ids["train"])
    _prev_cache = {}
    def refresh_selfroll(model):
        """자기 생성 화면으로 prev_hint 재구성 (disp50 롤아웃 분포 일치)."""
        model.eval()
        order = sorted(range(len(train_data)),
                       key=lambda i: train_data[i][0])
        chain = {}
        with torch.no_grad():
            for i in order:
                fid_str, frame, groups, motion = train_data[i]
                run, idx = fid_str.rsplit("_frame_", 1); idx = int(idx)
                p = F.prev_of(run, idx)
                if p is None:
                    g2, m2 = groups_for(fid_str, frame, None, None, None)
                else:
                    if (run, p) not in _prev_cache:
                        _prev_cache[(run, p)] = F.load_frame(
                            F.fid(run, p), "768")
                    pf = _prev_cache[(run, p)]
                    prev_img = chain.get(run)
                    if prev_img is None or prev_img[1] != p:
                        pg, pm = groups_for(F.fid(run, p), pf,
                                            None, None, None)
                        prev_img = (predict_img(torch, model, pf, pg, pm)[0], p)
                    g2, m2 = groups_for(fid_str, frame, prev_img[0], pf, p)
                train_data[i] = (fid_str, frame, g2, m2)
                img, _ = predict_img(torch, model, frame, g2, m2)
                chain[run] = (img, idx)
        model.train()
        print("SELFROLL_REFRESH", len(train_data), flush=True)
    val_data = build(ids["val"])
    print("F2_REDO_CONFIG", {"arm": args.arm,
                             "layer_inject": args.layer_inject,
                             "steps": args.steps, "hole_nointerp": True,
                             "dense_residual": "e1+e2",
                             "branch_dropout": 0.25,
                             "active_branches": ACTIVE,
                             "inj_cap_eff": INJ_CAP,
                             "self_rollout": bool(args.self_rollout),
                             "train_n": len(train_data),
                             "val_n": len(val_data)}, flush=True)

    def loss_fn(frame, groups, motion, drop=()):
        return loss_of(torch, model, frame, groups, motion, drop)

    diag = None
    for attempt in range(3):
        torch.manual_seed(attempt)
        model = build_model(torch, layer_inject=args.layer_inject == "on")
        diag = diagnostics(torch, model, train_data, loss_fn)
        diag["attempt"] = attempt
        print("DIAGNOSTICS", json.dumps(diag), flush=True)
        if diag["cosine_gate_pass"]:
            break
        print("COSINE_GATE_FAIL reinit", attempt, flush=True)
    json.dump(diag, open(os.path.join(args.outdir,
                                      f"{args.arm}_diagnostics.json"),
                         "w"), ensure_ascii=False, indent=1)
    if not diag["cosine_gate_pass"]:
        print("BLOCKED cosine>=0.99 after 3 attempts; no main training",
              flush=True)
        sys.exit(44)

    # far shuffle 후보: 다른 run 인덱스
    runs_of = [d[0].rsplit("_frame_", 1)[0] for d in train_data]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,
                                                       T_max=args.steps)
    rng = np.random.default_rng(0)
    best, best_state, hist = -1, None, []
    gaps, hole_gaps, hinges = [], [], []
    inj_ratios, inj_eff_ratios, inj_eff2_ratios = [], [], []
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        sel = rng.integers(0, len(train_data), 2)
        opt.zero_grad(set_to_none=True)
        step_losses = []
        for j in sel:
            fid_str, frame, groups, motion = train_data[j]
            drop = tuple(n for n in ACTIVE if rng.random() < 0.25)
            if len(drop) == len(ACTIVE):
                drop = drop[:1]
            correct, hl_ok = loss_fn(frame, groups, motion, drop)
            far = [k for k in range(len(train_data))
                   if runs_of[k] != runs_of[j]]
            k = int(far[rng.integers(0, len(far))]) if far else \
                (j + 1) % len(train_data)
            _, _, groups2, motion2 = train_data[k]
            shuffled_groups = dict(groups)
            _shuf = "prev_hint" if "prev_hint" in ACTIVE else "geometry"
            shuffled_groups[_shuf] = groups2[_shuf]
            shuffled, hl_far = loss_fn(frame, shuffled_groups, motion2,
                                       drop)
            total, gap, hinge = hinge_stats(correct, shuffled)
            gaps.append(float(gap))
            hole_gaps.append(float(hl_far - hl_ok))
            hinges.append(float(hinge > 0))
            (total / len(sel)).backward()
            step_losses.append(float(correct))
            if "inj_rms_ratio_e1" in model.last_aux:
                inj_ratios.append(model.last_aux["inj_rms_ratio_e1"])
                inj_eff_ratios.append(model.last_aux["inj_eff_ratio_e1"])
                inj_eff2_ratios.append(model.last_aux["inj_eff_ratio_e2"])
        opt.step()
        sched.step()
        if args.self_rollout and step % 250 == 0 and step < args.steps:
            refresh_selfroll(model)
        if step % 500 == 0 or step == args.steps:
            model.eval()
            vals, hls = [], []
            for fid_str, frame, groups, motion in val_data:
                img, raw = predict_img(torch, model, frame, groups, motion)
                vals.append(F.metrics(img, frame["gt"])["ssim_gt"])
                hls.append(hole_metrics(img, frame)["hole_l1"])
            model.train()
            v = float(np.mean(vals))
            hist.append({"step": step,
                         "loss": round(float(np.mean(step_losses)), 5),
                         "val_ssim768": round(v, 4),
                         "val_hole_l1": round(float(np.mean(hls)), 5),
                         "gap_recent": round(float(np.mean(gaps[-200:])), 5),
                         "hole_gap_recent": round(
                             float(np.mean(hole_gaps[-200:])), 5)})
            print(args.arm, hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k2: t.detach().cpu().clone()
                              for k2, t in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    torch.save(model.state_dict(),
               os.path.join(args.outdir, f"{args.arm}.pt"))
    train_info = {"steps": args.steps, "val_best_ssim768": round(best, 4),
                  "hist": hist, "groups": GROUP_CH, "contrastive": True,
                  "margin": 0.01, "weight": 1.0,
                  "gap_last200": round(float(np.mean(gaps[-200:])), 5),
                  "hole_gap_last200": round(
                      float(np.mean(hole_gaps[-200:])), 5),
                  "hinge_active_last200": round(float(np.mean(hinges[-200:])),
                                                4),
                  "inj_rms_ratio_e1_mean": round(
                      float(np.mean(inj_ratios)), 5) if inj_ratios else None,
                  "inj_eff_ratio_e1_mean": round(
                      float(np.mean(inj_eff_ratios)), 5)
                      if inj_eff_ratios else None,
                  "inj_eff_ratio_e1_max": round(
                      float(np.max(inj_eff_ratios)), 5)
                      if inj_eff_ratios else None,
                  "inj_eff_ratio_e2_mean": round(
                      float(np.mean(inj_eff2_ratios)), 5)
                      if inj_eff2_ratios else None,
                  "inj_cap_eff": INJ_CAP, "active_branches": ACTIVE,
                  "self_rollout": bool(args.self_rollout),
                  "gate_e1": float(model.gate_e1),
                  "gate_e2": float(model.gate_e2),
                  "train_sec": round(time.time() - t0, 1)}
    if args.skip_eval:
        print(json.dumps({"train": train_info, "diagnostics": diag}))
        return

    # 대표15 (raw 분리 포함)
    erows, eimgs, eraw = [], [], []
    eval_cache = []
    for fid_str in ids["eval15"]:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        p = F.prev_of(run, idx)
        if p is None:
            groups, motion = groups_for(fid_str, frame, None, None, None)
        else:
            prev_frame = F.load_frame(F.fid(run, p), "768")
            prev_img = F.predict(torch, base_model, prev_frame, "base768")
            groups, motion = groups_for(fid_str, frame, prev_img,
                                        prev_frame, p)
        eval_cache.append((fid_str, frame, groups, motion))
        img, raw = predict_img(torch, model, frame, groups, motion)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(F2.boundary_mae(img, frame), 3)
        m.update(hole_metrics(img, frame))
        m["raw_ssim_gt"] = F.metrics(raw, frame["gt"])["ssim_gt"]
        m["raw_hole_l1"] = hole_metrics(raw, frame)["hole_l1"]
        erows.append({"id": fid_str, **m})
        eimgs.append(img)
        eraw.append(raw)

    # 표시50 롤아웃 캐시 + 대조군
    cached, prev_img, prev_frame, prev_idx = [], None, None, None
    for fid_str in ids["disp50"]:
        frame = F.load_frame(fid_str, "768")
        groups, motion = groups_for(fid_str, frame, prev_img, prev_frame,
                                    prev_idx)
        cached.append((fid_str, frame, groups, motion))
        prev_img, _ = predict_img(torch, model, frame, groups, motion)
        prev_frame = frame
        prev_idx = int(fid_str.rsplit("_frame_", 1)[1])
    far_src = [c for c in eval_cache
               if not c[0].startswith("town10")] or eval_cache

    def sequence(mode="fusion", branch=None):
        rows, imgs = [], []
        for n, (fid_str, frame, groups, motion) in enumerate(cached):
            g2 = dict(groups)
            mot = motion
            src_a = far_src[n % len(far_src)]
            src_b = far_src[(n + 3) % len(far_src)]
            if mode == "remove":
                for g in ([branch] if branch else list(ACTIVE)):
                    g2[g] = np.zeros_like(groups[g])
            elif mode == "far_shuffle":
                for g in ([branch] if branch else list(ACTIVE)):
                    g2[g] = (src_a if g == "geometry" else src_b)[2][g]
                if branch in (None, "prev_hint"):
                    mot = src_b[3]
            elif mode == "counterfactual":
                # 일관된 다른 장면 조건 전부 (geometry+prev_hint+motion)
                for g in ACTIVE:
                    g2[g] = src_a[2][g]
                mot = src_a[3]
            img, raw = predict_img(torch, model, frame, g2, mot)
            m = F.metrics(img, frame["gt"])
            m["boundary_mae"] = round(F2.boundary_mae(img, frame), 3)
            m.update(hole_metrics(img, frame))
            m["raw_ssim_gt"] = F.metrics(raw, frame["gt"])["ssim_gt"]
            m["raw_hole_l1"] = hole_metrics(raw, frame)["hole_l1"]
            rows.append({"id": fid_str, "n": n, **m})
            imgs.append(img)
        return rows, imgs

    def agg(rows):
        s = F2.summarize(rows)
        for key in ("hole_l1", "boundary_l1", "observed_l1",
                    "raw_ssim_gt", "raw_hole_l1"):
            vals = [r[key] for r in rows if r.get(key) is not None]
            s[key] = round(float(np.mean(vals)), 5) if vals else None
        return s

    drows, dimgs = sequence()
    controls = {}
    for branch in tuple(ACTIVE) + (None,):
        name = branch or "all"
        controls[name] = {}
        for mode in ("remove", "far_shuffle"):
            r, _ = sequence(mode, branch)
            controls[name][mode] = agg(r)
    r, _ = sequence("counterfactual")
    controls["counterfactual_all"] = agg(r)
    fusion_agg = agg(drows)
    evidence = {}
    for name in tuple(ACTIVE) + ("all",):
        c = controls[name]
        evidence[name] = bool(
            fusion_agg["ssim"] > c["remove"]["ssim"]
            and fusion_agg["ssim"] > c["far_shuffle"]["ssim"]
            and fusion_agg["hole_l1"] < c["remove"]["hole_l1"]
            and fusion_agg["hole_l1"] < c["far_shuffle"]["hole_l1"])
    contact, video = F2.media(args.arm, eimgs, ids["eval15"], dimgs,
                              ids["disp50"])
    eval_agg, disp_agg = agg(erows), fusion_agg
    summary = {
        "arm": args.arm, "layer_inject": args.layer_inject,
        "design": "f2_injection dense_residual e1+e2 xy LN->centering->xy "
                  "branch_dropout0.25 hole_nointerp inj_cap_eff=%s "
                  "active=%s self_rollout=%s" % (INJ_CAP, ACTIVE,
                                                 bool(args.self_rollout)),
        "resolution": "768x432 supervision/eval (not native 1920, "
                      "main 8GB labelled limit)",
        "diagnostics": diag, "train": train_info,
        "eval15": eval_agg, "disp50": disp_agg,
        "disp50_bg_motion": F2.bg_motion(dimgs, ids["disp50"]),
        "controls_disp50": controls,
        "input_use_evidence": evidence,
        "gate": GATE,
        "gate_pass": bool(eval_agg["ssim"] >= GATE["rep15"]
                          and eval_agg["edge_f1"] >= GATE["edge_min"]
                          and disp_agg["ssim"] >= GATE["disp50"]),
        "contact": contact, "video": video,
        "eval15_rows": erows, "disp50_rows": drows,
    }
    json.dump(summary, open(os.path.join(args.outdir,
                                         f"{args.arm}_summary.json"), "w"),
              ensure_ascii=False, indent=1)
    print("ARM_DONE", args.arm, eval_agg, disp_agg,
          summary["disp50_bg_motion"], "evidence", evidence,
          "gate_pass", summary["gate_pass"], flush=True)
    for name, c in controls.items():
        print("CONTROL", name,
              {k: (v["ssim"], v["hole_l1"]) for k, v in c.items()}
              if isinstance(c, dict) and "remove" in c
              else (c["ssim"], c["hole_l1"]), flush=True)


if __name__ == "__main__":
    main()
