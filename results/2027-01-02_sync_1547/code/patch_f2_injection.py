#!/usr/bin/env python3
"""F2 injection follow-up: copy f2_redo -> f2_injection with cap/branches/self-rollout."""
import pathlib, hashlib
src = pathlib.Path.home() / "carla-work/f2_redo_experiment.py"
dst = pathlib.Path.home() / "carla-work/f2_injection_experiment.py"
s = src.read_text()

def rep(old, new, n=1):
    global s
    assert s.count(old) >= n, f"NOT FOUND: {old[:120]}"
    s = s.replace(old, new, n)

rep('"""메인 F2 redo (2027-01-02 시작, Lee 큐 조건 반영).',
    '"""메인 F2 injection 후속 (2027-01-02, Lee 지시 05:16/11:04 큐 1순위).\n'
    '조건: injection RMS sweep/cap(effective gate*inj/hidden 상한, raw도 기록),\n'
    'prev_hint 제거(geometry-only) 팔과 prev_hint 자기 롤아웃 학습 팔 분리,\n'
    'geometry-only dense residual, 구멍 보간 제거, 층 주입 ON/OFF,\n'
    'branch remove/far-shuffle/counterfactual, 토큰 cosine 게이트>=0.99 금지.\n'
    '원본 F2 redo 설계:\n')
rep('GROUP_CH = {"geometry": 5, "prev_hint": 4}',
    'GROUP_CH = {"geometry": 5, "prev_hint": 4}\n'
    'ACTIVE = ["geometry", "prev_hint"]  # main()에서 --branches로 설정\n'
    'INJ_CAP = None  # effective injection RMS/hidden RMS 상한')
rep('def build_model(torch, layer_inject=True):',
    'def build_model(torch, layer_inject=True, active=None, inj_cap=None):\n'
    '    active = list(active or ACTIVE)\n'
    '    inj_cap = INJ_CAP if inj_cap is None else inj_cap')
rep('''            self.encoders = nn.ModuleDict(
                {n: enc(c) for n, c in GROUP_CH.items()})
            self.branch_ln = nn.ModuleDict(
                {n: nn.LayerNorm(32) for n in GROUP_CH})''',
    '''            self.active = active
            self.inj_cap = inj_cap
            self.encoders = nn.ModuleDict(
                {n: enc(GROUP_CH[n]) for n in active})
            self.branch_ln = nn.ModuleDict(
                {n: nn.LayerNorm(32) for n in active})''')
rep('self.fuse = nn.Conv2d(32 * 3, 32, 1)',
    'self.fuse = nn.Conv2d(32 * (1 + len(active)), 32, 1)')
rep('            for name in GROUP_CH:\n                pre, post = self.branch_feat(name, group_inputs[name])',
    '            for name in self.active:\n                pre, post = self.branch_feat(name, group_inputs[name])')
rep('''            self.last_aux = {"pre": pres, "fused": fused,
                             "post": {n: feats[i + 1] for i, n
                                      in enumerate(GROUP_CH)}}''',
    '''            self.last_aux = {"pre": pres, "fused": fused,
                             "post": {n: feats[i + 1] for i, n
                                      in enumerate(self.active)}}''')
# injection cap e1
rep('''                self.last_aux["inj_rms_ratio_e1"] = float(
                    (inj1.detach().pow(2).mean().sqrt()
                     / (e1.detach().pow(2).mean().sqrt() + 1e-9)))
                e1 = e1 + self.gate_e1 * inj1''',
    '''                raw1 = float(inj1.detach().pow(2).mean().sqrt()
                             / (e1.detach().pow(2).mean().sqrt() + 1e-9))
                eff1 = abs(float(self.gate_e1.detach())) * raw1
                scale1 = 1.0
                if self.inj_cap and eff1 > self.inj_cap:
                    scale1 = self.inj_cap / (eff1 + 1e-9)
                self.last_aux["inj_rms_ratio_e1"] = raw1
                self.last_aux["inj_eff_ratio_e1"] = eff1 * scale1
                e1 = e1 + self.gate_e1 * scale1 * inj1''')
rep('''                self.last_aux["inj_rms_ratio_e2"] = float(
                    (inj2.detach().pow(2).mean().sqrt()
                     / (e2.detach().pow(2).mean().sqrt() + 1e-9)))
                e2 = e2 + self.gate_e2 * inj2''',
    '''                raw2 = float(inj2.detach().pow(2).mean().sqrt()
                             / (e2.detach().pow(2).mean().sqrt() + 1e-9))
                eff2 = abs(float(self.gate_e2.detach())) * raw2
                scale2 = 1.0
                if self.inj_cap and eff2 > self.inj_cap:
                    scale2 = self.inj_cap / (eff2 + 1e-9)
                self.last_aux["inj_rms_ratio_e2"] = raw2
                self.last_aux["inj_eff_ratio_e2"] = eff2 * scale2
                e2 = e2 + self.gate_e2 * scale2 * inj2''')
# diagnostics: active branches only
rep('    cos_pre = {n: [] for n in GROUP_CH}\n    cos_post = {n: [] for n in GROUP_CH}',
    '    cos_pre = {n: [] for n in ACTIVE}\n    cos_post = {n: [] for n in ACTIVE}')
rep('''                aux.append({n: (model.last_aux["pre"][n].clone(),
                                model.last_aux["post"][n].clone())
                            for n in GROUP_CH})''',
    '''                aux.append({n: (model.last_aux["pre"][n].clone(),
                                model.last_aux["post"][n].clone())
                            for n in ACTIVE})''')
rep('            for n in GROUP_CH:\n                cos_pre[n].append',
    '            for n in ACTIVE:\n                cos_pre[n].append')
rep('''            far_groups = dict(groups)
            far_groups["prev_hint"] = g2["prev_hint"]''',
    '''            far_groups = dict(groups)
            for _n in ACTIVE:
                far_groups[_n] = g2[_n]''')
rep('''    grad_ratio = {n: round(gnorm(probe.encoders[n].parameters()) / base_g, 5)
                  for n in GROUP_CH}''',
    '''    grad_ratio = {n: round(gnorm(probe.encoders[n].parameters()) / base_g, 5)
                  for n in ACTIVE}''')
# args
rep('''    ap.add_argument("--skip-eval", action="store_true")''',
    '''    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--inj-cap", type=float, default=0.25)
    ap.add_argument("--branches", choices=["geo", "geo_prev"],
                    default="geo")
    ap.add_argument("--self-rollout", action="store_true")''')
rep('''    args = ap.parse_args()''',
    '''    args = ap.parse_args()
    global ACTIVE, INJ_CAP
    ACTIVE = ["geometry"] if args.branches == "geo" else \\
        ["geometry", "prev_hint"]
    INJ_CAP = args.inj_cap''')
# config print
rep('''                             "branch_dropout": 0.25,''',
    '''                             "branch_dropout": 0.25,
                             "active_branches": ACTIVE,
                             "inj_cap_eff": INJ_CAP,
                             "self_rollout": bool(args.self_rollout),''')
# self-rollout refresh helper + prev cache: insert before train_data build usage
rep('''    train_data = build(ids["train"])''',
    '''    train_data = build(ids["train"])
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
        print("SELFROLL_REFRESH", len(train_data), flush=True)''')
# training loop: dropout/contrastive over ACTIVE, refresh, eff ratios
rep('''            drop = tuple(n for n in GROUP_CH if rng.random() < 0.25)
            if len(drop) == len(GROUP_CH):''',
    '''            drop = tuple(n for n in ACTIVE if rng.random() < 0.25)
            if len(drop) == len(ACTIVE):''')
rep('''            shuffled_groups = dict(groups)
            shuffled_groups["prev_hint"] = groups2["prev_hint"]''',
    '''            shuffled_groups = dict(groups)
            _shuf = "prev_hint" if "prev_hint" in ACTIVE else "geometry"
            shuffled_groups[_shuf] = groups2[_shuf]''')
rep('''    inj_ratios = []''',
    '''    inj_ratios, inj_eff_ratios, inj_eff2_ratios = [], [], []''')
rep('''            if "inj_rms_ratio_e1" in model.last_aux:
                inj_ratios.append(model.last_aux["inj_rms_ratio_e1"])''',
    '''            if "inj_rms_ratio_e1" in model.last_aux:
                inj_ratios.append(model.last_aux["inj_rms_ratio_e1"])
                inj_eff_ratios.append(model.last_aux["inj_eff_ratio_e1"])
                inj_eff2_ratios.append(model.last_aux["inj_eff_ratio_e2"])''')
rep('''        opt.step()
        sched.step()''',
    '''        opt.step()
        sched.step()
        if args.self_rollout and step % 250 == 0 and step < args.steps:
            refresh_selfroll(model)''')
rep('''                  "inj_rms_ratio_e1_mean": round(
                      float(np.mean(inj_ratios)), 5) if inj_ratios else None,''',
    '''                  "inj_rms_ratio_e1_mean": round(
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
                  "self_rollout": bool(args.self_rollout),''')
# controls over ACTIVE
rep('''            if mode == "remove":
                for g in ([branch] if branch else list(GROUP_CH)):''',
    '''            if mode == "remove":
                for g in ([branch] if branch else list(ACTIVE)):''')
rep('''            elif mode == "far_shuffle":
                for g in ([branch] if branch else list(GROUP_CH)):''',
    '''            elif mode == "far_shuffle":
                for g in ([branch] if branch else list(ACTIVE)):''')
rep('''                for g in GROUP_CH:
                    g2[g] = src_a[2][g]''',
    '''                for g in ACTIVE:
                    g2[g] = src_a[2][g]''')
rep('''    for branch in ("geometry", "prev_hint", None):''',
    '''    for branch in tuple(ACTIVE) + (None,):''')
rep('''    for name in ("geometry", "prev_hint", "all"):''',
    '''    for name in tuple(ACTIVE) + ("all",):''')
rep('''        "design": "f2_redo dense_residual e1+e2 xy LN->centering->xy "
                  "branch_dropout0.25 hole_nointerp",''',
    '''        "design": "f2_injection dense_residual e1+e2 xy LN->centering->xy "
                  "branch_dropout0.25 hole_nointerp inj_cap_eff=%s "
                  "active=%s self_rollout=%s" % (INJ_CAP, ACTIVE,
                                                 bool(args.self_rollout)),''')
dst.write_text(s)
print(dst, hashlib.sha256(s.encode()).hexdigest(), len(s))
