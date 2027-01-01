#!/usr/bin/env python3
"""Build c2_experiment.py from b_parallel_experiment.py (C2 = C position-loss
+ unobserved separation + many-info separate branches, main 2027-01-01)."""
import pathlib, hashlib
src = pathlib.Path.home() / "carla-work/b_parallel_experiment.py"
dst = pathlib.Path.home() / "carla-work/c2_experiment.py"
s = src.read_text()

def rep(old, new, n=1):
    global s
    assert s.count(old) >= n, f"pattern not found: {old[:120]!r} count={s.count(old)}"
    s = s.replace(old, new, n)

# --- header / identity ---
rep('"""C position-loss rerun, ego separate + surroundings only (main, 2027-01-01).',
    '"""C2: C position-loss + unobserved separation + many-info (main, 2027-01-01).')
rep('OUT = "/mnt/data/c-posloss-ego-20270101"', 'OUT = "/mnt/data/c2-20270101"')
rep('GROUPS = ["raw", "geometry", "pose"]  # B parallel: raw+geometry+pose separate branches',
    'GROUPS = ["raw", "geometry", "pose"]  # C2: raw+geometry+time/pose separate branches; semantic diag arm only (blocked, no aligned cache)')

# --- geometry masks: observed + hole + height + distance(logrange) + canny ---
rep("""        masks = np.concatenate([
            np.asarray(Image.fromarray((weight * 255).astype(np.uint8))
                       .resize((lat_w, lat_h)), np.float32)[None] / 255.0,
            np.asarray(Image.fromarray(
                (np.clip(height, -1, 3) * 42 + 127).astype(np.uint8))
                .resize((lat_w, lat_h)), np.float32)[None] / 255.0,
            canny], axis=0)""",
    """        def _rs(a, lo, hi):
            a = np.clip((a - lo) / (hi - lo), 0, 1)
            return np.asarray(Image.fromarray((a * 255).astype(np.uint8))
                              .resize((lat_w, lat_h)), np.float32)[None] / 255.0
        # C2 geometry dense input: observed mask + hole mask + height +
        # distance (log range) + canny, output-view aligned.
        masks = np.concatenate([_rs(weight, 0, 1), _rs(1.0 - weight, 0, 1),
                                _rs(height, -1, 3), _rs(logrange, -2, 3),
                                canny], axis=0)""")
rep("self.geo_lat = nn.Sequential(conv_block(7, 128, 2),",
    "self.geo_lat = nn.Sequential(conv_block(9, 128, 2),  # bev_lat4 + masks5")

# --- branch token centering/LN (token-collapse prevention, all branches) ---
rep("""            self.geo_ln = nn.LayerNorm(D)""",
    """            self.geo_ln = nn.LayerNorm(D)
            self.branch_ln = nn.ModuleDict({g: nn.LayerNorm(D) for g in GROUPS})
            self.center_tokens = True  # diagnostics toggles for before/after""")
rep("""                gl_tok = self._tokens(gl[None], 1, 2, self.geo_lat_pos) + \\
                    self._grid_feat(gl.shape[1], gl.shape[2])[None]
                gl_tok = self.geo_ln(gl_tok - gl_tok.mean(dim=1, keepdim=True))""",
    """                # lessons checklist order: content tokens only
                # LayerNorm -> centering -> xy/pos/group embeddings.
                content = gl.reshape(gl.shape[0], -1).transpose(0, 1)[None]  # 1,HW,D
                content = self.geo_ln(content)
                content = content - content.mean(dim=1, keepdim=True)
                gl_tok = content + self.geo_lat_pos[None] + \\
                    self._grid_feat(gl.shape[1], gl.shape[2])[None] + \\
                    self.group_emb.weight[1] + self.sub_emb.weight[2]""")
rep("""                ptok = self.pose_branch(torch.stack(feats))[None]
                groups["pose"] = ptok + self.group_emb.weight[2] + self.sub_emb.weight[4]
            return groups""",
    """                ptok = self.pose_branch(torch.stack(feats))[None]
                groups["pose"] = ptok + self.group_emb.weight[2] + self.sub_emb.weight[4]
            if self.center_tokens:
                # Remove the shared mean component that made correct vs
                # far-shuffle tokens ~identical in B/C diagnostics
                # (cosine 0.997-1.0); content-only LN -> centering.
                for g in list(groups):
                    if groups[g].shape[1] > 1:
                        t = self.branch_ln[g](groups[g])
                        groups[g] = t - t.mean(dim=1, keepdim=True)
            return groups""")

# --- diagnostics: branch-token cosine before/after centering, ratios, gap ---
rep("""    cos={}
    for name,shuffle in [("raw",("raw",)),("geometry",("geometry",)),("pose",("pose",)),("all",tuple(GROUPS))]:
        vals=[]
        for idx in idxs:
            a,_=flat(idx); b,_=flat(idx,shuffle=shuffle); vals.append(float((a*b).sum()))
        cos[f"correct_vs_far_shuffle_{name}_cosine"]=round(float(np.mean(vals)),4)""",
    """    cos={}
    for name,shuffle in [("raw",("raw",)),("geometry",("geometry",)),("pose",("pose",)),("all",tuple(GROUPS))]:
        vals=[]
        for idx in idxs:
            a,_=flat(idx); b,_=flat(idx,shuffle=shuffle); vals.append(float((a*b).sum()))
        cos[f"adapter_output_correct_vs_far_shuffle_{name}_cosine"]=round(float(np.mean(vals)),4)
    # Branch-token cosine (the token-collapse gate): aligned tokens of the
    # correct scene vs a far scene, before/after centering.
    import torch as _t
    def branch_toks(idx, center):
        adapter.center_tokens = center
        with _t.no_grad(), _t.autocast("cuda", dtype=_t.float16):
            s = to_cuda_sample(data.sample({g: idx for g in GROUPS}))
            groups = adapter.branch_tokens(s, set())
        adapter.center_tokens = True
        return {g: groups[g].float().detach().cpu() for g in GROUPS}
    for center, tag in [(False, "before_centering"), (True, "after_centering")]:
        for g in GROUPS:
            vals = []
            for idx in idxs:
                neg = hard_negative(data, idx, rng, True)
                a = branch_toks(idx, center)[g][0]
                b = branch_toks(neg, center)[g][0]
                vals.append(float(_t.nn.functional.cosine_similarity(a, b, dim=-1).mean()))
            cos[f"branch_token_{g}_cosine_{tag}"] = round(float(np.mean(vals)), 4)""")
rep("""    return {"scenes":idxs,**cos,"attention_entropy":diag.get("attention_entropy"),""",
    """    kv_len = 3120 + 1296 + 5
    ent = diag.get("attention_entropy")
    return {"scenes":idxs,**cos,"attention_entropy":ent,
            "attention_entropy_normalized": (round(ent / float(np.log(kv_len)), 4) if ent else None),
            "branch_gradient_ratios_vs_raw_dino": {
                k: (round(v / grads["raw_dino"], 4) if grads.get("raw_dino") else None)
                for k, v in grads.items()},
            "far_shuffle_gap_l1_first": round(gaps[0], 6),""")

# --- train: diag gate + position loss restored + labels ---
rep("""    diagnostics = None
    if args.steps > 10:
        diagnostics = adapter_diagnostics(data, adapter, train_idx, np.random.default_rng(7))
        print("B_PARALLEL_DIAGNOSTICS " + json.dumps(diagnostics), flush=True)
        import torch as _td; _td.cuda.empty_cache()""",
    """    diagnostics = None
    if args.steps > 10 or getattr(args, "diag_only", False):
        diagnostics = adapter_diagnostics(data, adapter, train_idx, np.random.default_rng(7))
        print("C2_DIAGNOSTICS " + json.dumps(diagnostics), flush=True)
        os.makedirs(args.out, exist_ok=True)
        json.dump(diagnostics, open(os.path.join(args.out, "diagnostics.json"), "w"),
                  ensure_ascii=False, indent=2)
        import torch as _td; _td.cuda.empty_cache()
        blocked = {k: v for k, v in diagnostics.items()
                   if k.startswith("branch_token_") and k.endswith("after_centering")
                   and v is not None and v >= 0.99}
        if blocked:
            print("C2_TOKEN_COLLAPSE_BLOCKED cosine>=0.99 " +
                  json.dumps(blocked), flush=True)
            raise SystemExit(44)
        print("C2_TOKEN_GATE_PASS branch_token_cosine_after_centering<0.99",
              flush=True)
        if getattr(args, "diag_only", False):
            return diagnostics""")
rep('print(f"B parallel raw+geometry+pose layer_inject={args.layer_inject} width={args.width} adapter_params="',
    'print(f"C2 posloss+unobserved-sep raw+geometry+time/pose layer_inject={args.layer_inject} width={args.width} adapter_params="')
rep("""        hole_lat, _pw = f_masks(data, idx, args.width)
        # observed fixed, hole/boundary generation; ego surroundings only
        pos_w_np = (0.25 + 0.75 * hole_lat) * ego_latent_weight(args.width)""",
    """        hole_lat, pos_w_c = f_masks(data, idx, args.width)
        # C position loss (1+18*lane+9*canny; sem_tag missing -> canny-only)
        # x hole/boundary emphasis x ego-surroundings-only. Observed fixed.
        pos_w_np = pos_w_c * (0.25 + 0.75 * hole_lat) * ego_latent_weight(args.width)""")
rep('"arm": f"b_parallel_raw_geometry_pose_layer{args.layer_inject}"',
    '"arm": f"c2_posloss_unobserved_raw_geometry_pose_layer{args.layer_inject}"')
rep('''                       "hole/boundary-weighted MSE, hole+boundary gated residuals, "''',
    '''                       "C position-loss (1+18lane+9canny, sem_tag missing->canny) "
                       "x hole/boundary-weighted MSE, hole+boundary gated residuals, "''')
rep('"branches": "raw+geometry+pose separate; temporal/diagnostic removed; pose global tokens"',
    '"branches": "raw fisheye DINOv2+RGB CNN / geometry dense residual (output-aligned projected RGB+observed/hole masks+height+distance, xy+LN+centering, baseRGB+farInfoNCE0.5, no aux) / time+pose global tokens separate; semantic+instance+actor-box diagnostic arm only, BLOCKED no aligned cache for this dataset"')
rep('"adapter_delivery": "patch xy/camera ray/camera offset/yaw sin-cos/ego pose "',
    '"gate": "rep15>=0.5589 (C 0.5489+0.01), edge retention>=80%, disp50 no drop; fusion>remove and >far-shuffle only counts as input-use evidence",\n        "adapter_delivery": "patch xy/camera ray/camera offset/yaw sin-cos/ego pose "')

# --- eval: nofix control, semantic diag blocked, hole/boundary + raw metrics ---
rep("""            elif args.mode not in ("fusion", "perturb_pose"):
                raise ValueError(args.mode)""",
    """            elif args.mode not in ("fusion", "perturb_pose", "nofix"):
                raise ValueError(args.mode)""")
rep("""                down, mid, context, _ = adapter(s, dropped, scale=0.6)
                hole_lat, _pw = f_masks(data, idx, args.width)
                down, mid = gate_hole(down, mid, hole_lat)""",
    """                down, mid, context, _ = adapter(s, dropped, scale=0.6)
                hole_lat, _pw = f_masks(data, idx, args.width)
                if args.mode != "nofix":  # observed-fix ON: hole/boundary only
                    down, mid = gate_hole(down, mid, hole_lat)""")
rep("""            img768 = np.asarray(Image.fromarray(img).resize((768, 432))).astype(np.float32)
            import f_list_experiment as FL
            try:
                fr = FL.load_frame(pid)
                alpha = np.clip(fr["alpha"].astype(np.float32), 0, 1)[..., None]
                img768 = np.clip(alpha * fr["inp"].astype(np.float32) + (1 - alpha) * img768, 0, 255)
            except FileNotFoundError:
                pass""",
    """            img768 = np.asarray(Image.fromarray(img).resize((768, 432))).astype(np.float32)
            raw768 = img768.copy()  # raw generated, before observed-fix composite
            import f_list_experiment as FL
            fr = None
            try:
                fr = FL.load_frame(pid)
                if args.mode != "nofix":  # observed-fix OFF control skips copy
                    alpha = np.clip(fr["alpha"].astype(np.float32), 0, 1)[..., None]
                    img768 = np.clip(alpha * fr["inp"].astype(np.float32) + (1 - alpha) * img768, 0, 255)
            except FileNotFoundError:
                pass""")
rep("""            rows.append({"id": pid, "split": p["split"], "map": p["map"],
                         "weather": p["weather"],
                         "after": {**image_metrics(img768, gt, bev),
                                   "infer_s": infer_s[pid],
                                   "image_std": round(float(img.std()), 2)}})""",
    """            hole_m = {}
            if fr is not None and "hole" in fr:
                hm = fr["hole"].astype(bool)
                if hm.shape != gt.shape[:2]:
                    hm = np.asarray(Image.fromarray((hm * 255).astype(np.uint8))
                                    .resize((768, 432))) > 127
                pad = np.pad(hm, 2)
                dil = np.zeros_like(hm); ero = np.ones_like(hm)
                for dy in range(5):
                    for dx in range(5):
                        dil |= pad[dy:dy + hm.shape[0], dx:dx + hm.shape[1]]
                        ero &= pad[dy:dy + hm.shape[0], dx:dx + hm.shape[1]]
                bnd = dil & ~ero
                diff = np.abs(img768.astype(float) - gt.astype(float)).mean(-1)
                for nm, m in [("hole", hm), ("boundary", bnd), ("observed", ~hm)]:
                    hole_m[f"{nm}_mae"] = round(float(diff[m].mean()), 3) if m.any() else None
                hole_m["hole_frac"] = round(float(hm.mean()), 4)
            rows.append({"id": pid, "split": p["split"], "map": p["map"],
                         "weather": p["weather"],
                         "after": {**image_metrics(img768, gt, bev),
                                   "raw_ssim_gt": image_metrics(
                                       np.clip(raw768, 0, 255).astype(np.uint8),
                                       gt, bev)["ssim_gt"],
                                   **hole_m,
                                   "infer_s": infer_s[pid],
                                   "image_std": round(float(img.std()), 2)}})""")
rep("""               "hist_corr": mean("hist_corr_gt"),""",
    """               "hist_corr": mean("hist_corr_gt"),
               "raw_ssim": mean("raw_ssim_gt"),
               "hole_mae": (round(float(np.mean([r["after"]["hole_mae"] for r in rows
                            if r["after"].get("hole_mae") is not None])), 3)
                            if any(r["after"].get("hole_mae") is not None for r in rows) else None),
               "boundary_mae": (round(float(np.mean([r["after"]["boundary_mae"] for r in rows
                            if r["after"].get("boundary_mae") is not None])), 3)
                            if any(r["after"].get("boundary_mae") is not None for r in rows) else None),""")

# --- media labels ---
s = s.replace('"B parallel raw+geometry+pose"', '"C2 posloss+unobserved raw+geometry+pose"')
s = s.replace('"contact_b_parallel.jpg"', '"contact_c2.jpg"')
s = s.replace('"gt_vs_b_parallel.mp4"', '"gt_vs_c2.mp4"')

# --- CLI: diag-only + semantic diag blocked entry ---
rep('''    tr.add_argument("--out", required=True)''',
    '''    tr.add_argument("--out", required=True)
    tr.add_argument("--diag-only", action="store_true")''')
rep('''    sub.add_parser("prep")''',
    '''    sub.add_parser("prep")
    sub.add_parser("semantic-diag")''')
rep("""    if args.cmd == "prep":
        prep_cache()""",
    """    if args.cmd == "prep":
        prep_cache()
    elif args.cmd == "semantic-diag":
        need = [os.path.join(CACHE, f) for f in
                ("semantic.npy", "instance.npy", "actor_box.json")]
        missing = [p for p in need if not os.path.exists(p)]
        if missing:
            print("C2_SEMANTIC_DIAG_BLOCKED no aligned semantic/instance/"
                  "actor-box cache for this dataset; missing=" +
                  ",".join(missing) +
                  " (diagnostic arm only, main C2 unaffected)", flush=True)
            raise SystemExit(3)
        print("semantic diag cache present; arm not implemented in C2 v1")""")

dst.write_text(s)
print(dst, len(s), hashlib.sha256(s.encode()).hexdigest())
