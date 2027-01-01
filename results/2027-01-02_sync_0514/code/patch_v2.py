import pathlib
src=pathlib.Path('/mnt/hdd/suhlee/v-orv-probe-20261231/v2_raw_geometry_experiment.py').read_text()
def rep(a,b,n=1):
    global src
    assert src.count(a)>=n,(a[:80],src.count(a))
    src=src.replace(a,b,n)
rep('OUT = os.path.join(BASE, "v2_raw_geometry")','OUT = "/mnt/hdd/suhlee/v2-reinforce-20270101/out"')
rep('''def final_comp(mm, i, resid):''','''def final_comp(mm, i, resid, alpha_max=0.30, raw_only=False):''')
rep('''    raw = np.clip(base.astype(np.float32) + r768 * 127.5, 0, 255)''','''    raw = np.clip(base.astype(np.float32) + r768 * 127.5, 0, 255)
    if raw_only:
        return np.clip(np.round(raw),0,255).astype(np.uint8)''')
rep('alpha = np.clip(dm / 48.0, 0, 1) * 0.30  # feather48_a30 (probe3/V2 main)','alpha = np.clip(dm / 48.0, 0, 1) * alpha_max  # feather48, alpha axis')
# self prev storage
rep('''    probe3_resid = np.load(os.path.join(BASE, "v2_prev_frame", "probe3_resid.npy"), mmap_mode="r")''','''    probe3_resid = np.load(os.path.join(BASE, "v2_prev_frame", "probe3_resid.npy"), mmap_mode="r")
    SELF_PREV = {}  # Self-Forcing: own generated rollout residuals by frame idx''')
rep('''                r = (np.asarray(probe3_resid[src], np.float32)
                     if src >= 0 else np.zeros((3, P.H, P.W), np.float32))
            srcs.append(src)
            if flips[j]:
                r = r[:, :, ::-1]
            rows.append(np.ascontiguousarray(r))
        return torch.as_tensor(np.stack(rows), device="cuda"), srcs

    def prev_for''','''                if src in SELF_PREV:
                    r = np.asarray(SELF_PREV[src], np.float32)
                else:
                    r = (np.asarray(probe3_resid[src], np.float32)
                         if src >= 0 else np.zeros((3, P.H, P.W), np.float32))
            srcs.append(src)
            if flips[j]:
                r = r[:, :, ::-1]
            rows.append(np.ascontiguousarray(r))
        return torch.as_tensor(np.stack(rows), device="cuda"), srcs

    def prev_for''')
# geom conv base RGB init
rep('''                new.weight.zero_()
                new.weight[:, :5].copy_(old.weight)''','''                new.weight.zero_()
                new.weight[:, :5].copy_(old.weight)
                nn.init.normal_(new.weight[:, 5:], std=0.05)  # base RGB not zero-init (V lesson)''')
# geometry content-only centering
rep('''            map_tok = gf.flatten(2).transpose(1, 2) + m.xy_mlp(m.xy_map)[None] \\
                + m.modality[1] + m.time_embed
            geom_tok = torch.cat([self.cam_tokens(dep_f, bt, 1), map_tok], dim=1)
            # diagnostic combo order: LayerNorm -> token centering -> xy
            geom_tok = m.geom_norm(geom_tok)
            geom_tok = geom_tok - geom_tok.mean(dim=1, keepdim=True)
            geom_tok = geom_tok + m.xy_mlp(m.xy_geom_all)[None] \\
                + m.modality[1] + m.time_embed''','''            map_tok = gf.flatten(2).transpose(1, 2)  # content only
            dep_tok = dep_f.permute(0,1,3,4,2).reshape(b, 4*P.TOK_CAM, 128)  # content only
            geom_tok = torch.cat([dep_tok, map_tok], dim=1)
            # diagnostic combo order: content LayerNorm -> centering -> xy (0.1 scaled embeddings)
            geom_tok = m.geom_norm(geom_tok)
            geom_tok = geom_tok - geom_tok.mean(dim=1, keepdim=True)
            geom_tok = geom_tok + 0.1*(m.xy_mlp(m.xy_geom_all)[None] + m.modality[1] + m.time_embed)''')
# reinit geometry/depth encoders after init load
rep('''            print(f"init from {args.init}: {loaded} tensors", flush=True)
        return model''','''            print(f"init from {args.init}: {loaded} tensors", flush=True)
        # V lesson: learned geometry encoder collapse -> reinit depth/geometry encoders
        torch.manual_seed(1)
        for mod in [model.base.depth_cnn, model.base.depth_proj, model.base.geom_cnn, model.base.geom_proj]:
            for layer in mod.modules():
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
        print("geometry/depth encoders reinitialized (V lesson)", flush=True)
        return model''')
# arms
rep('''    ARMS = {
        "frame1": {"sites": ("e2", "e3", "e4", "d3", "d2"), "latest": False, "prev": "frame1"},
        "seg8": {"sites": ("e2", "e3", "e4", "d3", "d2"), "latest": False, "prev": "seg8"},
        "seg8_latest": {"sites": ("e2", "e3", "e4", "d3", "d2"), "latest": True, "prev": "seg8"},
    }''','''    ARMS = {
        "sf_on": {"sites": ("e2", "e3", "e4", "d3", "d2"), "latest": True, "prev": "seg8"},
        "sf_off": {"sites": (), "latest": True, "prev": "seg8"},
    }''')
rep('ap.add_argument("--arms", default="frame1,seg8,seg8_latest")','ap.add_argument("--arms", default="sf_on,sf_off")')
# sigma sweep schedule
rep('alpha = float(rng_aug.uniform(0.1, 0.6))','alpha = [0.1, 0.3, 0.5][len(schedule) % 3]  # prev noise sigma sweep')
# self-forcing rollout generation at half steps: insert at loop start
rep('''        for step in range(1, args.steps + 1):
            if step % 10 == 1: P.guard()''','''        for step in range(1, args.steps + 1):
            if step == args.steps // 2 + 1 and not SELF_PREV:
                # Self-Forcing: generate own rollout prev for train frames, use thereafter
                model.eval(); gen = {}
                with torch.no_grad():
                    for s0 in range(0, len(train_idx), 8):
                        batch = np.array(train_idx[s0:s0+8]); fl = np.zeros(len(batch), bool)
                        bt_g = make_bt(batch, fl)
                        pr_g, src_g = prev_for(cfg["prev"], batch, fl, "normal")
                        mot_g = [rel_motion(poses, int(i), src_g[k]) for k, i in enumerate(batch)]
                        pw_g, val_g = warp_prev(torch, pr_g, mot_g, fl)
                        tok_g = model.tokens_with_controls(bt_g)
                        lat_g = model.tokens_with_controls(make_bt(latest_idxs(batch), fl)) if cfg["latest"] else None
                        a_g = torch.full((len(batch),), 0.3, device="cuda")
                        eps_g = torch.randn_like(pw_g) * 0.5
                        z_g = 0.7 * pw_g + 0.3 * eps_g
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out_g = model(bt_g, tok_g, z_g, torch.zeros_like(a_g), a_g, prev_w=pw_g, valid=val_g, latest_tokens=lat_g)
                        for i_, r_ in zip(batch, out_g["residual"].float().cpu().numpy()):
                            gen[int(i_)] = r_
                SELF_PREV.update(gen); model.train()
                print(arm_name, "SELF_FORCING rollout prev generated", len(gen), flush=True)
            if step % 10 == 1: P.guard()''')
# predict_set comp options + pose perturb
rep('''        def predict_set(idxs, prev_mode="normal", alpha=0.3, warp=True,
                        use_4dgs=True, drop_branches=(), shuffle_branches=(),
                        sequential=False, latest_override=None):''','''        def predict_set(idxs, prev_mode="normal", alpha=0.3, warp=True,
                        use_4dgs=True, drop_branches=(), shuffle_branches=(),
                        sequential=False, latest_override=None, comp_alpha=0.30,
                        raw_only=False, pose_perturb_deg=0.0):''')
rep('''                    bt = make_bt(batch, flips)
                    if prev_mode == "remove":''','''                    bt = make_bt(batch, flips)
                    if pose_perturb_deg:
                        th = math.radians(pose_perturb_deg)
                        sy, cy = bt["cam_pose6"][:, :, 3].clone(), bt["cam_pose6"][:, :, 4].clone()
                        bt["cam_pose6"][:, :, 3] = sy * math.cos(th) + cy * math.sin(th)
                        bt["cam_pose6"][:, :, 4] = cy * math.cos(th) - sy * math.sin(th)
                        bt["ego_yaw"] = bt["ego_yaw"] + th
                    if prev_mode == "remove":''')
rep('preds[int(i)] = final_comp(mm, int(i), r_)','preds[int(i)] = final_comp(mm, int(i), r_, alpha_max=comp_alpha, raw_only=raw_only)')
# controls add raw/feather/pose/sigma
rep('''                    ("all_remove", {"drop_branches": model.branches}),
                    ("all_shuffle", {"shuffle_branches": model.branches})]''','''                    ("all_remove", {"drop_branches": model.branches}),
                    ("all_shuffle", {"shuffle_branches": model.branches}),
                    ("raw_generated", {"raw_only": True}),
                    ("feather_a50", {"comp_alpha": 0.50}),
                    ("feather_a100", {"comp_alpha": 1.00}),
                    ("pose_perturb10", {"pose_perturb_deg": 10.0}),
                    ("sigma01", {"alpha": 0.1}), ("sigma05", {"alpha": 0.5})]''')
# frame index drop for disp50 normal
rep('''                arm_summary["sets"][set_name][cname] = agg''','''                if set_name == "disp50" and cname == "normal":
                    ss = [r.get("ssim", r.get("ssim_gt", 0)) for r in rows]
                    agg["frame_ssim_first8"] = round(float(np.mean(ss[:8])), 4)
                    agg["frame_ssim_last8"] = round(float(np.mean(ss[-8:])), 4)
                    agg["frame_index_drop"] = round(float(np.mean(ss[:8]) - np.mean(ss[-8:])), 4)
                arm_summary["sets"][set_name][cname] = agg''')
# summary experiment label
rep('summary = {"experiment": "V2 raw+geometry+pose re-experiment:','summary = {"experiment": "V2 reinforcement Self-Forcing: own rollout prev retrain, sigma sweep 0.1/0.3/0.5, latest re-inject, flow/temporal loss, pose perturb control, raw-generated eval + feather alpha axis, geometry reinit+content centering; ')
pathlib.Path('/mnt/hdd/suhlee/v2-reinforce-20270101/v2_reinforce_experiment.py').write_text(src)
print('patched ok', len(src))
