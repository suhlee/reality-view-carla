import pathlib, re
src = pathlib.Path('/mnt/hdd/suhlee/o2-parts-20270101/o2_parts.py').read_text()
s = src
def rep(old, new, cnt=1):
    global s
    assert old in s, old[:120]
    s = s.replace(old, new, cnt)

rep('BRANCHES = ["raw", "geometry", "pose", "register"]',
    'BRANCHES = ["raw", "geometry", "pose", "register", "time"]\nRGB_WEIGHT = 0.25  # X channel restriction axis: 0 / 0.25(low) / 1.0(existing)\nGEOM_WEIGHT = 2.0  # geometry dense strong (post-projection, LayerNorm-proof)\nDIAG_BLOCKED = "BLOCKED: aligned 3-diagnostic cache absent (no READY_3DIAG_ALIGNED); diagnostic arm not run, no partial/substitute data"')
rep('TOKEN_COUNTS = {"raw": 4 * TOK_CAM, "geometry": 4 * TOK_CAM + 288, "pose": 16, "register": 8}',
    'TOKEN_COUNTS = {"raw": 4 * TOK_CAM, "geometry": 4 * TOK_CAM + 288, "pose": 16, "register": 8, "time": 288}')
rep('''            "plan": np.asarray(mm["plan"][src], np.float32),''',
    '''            "plan": np.asarray(mm["plan"][src], np.float32),
            "temporal": np.asarray(mm["temporal"][src], np.float32),''')
# modality/null size 4->5, time encoder
rep('self.modality = nn.Parameter(torch.zeros(4, 1, 128))','self.modality = nn.Parameter(torch.zeros(5, 1, 128))')
rep('self.null_tok = nn.Parameter(torch.zeros(4, 1, 128))','self.null_tok = nn.Parameter(torch.zeros(5, 1, 128))')
rep('''            self.register_norm = nn.LayerNorm(128)''',
    '''            self.register_norm = nn.LayerNorm(128)
            # Time branch (X): frame register is register branch above;
            # flow proxy from temporal cache (prev_hole/hole-change/
            # base-change channels) -> dense map tokens.
            self.time_cnn = down_cnn(5, (32, 64, 128))
            self.time_proj = nn.Conv2d(128, 128, 1)
            self.time_norm = nn.LayerNorm(128)
            self.film_norm = nn.LayerNorm(128)''')
rep('''            out["register"] = reg + 0.1 * (self.modality[3]
                                           + self.time_embed)
            return out''',
    '''            out["register"] = reg + 0.1 * (self.modality[3]
                                           + self.time_embed)
            # Time/flow tokens: content LayerNorm -> centering -> xy
            tf = self.time_proj(self.time_cnn(bt["temporal"].float()))
            tt = self.map_tokens(tf, 4, content_only=True)
            tt = self.time_norm(tt)
            tt = tt - tt.mean(dim=1, keepdim=True)
            out["time"] = tt + self.xy_mlp(self.xy_map)[None] \\
                + 0.1 * (self.modality[4] + self.time_embed)
            return out

        def geometry_dense(self, bt):
            """Dense geometry map aligned to FLUX image-token grid.
            geom_cnn output is 27x48 for 384x216 weak input, exactly
            the 768x432/16 image token grid (row-major). No spatial
            centering (Q15 dense-FiLM centering lowered score)."""
            feat = self._geom_map_feat(bt)  # B,128,27,48
            t = feat.flatten(2).transpose(1, 2)  # B,1296,128
            return self.film_norm(t)''')
# AdapterState film
rep('''        self.enabled = False''','''        self.enabled = False
        self.film = None        # dense geometry tokens B,1296,128''')
# SpatialAdapter film proj + delta
rep('''            self.sites = nn.ModuleList(
                [CrossInject() for _ in range(n_sites)])''',
    '''            self.sites = nn.ModuleList(
                [CrossInject() for _ in range(n_sites)])
            # Dense geometry FiLM (X, lessons G2): per-image-token
            # scale/shift from aligned geometry map; zero-init so
            # step 0 == frozen FLUX. Applied at middle sites only.
            self.film = nn.Linear(128, 2 * flux_dim)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

        def film_delta(self, hid, film_tok):
            dtype = hid.dtype
            ss = self.film(film_tok.float())
            scale, shift = ss.chunk(2, dim=-1)
            delta = shift + torch.tanh(scale) * 0.1 * hid.float()
            with torch.no_grad():
                d_rms = delta.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                x_rms = hid.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                self.last_film_rms_ratio = float((d_rms / (x_rms + 1e-6)).mean())
                cap = (0.15 * x_rms / (d_rms + 1e-6)).clamp(max=1.0)
            return (delta * cap).to(dtype)''')
# hooks: add film at middle sites (1 and 4)
s = s.replace('hid + site(hid, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens)',
              'hid + site(hid, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens) + (adapter.film_delta(hid, state.film) if (state.film is not None and site_idx in (1, 4)) else 0)')
s = s.replace('img + site(img, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens)',
              'img + site(img, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens) + (adapter.film_delta(img, state.film) if (state.film is not None and site_idx in (1, 4)) else 0)')
assert 'film_delta(hid' in s and 'film_delta(img' in s
# assemble_tokens: per-branch projection + channel weights; return tokens only (compat)
rep('''        parts.append(t)
    return adapter.project(torch.cat(parts, dim=1))''',
    '''        parts.append(t)
    # X channel restriction applied AFTER projection+LayerNorm,
    # otherwise LayerNorm would renormalise the scale away.
    weights = {"raw": RGB_WEIGHT, "register": RGB_WEIGHT,
               "geometry": GEOM_WEIGHT, "pose": 1.0, "time": 1.0}
    proj = [adapter.project(p) * weights[name]
            for p, name in zip(parts, BRANCHES)]
    return torch.cat(proj, dim=1)''')
# assemble_sites returns film too
rep('''    full = assemble_tokens(branch_model, adapter, bt, drop=drop,
                           override=override, drop_mask=drop_mask)
    if PARTS_MODE not in ("condsep", "both"):
        return full, [full] * 6''',
    '''    full = assemble_tokens(branch_model, adapter, bt, drop=drop,
                           override=override, drop_mask=drop_mask)
    # Dense geometry FiLM tokens; geometry remove/drop closes it,
    # geometry shuffle is handled by caller via film_override.
    film = branch_model.geometry_dense(bt) * GEOM_WEIGHT
    if "geometry" in drop:
        film = film * 0.0
    elif drop_mask is not None and "geometry" in drop_mask:
        film = film * (1 - drop_mask["geometry"].float().view(-1, 1, 1))
    if PARTS_MODE not in ("condsep", "both"):
        return full, [full] * 6, film''')
rep('''        sites.append(torch.cat(
            [full[:, bounds[n][0]:bounds[n][1]] for n in names], dim=1))
    return full, sites''',
    '''        sites.append(torch.cat(
            [full[:, bounds[n][0]:bounds[n][1]] for n in names], dim=1))
    return full, sites, film''')
# pretrain diagnostics: geometry cosine remediation + extra metrics
rep('''    toks = branch_model.branch_tokens(bt)
    toks_far = branch_model.branch_tokens(bt_far)
    diag = {}''',
    '''    # X geometry-token strengthening: target cosine <=0.95.
    # Remediation (lessons G4/V2): strengthen base-RGB channels of
    # geometry CNN first conv x2 per attempt (max 3), re-measure.
    # >=0.99 after remediation = main training banned (caller abort).
    attempts = []
    for att in range(4):
        t0_ = branch_model.branch_tokens(bt)["geometry"].float()
        t1_ = branch_model.branch_tokens(bt_far)["geometry"].float()
        cos_g = float(F.cosine_similarity(t0_, t1_, dim=-1).mean().detach())
        attempts.append({"attempt": att, "cosine_geometry": cos_g,
                         "base_rgb_channel_scale_cum": float(2 ** att)})
        print("GEOM_COSINE_ATTEMPT", attempts[-1], flush=True)
        if cos_g <= 0.95 or att == 3:
            break
        with torch.no_grad():
            branch_model.geom_cnn[0].weight[:, 5:8] *= 2.0
    toks = branch_model.branch_tokens(bt)
    toks_far = branch_model.branch_tokens(bt_far)
    diag = {"geometry_cosine_attempts": attempts,
            "geometry_cosine_target_le_0.95": bool(attempts[-1]["cosine_geometry"] <= 0.95),
            "diagnostic_arm": DIAG_BLOCKED,
            "rgb_weight": RGB_WEIGHT, "geom_weight": GEOM_WEIGHT}''')
rep('''    diag["grad_raw"] = gnorm(raw_names); diag["grad_geometry"] = gnorm(geom_names); diag["grad_register"] = gnorm(("register",)); diag["grad_pose"] = gnorm(("pose",)); diag["grad_pose"] = gnorm(("pose",))''',
    '''    diag["grad_raw"] = gnorm(raw_names); diag["grad_geometry"] = gnorm(geom_names); diag["grad_register"] = gnorm(("register",)); diag["grad_pose"] = gnorm(("pose",)); diag["grad_time"] = gnorm(("time",))
    diag["grad_ratio_geometry_over_raw"] = (diag["grad_geometry"] / diag["grad_raw"]) if diag["grad_raw"] > 0 else None
    diag["grad_note"] = "rgb_weight=0 arm: raw/register gradient 0 by design (channel closed), not a collapse"''')
rep('''    diag["overfit8_loss_first"] = losses[0]; diag["overfit8_loss_last"] = losses[-1]''',
    '''    diag["overfit8_loss_first"] = losses[0]; diag["overfit8_loss_last"] = losses[-1]
    diag["overfit8_reduction_frac"] = float((losses[0] - losses[-1]) / max(losses[0], 1e-9))
    # attention entropy proxy (token self-attention, pretrain);
    # true site entropy+normalised value logged during training.
    with torch.no_grad():
        z = assemble_tokens(branch_model, adapter, bt).float()
        pr = torch.softmax(z @ z.transpose(-1, -2) / (z.shape[-1] ** 0.5), dim=-1)
        ent = float((-(pr.clamp_min(1e-9).log() * pr).sum(-1)).mean())
        diag["attention_entropy_proxy"] = ent
        diag["attention_entropy_proxy_normalised"] = ent / float(np.log(z.shape[1]))''')
# train: unpack film, set state.film, clear, entropy normalised + film rms
rep('''            tokens, site_tokens = assemble_sites(
                branch_model, adapter, bt, drop_mask=drop_mask)''',
    '''            tokens, site_tokens, film_tok = assemble_sites(
                branch_model, adapter, bt, drop_mask=drop_mask)''')
rep('''            state.tokens = site_tokens if LAYER_MODE == "on" else None
            state.txt_len = emb["prompt_embeds"].shape[1]''',
    '''            state.tokens = site_tokens if LAYER_MODE == "on" else None
            state.film = film_tok if LAYER_MODE == "on" else None
            state.txt_len = emb["prompt_embeds"].shape[1]''')
rep('''            (total_loss / args.accum).backward()
            state.enabled = False
            state.tokens = None''',
    '''            (total_loss / args.accum).backward()
            state.enabled = False
            state.tokens = None
            state.film = None''')
rep('''                   "attn_entropy_sites": [round(float(getattr(site, "last_attn_entropy", 0.0)), 4) for site in adapter.sites],''',
    '''                   "attn_entropy_sites": [round(float(getattr(site, "last_attn_entropy", 0.0)), 4) for site in adapter.sites],
                   "attn_entropy_normalised_sites": [round(float(getattr(site, "last_attn_entropy", 0.0)) / float(np.log(sum(TOKEN_COUNTS.values()))), 4) for site in adapter.sites],
                   "film_rms_ratio": round(float(getattr(adapter, "last_film_rms_ratio", 0.0)), 5),''')
# eval generate_arm: film + shuffle film
rep('''                full_tok, site_tokens = assemble_sites(
                    branch_model, adapter, bt, drop=drop,
                    override=override)
                state.tokens = site_tokens if LAYER_MODE == "on" else None''',
    '''                full_tok, site_tokens, film_tok = assemble_sites(
                    branch_model, adapter, bt, drop=drop,
                    override=override)
                if "geometry" in shuffle:
                    film_tok = branch_model.geometry_dense(bt_h) * GEOM_WEIGHT
                state.tokens = site_tokens if LAYER_MODE == "on" else None
                state.film = film_tok if LAYER_MODE == "on" else None''')
s = s.replace('''            finally:
                state.enabled = False
                state.tokens = None''','''            finally:
                state.enabled = False
                state.tokens = None
                state.film = None''')
s = s.replace('''                emb = embeds[weather_key(pids[i])]
                state.enabled = False
                state.tokens = None''','''                emb = embeds[weather_key(pids[i])]
                state.enabled = False
                state.tokens = None
                state.film = None''')
# args rgb/geom weight
rep('''    ap.add_argument("--layer", default="on", choices=["on", "off"])''',
    '''    ap.add_argument("--layer", default="on", choices=["on", "off"])
    ap.add_argument("--rgb-weight", type=float, default=0.25,
                    help="X RGB channel weight axis: 0 / 0.25 low / 1.0 existing")
    ap.add_argument("--geom-weight", type=float, default=2.0)''')
rep('''    global PARTS_MODE, LAYER_MODE
    PARTS_MODE, LAYER_MODE = args.parts, args.layer
    print("PARTS", PARTS_MODE, "LAYER", LAYER_MODE, flush=True)''',
    '''    global PARTS_MODE, LAYER_MODE, RGB_WEIGHT, GEOM_WEIGHT
    PARTS_MODE, LAYER_MODE = args.parts, args.layer
    RGB_WEIGHT, GEOM_WEIGHT = args.rgb_weight, args.geom_weight
    print("X_REINFORCE parts", PARTS_MODE, "layer", LAYER_MODE,
          "rgb_weight", RGB_WEIGHT, "geom_weight", GEOM_WEIGHT,
          "branches", BRANCHES, "diag", DIAG_BLOCKED, flush=True)
    print("LESSONS_CHECKPOINT G1 token-collapse diag gate cos>=0.99 ban, geom<=0.95 target; "
          "G2 adapter-not-read dense FiLM+raw-eval; G3 feather dilution raw/hole/boundary metrics; "
          "G4 geom zero-init base-RGB channel check; G5 entropy normalised log; "
          "G6/G7 diag 3-cache BLOCKED no partial; G8 CARLA driver not used; "
          "fusion>remove AND >far-shuffle only evidence; prev generator-start only; "
          "observed fixed hole+boundary only; ego separate; layer ON/OFF both; 768 cache not native1920",
          flush=True)''')
# abort includes time
rep('bad = [n for n in ("raw", "geometry", "register")','bad = [n for n in ("raw", "geometry", "register", "time")')
# eval arms extra branch controls
rep('''        ("prev_shuffle", dict(prev_mode="shuffle", sigma=0.3, **common)),
    ]''',
    '''        ("prev_shuffle", dict(prev_mode="shuffle", sigma=0.3, **common)),
        ("remove_raw", dict(prev_mode="warp", sigma=0.3, drop=("raw",), **common)),
        ("shuffle_raw", dict(prev_mode="warp", sigma=0.3, shuffle=("raw",), **common)),
        ("remove_pose", dict(prev_mode="warp", sigma=0.3, drop=("pose",), **common)),
        ("shuffle_pose", dict(prev_mode="warp", sigma=0.3, shuffle=("pose",), **common)),
        ("remove_time", dict(prev_mode="warp", sigma=0.3, drop=("time",), **common)),
        ("shuffle_time", dict(prev_mode="warp", sigma=0.3, shuffle=("time",), **common)),
    ]''')
# raw arms capture + summary
rep('''    final_imgs = {"eval15": {}, "disp50": {}}''',
    '''    final_imgs = {"eval15": {}, "disp50": {}}
    raw_imgs = {"eval15": {}, "disp50": {}}''')
rep('''            final_imgs[set_name][arm] = finals''',
    '''            final_imgs[set_name][arm] = finals
            raw_imgs[set_name][arm] = {i: apply_ego(raws[i].copy()) for i in idxs}''')
rep('''    ev = summary["arms"]["eval15"]''',
    '''    # Raw generation evaluation (pre-feather, ego separate): feather
    # composite must not be the only basis for input-use evidence.
    summary["raw_arms"] = {}
    for set_name in ("eval15", "disp50"):
        idxs = idx[set_name]
        summary["raw_arms"][set_name] = {}
        for arm, imgs in raw_imgs[set_name].items():
            rows = [metrics(imgs[i], np.asarray(mm["gt"][i]),
                            np.asarray(mm["hole"][i])) for i in idxs]
            summary["raw_arms"][set_name][arm] = aggregate(rows)
            print("RAW", set_name, arm, summary["raw_arms"][set_name][arm], flush=True)
    summary["x_design"] = {
        "rgb_weight": RGB_WEIGHT, "geom_weight": GEOM_WEIGHT,
        "rgb_axis": "0 closed / 0.25 low local+register / 1.0 existing; dedicated fisheye RGB encoder kept, channel restricted post-projection",
        "geometry": "dense strong: depth+output-aligned geometry tokens x2 + dense FiLM scale/shift at middle sites (27x48 aligned), condsep geometry middle sites only",
        "pose": "global pose tokens", "time": "frame register (per-camera) + temporal/flow-proxy branch",
        "diagnostic_arm": DIAG_BLOCKED,
        "prev": "generator start/hint only, never adapter",
        "composite": "observed fixed, hole+boundary feather48_a30, ego Model3 separate; raw pre-feather metrics in raw_arms",
        "layer_mode": LAYER_MODE, "parts_mode": PARTS_MODE,
        "gate_eval15_ssim_target": 0.6888,
        "lessons_checkpoint": "G1-G8 checkpoint printed at start (LESSONS_CHECKPOINT) and in runner log",
    }
    ev = summary["arms"]["eval15"]''')
rep('"probe": "O2 prev-screen reinsertion (warp+noise generator start) + FLUX parallel raw+geometry+pose",',
    '"probe": "X reinforce (WanDrive channel restriction): geometry dense strong + pose global + time register/flow + RGB low-weight axis; based on O2 parts both",')
pathlib.Path('/mnt/hdd/suhlee/x-reinforce-20270101').mkdir(parents=True, exist_ok=True)
out = pathlib.Path('/mnt/hdd/suhlee/x-reinforce-20270101/x_reinforce.py')
out.write_text(s)
print('written', out, len(s))
