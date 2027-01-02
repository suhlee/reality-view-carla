import pathlib
p = pathlib.Path.home()/"suhlee/o2-sem-dense-20270102/o2_sem_dense.py"
s = p.read_text()
def rep(old,new,cnt=1):
    global s
    assert s.count(old)>=cnt, f"NOT FOUND: {old[:140]!r} count={s.count(old)}"
    s=s.replace(old,new,cnt)

# ---------- diagnostics: semantic pos-mean estimation ----------
rep('''    toks = branch_model.branch_tokens(bt)
    toks_far = branch_model.branch_tokens(bt_far)
    diag = {"geometry_cosine_attempts": attempts,''',
'''    # Semantic collapse remediation: position-mean centering.
    sem_attempts = []
    with torch.no_grad():
        def _sem_cos():
            a = branch_model.branch_tokens(bt)["semantic"].float()
            b = branch_model.branch_tokens(bt_far)["semantic"].float()
            return float(F.cosine_similarity(a, b, dim=-1).mean())
        sem_attempts.append({"attempt": 0, "cosine_semantic": _sem_cos(),
                             "fix": "none"})
        if float(branch_model.sem_pos_mean_ready) < 0.5:
            contents = []
            for s0 in range(0, 64, 8):
                b64 = batch_tensors(torch, mm, dino_tok,
                                    train_idx[s0:s0 + 8])
                contents.append(
                    branch_model.semantic_content_pre(b64).float())
            branch_model.sem_pos_mean.copy_(
                torch.cat(contents, 0).mean(0, keepdim=True))
            branch_model.sem_pos_mean_ready.fill_(1.0)
            sem_attempts.append({
                "attempt": 1, "cosine_semantic": _sem_cos(),
                "fix": "position-mean centering from 64 train scenes "
                       "+ LayerNorm->centering->xy"})
        print("SEM_COSINE_ATTEMPTS", sem_attempts, flush=True)
    toks = branch_model.branch_tokens(bt)
    toks_far = branch_model.branch_tokens(bt_far)
    diag = {"geometry_cosine_attempts": attempts,
            "semantic_cosine_attempts": sem_attempts,
            "caps": {"sem_rms_cap": SEM_RMS_CAP,
                     "geom_rms_cap": GEOM_RMS_CAP,
                     "attn_rms_cap": ATTN_RMS_CAP,
                     "sem_dense_weight": SEM_DENSE_WEIGHT},''')

# adapter-output + dense cosine after per-branch loop
rep('''    # branch gradient: loss on projected tokens''',
'''    # Adapter-output cosine re-measure (projected tokens, correct
    # vs far-shuffle) + dense map cosine, separated by branch.
    with torch.no_grad():
        full = assemble_tokens(branch_model, adapter, bt).float()
        full_far = assemble_tokens(
            branch_model, adapter, bt,
            override={n: toks_far[n] for n in BRANCHES}).float()
        diag["adapter_output_cosine_all"] = float(
            F.cosine_similarity(full, full_far, dim=-1).mean())
        _pos = 0
        for _n in BRANCHES:
            _w = TOKEN_COUNTS[_n]
            diag[f"adapter_output_cosine_{_n}"] = float(
                F.cosine_similarity(full[:, _pos:_pos + _w],
                                    full_far[:, _pos:_pos + _w],
                                    dim=-1).mean())
            _pos += _w
        _d0 = branch_model.semantic_dense(bt).float()
        _d1 = branch_model.semantic_dense(bt_far).float()
        diag["cosine_semantic_dense"] = float(
            F.cosine_similarity(_d0, _d1, dim=-1).mean())
        diag["far_gap_semantic_dense"] = float((_d0 - _d1).abs().mean())
        _g0 = branch_model.geometry_dense(bt).float()
        _g1 = branch_model.geometry_dense(bt_far).float()
        diag["cosine_geometry_dense"] = float(
            F.cosine_similarity(_g0, _g1, dim=-1).mean())
        diag["far_gap_geometry_dense"] = float((_g0 - _g1).abs().mean())
    # branch gradient: loss on projected tokens''')

rep('''    diag["grad_note"] = "rgb_weight=0 arm: raw/register gradient 0 by design (channel closed), not a collapse"''',
'''    diag["grad_note"] = "rgb_weight=0 arm: raw/register gradient 0 by design (channel closed), not a collapse"
    diag["grad_ratio_semantic_over_geometry"] = (
        diag["grad_semantic"] / diag["grad_geometry"]
        if diag["grad_geometry"] > 0 else None)
    diag["grad_ratio_semantic_over_raw"] = (
        diag["grad_semantic"] / diag["grad_raw"]
        if diag["grad_raw"] > 0 else None)''')

rep('''    print("PRETRAIN_DIAGNOSTICS", json.dumps(diag), flush=True)''',
'''    diag["pose_cosine_note"] = ("pose rig near-constant across scenes; "
        "cosine ~1 by construction, excluded from >=0.99 abort, "
        "recorded only; content branches raw/geometry/register/time/"
        "semantic are gated")
    diag["gate_checks"] = {
        "cosine_le_0.95": {n: bool(diag.get(f"cosine_{n}", 9) <= 0.95)
                           for n in ("raw", "geometry", "register",
                                     "time", "semantic")},
        "cosine_ge_0.99_ban": {n: bool(diag.get(f"cosine_{n}", 0) >= 0.99)
                               for n in ("raw", "geometry", "register",
                                         "time", "semantic")},
        "entropy_norm_le_0.95": bool(
            diag.get("attention_entropy_proxy_normalised", 9) <= 0.95),
        "overfit8_reduction_ge_0.30": bool(
            diag.get("overfit8_reduction_frac", 0) >= 0.30),
        "far_gap_ge_0.005": {n: bool(diag.get(f"far_gap_{n}", 0) >= 0.005)
                             for n in BRANCHES},
        "grad_ratio_geometry_over_raw_0.2_5": bool(
            diag.get("grad_ratio_geometry_over_raw") is not None
            and 0.2 <= diag["grad_ratio_geometry_over_raw"] <= 5.0),
        "grad_ratio_semantic_over_geometry_0.2_5": bool(
            diag.get("grad_ratio_semantic_over_geometry") is not None
            and 0.2 <= diag["grad_ratio_semantic_over_geometry"] <= 5.0),
    }
    print("PRETRAIN_DIAGNOSTICS", json.dumps(diag), flush=True)''')

# ---------- train wiring ----------
rep('''            tokens, site_tokens, film_tok = assemble_sites(
                branch_model, adapter, bt, drop_mask=drop_mask)''',
'''            tokens, site_tokens, film_tok, sem_film_tok = assemble_sites(
                branch_model, adapter, bt, drop_mask=drop_mask)''')
rep('''            state.film = film_tok if LAYER_MODE == "on" else None
            state.txt_len''',
'''            state.film = film_tok if LAYER_MODE == "on" else None
            state.sem_film = sem_film_tok if LAYER_MODE == "on" else None
            state.txt_len''')
# bt_div add sem + semantic InfoNCE
rep('''                "base_small": torch.as_tensor(np.stack([
                    np.moveaxis(cv2.resize(
                        np.asarray(mm["base"][k]), (W, H),
                        interpolation=cv2.INTER_AREA).astype(np.float32)
                        / 127.5 - 1.0, -1, 0) for k in div_idx]),
                    device="cuda"),
            }''',
'''                "base_small": torch.as_tensor(np.stack([
                    np.moveaxis(cv2.resize(
                        np.asarray(mm["base"][k]), (W, H),
                        interpolation=cv2.INTER_AREA).astype(np.float32)
                        / 127.5 - 1.0, -1, 0) for k in div_idx]),
                    device="cuda"),
                "sem": torch.as_tensor(np.stack(
                    [np.asarray(mm["sem_idx"][k]) for k in div_idx]),
                    device="cuda"),
            }''')
rep('''            loss_infonce = torch.nn.functional.cross_entropy(logits, labels)
            total_loss = loss + 0.5 * loss_infonce''',
'''            loss_infonce = torch.nn.functional.cross_entropy(logits, labels)
            # Semantic far-scene InfoNCE 0.5 (collapse prevention,
            # same weight as geometry; labelled, not aux recon).
            emb_s = branch_model.semantic_global(bt_div)
            loss_infonce_sem = torch.nn.functional.cross_entropy(
                emb_s @ emb_s.T / 0.1, labels)
            total_loss = loss + 0.5 * loss_infonce + 0.5 * loss_infonce_sem''')
rep('''            state.enabled = False
            state.tokens = None
            state.film = None
            agg["loss"]''',
'''            state.enabled = False
            state.tokens = None
            state.film = None
            state.sem_film = None
            agg["loss"]''')
rep('''            agg["infonce"] = agg.get("infonce", 0.0) + float(loss_infonce.detach()) / args.accum''',
'''            agg["infonce"] = agg.get("infonce", 0.0) + float(loss_infonce.detach()) / args.accum
            agg["infonce_sem"] = agg.get("infonce_sem", 0.0) + float(loss_infonce_sem.detach()) / args.accum''')
rep('''                   "film_rms_ratio": round(float(getattr(adapter, "last_film_rms_ratio", 0.0)), 5),''',
'''                   "film_rms_ratio": round(float(getattr(adapter, "last_film_rms_ratio", 0.0)), 5),
                   "film_rms_ratio_post": round(float(getattr(adapter, "last_film_rms_ratio_post", 0.0)), 5),
                   "sem_film_rms_ratio_e1": round(float(adapter.last_sem_rms_ratio_by_site.get(1, 0.0)), 5),
                   "sem_film_rms_ratio_e2": round(float(adapter.last_sem_rms_ratio_by_site.get(4, 0.0)), 5),
                   "sem_film_rms_ratio_post_e1": round(float(adapter.last_sem_rms_ratio_post_by_site.get(1, 0.0)), 5),
                   "sem_film_rms_ratio_post_e2": round(float(adapter.last_sem_rms_ratio_post_by_site.get(4, 0.0)), 5),
                   "sem_rms_cap": SEM_RMS_CAP,
                   "infonce_sem_mean": round(agg.get("infonce_sem", 0.0) / n, 5),''')

# ---------- generate_arm wiring ----------
rep('''                 prev_mode="none", sigma=0.3, sequential=False,
                 prev_gen=None, warped_prev=None, prev_idx=None):''',
'''                 prev_mode="none", sigma=0.3, sequential=False,
                 prev_gen=None, warped_prev=None, prev_idx=None,
                 sem_dense_mode="on"):''')
rep('''                full_tok, site_tokens, film_tok = assemble_sites(
                    branch_model, adapter, bt, drop=drop,
                    override=override)
                if "geometry" in shuffle:
                    film_tok = branch_model.geometry_dense(bt_h) * GEOM_WEIGHT
                state.tokens = site_tokens if LAYER_MODE == "on" else None
                state.film = film_tok if LAYER_MODE == "on" else None''',
'''                full_tok, site_tokens, film_tok, sem_film_tok = assemble_sites(
                    branch_model, adapter, bt, drop=drop,
                    override=override, sem_dense_mode=sem_dense_mode)
                if "geometry" in shuffle:
                    film_tok = branch_model.geometry_dense(bt_h) * GEOM_WEIGHT
                if "semantic" in shuffle and sem_dense_mode != "off":
                    sem_film_tok = branch_model.semantic_dense(bt_h) * SEM_DENSE_WEIGHT
                state.tokens = site_tokens if LAYER_MODE == "on" else None
                state.film = film_tok if LAYER_MODE == "on" else None
                state.sem_film = sem_film_tok if LAYER_MODE == "on" else None''')
rep('''                state.enabled = False
                state.tokens = None
                state.film = None
                prompt_embeds = emb["prompt_embeds"]''',
'''                state.enabled = False
                state.tokens = None
                state.film = None
                state.sem_film = None
                prompt_embeds = emb["prompt_embeds"]''')
rep('''            finally:
                state.enabled = False
                state.tokens = None
                state.film = None''',
'''            finally:
                state.enabled = False
                state.tokens = None
                state.film = None
                state.sem_film = None''')

# ffmpeg absolute path
rep('["ffmpeg", "-y", "-framerate", "10", "-i",',
    '["/usr/bin/ffmpeg", "-y", "-framerate", "10", "-i",')

# ---------- main args ----------
rep('''    ap.add_argument("--geom-weight", type=float, default=2.0)''',
'''    ap.add_argument("--geom-weight", type=float, default=2.0)
    ap.add_argument("--sem-rms-cap", type=float, default=0.15,
                    help="semantic dense FiLM injection RMS/hidden cap")
    ap.add_argument("--geom-rms-cap", type=float, default=0.15)
    ap.add_argument("--attn-rms-cap", type=float, default=0.15)
    ap.add_argument("--sem-dense-weight", type=float, default=1.0)
    ap.add_argument("--smoke-sem-dense", action="store_true",
                    help="branch/adapter/diagnostics smoke, no FLUX")''')
rep('''    global PARTS_MODE, LAYER_MODE, RGB_WEIGHT, GEOM_WEIGHT, COMPOSITE_MODE
    PARTS_MODE, LAYER_MODE = args.parts, args.layer
    RGB_WEIGHT, GEOM_WEIGHT = args.rgb_weight, args.geom_weight
    COMPOSITE_MODE = args.composite''',
'''    global PARTS_MODE, LAYER_MODE, RGB_WEIGHT, GEOM_WEIGHT, COMPOSITE_MODE
    global SEM_RMS_CAP, GEOM_RMS_CAP, ATTN_RMS_CAP, SEM_DENSE_WEIGHT
    PARTS_MODE, LAYER_MODE = args.parts, args.layer
    RGB_WEIGHT, GEOM_WEIGHT = args.rgb_weight, args.geom_weight
    COMPOSITE_MODE = args.composite
    SEM_RMS_CAP, GEOM_RMS_CAP = args.sem_rms_cap, args.geom_rms_cap
    ATTN_RMS_CAP, SEM_DENSE_WEIGHT = args.attn_rms_cap, args.sem_dense_weight''')
rep('''    print("O3_PROBE unobserved-separation FLUX residual hole-only composite", COMPOSITE_MODE, "parts", PARTS_MODE, "layer", LAYER_MODE,
          "rgb_weight", RGB_WEIGHT, "geom_weight", GEOM_WEIGHT,
          "branches", BRANCHES, "diag", DIAG_BLOCKED, flush=True)''',
'''    print("O2_SEM_DENSE semantic dense FiLM channel re-experiment", COMPOSITE_MODE, "parts", PARTS_MODE, "layer", LAYER_MODE,
          "rgb_weight", RGB_WEIGHT, "geom_weight", GEOM_WEIGHT,
          "sem_rms_cap", SEM_RMS_CAP, "geom_rms_cap", GEOM_RMS_CAP,
          "attn_rms_cap", ATTN_RMS_CAP,
          "branches", BRANCHES, "diag", DIAG_BLOCKED, flush=True)
    print("SEM_DENSE_DESIGN semantic_completed+uncertainty dense FiLM "
          "separate head from geometry, learned spatial resampler to "
          "27x48 output token grid (not geometric projection, no "
          "output-view semantic cache/intrinsics in pcache), middle "
          "sites e1/e2, RMS cap sweep, pos-mean centering collapse "
          "fix, adapter-output cosine, sem_dense_off/only/remove/"
          "far-shuffle counterfactual separation", flush=True)''')

# smoke block after dry-run
rep('''        return
    if args.eval_only and not args.resume:''',
'''        return
    if args.smoke_sem_dense:
        import torch
        torch.manual_seed(args.seed)
        branch_model = build_branch_model(torch)
        adapter = build_adapter(torch, 3072)(6).cuda()
        diag = pretrain_diagnostics(torch, branch_model, adapter, mm,
                                    dino_tok, pids, idx["train"])
        bt = batch_tensors(torch, mm, dino_tok, idx["train"][:2])
        with torch.no_grad():
            dense = branch_model.semantic_dense(bt)
            hid = torch.randn(2, 1296, 3072, device="cuda",
                              dtype=torch.bfloat16)
            delta = adapter.sem_film_delta(hid, dense, 1)
            full, sites, film, sem_film = assemble_sites(
                branch_model, adapter, bt)
        print("SMOKE_OK dense", tuple(dense.shape),
              "finite", bool(torch.isfinite(dense).all()),
              "delta", tuple(delta.shape),
              "sem_film", tuple(sem_film.shape),
              "cosine_semantic", diag.get("cosine_semantic"),
              "cosine_semantic_dense", diag.get("cosine_semantic_dense"),
              "adapter_output_cosine_semantic",
              diag.get("adapter_output_cosine_semantic"),
              "gate_checks", json.dumps(diag.get("gate_checks")),
              flush=True)
        return
    if args.eval_only and not args.resume:''')

# abort gate includes semantic
rep('''    bad = [n for n in ("raw", "geometry", "register", "time")
           if diagnostics.get(f"cosine_{n}", 0) >= 0.99]''',
'''    bad = [n for n in ("raw", "geometry", "register", "time",
                       "semantic")
           if diagnostics.get(f"cosine_{n}", 0) >= 0.99]''')

# eval arms: dense separation
rep('''        ("shuffle_semantic", dict(prev_mode="none", sigma=0.3, shuffle=("semantic",), **common)),
    ]''',
'''        ("shuffle_semantic", dict(prev_mode="none", sigma=0.3, shuffle=("semantic",), **common)),
        ("sem_dense_off", dict(prev_mode="none", sigma=0.3, sem_dense_mode="off", **common)),
        ("sem_dense_only", dict(prev_mode="none", sigma=0.3, sem_dense_mode="only", **common)),
    ]''')

# ---------- summary labels ----------
rep('"probe": "O2 reinforce rerun (lessons): geometry dense x2+FiLM, RGB restriction axis, no-feather hole-only composite, hole L1/gap judgement; based on X/O2 parts both",',
    '"probe": "O2 semantic adapter-channel re-experiment (Lee 2027-01-02 09:01): semantic_completed+uncertainty dense FiLM forced channel separate from geometry dense, injection RMS cap sweep, pos-mean centering collapse fix, no prev hint, hole loss 1+9, no-feather hole-only, gate 0.6888, reduced 768x432 not native1920; based on O3 copy",')
rep('''            "pretrain_diagnostics": diagnostics,''',
'''            "pretrain_diagnostics": diagnostics,
            "sem_dense_design": "semantic_completed+uncertainty dedicated encoder -> pos-mean centred tokens -> learned spatial resampler (output-grid xy queries) -> 27x48 dense map -> separate sem_film FiLM head at middle sites e1/e2; NOT geometric projection (no output-view semantic cache/intrinsics in pcache); geometry dense separate head/cap; layer OFF = ctx tokens only, dense FiLM inactive (control)",
            "caps": {"sem_rms_cap": SEM_RMS_CAP,
                     "geom_rms_cap": GEOM_RMS_CAP,
                     "attn_rms_cap": ATTN_RMS_CAP,
                     "sem_dense_weight": SEM_DENSE_WEIGHT},
            "references": "O2 sem no_feather fusion(prev_warp) 0.6224 prev_none 0.6584 hole 24.328; O3 ON prev_none 0.6596 hole 22.1321 OFF 0.6487; X2 best rgblow_on 0.6600 hole 21.898 (2027-01-02)",''')
rep('"adapter_delivery": "raw+geometry+pose separate channels; temporal/diagnostic removed; prev never adapter; branch dropout 0.25; far-shuffle eval controls; hidden-relative injection RMS cap 0.15 logged per site; layer injection ON=prev_warp_s03 vs OFF=prev_warp_no_adapter in eval15+disp50",',
    '"adapter_delivery": "raw+geometry+pose+register+time+semantic separate channels; prev never adapter and no prev hint in train/main eval; branch dropout 0.25 closes token+dense per branch; remove/far-shuffle/counterfactual + sem_dense_off/only separation; injection RMS/hidden RMS pre/post cap logged per site (attn, geometry film, semantic film e1/e2); layer ON=hooks+dense FiLM, OFF=ctx tokens only",')

# gate_check semantic separation
rep('''        "o2_no_feather_reference": "O2 rgbexist ON sem no_feather fusion(prev_warp) 0.6224, prev_none 0.6584, hole_mae 24.328 (2027-01-02)",
    }''',
'''        "o2_no_feather_reference": "O2 rgbexist ON sem no_feather fusion(prev_warp) 0.6224, prev_none 0.6584, hole_mae 24.328 (2027-01-02)",
        "sem_rms_cap": SEM_RMS_CAP,
        "hole_mae_remove_semantic": ev["remove_semantic"]["hole_mae"],
        "hole_mae_shuffle_semantic": ev["shuffle_semantic"]["hole_mae"],
        "hole_mae_sem_dense_off": ev["sem_dense_off"]["hole_mae"],
        "hole_mae_sem_dense_only": ev["sem_dense_only"]["hole_mae"],
        "sem_gap_remove_minus_main_hole": round(ev["remove_semantic"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "sem_gap_shuffle_minus_main_hole": round(ev["shuffle_semantic"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "sem_dense_contrib_ssim_main_minus_dense_off": round(ev[main_arm]["ssim"] - ev["sem_dense_off"]["ssim"], 4),
        "sem_dense_contrib_hole_dense_off_minus_main": round(ev["sem_dense_off"]["hole_mae"] - ev[main_arm]["hole_mae"], 4),
        "fusion_beats_semantic_remove_and_shuffle_eval15": bool(ev[main_arm]["ssim"] > ev["remove_semantic"]["ssim"] and ev[main_arm]["ssim"] > ev["shuffle_semantic"]["ssim"]),
    }''')

# summary first, media non-fatal
rep('''    contact, videos = make_media(mm, pids, idx, final_imgs, media_dir)
    summary["files"] = [contact] + videos + [
        args.resume or os.path.join(args.out, "adapter_final.pt"),
        os.path.join(args.out, "summary.json"),
        os.path.join(args.out, "report.md"),
        finals_dir, os.path.join(args.out, "raw_cand")]
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_report(os.path.join(args.out, "report.md"), summary)''',
'''    # Summary FIRST (O3 lesson: media failure must not lose summary),
    # media non-fatal with absolute ffmpeg path.
    summary["files"] = [
        args.resume or os.path.join(args.out, "adapter_final.pt"),
        os.path.join(args.out, "summary.json"),
        os.path.join(args.out, "report.md"),
        finals_dir, os.path.join(args.out, "raw_cand")]
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("SUMMARY_WRITTEN", os.path.join(args.out, "summary.json"),
          flush=True)
    try:
        contact, videos = make_media(mm, pids, idx, final_imgs, media_dir)
        summary["files"] = [contact] + videos + summary["files"]
        summary["media_error"] = None
    except Exception as e:  # noqa: BLE001 - non-fatal by design
        summary["media_error"] = repr(e)
        print("MEDIA_NONFATAL_ERROR", repr(e), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    try:
        write_report(os.path.join(args.out, "report.md"), summary)
    except Exception as e:  # noqa: BLE001
        print("REPORT_NONFATAL_ERROR", repr(e), flush=True)''')

p.write_text(s)
print("PATCH2_OK len",len(s))

