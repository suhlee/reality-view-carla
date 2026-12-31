#!/usr/bin/env python3
"""Transform main e_parallel_experiment.py into e2_experiment.py.

E2 = E + previous generated screen ego-motion warp + noise mix into the
generator start/hint (never through the adapter), with Lee's 2026-12-31
21:57 adapter-delivery principles and 22:27 raw+geometry-only branches.
"""
import pathlib, re, sys

src = pathlib.Path(sys.argv[1]).read_text()
out = pathlib.Path(sys.argv[2])

def rep(old, new, count=1):
    global src
    if old not in src:
        raise SystemExit(f"pattern not found: {old[:120]!r}")
    src = src.replace(old, new, count)

rep('"""E parallel-encoder + Spatial Adapter experiment (B LoRA+ControlNet frozen, adapter only) (main, 2026-12-31).',
    '"""E2 experiment (main, 2026-12-31): E + previous generated screen warp/noise hint.')
rep('''  raw branch       : original fisheye DINOv2 tokens + original fisheye RGB CNN
  geometry branch  : projected BEV RGB VAE latent + masks + BEV feature/height/range
  temporal branch  : previous-frame DINO tokens + relative ego pose
  diagnostic branch: semantic / simulated-LiDAR / waypoint BEV encoders''',
    '''  raw branch       : original fisheye DINOv2 tokens + original fisheye RGB CNN
  geometry branch  : output-view projected RGB VAE latent + masks + BEV feature/height/range
  (temporal and diagnostic adapter branches removed, Lee 2026-12-31 22:27 KST;
   previous generated screen goes only to the generator start/hint after
   ego-motion warp + noise mixing, never through the adapter)''')
rep('OUT = "/mnt/data/e-parallel-20261231"', 'OUT = "/mnt/data/e2-20261231"')
rep('GROUPS = ["raw", "geometry", "temporal", "diagnostic"]',
    'GROUPS = ["raw", "geometry"]  # raw+geometry only (Lee 2026-12-31 22:27 KST)')

# --- Data.sample: raw+geometry only, carry ego pose for sin/cos embedding ---
rep('''        raw_i, geo_i = sources["raw"], sources["geometry"]
        tmp_i, dia_i = sources["temporal"], sources["diagnostic"]
        prev = int(self.prev[tmp_i])
        prev_i = prev if prev >= 0 else tmp_i
''', '''        raw_i, geo_i = sources["raw"], sources["geometry"]
''')
rep('''            "prev_dino": np.asarray(self.raw[prev_i], np.float16),
            "rel_pose": self.rel_pose(tmp_i),
            "diag": np.asarray(self.extra[dia_i], np.float32).transpose(2, 0, 1),
''', '''            "pose": np.asarray(self.pose[raw_i], np.float32),
''')

# --- CrossBlock: optional attention entropy for pre-train diagnostics ---
rep('''        def forward(self, q, kv):
            a, _ = self.attn(self.nq(q), self.nk(kv), self.nk(kv),
                             need_weights=False)
            q = q + a
            return q + self.ff(self.nf(q))''',
    '''        def forward(self, q, kv, diagnostics=False):
            if diagnostics:
                a, w = self.attn(self.nq(q), self.nk(kv), self.nk(kv),
                                 need_weights=True, average_attn_weights=True)
                p = w.clamp_min(1e-9)
                self.last_entropy = float((-(p * p.log()).sum(-1)).mean())
            else:
                a, _ = self.attn(self.nq(q), self.nk(kv), self.nk(kv),
                                 need_weights=False)
            q = q + a
            return q + self.ff(self.nf(q))''')

# --- Adapter modules: drop prev/diagnostic encoders, add xy/ray projection ---
rep('''            self.prev_proj = nn.Linear(384, D)
            self.pose_proj = nn.Sequential(nn.Linear(5, D), nn.SiLU(),
                                           nn.Linear(D, D))
''', '''            self.pose_proj = nn.Sequential(nn.Linear(5, D), nn.SiLU(),
                                           nn.Linear(D, D))
            # patch xy + camera ray sin/cos + pitch sin/cos + camera offset xy
            # + camera yaw sin/cos (rear yaw via sin/cos, no +-180 flip)
            self.pos_proj = nn.Sequential(nn.Linear(10, D), nn.SiLU(),
                                          nn.Linear(D, D))
''')
for name, cin in [("diag_sem", 5), ("diag_lid", 2), ("diag_way", 1)]:
    rep(f'''            self.{name} = nn.Sequential(conv_block({cin}, 128, 3),
                                          conv_block(128, D, 2))
''', '')
rep('            self.prev_pos = nn.Parameter(torch.randn(10 * 14, D) * 0.02)\n', '')
rep('            self.null = nn.Parameter(torch.randn(4, D) * 0.02)',
    '            self.null = nn.Parameter(torch.randn(2, D) * 0.02)\n            self.last_diag = {}')

# --- Adapter helpers + branch_tokens raw/geometry with xy/ray/pose ---
helpers = '''
        def _grid_feat(self, h, w, cam=None, bev=False):
            """patch xy, ray sin/cos, pitch sin/cos, camera offset, cam yaw sin/cos."""
            ys = torch.linspace(-1, 1, h, device="cuda")
            xs = torch.linspace(-1, 1, w, device="cuda")
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            if bev:
                # geometry map cell direction from ego (top-down), output-aligned
                az = torch.atan2(xx, -yy + 1e-6)
                pitch = torch.zeros_like(xx)
                off = torch.zeros(2, device="cuda")
                yaw = torch.tensor(math.pi, device="cuda")  # rear viewpoint
            elif cam is None:
                # output-view geometry latent grid, rear 8m / above 5m view
                az = math.pi + xx * math.radians(60)
                pitch = yy * math.radians(35)
                off = torch.tensor([-4.0, 0.0], device="cuda")
                yaw = torch.tensor(math.pi, device="cuda")
            else:
                centers = [0.0, 180.0, -90.0, 90.0]  # front rear left right
                offsets = [(2.0, 0.0), (-2.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
                az = math.radians(centers[cam]) + xx * math.radians(95)
                pitch = -yy * math.radians(50)
                off = torch.tensor(offsets[cam], device="cuda")
                yaw = torch.tensor(math.radians(centers[cam]), device="cuda")
            feat = torch.stack([
                xx, yy, torch.sin(az), torch.cos(az),
                torch.sin(pitch), torch.cos(pitch),
                off[0].expand_as(xx) / 4.0, off[1].expand_as(xx) / 4.0,
                torch.sin(yaw).expand_as(xx), torch.cos(yaw).expand_as(xx),
            ], dim=-1).reshape(-1, 10)
            return self.pos_proj(feat)

        def _pose_emb(self, s):
            pose = s["pose"].float().reshape(-1)
            yaw = torch.deg2rad(pose[2])
            feat = torch.stack([torch.sin(yaw), torch.cos(yaw),
                                pose[3] / 10.0,
                                torch.zeros_like(yaw), torch.ones_like(yaw)])
            return self.pose_proj(feat)

'''
rep('        def branch_tokens(self, s, dropped):',
    helpers + '        def branch_tokens(self, s, dropped):')

rep('''                dino_tok = self.dino_proj(
                    dino.permute(0, 2, 3, 1).reshape(4, -1, 384)) + \\
                    self.depth_proj(depth_feat.permute(0, 2, 3, 1)
                                    .reshape(4, -1, 2)) + \\
                    self.cam_emb.weight[:, None, :] + self.dino_pos[None]''',
    '''                dino_tok = self.dino_proj(
                    dino.permute(0, 2, 3, 1).reshape(4, -1, 384)) + \\
                    self.depth_proj(depth_feat.permute(0, 2, 3, 1)
                                    .reshape(4, -1, 2)) + \\
                    self.cam_emb.weight[:, None, :] + self.dino_pos[None] + \\
                    torch.stack([self._grid_feat(20, 27, cam=c)
                                 for c in range(4)]) + self._pose_emb(s)[None, None]''')
rep('''                cnn_tok = cnn.flatten(2).transpose(1, 2) + \\
                    self.cam_emb.weight[:, None, :] + self.cnn_pos[None]''',
    '''                cnn_tok = cnn.flatten(2).transpose(1, 2) + \\
                    self.cam_emb.weight[:, None, :] + self.cnn_pos[None] + \\
                    torch.stack([self._grid_feat(12, 20, cam=c)
                                 for c in range(4)]) + self._pose_emb(s)[None, None]''')
rep('''                gl_tok = self._tokens(gl[None], 1, 2, self.geo_lat_pos)
                gm = self.geo_map(s["geo_map"].float()[None])[0]
                gm_tok = self._tokens(gm[None], 1, 3, self.map_pos)''',
    '''                gl_tok = self._tokens(gl[None], 1, 2, self.geo_lat_pos) + \\
                    self._grid_feat(gl.shape[1], gl.shape[2])[None] + \\
                    self._pose_emb(s)[None, None]
                gm = self.geo_map(s["geo_map"].float()[None])[0]
                gm_tok = self._tokens(gm[None], 1, 3, self.map_pos) + \\
                    self._grid_feat(gm.shape[1], gm.shape[2], bev=True)[None] + \\
                    self._pose_emb(s)[None, None]''')

# delete temporal + diagnostic branch blocks
start = src.index('            if "temporal" in dropped:')
end = src.index('            return groups', start)
src = src[:start] + src[end:]

# --- Adapter forward: diagnostics + RMS records ---
rep('''        def forward(self, s, dropped=(), scale=1.0):
            groups = self.branch_tokens(s, set(dropped))
            kv = torch.cat([groups[g] for g in GROUPS], dim=1)
            q = (self.spatial_q + self.spatial_pos)[None]
            for block in self.blocks:
                q = block(q, kv)''',
    '''        def forward(self, s, dropped=(), scale=1.0, diagnostics=False):
            groups = self.branch_tokens(s, set(dropped))
            kv = torch.cat([groups[g] for g in GROUPS], dim=1)
            q = (self.spatial_q + self.spatial_pos)[None]
            for i, block in enumerate(self.blocks):
                q = block(q, kv, diagnostics=diagnostics and i == 0)''')
rep('''            if scale != 1.0:
                down = [d * scale for d in down]; mid = mid * scale
            return down, mid, context, {g: int(groups[g].shape[1])
                                        for g in GROUPS}''',
    '''            if scale != 1.0:
                down = [d * scale for d in down]; mid = mid * scale
            self.last_diag = {
                "context_rms": float(context.detach().float().pow(2).mean().sqrt()),
                "residual_rms": [float(d.detach().float().pow(2).mean().sqrt())
                                 for d in down],
                "mid_rms": float(mid.detach().float().pow(2).mean().sqrt()),
                "attention_entropy": getattr(self.blocks[0], "last_entropy", None),
            }
            return down, mid, context, {g: int(groups[g].shape[1])
                                        for g in GROUPS}''')

# --- far-shuffle hard negative (no adjacent-frame shuffle) ---
start = src.index('def hard_negative(data, idx, rng, train_only=True):')
end = src.index('\n\ndef train(args):', start)
src = src[:start] + '''def hard_negative(data, idx, rng, train_only=True):
    """Far-shuffle: same map/weather hard scene, far in time or another run."""
    p = data.pairs[idx]
    def far(q):
        return q["run"] != p["run"] or abs(
            q["source_frame_index"] - p["source_frame_index"]) >= 60
    cand = [i for i, q in enumerate(data.pairs)
            if i != idx and q["map"] == p["map"] and
            q["weather"] == p["weather"] and far(q) and
            (q["split"] == "train" if train_only else True)]
    if not cand:
        cand = [i for i, q in enumerate(data.pairs)
                if i != idx and far(q) and
                (q["split"] == "train" if train_only else True)]
    return int(cand[rng.integers(len(cand))])


def warp_latent(lat, data, idx, src_idx):
    """Ego-motion warp a previous latent toward the current viewpoint.

    Affine approximation from ego pose delta (forward/right/yaw); the
    previous screen is a generator hint only, never an adapter input.
    """
    import torch
    import torch.nn.functional as F
    if src_idx < 0 or src_idx == idx:
        return lat
    cur, old = data.pose[idx], data.pose[src_idx]
    dxy = cur[:2] - old[:2]
    yaw = math.radians(float(cur[2]))
    fwd = math.cos(yaw) * dxy[0] + math.sin(yaw) * dxy[1]
    right = -math.sin(yaw) * dxy[0] + math.cos(yaw) * dxy[1]
    dyaw = math.radians((float(cur[2] - old[2]) + 180) % 360 - 180)
    scale = 1.0 + float(np.clip(fwd / 40.0, -0.15, 0.15))
    cos, sin = math.cos(-dyaw) / scale, math.sin(-dyaw) / scale
    theta = torch.tensor([[cos, -sin, float(np.clip(-right / 12.0, -0.3, 0.3))],
                          [sin, cos, float(np.clip(fwd / 30.0, -0.3, 0.3))]],
                         device=lat.device, dtype=torch.float32)[None]
    grid = F.affine_grid(theta, lat.shape, align_corners=False)
    return F.grid_sample(lat.float(), grid, mode="bilinear",
                         padding_mode="border", align_corners=False)


def adapter_diagnostics(data, adapter, train_idx, rng):
    """Pre-train diagnostics (Lee 2026-12-31 21:57 KST adapter principles)."""
    import copy
    import torch
    idxs = [int(x) for x in rng.choice(train_idx, size=min(8, len(train_idx)),
                                       replace=False)]
    def flat(idx, dropped=(), shuffle=None):
        sources = {g: idx for g in GROUPS}
        if shuffle:
            for g in shuffle:
                sources[g] = hard_negative(data, idx, rng, True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            s = to_cuda_sample(data.sample(sources))
            down, mid, context, _ = adapter(s, dropped, scale=ENC_SCALE,
                                            diagnostics=True)
        vec = torch.cat([context.float().flatten()] +
                        [d.float().flatten()[::97] for d in down]).detach().cpu()
        del s, down, mid, context
        torch.cuda.empty_cache()
        return vec / vec.norm().clamp_min(1e-9), dict(adapter.last_diag)
    cos = {}
    for name, shuffle in [("raw", ("raw",)), ("geometry", ("geometry",)),
                          ("all", tuple(GROUPS))]:
        vals = []
        for idx in idxs:
            a, _ = flat(idx); b, _ = flat(idx, shuffle=shuffle)
            vals.append(float((a * b).sum()))
        cos[f"correct_vs_far_shuffle_{name}_cosine"] = round(float(np.mean(vals)), 4)
    _, diag = flat(idxs[0])
    # branch gradient norms (adapter-only probe loss)
    adapter.zero_grad(set_to_none=True)
    s = to_cuda_sample(data.sample({g: idxs[0] for g in GROUPS}))
    with torch.autocast("cuda", dtype=torch.float16):
        down, mid, context, _ = adapter(s, (), scale=ENC_SCALE)
    (context.float().pow(2).mean() +
     sum(d.float().pow(2).mean() for d in down)).backward()
    grads = {}
    for name, mod in [("raw_dino", adapter.dino_proj),
                      ("raw_cnn", adapter.rgb_cnn),
                      ("geometry_lat", adapter.geo_lat),
                      ("geometry_map", adapter.geo_map),
                      ("pos_proj", adapter.pos_proj)]:
        vals = [float(p.grad.norm()) for p in mod.parameters()
                if p.grad is not None]
        grads[name] = round(float(np.sqrt(sum(v * v for v in vals))), 6) if vals else 0.0
    adapter.zero_grad(set_to_none=True)
    # 8-scene overfit probe: can the adapter separate correct vs far-shuffle?
    state = copy.deepcopy(adapter.state_dict())
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
    gaps = []
    for step in range(21):
        idx = idxs[step % len(idxs)]
        neg = hard_negative(data, idx, rng, True)
        outs = []
        for src_idx in (idx, neg):
            s = to_cuda_sample(data.sample({g: src_idx for g in GROUPS}))
            with torch.autocast("cuda", dtype=torch.float16):
                down, mid, context, _ = adapter(s, (), scale=ENC_SCALE)
            outs.append(context.float().flatten()[::17])
            del s, down, mid
        gap = float((outs[0] - outs[1]).pow(2).mean().sqrt())
        gaps.append(gap)
        if step < 20:
            loss = torch.relu(0.05 - (outs[0] - outs[1]).pow(2).mean().sqrt())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    adapter.load_state_dict(state); adapter.zero_grad(set_to_none=True)
    return {"scenes": idxs, **cos, "attention_entropy": diag.get("attention_entropy"),
            "context_rms": diag.get("context_rms"),
            "residual_rms": diag.get("residual_rms"),
            "branch_gradient_norms": grads,
            "overfit_probe_8scene_gap_first": round(gaps[0], 6),
            "overfit_probe_8scene_gap_last": round(gaps[-1], 6)}
''' + src[end:]

# --- train: diagnostics, prev hint, RMS ratio logging, summary ---
# Diagnostics run before UNet/ControlNet load so they fit main 8GB.
rep('''    unet = load_unet(True)
    controlnet = load_controlnet()
    adapter = build_adapter(args.width).cuda().float(); adapter.train()''',
    '''    adapter = build_adapter(args.width).cuda().float(); adapter.train()''')
rep('''    print(f"E parallel width={args.width} adapter_params="''',
    '''    diagnostics = None
    if args.steps > 10:
        diagnostics = adapter_diagnostics(
            data, adapter, train_idx, np.random.default_rng(7))
        print("E2_DIAGNOSTICS " + json.dumps(diagnostics), flush=True)
        import torch as _torch_diag
        _torch_diag.cuda.empty_cache()
    unet = load_unet(True)
    controlnet = load_controlnet()
    print(f"E2 width={args.width} adapter_params="''')
# opt line unchanged; diagnostics already inserted before UNet load above.
rep('''        noisy = (ac.sqrt() * data.gt_lat[idx].cuda().float() +
                 (1 - ac).sqrt() * noise)[None].half()''',
    '''        prev_idx = int(data.prev[idx])
        prev_lat = (warp_latent(data.gt_lat[prev_idx].cuda().float()[None],
                                data, idx, prev_idx)[0]
                    if prev_idx >= 0 else torch.zeros_like(noise))
        hint = (1 - args.prev_alpha) * data.gt_lat[idx].cuda().float() + \\
            args.prev_alpha * prev_lat
        noisy = (ac.sqrt() * hint + (1 - ac).sqrt() * noise)[None].half()''')
rep('''            print(f"step {step}/{args.steps} branch={branch} "
                  f"corr100 {np.mean(corr[-100:]):.4f} "
                  f"gap100 {np.mean(gaps[-100:]):.4f} "
                  f"hinge100 {np.mean(hinges[-100:]):.2f} "
                  f"{time.time()-t0:.0f}s peak "
                  f"{torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True); log_f.flush()''',
    '''            noisy_rms = float(noisy.float().pow(2).mean().sqrt())
            emb_rms = float(emb.float().pow(2).mean().sqrt())
            print(f"step {step}/{args.steps} branch={branch} "
                  f"corr100 {np.mean(corr[-100:]):.4f} "
                  f"gap100 {np.mean(gaps[-100:]):.4f} "
                  f"hinge100 {np.mean(hinges[-100:]):.2f} "
                  f"residual_rms_ratio_vs_noisy_hidden_proxy="
                  f"{[round(r / max(noisy_rms, 1e-9), 4) for r in adapter.last_diag.get('residual_rms', [])]} "
                  f"context_rms_ratio_vs_text_hidden="
                  f"{adapter.last_diag.get('context_rms', 0) / max(emb_rms, 1e-9):.4f} "
                  f"{time.time()-t0:.0f}s peak "
                  f"{torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                  flush=True); log_f.flush()''')
rep('"arm": "e_parallel_spatial_adapter_b_lora_controlnet_frozen"',
    '"arm": "e2_prev_warp_noise_raw_geometry_only"')
rep('''        "diagnostic_inputs": "semantic/simulated-LiDAR/waypoint branch is "
                             "diagnostic, not mainline adoption evidence",''',
    '''        "branches": "raw+geometry only; temporal/diagnostic adapter branches removed",
        "prev_hint": "previous GT latent in training (proxy for previous generated "
                     "screen), ego-motion warp + noise mix into generator start/hint, "
                     "never through adapter",
        "prev_alpha": args.prev_alpha,
        "adapter_delivery": "patch xy/camera ray/camera offset/yaw sin-cos/ego pose "
                            "sin-cos embeddings; output-view geometry latent; "
                            "far-shuffle contrastive; RMS ratios logged",
        "diagnostics": diagnostics,''')

# --- eval: prev/segment/latest modes and controls ---
rep('''    latents_out, infer_s = {}, {}
    with torch.no_grad():
        for pid in ids:
            start = time.time(); idx = by_id[pid]
            sources = {g: idx for g in GROUPS}; dropped = ()
            if args.mode.startswith("remove_"):
                dropped = (args.mode.removeprefix("remove_"),)
            elif args.mode.startswith("shuffle_"):
                branch = args.mode.removeprefix("shuffle_")
                sources[branch] = hard_negative(data, idx, rng, False)
            elif args.mode != "fusion":
                raise ValueError(args.mode)
            with torch.autocast("cuda", dtype=torch.float16):
                s = to_cuda_sample(data.sample(sources))
                down, mid, context, _ = adapter(s, dropped, scale=ENC_SCALE)
                hole_lat, _pw = f_masks(data, idx, args.width)
                down, mid = gate_hole(down, mid, hole_lat)''',
    '''    latents_out, infer_s = {}, {}
    generated = []  # sequential generated latents (disp50 segment feedback)
    seg_adapter = None
    with torch.no_grad():
        for pos, pid in enumerate(ids):
            start = time.time(); idx = by_id[pid]
            sources = {g: idx for g in GROUPS}; dropped = ()
            mode = args.mode
            if mode.startswith("remove_"):
                branch = mode.removeprefix("remove_")
                dropped = tuple(GROUPS) if branch == "all" else (branch,)
            elif mode.startswith("shuffle_"):
                branch = mode.removeprefix("shuffle_")
                for g in (GROUPS if branch == "all" else [branch]):
                    sources[g] = hard_negative(data, idx, rng, False)
            elif mode not in ("fusion", "seg8", "seg8_latest",
                              "prev_remove", "prev_shuffle", "prev_nowarp"):
                raise ValueError(mode)
            # seg8: adapter condition frozen at segment start; seg8_latest:
            # latest adapter features recomputed each frame/denoising step.
            s = None
            if mode == "seg8" and pos % 8 != 0 and seg_adapter is not None:
                down, mid, context = seg_adapter
                hole_lat, _pw = f_masks(data, idx, args.width)
                down, mid = gate_hole([d.clone() for d in down], mid.clone(),
                                      hole_lat)
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    s = to_cuda_sample(data.sample(sources))
                    down, mid, context, _ = adapter(s, dropped, scale=ENC_SCALE)
                    hole_lat, _pw = f_masks(data, idx, args.width)
                    down, mid = gate_hole(down, mid, hole_lat)
                if mode == "seg8" and pos % 8 == 0:
                    seg_adapter = ([d.clone() for d in down], mid.clone(),
                                   context.clone())''')
rep('''            lat = torch.randn((1, 4, lat_h, lat_w), generator=gen,
                              device="cuda", dtype=torch.float16) * \\
                scheduler.init_noise_sigma''',
    '''            lat = torch.randn((1, 4, lat_h, lat_w), generator=gen,
                              device="cuda", dtype=torch.float16) * \\
                scheduler.init_noise_sigma
            # Previous generated screen hint: warp + noise mix, generator
            # start only (never adapter). seg8 uses the previous segment's
            # corresponding generated frame when available.
            prev_lat = None
            if mode != "prev_remove":
                if mode in ("seg8", "seg8_latest") and len(generated) >= 8:
                    prev_lat, prev_src = generated[-8]
                elif generated:
                    prev_lat, prev_src = generated[-1]
                else:
                    pidx = int(data.prev[idx])
                    if pidx >= 0:
                        prev_lat = data.gt_lat[pidx].cuda().float()[None]
                        prev_src = pidx
                if prev_lat is not None:
                    if mode == "prev_shuffle":
                        prev_src = hard_negative(data, idx, rng, False)
                        prev_lat = data.gt_lat[prev_src].cuda().float()[None]
                    if mode != "prev_nowarp":
                        prev_lat = warp_latent(prev_lat.cuda().float(),
                                               data, idx, prev_src)
                    lat = ((1 - args.prev_alpha) * lat.float() +
                           args.prev_alpha * prev_lat.float()).half()''')
rep('''            for t in scheduler.timesteps:
                inp = scheduler.scale_model_input(torch.cat([lat, lat]), t)''',
    '''            for t in scheduler.timesteps:
                if mode == "seg8_latest":
                    with torch.autocast("cuda", dtype=torch.float16):
                        s = to_cuda_sample(data.sample(sources))
                        down, mid, context, _ = adapter(
                            s, dropped, scale=ENC_SCALE)
                        down, mid = gate_hole(down, mid, hole_lat)
                    ctx = torch.cat([emb, context.half().repeat(2, 1, 1)], dim=1)
                inp = scheduler.scale_model_input(torch.cat([lat, lat]), t)''')
rep('''            latents_out[pid] = lat.cpu()''',
    '''            latents_out[pid] = lat.cpu()
            generated.append((lat.detach().clone(), idx))''')
rep('''        d.text((520, 4), "E parallel Spatial Adapter", fill="black")''',
    '''        d.text((520, 4), "E2 prev warp+noise raw+geometry", fill="black")''')
rep('contact = os.path.join(args.outdir, "contact_e_parallel.jpg")',
    'contact = os.path.join(args.outdir, "contact_e2.jpg")')
rep('video = os.path.join(args.outdir, "gt_vs_e_parallel.mp4")',
    'video = os.path.join(args.outdir, "gt_vs_e2.mp4")')

# --- CLI prev alpha ---
rep('''    tr.add_argument("--branch-dropout", type=float, default=0.25)''',
    '''    tr.add_argument("--branch-dropout", type=float, default=0.25)
    tr.add_argument("--prev-alpha", type=float, default=0.35)''')
rep('''    ev.add_argument("--limit", type=int, default=0)''',
    '''    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--prev-alpha", type=float, default=0.35)''')

out.write_text(src)
print(f"wrote {out} bytes={len(src)}")
