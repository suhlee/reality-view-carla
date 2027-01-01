#!/usr/bin/env python3
"""C position-loss rerun: raw+geometry, adapter delivery, ego separate.

Lee 2027-01-01 07:58 KST: in B/C/E, ego car is rendered separately and
only the surroundings are generated.  Training loss weight is zero inside
the ego silhouette (latent), observed-fixed alpha composite is applied
where the F cache exists, and composite_ego_opaque renders the known ego
model on top at eval.  Adapter branches are raw+geometry only with
patch xy / camera ray / camera offset / yaw sin-cos / ego pose embeddings,
far-shuffle contrastive, RMS-ratio logging and pre-train diagnostics.
"""
import pathlib, sys
src = pathlib.Path(sys.argv[1]).read_text(); out = pathlib.Path(sys.argv[2])
def rep(old, new, count=1):
    global src
    if old not in src: raise SystemExit(f"pattern not found: {old[:140]!r}")
    src = src.replace(old, new, count)

rep('"""C parallel-encoder + Spatial Adapter experiment (main, 2026-12-31).',
    '"""C position-loss rerun, ego separate + surroundings only (main, 2027-01-01).')
rep('''  raw branch       : original fisheye DINOv2 tokens + original fisheye RGB CNN
  geometry branch  : projected BEV RGB VAE latent + masks + BEV feature/height/range
  temporal branch  : previous-frame DINO tokens + relative ego pose
  diagnostic branch: semantic / simulated-LiDAR / waypoint BEV encoders''',
    '''  raw branch       : original fisheye DINOv2 tokens + original fisheye RGB CNN
  geometry branch  : output-view projected RGB VAE latent + masks + BEV feature/height/range
  (temporal/diagnostic adapter branches removed; ego car rendered separately,
   surroundings only generated: ego-region loss weight 0, ego composited at eval)''')
rep('OUT = "/mnt/data/c-parallel-20261231"\nCACHE = os.path.join(OUT, "cache")',
    'OUT = "/mnt/data/c-posloss-ego-20270101"\nCACHE = "/mnt/data/c-parallel-20261231/cache"')
rep('GROUPS = ["raw", "geometry", "temporal", "diagnostic"]',
    'GROUPS = ["raw", "geometry"]  # raw+geometry only')
# geometry token grid fix from e_parallel (512 width)
rep('''        def _tokens(self, x, group, sub, pos=None, cam=False):
            # x: (N,C,H,W) or (1,N,D)''',
    '''        def _tokens(self, x, group, sub, pos=None, cam=False):
            # x: (N,C,H,W) or (1,N,D)
            hw = (x.shape[2], x.shape[3]) if x.dim() == 4 else None''')
rep('''                    else:
                        side = int(math.sqrt(p.shape[0]))
                        if side * side == p.shape[0]:
                            p = F.interpolate(
                                p.reshape(1, side, side, D).permute(0, 3, 1, 2),
                                size=(20, 20), mode="bilinear",
                                align_corners=False).permute(0, 2, 3, 1) \\
                                .reshape(-1, D)''',
    '''                    elif hw is not None:
                        grids = {1296: (27, 48), 400: (20, 20)}
                        ph, pw = grids.get(p.shape[0], (int(math.sqrt(p.shape[0])), int(math.sqrt(p.shape[0]))))
                        p = F.interpolate(
                            p.reshape(1, ph, pw, D).permute(0, 3, 1, 2),
                            size=hw, mode="bilinear",
                            align_corners=False).permute(0, 2, 3, 1) \\
                            .reshape(-1, D)''')
# Data.sample raw+geometry + pose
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
# CrossBlock entropy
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
rep('''            self.prev_proj = nn.Linear(384, D)
            self.pose_proj = nn.Sequential(nn.Linear(5, D), nn.SiLU(),
                                           nn.Linear(D, D))
''', '''            self.pose_proj = nn.Sequential(nn.Linear(5, D), nn.SiLU(),
                                           nn.Linear(D, D))
            self.pos_proj = nn.Sequential(nn.Linear(10, D), nn.SiLU(),
                                          nn.Linear(D, D))
''')
for name, cin in [("diag_sem",5),("diag_lid",2),("diag_way",1)]:
    rep(f'''            self.{name} = nn.Sequential(conv_block({cin}, 128, 3),
                                          conv_block(128, D, 2))
''','')
rep('            self.prev_pos = nn.Parameter(torch.randn(10 * 14, D) * 0.02)\n','')
rep('            self.null = nn.Parameter(torch.randn(4, D) * 0.02)',
    '            self.null = nn.Parameter(torch.randn(2, D) * 0.02)\n            self.last_diag = {}')
helpers='''
        def _grid_feat(self, h, w, cam=None, bev=False):
            ys = torch.linspace(-1, 1, h, device="cuda"); xs = torch.linspace(-1, 1, w, device="cuda")
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            if bev:
                az = torch.atan2(xx, -yy + 1e-6); pitch = torch.zeros_like(xx)
                off = torch.zeros(2, device="cuda"); yaw = torch.tensor(math.pi, device="cuda")
            elif cam is None:
                az = math.pi + xx * math.radians(60); pitch = yy * math.radians(35)
                off = torch.tensor([-4.0, 0.0], device="cuda"); yaw = torch.tensor(math.pi, device="cuda")
            else:
                centers=[0.0,180.0,-90.0,90.0]; offsets=[(2.0,0.0),(-2.0,0.0),(0.0,-1.0),(0.0,1.0)]
                az = math.radians(centers[cam]) + xx * math.radians(95); pitch = -yy * math.radians(50)
                off = torch.tensor(offsets[cam], device="cuda"); yaw = torch.tensor(math.radians(centers[cam]), device="cuda")
            feat = torch.stack([xx, yy, torch.sin(az), torch.cos(az), torch.sin(pitch), torch.cos(pitch),
                off[0].expand_as(xx)/4.0, off[1].expand_as(xx)/4.0,
                torch.sin(yaw).expand_as(xx), torch.cos(yaw).expand_as(xx)], dim=-1).reshape(-1,10)
            return self.pos_proj(feat)
        def _pose_emb(self, s):
            pose = s["pose"].float().reshape(-1); yaw = torch.deg2rad(pose[2])
            feat = torch.stack([torch.sin(yaw), torch.cos(yaw), pose[3]/10.0, torch.zeros_like(yaw), torch.ones_like(yaw)])
            return self.pose_proj(feat)
'''
rep('        def branch_tokens(self, s, dropped):', helpers+'        def branch_tokens(self, s, dropped):')
rep('''                    self.cam_emb.weight[:, None, :] + self.dino_pos[None]''',
    '''                    self.cam_emb.weight[:, None, :] + self.dino_pos[None] + \\
                    torch.stack([self._grid_feat(20, 27, cam=c) for c in range(4)]) + self._pose_emb(s)[None, None]''')
rep('''                    self.cam_emb.weight[:, None, :] + self.cnn_pos[None]''',
    '''                    self.cam_emb.weight[:, None, :] + self.cnn_pos[None] + \\
                    torch.stack([self._grid_feat(12, 20, cam=c) for c in range(4)]) + self._pose_emb(s)[None, None]''')
rep('''                gl_tok = self._tokens(gl[None], 1, 2, self.geo_lat_pos)
                gm = self.geo_map(s["geo_map"].float()[None])[0]
                gm_tok = self._tokens(gm[None], 1, 3, self.map_pos)''',
    '''                gl_tok = self._tokens(gl[None], 1, 2, self.geo_lat_pos) + \\
                    self._grid_feat(gl.shape[1], gl.shape[2])[None] + self._pose_emb(s)[None, None]
                gm = self.geo_map(s["geo_map"].float()[None])[0]
                gm_tok = self._tokens(gm[None], 1, 3, self.map_pos) + \\
                    self._grid_feat(gm.shape[1], gm.shape[2], bev=True)[None] + self._pose_emb(s)[None, None]''')
start=src.index('            if "temporal" in dropped:'); end=src.index('            return groups',start)
src=src[:start]+src[end:]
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
            self.last_diag = {"context_rms": float(context.detach().float().pow(2).mean().sqrt()),
                "residual_rms": [float(d.detach().float().pow(2).mean().sqrt()) for d in down],
                "mid_rms": float(mid.detach().float().pow(2).mean().sqrt()),
                "attention_entropy": getattr(self.blocks[0], "last_entropy", None)}
            return down, mid, context, {g: int(groups[g].shape[1]) for g in GROUPS}''')
# f_masks + gate_hole + ego latent mask, before hard_negative; far-shuffle + diagnostics
start=src.index('def hard_negative(data, idx, rng, train_only=True):')
end=src.index('\n\ndef train(args):',start)
src=src[:start]+'''_F_MASK_CACHE = {}
def f_masks(data, idx, width):
    key=(idx,width)
    if key in _F_MASK_CACHE: return _F_MASK_CACHE[key]
    import torch; import torch.nn.functional as F; import f_list_experiment as FL
    lat_h, lat_w = width*9//128, width//8
    canny = torch.from_numpy(np.asarray(data.canny[idx],np.float32)/255.0)[None,None]
    canny_lat = F.interpolate(canny,size=(lat_h,lat_w),mode="area")[0,0].numpy()
    try: fr = FL.load_frame(data.pairs[idx]["id"])
    except FileNotFoundError:
        out=(np.ones((lat_h,lat_w),np.float32),(1.0+9.0*canny_lat).astype(np.float32))
        _F_MASK_CACHE[key]=out; return out
    hole=torch.from_numpy(fr["hole"].astype(np.float32))[None,None]
    hole_lat=F.interpolate(hole,size=(lat_h,lat_w),mode="area")[0,0].numpy()
    if "sem_tag" in fr and "sem_valid" in fr:
        lane=((fr["sem_tag"]==24)&fr["sem_valid"]).astype(np.float32)
        lane_lat=F.max_pool2d(torch.from_numpy(lane)[None,None],(432//lat_h,768//lat_w))[0,0].numpy()
        pos_w=(1.0+18.0*lane_lat+9.0*canny_lat).astype(np.float32)
    else:
        pos_w=(1.0+9.0*canny_lat).astype(np.float32)
    _F_MASK_CACHE[key]=(hole_lat,pos_w); return hole_lat,pos_w

def gate_hole(down, mid, hole_lat):
    import torch; import torch.nn.functional as F
    h=torch.from_numpy(np.ascontiguousarray(hole_lat)).cuda()[None,None]
    down=[d*F.interpolate(h,size=d.shape[-2:],mode="bilinear",align_corners=False).to(d.dtype) for d in down]
    mid=mid*F.interpolate(h,size=mid.shape[-2:],mode="bilinear",align_corners=False).to(mid.dtype)
    return down,mid

_EGO_LAT_CACHE={}
def ego_latent_weight(width):
    """0 inside ego silhouette, 1 in surroundings (latent grid)."""
    if width in _EGO_LAT_CACHE: return _EGO_LAT_CACHE[width]
    import torch; import torch.nn.functional as F
    from geo_ego_separated import ego_pixel_mask
    mask=ego_pixel_mask(768,432).astype(np.float32)
    lat_h,lat_w=width*9//128,width//8
    m=F.max_pool2d(torch.from_numpy(mask)[None,None],(432//lat_h,768//lat_w))[0,0].numpy()
    w=(1.0-np.clip(m,0,1)).astype(np.float32)
    _EGO_LAT_CACHE[width]=w; return w

def hard_negative(data, idx, rng, train_only=True):
    """Far-shuffle: same map/weather, far in time or another run."""
    p=data.pairs[idx]
    def far(q): return q["run"]!=p["run"] or abs(q["source_frame_index"]-p["source_frame_index"])>=60
    cand=[i for i,q in enumerate(data.pairs) if i!=idx and q["map"]==p["map"] and q["weather"]==p["weather"] and far(q) and (q["split"]=="train" if train_only else True)]
    if not cand: cand=[i for i,q in enumerate(data.pairs) if i!=idx and far(q) and (q["split"]=="train" if train_only else True)]
    return int(cand[rng.integers(len(cand))])

def adapter_diagnostics(data, adapter, train_idx, rng):
    import copy, torch
    idxs=[int(x) for x in rng.choice(train_idx,size=min(8,len(train_idx)),replace=False)]
    def flat(idx, shuffle=None):
        sources={g:idx for g in GROUPS}
        if shuffle:
            for g in shuffle: sources[g]=hard_negative(data,idx,rng,True)
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16):
            s=to_cuda_sample(data.sample(sources))
            down,mid,context,_=adapter(s,(),scale=0.6,diagnostics=True)
        vec=torch.cat([context.float().flatten()]+[d.float().flatten()[::97] for d in down]).detach().cpu()
        del s,down,mid,context; torch.cuda.empty_cache()
        return vec/vec.norm().clamp_min(1e-9), dict(adapter.last_diag)
    cos={}
    for name,shuffle in [("raw",("raw",)),("geometry",("geometry",)),("all",tuple(GROUPS))]:
        vals=[]
        for idx in idxs:
            a,_=flat(idx); b,_=flat(idx,shuffle=shuffle); vals.append(float((a*b).sum()))
        cos[f"correct_vs_far_shuffle_{name}_cosine"]=round(float(np.mean(vals)),4)
    _,diag=flat(idxs[0]); adapter.zero_grad(set_to_none=True)
    s=to_cuda_sample(data.sample({g:idxs[0] for g in GROUPS}))
    with torch.autocast("cuda",dtype=torch.float16):
        down,mid,context,_=adapter(s,(),scale=0.6)
    (context.float().pow(2).mean()+sum(d.float().pow(2).mean() for d in down)).backward()
    grads={}
    for name,mod in [("raw_dino",adapter.dino_proj),("raw_cnn",adapter.rgb_cnn),("geometry_lat",adapter.geo_lat),("geometry_map",adapter.geo_map),("pos_proj",adapter.pos_proj)]:
        vals=[float(p.grad.norm()) for p in mod.parameters() if p.grad is not None]
        grads[name]=round(float(np.sqrt(sum(v*v for v in vals))),6) if vals else 0.0
    adapter.zero_grad(set_to_none=True)
    state=copy.deepcopy(adapter.state_dict()); opt=torch.optim.AdamW(adapter.parameters(),lr=1e-3); gaps=[]
    for step in range(21):
        idx=idxs[step%len(idxs)]; neg=hard_negative(data,idx,rng,True); outs=[]
        for src_idx in (idx,neg):
            s=to_cuda_sample(data.sample({g:src_idx for g in GROUPS}))
            with torch.autocast("cuda",dtype=torch.float16):
                down,mid,context,_=adapter(s,(),scale=0.6)
            outs.append(context.float().flatten()[::17]); del s,down,mid
        gaps.append(float((outs[0]-outs[1]).pow(2).mean().sqrt()))
        if step<20:
            loss=torch.relu(0.05-(outs[0]-outs[1]).pow(2).mean().sqrt())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    adapter.load_state_dict(state); adapter.zero_grad(set_to_none=True)
    return {"scenes":idxs,**cos,"attention_entropy":diag.get("attention_entropy"),
            "context_rms":diag.get("context_rms"),"residual_rms":diag.get("residual_rms"),
            "branch_gradient_norms":grads,
            "overfit_probe_8scene_gap_first":round(gaps[0],6),
            "overfit_probe_8scene_gap_last":round(gaps[-1],6)}
'''+src[end:]
# train: diagnostics before unet, pos loss ego-masked, hole gate, contrastive
rep('''    unet = load_unet(True)
    adapter = build_adapter(args.width).cuda().float(); adapter.train()''',
    '''    adapter = build_adapter(args.width).cuda().float(); adapter.train()
    diagnostics = None
    if args.steps > 10:
        diagnostics = adapter_diagnostics(data, adapter, train_idx, np.random.default_rng(7))
        print("C_POSLOSS_EGO_DIAGNOSTICS " + json.dumps(diagnostics), flush=True)
        import torch as _td; _td.cuda.empty_cache()
    unet = load_unet(True)''')
rep('print(f"C parallel width={args.width} adapter_params="',
    'print(f"C posloss ego-separate width={args.width} adapter_params="')
rep('''        for g, base_lr in zip(opt.param_groups, (2e-4, 5e-4)):
            g["lr"] = base_lr * lr_factor(step, args.steps, 100)''',
    '''        for g, base_lr in zip(opt.param_groups, (2e-4, 5e-4)):
            g["lr"] = base_lr * lr_factor(step, args.steps, 100)
        hole_lat, pos_w_np = f_masks(data, idx, args.width)
        # surroundings only: zero loss weight inside ego silhouette
        pos_w_np = pos_w_np * ego_latent_weight(args.width)
        import torch as _t
        pos_w = _t.from_numpy(np.ascontiguousarray(pos_w_np)).cuda()''')
rep('''            down, mid, context, _ = adapter(s_shuf, dropped, scale=0.6)
            pred_s = unet_forward(unet, noisy, t, emb, pooled, args.width,
                                  down, mid, context)
            loss_s = ((pred_s.float() - noise[None].float()) ** 2).mean()''',
    '''            down, mid, context, _ = adapter(s_shuf, dropped, scale=0.6)
            down, mid = gate_hole(down, mid, hole_lat)
            pred_s = unet_forward(unet, noisy, t, emb, pooled, args.width,
                                  down, mid, context)
            err_s = (pred_s.float() - noise[None].float()) ** 2
            loss_s = (err_s * pos_w[None, None]).sum() / (4 * pos_w.sum())''')
rep('''            down, mid, context, token_counts = adapter(s, dropped, scale=0.6)
            pred = unet_forward(unet, noisy, t, emb, pooled, args.width,
                                down, mid, context)
            loss_c = ((pred.float() - noise[None].float()) ** 2).mean()''',
    '''            down, mid, context, token_counts = adapter(s, dropped, scale=0.6)
            down, mid = gate_hole(down, mid, hole_lat)
            pred = unet_forward(unet, noisy, t, emb, pooled, args.width,
                                down, mid, context)
            err_c = (pred.float() - noise[None].float()) ** 2
            loss_c = (err_c * pos_w[None, None]).sum() / (4 * pos_w.sum())''')
rep('''        hinge = torch.relu(0.01 - gap)
        loss = loss_c + hinge''',
    '''        hinge = torch.relu(0.03 - gap)
        loss = loss_c + 2.0 * hinge''')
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
rep('"arm": "c_parallel_spatial_adapter"','"arm": "c_posloss_ego_separate_raw_geometry"')
rep('''        "contrastive": "one branch per step, hard-negative shuffled branch, "
                       "detached shuffled loss, margin 0.01 weight 1.0",''',
    '''        "contrastive": "one branch per step, far-shuffle hard-negative branch, "
                       "detached shuffled loss, margin 0.03 weight 2.0, "
                       "lane/canny position-weighted MSE (1+18*lane+9*canny; "
                       "sem_tag missing -> canny-only), hole-gated residuals, "
                       "ego-region loss weight 0 (surroundings only)",''')
rep('''        "diagnostic_inputs": "semantic/simulated-LiDAR/waypoint branch is "
                             "diagnostic, not mainline adoption evidence",''',
    '''        "branches": "raw+geometry only; temporal/diagnostic removed",
        "ego": "ego rendered separately (composite_ego_opaque at eval); "
               "surroundings only generated; ego latent loss weight 0",
        "adapter_delivery": "patch xy/camera ray/camera offset/yaw sin-cos/ego pose "
                            "sin-cos; output-view geometry; far-shuffle; RMS ratios",
        "diagnostics": diagnostics,''')
# eval modes all, hole gate, alpha + ego composite, save final as _after
rep('''            if args.mode.startswith("remove_"):
                dropped = (args.mode.removeprefix("remove_"),)
            elif args.mode.startswith("shuffle_"):
                branch = args.mode.removeprefix("shuffle_")
                sources[branch] = hard_negative(data, idx, rng, False)''',
    '''            if args.mode.startswith("remove_"):
                branch = args.mode.removeprefix("remove_")
                dropped = tuple(GROUPS) if branch == "all" else (branch,)
            elif args.mode.startswith("shuffle_"):
                branch = args.mode.removeprefix("shuffle_")
                for g in (GROUPS if branch == "all" else [branch]):
                    sources[g] = hard_negative(data, idx, rng, False)''')
rep('''                down, mid, context, _ = adapter(s, dropped, scale=0.6)
            emb_p, pooled_p''',
    '''                down, mid, context, _ = adapter(s, dropped, scale=0.6)
                hole_lat, _pw = f_masks(data, idx, args.width)
                down, mid = gate_hole(down, mid, hole_lat)
            emb_p, pooled_p''')
rep('''            img768 = np.asarray(Image.fromarray(img).resize((768, 432)))
            Image.fromarray(img).save(os.path.join(args.out, pid + "_after.png"))''',
    '''            img768 = np.asarray(Image.fromarray(img).resize((768, 432))).astype(np.float32)
            import f_list_experiment as FL
            try:
                fr = FL.load_frame(pid)
                alpha = np.clip(fr["alpha"].astype(np.float32), 0, 1)[..., None]
                img768 = np.clip(alpha * fr["inp"].astype(np.float32) + (1 - alpha) * img768, 0, 255)
            except FileNotFoundError:
                pass
            # ego car rendered separately on top; generation is surroundings only
            from geo_ego_separated import composite_ego_opaque
            img768 = composite_ego_opaque(np.clip(img768, 0, 255).astype(np.uint8))
            Image.fromarray(img768).save(os.path.join(args.out, pid + "_after.png"))''')
rep('d.text((520, 4), "C parallel Spatial Adapter", fill="black")',
    'd.text((520, 4), "C posloss ego-separate raw+geometry", fill="black")')
rep('contact = os.path.join(args.outdir, "contact_c_parallel.jpg")',
    'contact = os.path.join(args.outdir, "contact_c_posloss_ego.jpg")')
rep('video = os.path.join(args.outdir, "gt_vs_c_parallel.mp4")',
    'video = os.path.join(args.outdir, "gt_vs_c_posloss_ego.mp4")')
rep('tr.add_argument("--branch-dropout", type=float, default=0.1)',
    'tr.add_argument("--branch-dropout", type=float, default=0.25)')
out.write_text(src); print(f"wrote {out} bytes={len(src)}")
