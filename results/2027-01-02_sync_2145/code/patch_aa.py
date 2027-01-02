import re, sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new, cnt=1):
    global s
    assert old in s, "NOT FOUND: " + old[:120]
    s = s.replace(old, new, cnt)

# ---- header / labels
rep('"""O2 prev-screen reinsertion + FLUX parallel raw+geometry+pose (sub2).',
    '"""AA fisheye BEV-query deformable atlas + FLUX parallel bev+geometry+pose (sub2).\nAA design (queue 2027-01-02 AA common conditions): BEV cell queries\n(28 lateral x 16 longitudinal = 448 cells, x_fwd[-14,18]m y_lat[-14,14]m\nz=0) project through each camera ray (cam_pose xyz/yaw sin-cos/pitch,\nfisheye az +-95deg el scale from cam_embed) + learned deformable offsets\n(tanh*0.15) and grid_sample per-camera DINO+RGB+depth feature maps;\ncamera attention masked by ray validity. Position address is structural\n(BEV cell -> ray -> image sample), not cross-attention-discovered.\nPose branch separate (yaw sin/cos, ego-motion/plan); pose/ray perturbation\ncontrol arm perturb_pose_ray (yaw+15deg, cam pos shift) at eval.\nObserved fixed, hole+boundary only, no harmonic/feather, layer ON/OFF,\nbranch remove/far-shuffle, evidence only fusion>remove AND >far-shuffle,\ngate eval15 0.6888 edge80 disp50 no-drop, hole L1/gap, token-collapse\ndiag gate cosine<=0.95 target / >=0.99 main-training ban, adapter-output\ncosine in diagnostics, injection RMS cap 0.15 logged, semantic\ndiagnostic-only, instance/actor BLOCKED, 768x432 cache NOT native1920.')
rep('BRANCHES = ["raw", "geometry", "pose", "register", "time"]',
    'BRANCHES = ["bev", "geometry", "pose", "register", "time"]')
rep('TOKEN_COUNTS = {"raw": 4 * TOK_CAM,',
    'TOKEN_COUNTS = {"bev": 448,')
rep('weights = {"raw": RGB_WEIGHT, "register": RGB_WEIGHT,',
    'weights = {"bev": RGB_WEIGHT, "register": RGB_WEIGHT,')
rep('("remove_raw", dict(prev_mode="warp", sigma=0.3, drop=("raw",), **common)),',
    '("remove_bev", dict(prev_mode="warp", sigma=0.3, drop=("bev",), **common)),\n        ("perturb_pose_ray", dict(prev_mode="warp", sigma=0.3, perturb_deg=15.0, **common)),')
rep('("shuffle_raw", dict(prev_mode="warp", sigma=0.3, shuffle=("raw",), **common)),',
    '("shuffle_bev", dict(prev_mode="warp", sigma=0.3, shuffle=("bev",), **common)),')
rep('bad = [n for n in ("raw", "geometry", "register", "time")',
    'bad = [n for n in ("bev", "geometry", "register", "time")')
rep('"raw": "fisheye DINOv2 cached tokens + shared CNN 256x144 RGB; patch xy/camera ray/ego cam pose yaw sin-cos/time/modality"',
    '"bev": "AA BEV-query deformable atlas: 28x16 BEV cells project via camera ray (pose xyz/yaw sin-cos/pitch) + learned deformable offsets, grid_sample DINO+RGB+depth per-camera maps, validity-masked camera attention; structural position address"')
rep('print("X_RERUN composite"', 'print("AA_BEV_QUERY composite"')
rep('"rgb_axis": "0 closed / 0.25 low local+register / 1.0 existing; dedicated fisheye RGB encoder kept, channel restricted post-projection"',
    '"bev_axis": "AA main arm bev_weight=1.0 (rgb-weight arg); BEV query atlas replaces raw local tokens, register over BEV tokens"')
rep('"adapter_delivery": "raw+geometry+pose separate channels;',
    '"adapter_delivery": "bev(BEV-query deformable atlas)+geometry+pose separate channels; pose/ray perturb control perturb_pose_ray yaw+15deg;')

# ---- branch model: add BEV modules in __init__ (after film_norm)
rep('            self.film_norm = nn.LayerNorm(128)\n',
    '''            self.film_norm = nn.LayerNorm(128)
            # AA BEV-query deformable atlas modules
            self.bev_query = nn.Parameter(torch.zeros(448, 128))
            nn.init.normal_(self.bev_query, std=0.02)
            self.bev_pos_mlp = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128))
            self.bev_offset = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 4 * 2))
            nn.init.zeros_(self.bev_offset[-1].weight); nn.init.zeros_(self.bev_offset[-1].bias)
            self.bev_cam_score = nn.Sequential(nn.Linear(128 + 3, 128), nn.SiLU(), nn.Linear(128, 1))
            self.bev_out = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
            self.perturb_deg = 0.0  # eval pose/ray perturbation control
            cells = []
            for ix in range(16):        # longitudinal x_fwd -14..18 m
                for iy in range(28):    # lateral y -14..14 m
                    cells.append([-14.0 + 32.0 * ix / 15.0, -14.0 + 28.0 * iy / 27.0, 0.0])
            self.register_buffer("bev_cells", torch.tensor(cells, dtype=torch.float32))
            self.last_bev_stats = {}
''')

# ---- replace raw token construction with BEV query sampling
old_raw = '''            raw_tok = self.cam_tokens(dino + rgb_f, bt, 0,
                                      content_only=True)
            raw_tok = self.raw_norm(raw_tok)
            raw_tok = raw_tok - raw_tok.mean(dim=1, keepdim=True)
            raw_tok = raw_tok + self.xy_mlp(
                self.xy_cam.repeat(4, 1))[None] \\
                + 0.1 * self.cam_embed(bt, 0)
            out["raw"] = raw_tok'''
new_bev = '''            # AA: BEV cell query -> camera ray projection -> deformable
            # offset -> grid_sample per-camera feature atlas.
            dep0 = bt["depth"].float().reshape(b * 4, 1, 144, 256)
            dep_full = self.depth_proj(self.depth_cnn(dep0))  # b*4,128,18,32
            rgb_full = self.rgb_proj(self.rgb_cnn(rgb))       # b*4,128,18,32
            dino_full = F.interpolate(
                dino.reshape(b * 4, 128, POOL_H, POOL_W),
                size=(18, 32), mode="bilinear", align_corners=False)
            atlas = (dino_full + rgb_full + dep_full).reshape(b, 4, 128, 18, 32)
            cells = self.bev_cells  # 448,3 ego frame x_fwd,y_lat,z
            query = self.bev_query + self.bev_pos_mlp(cells / 20.0)  # 448,128
            cam_pos = bt["cam_pose"].float()[:, :, :3] * 4.0  # approx metres
            yaw = bt["yaw_d_rad"].float()  # B,4
            pitch = bt["cam_pose"].float()[:, :, 4] * 0.7853981633974483
            if self.perturb_deg:
                yaw = yaw + self.perturb_deg * 3.141592653589793 / 180.0
                cam_pos = cam_pos + torch.tensor([0.5, -0.5, 0.0], device=cam_pos.device)
            d = cells[None, None] - cam_pos[:, :, None]        # B,4,448,3
            az = torch.atan2(d[..., 1], d[..., 0]) - yaw[:, :, None]
            az = torch.atan2(torch.sin(az), torch.cos(az))
            el = torch.atan2(d[..., 2], torch.hypot(d[..., 0], d[..., 1]))
            u = az / 1.6580627893946132                        # +-95deg fisheye
            v = (pitch[:, :, None] - el) / 0.9250245035569946
            valid = (u.abs() <= 1.0) & (v.abs() <= 1.0)        # B,4,448
            off = torch.tanh(self.bev_offset(query)).reshape(448, 4, 2)
            grid = torch.stack([u, v], dim=-1) + 0.15 * off.permute(1, 0, 2)[None]
            sampled = []
            for c in range(4):
                sampled.append(F.grid_sample(
                    atlas[:, c], grid[:, c].reshape(b, 16, 28, 2),
                    mode="bilinear", padding_mode="zeros",
                    align_corners=True).reshape(b, 128, 448).transpose(1, 2))
            sampled = torch.stack(sampled, dim=1)              # B,4,448,128
            ray = torch.stack([torch.cos(el) * torch.cos(az),
                               torch.cos(el) * torch.sin(az),
                               torch.sin(el)], dim=-1)         # B,4,448,3
            score = self.bev_cam_score(torch.cat(
                [query[None, None].expand(b, 4, 448, 128), ray], dim=-1))[..., 0]
            score = score.masked_fill(~valid, -1e4)
            att = torch.softmax(score, dim=1) * valid.float()
            att = att / att.sum(dim=1, keepdim=True).clamp_min(1e-6)
            bev_tok = (att[..., None] * sampled).sum(dim=1)    # B,448,128
            bev_tok = self.bev_out(bev_tok) + 0.1 * query[None]
            with torch.no_grad():
                self.last_bev_stats = {
                    "bev_valid_frac": float(valid.float().mean()),
                    "bev_attn_entropy": float((-(att.clamp_min(1e-9).log() * att).sum(1)).mean()),
                    "bev_offset_abs_mean": float(off.abs().mean().detach()),
                    "perturb_deg": float(self.perturb_deg)}
            bev_tok = self.raw_norm(bev_tok)
            bev_tok = bev_tok - bev_tok.mean(dim=1, keepdim=True)
            bev_xy = torch.stack([cells[:, 1] / 14.0, cells[:, 0] / 18.0], dim=-1)
            bev_tok = bev_tok + self.xy_mlp(bev_xy)[None] \\
                + 0.1 * (self.modality[0] + self.time_embed)
            out["bev"] = bev_tok'''
rep(old_raw, new_bev)
rep('raw_cam = out["raw"].reshape(b, 4, TOK_CAM, 128)',
    'raw_cam = out["bev"].reshape(b, 4, TOK_CAM, 128)  # register over BEV token groups')

# ---- generate_arm perturb param
rep('prev_gen=None, warped_prev=None, prev_idx=None):',
    'prev_gen=None, warped_prev=None, prev_idx=None, perturb_deg=0.0):')
rep('''                full_tok, site_tokens, film_tok = assemble_sites(
                    branch_model, adapter, bt, drop=drop,
                    override=override)''',
    '''                branch_model.perturb_deg = float(perturb_deg)
                try:
                    full_tok, site_tokens, film_tok = assemble_sites(
                        branch_model, adapter, bt, drop=drop,
                        override=override)
                finally:
                    branch_model.perturb_deg = 0.0''')

# ---- diagnostics: adapter-output cosine + bev stats + perturb cosine
rep('''    print("PRETRAIN_DIAGNOSTICS", json.dumps(diag), flush=True)''',
    '''    with torch.no_grad():
        fa = assemble_tokens(branch_model, adapter, bt).float()
        fb = assemble_tokens(branch_model, adapter, bt_far).float()
        diag["adapter_output_cosine"] = float(F.cosine_similarity(fa, fb, dim=-1).mean())
        diag["bev_stats"] = dict(branch_model.last_bev_stats)
        branch_model.perturb_deg = 15.0
        tp = branch_model.branch_tokens(bt)["bev"].float()
        branch_model.perturb_deg = 0.0
        diag["bev_perturb15_cosine_vs_correct"] = float(
            F.cosine_similarity(toks["bev"].float(), tp, dim=-1).mean())
        diag["bev_perturb15_gap"] = float((toks["bev"].float() - tp).abs().mean())
    print("PRETRAIN_DIAGNOSTICS", json.dumps(diag), flush=True)''')
rep('diag["grad_raw"] = gnorm(raw_names);',
    'diag["grad_bev"] = gnorm(raw_names + ("bev",)); diag["grad_raw"] = diag["grad_bev"];')

open(p, "w").write(s)
print("patched ok", len(s))
