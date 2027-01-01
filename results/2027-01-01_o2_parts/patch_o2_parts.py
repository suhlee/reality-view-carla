import pathlib
p = pathlib.Path('/mnt/hdd/suhlee/o2-parts-20270101/o2_parts.py')
s = p.read_text()
def rep(old, new, cnt=1):
    global s
    assert old in s, 'NOT FOUND: ' + old[:120]
    s = s.replace(old, new, cnt)

rep('BRANCHES = ["raw", "geometry", "pose"]\nTOKEN_COUNTS = {"raw": 4 * TOK_CAM, "geometry": 4 * TOK_CAM + 288, "pose": 16}',
    'BRANCHES = ["raw", "geometry", "pose", "register"]\nTOKEN_COUNTS = {"raw": 4 * TOK_CAM, "geometry": 4 * TOK_CAM + 288, "pose": 16, "register": 8}\nPARTS_MODE = "none"  # none|register|condsep|both\nLAYER_MODE = "on"    # on=per-layer hooks, off=context tokens only')
rep('self.modality = nn.Parameter(torch.zeros(3, 1, 128))',
    'self.modality = nn.Parameter(torch.zeros(4, 1, 128))')
rep('self.null_tok = nn.Parameter(torch.zeros(3, 1, 128))',
    'self.null_tok = nn.Parameter(torch.zeros(4, 1, 128))')
rep('''            self.pose_norm = nn.LayerNorm(128)
''',
    '''            self.pose_norm = nn.LayerNorm(128)
            self.raw_norm = nn.LayerNorm(128)
            # Register tokens: 2 learned queries per camera, content-
            # dependent cross-attention over that camera's raw tokens
            # (camera x time synchronisation register, DriveWeave part).
            self.register_query = nn.Parameter(torch.zeros(4, 2, 128))
            nn.init.normal_(self.register_query, std=0.02)
            self.register_norm = nn.LayerNorm(128)
''')
# cam_tokens: content-only option + embedding helper
rep('''        def cam_tokens(self, feat, bt, modality_idx):
            b = feat.shape[0]
            t = feat.permute(0, 1, 3, 4, 2).reshape(b, 4, TOK_CAM, 128)
            pose = self.cam_pose_mlp(bt["cam_pose6"].float())[:, :, None, :]
            xy = self.xy_mlp(self.xy_cam)[None, None]
            xyv = self.xy_cam
            az = bt["yaw_d_rad"].float()[:, :, None] + xyv[None, None, :, 0] * 1.6580627893946132
            pitch = bt["cam_pose6"][:, :, 5].float() * 0.7853981633974483
            el = pitch[:, :, None] - xyv[None, None, :, 1] * 0.9250245035569946
            ray = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], dim=-1)
            t = t + pose + xy + self.ray_mlp(ray) + self.modality[modality_idx] + self.time_embed
            return t.reshape(b, 4 * TOK_CAM, 128)
''',
    '''        def cam_embed(self, bt, modality_idx):
            pose = self.cam_pose_mlp(bt["cam_pose6"].float())[:, :, None, :]
            xy = self.xy_mlp(self.xy_cam)[None, None]
            xyv = self.xy_cam
            az = bt["yaw_d_rad"].float()[:, :, None] + xyv[None, None, :, 0] * 1.6580627893946132
            pitch = bt["cam_pose6"][:, :, 5].float() * 0.7853981633974483
            el = pitch[:, :, None] - xyv[None, None, :, 1] * 0.9250245035569946
            ray = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], dim=-1)
            e = pose + xy + self.ray_mlp(ray) + self.modality[modality_idx] + self.time_embed
            return e.reshape(bt["dino"].shape[0], 4 * TOK_CAM, 128)

        def cam_tokens(self, feat, bt, modality_idx, content_only=False):
            b = feat.shape[0]
            t = feat.permute(0, 1, 3, 4, 2).reshape(b, 4 * TOK_CAM, 128)
            if content_only:
                return t
            return t + self.cam_embed(bt, modality_idx)
''')
rep('''        def map_tokens(self, feat, modality_idx, temporal=False):
            # feat B,128,h,w -> B,288,128
            f = F.adaptive_avg_pool2d(feat, (12, 24))
            t = f.flatten(2).transpose(1, 2)
            t = t + self.xy_mlp(self.xy_map)[None] \\
                + self.modality[modality_idx] + self.time_embed
            return t
''',
    '''        def map_tokens(self, feat, modality_idx, temporal=False,
                       content_only=False):
            f = F.adaptive_avg_pool2d(feat, (12, 24))
            t = f.flatten(2).transpose(1, 2)
            if content_only:
                return t
            t = t + self.xy_mlp(self.xy_map)[None] \\
                + self.modality[modality_idx] + self.time_embed
            return t
''')
# branch_tokens raw/geometry centering order + register
rep('''            out["raw"] = self.cam_tokens(dino + rgb_f, bt, 0)
''',
    '''            raw_tok = self.cam_tokens(dino + rgb_f, bt, 0,
                                      content_only=True)
            raw_tok = self.raw_norm(raw_tok)
            raw_tok = raw_tok - raw_tok.mean(dim=1, keepdim=True)
            raw_tok = raw_tok + self.xy_mlp(
                self.xy_cam.repeat(4, 1))[None] \\
                + 0.1 * self.cam_embed(bt, 0)
            out["raw"] = raw_tok
''')
rep('''            geom_tok = torch.cat([
                self.cam_tokens(dep_f, bt, 1),
                self.map_tokens(geom_f, 1)], dim=1)
            # Diagnostic combo: LayerNorm -> token centering -> xy.
            geom_tok = self.geom_norm(geom_tok)
            geom_tok = geom_tok - geom_tok.mean(dim=1, keepdim=True)
            geom_tok = geom_tok + self.xy_mlp(self.xy_geom_all)[None] \\
                + self.modality[1] + self.time_embed
''',
    '''            geom_tok = torch.cat([
                self.cam_tokens(dep_f, bt, 1, content_only=True),
                self.map_tokens(geom_f, 1, content_only=True)], dim=1)
            # Diagnostic combo: content LayerNorm -> centering -> xy,
            # scene-independent embeddings scaled 0.1 (token-collapse fix).
            geom_tok = self.geom_norm(geom_tok)
            geom_tok = geom_tok - geom_tok.mean(dim=1, keepdim=True)
            geom_tok = geom_tok + self.xy_mlp(self.xy_geom_all)[None] \\
                + 0.1 * (self.modality[1] + self.time_embed)
''')
rep('''            pose_tok = self.pose_query + self.pose_mlp(pose_in)[:, None, :] \\
                + self.modality[2] + self.time_embed
            out["pose"] = self.pose_norm(pose_tok)
            return out
''',
    '''            pose_tok = self.pose_query + self.pose_mlp(pose_in)[:, None, :]
            pose_tok = self.pose_norm(pose_tok)
            pose_tok = pose_tok - pose_tok.mean(dim=1, keepdim=True)
            out["pose"] = pose_tok + 0.1 * (self.modality[2]
                                            + self.time_embed)
            # Register: per-camera learned queries attend raw tokens.
            raw_cam = out["raw"].reshape(b, 4, TOK_CAM, 128)
            q = self.register_query[None].expand(b, 4, 2, 128)
            att = torch.softmax(
                q @ raw_cam.transpose(-1, -2) / (128 ** 0.5), dim=-1)
            reg = (att @ raw_cam).reshape(b, 8, 128)
            reg = self.register_norm(reg)
            reg = reg - reg.mean(dim=1, keepdim=True)
            out["register"] = reg + 0.1 * (self.modality[3]
                                           + self.time_embed)
            return out
''')
# adapter ctx proj for layer OFF
rep('''            self.tok_proj = nn.Linear(128, tok_dim)
            self.tok_norm = nn.LayerNorm(tok_dim)
''',
    '''            self.tok_proj = nn.Linear(128, tok_dim)
            self.tok_norm = nn.LayerNorm(tok_dim)
            self.ctx_proj = nn.Linear(tok_dim, flux_dim)
            nn.init.normal_(self.ctx_proj.weight, std=0.02)
            nn.init.zeros_(self.ctx_proj.bias)
''')
# hooks site index
s = s.replace('def double_hook(module, inputs, output, site=site):',
              'def double_hook(module, inputs, output, site=site, site_idx=site_no - 1):')
s = s.replace('def single_hook(module, inputs, output, site=site):',
              'def single_hook(module, inputs, output, site=site, site_idx=site_no - 1):')
s = s.replace('site(hid, state.tokens)',
              'site(hid, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens)')
s = s.replace('site(img, state.tokens)',
              'site(img, state.tokens[site_idx] if isinstance(state.tokens, list) else state.tokens)')
# assemble: register absent unless parts register/both; assemble_sites
rep('''    toks = branch_model.branch_tokens(bt)
    parts = []
    for bi, name in enumerate(BRANCHES):
        t = toks[name]
''',
    '''    toks = branch_model.branch_tokens(bt)
    parts = []
    for bi, name in enumerate(BRANCHES):
        t = toks[name]
        if name == "register" and PARTS_MODE not in ("register", "both"):
            t = branch_model.null_tok[bi].expand_as(t)
''')
rep('''    return adapter.project(torch.cat(parts, dim=1))


# ------------------------------------------------------------- FLUX side''',
    '''    return adapter.project(torch.cat(parts, dim=1))


def assemble_sites(branch_model, adapter, bt, drop=(), override=None,
                   drop_mask=None):
    """Full projected tokens + per-site token lists.

    Condition-separated injection (WanDrive part): geometry structured
    control only at middle sites (double-mid=1, single-mid=4);
    raw/pose/register at all sites. Without condsep every site gets
    all tokens (existing O2 behaviour).
    """
    full = assemble_tokens(branch_model, adapter, bt, drop=drop,
                           override=override, drop_mask=drop_mask)
    if PARTS_MODE not in ("condsep", "both"):
        return full, [full] * 6
    bounds, pos = {}, 0
    for name in BRANCHES:
        bounds[name] = (pos, pos + TOKEN_COUNTS[name])
        pos += TOKEN_COUNTS[name]
    import torch
    sites = []
    for si in range(6):
        names = BRANCHES if si in (1, 4) else \\
            [n for n in BRANCHES if n != "geometry"]
        sites.append(torch.cat(
            [full[:, bounds[n][0]:bounds[n][1]] for n in names], dim=1))
    return full, sites


def ctx_tokens(adapter, full):
    """Layer-OFF condition: pooled adapter tokens as context tokens."""
    import torch
    pooled = torch.nn.functional.adaptive_avg_pool1d(
        full.float().transpose(1, 2), 16).transpose(1, 2)
    return adapter.ctx_proj(pooled).to(torch.bfloat16)


# ------------------------------------------------------------- FLUX side''')
# diagnostics far gap + register grad
rep('''        diag[f"cosine_{name}"] = float(F.cosine_similarity(a, b, dim=-1).mean().detach())
''',
    '''        diag[f"cosine_{name}"] = float(F.cosine_similarity(a, b, dim=-1).mean().detach())
        diag[f"far_gap_{name}"] = float((a - b).abs().mean().detach())
''')
rep('diag["grad_raw"] = gnorm(raw_names); diag["grad_geometry"] = gnorm(geom_names)',
    'diag["grad_raw"] = gnorm(raw_names); diag["grad_geometry"] = gnorm(geom_names); diag["grad_register"] = gnorm(("register",)); diag["grad_pose"] = gnorm(("pose",))')
# train tokens/layer
rep('''            tokens = assemble_tokens(branch_model, adapter, bt,
                                     drop_mask=drop_mask)
''',
    '''            tokens, site_tokens = assemble_sites(
                branch_model, adapter, bt, drop_mask=drop_mask)
''')
rep('''            state.tokens = tokens
            state.txt_len = emb["prompt_embeds"].shape[1]
            state.img_len = packed.shape[1]
            state.enabled = True
''',
    '''            state.tokens = site_tokens if LAYER_MODE == "on" else None
            state.txt_len = emb["prompt_embeds"].shape[1]
            state.img_len = packed.shape[1]
            state.enabled = LAYER_MODE == "on"
            enc_hid = emb["prompt_embeds"]
            txt_ids = emb["txt_ids"].reshape(-1, 3)
            if LAYER_MODE == "off":
                enc_hid = torch.cat([enc_hid, ctx_tokens(adapter, tokens)],
                                    dim=1)
                txt_ids = torch.cat(
                    [txt_ids, torch.zeros(16, 3, device="cuda",
                                          dtype=txt_ids.dtype)], dim=0)
''')
rep('''                encoder_hidden_states=emb["prompt_embeds"],
                txt_ids=emb["txt_ids"].reshape(-1, 3),
''',
    '''                encoder_hidden_states=enc_hid,
                txt_ids=txt_ids,
''')
# metrics hole/boundary ssim
rep('''def metrics(final, gt, hole):
''',
    '''def ssim_map(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = box_blur(a), box_blur(b)
    var_a = np.maximum(box_blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(box_blur(b * b) - mu_b ** 2, 0)
    cov = box_blur(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)
            / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)))


def metrics(final, gt, hole):
''')
rep('''    if hole.any():
        d = final[hole].astype(np.float64) - gt[hole].astype(np.float64)
''',
    '''    smap = ssim_map(final.mean(-1), gt.mean(-1))
    if hole.any():
        out["hole_ssim"] = float(smap[hole].mean())
        dil = cv2.dilate(hole.astype(np.uint8),
                         np.ones((15, 15), np.uint8)) > 0
        ero = cv2.erode(hole.astype(np.uint8),
                        np.ones((15, 15), np.uint8)) > 0
        band = dil & ~ero
        out["boundary_ssim"] = float(smap[band].mean()) if band.any() else 0.0
        d = final[hole].astype(np.float64) - gt[hole].astype(np.float64)
''')
# generate layer/parts
rep('''                state.tokens = assemble_tokens(
                    branch_model, adapter, bt, drop=drop,
                    override=override)
                emb = embeds[weather_key(pids[i])]
                state.txt_len = emb["prompt_embeds"].shape[1]
                state.img_len = (IMG_H // 16) * (IMG_W // 16)
                state.enabled = True
''',
    '''                full_tok, site_tokens = assemble_sites(
                    branch_model, adapter, bt, drop=drop,
                    override=override)
                state.tokens = site_tokens if LAYER_MODE == "on" else None
                emb = embeds[weather_key(pids[i])]
                state.txt_len = emb["prompt_embeds"].shape[1]
                state.img_len = (IMG_H // 16) * (IMG_W // 16)
                state.enabled = LAYER_MODE == "on"
                prompt_embeds = emb["prompt_embeds"]
                if LAYER_MODE == "off":
                    prompt_embeds = torch.cat(
                        [prompt_embeds, ctx_tokens(adapter, full_tok)],
                        dim=1)
''')
rep('''            else:
                emb = embeds[weather_key(pids[i])]
                state.enabled = False
                state.tokens = None
            try:
                gen = pipe(
                    prompt_embeds=emb["prompt_embeds"],
''',
    '''            else:
                emb = embeds[weather_key(pids[i])]
                state.enabled = False
                state.tokens = None
                prompt_embeds = emb["prompt_embeds"]
            try:
                gen = pipe(
                    prompt_embeds=prompt_embeds,
''')
rep('max_sequence_length=256, strength=float(sigma),',
    'max_sequence_length=288, strength=float(sigma),')
# media arms
s = s.replace('arms_media = ["input", "prev_none", "prev_warp_s03",\n                  "prev_shuffle", "prev_nowarp"]',
              'arms_media = ["input", "prev_none", "prev_warp_s03",\n                  "all_remove", "all_shuffle"]')
s = s.replace('for arm in ("prev_warp_s03", "prev_none", "prev_seg8_s03"):',
              'for arm in ("prev_warp_s03", "all_remove", "all_shuffle"):')
# args parts/layer, init default None
rep('''    ap.add_argument("--init-from", default=PREV_CKPT_DEFAULT,''',
    '''    ap.add_argument("--parts", default="none",
                    choices=["none", "register", "condsep", "both"])
    ap.add_argument("--layer", default="on", choices=["on", "off"])
    ap.add_argument("--init-from", default=None,''')
rep('''    args = ap.parse_args()
''',
    '''    args = ap.parse_args()
    global PARTS_MODE, LAYER_MODE
    PARTS_MODE, LAYER_MODE = args.parts, args.layer
    print("PARTS", PARTS_MODE, "LAYER", LAYER_MODE, flush=True)
''')
# diagnostics gate abort
rep('''    diagnostics = pretrain_diagnostics(torch, branch_model, adapter, mm, dino_tok, pids, idx["train"]) if not args.eval_only else {}
''',
    '''    diagnostics = pretrain_diagnostics(torch, branch_model, adapter, mm, dino_tok, pids, idx["train"]) if not args.eval_only else {}
    bad = [n for n in ("raw", "geometry", "register")
           if diagnostics.get(f"cosine_{n}", 0) >= 0.99]
    if bad:
        with open(os.path.join(args.out, "diagnostics_abort.json"), "w") as f:
            json.dump({"parts": PARTS_MODE, "layer": LAYER_MODE,
                       "diagnostics": diagnostics, "bad": bad}, f, indent=2)
        print("DIAGNOSTIC_GATE_ABORT cosine>=0.99", bad, flush=True)
        return
''')
# eval arms replace block
import re
start = s.index('    eval_arms = [')
end = s.index('    final_imgs = {"eval15": {}, "disp50": {}}')
new_arms = '''    eval_arms = [
        ("prev_none", dict(prev_mode="none", sigma=0.3, **common)),
        ("prev_warp_no_adapter", dict(prev_mode="warp", sigma=0.3,
                                      use_adapter=False, **common)),
        ("prev_warp_s03", dict(prev_mode="warp", sigma=0.3, **common)),
        ("all_remove", dict(prev_mode="warp", sigma=0.3,
                            drop=tuple(BRANCHES), **common)),
        ("all_shuffle", dict(prev_mode="warp", sigma=0.3,
                             shuffle=tuple(BRANCHES), **common)),
        ("remove_register", dict(prev_mode="warp", sigma=0.3,
                                 drop=("register",), **common)),
        ("shuffle_register", dict(prev_mode="warp", sigma=0.3,
                                  shuffle=("register",), **common)),
        ("remove_geometry", dict(prev_mode="warp", sigma=0.3,
                                 drop=("geometry",), **common)),
        ("shuffle_geometry", dict(prev_mode="warp", sigma=0.3,
                                  shuffle=("geometry",), **common)),
        ("prev_shuffle", dict(prev_mode="shuffle", sigma=0.3, **common)),
    ]
    disp_arms = [
        ("prev_warp_s03", dict(prev_mode="warp", sigma=0.3,
                               sequential=True, **common)),
        ("all_remove", dict(prev_mode="warp", sigma=0.3, sequential=True,
                            drop=tuple(BRANCHES), **common)),
        ("all_shuffle", dict(prev_mode="warp", sigma=0.3, sequential=True,
                             shuffle=tuple(BRANCHES), **common)),
    ]
'''
s = s[:start] + new_arms + s[end:]
# delta loop guard
rep('''    for branch in BRANCHES:
        summary["control_deltas_eval15"][f"prev_warp_s03-remove_{branch}"] = \\
            round(ev["prev_warp_s03"]["ssim"] - ev[f"remove_{branch}"]["ssim"], 4)
        summary["control_deltas_eval15"][f"prev_warp_s03-shuffle_{branch}"] = \\
            round(ev["prev_warp_s03"]["ssim"]
                  - ev[f"shuffle_{branch}"]["ssim"], 4)
''',
    '''    for branch in BRANCHES:
        if f"remove_{branch}" in ev:
            summary["control_deltas_eval15"][f"prev_warp_s03-remove_{branch}"] = \\
                round(ev["prev_warp_s03"]["ssim"] - ev[f"remove_{branch}"]["ssim"], 4)
        if f"shuffle_{branch}" in ev:
            summary["control_deltas_eval15"][f"prev_warp_s03-shuffle_{branch}"] = \\
                round(ev["prev_warp_s03"]["ssim"]
                      - ev[f"shuffle_{branch}"]["ssim"], 4)
''') if 'prev_warp_s03-remove_{branch}' in s else None
rep('''    summary = {
        "probe":''',
    '''    summary = {
        "parts_mode": PARTS_MODE, "layer_mode": LAYER_MODE,
        "probe":''')
p.write_text(s)
print('patched ok', len(s))
