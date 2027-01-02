import pathlib
p = pathlib.Path.home()/"suhlee/o2-sem-dense-20270102/o2_sem_dense.py"
s = p.read_text()
def rep(old,new,cnt=1):
    global s
    assert s.count(old)>=cnt, f"NOT FOUND: {old[:120]!r} count={s.count(old)}"
    s=s.replace(old,new,cnt)

rep('"""O3 unobserved-separation probe',
    '"""O2 semantic adapter-channel re-experiment (sub2, 2027-01-02, Lee 09:01): semantic_completed+uncertainty dense FiLM forced channel (learned spatial resampler to 27x48 output token grid, separate from geometry dense), injection RMS/hidden RMS cap sweep, semantic position-mean centering token-collapse fix, adapter-output cosine re-measure. Based on O3 copy. Original O3 doc: O3 unobserved-separation probe')

rep('GEOM_WEIGHT = 2.0  # geometry dense strong (post-projection, LayerNorm-proof)',
    '''GEOM_WEIGHT = 2.0  # geometry dense strong (post-projection, LayerNorm-proof)
SEM_RMS_CAP = 0.15   # semantic dense FiLM injection RMS/hidden RMS cap (sweep axis)
GEOM_RMS_CAP = 0.15  # geometry dense FiLM cap
ATTN_RMS_CAP = 0.15  # cross-attention injection cap
SEM_DENSE_WEIGHT = 1.0''')

# --- BranchEncoders init additions ---
rep('''            self.sem_norm = nn.LayerNorm(128)
''',
'''            self.sem_norm = nn.LayerNorm(128)
            # Semantic token-collapse fix (measured 2027-01-02):
            # semantic content cosine correct-vs-far was 0.988-0.990
            # (common layout dominates; xy scaling does not fix it).
            # Per-position dataset-mean centering (64 train scenes,
            # estimated in pretrain diagnostics, frozen buffer) then
            # LayerNorm -> centering -> xy gave cosine 0.583.
            self.sem_norm2 = nn.LayerNorm(128)
            self.register_buffer("sem_pos_mean",
                                 torch.zeros(1, 4 * TOK_CAM, 128))
            self.register_buffer("sem_pos_mean_ready",
                                 torch.zeros(1))
            self.sem_film_norm = nn.LayerNorm(128)
            self.sem_global = nn.Linear(128, 128)
            # Dense semantic resampler: learned queries on the
            # 27x48 FLUX image-token grid (768x432/16) cross-attend
            # camera semantic tokens. This is a learned spatial
            # resampler to the output token grid, NOT a geometric
            # projection (pcache has no output-view semantic cache
            # or fisheye intrinsics); labelled as such everywhere.
            self.sem_dense_query = nn.Parameter(
                torch.zeros(1, 27 * 48, 128))
            nn.init.normal_(self.sem_dense_query, std=0.02)
            xyd = []
            for yy in range(27):
                for xx in range(48):
                    xyd.append([xx / 47 * 2 - 1, yy / 26 * 2 - 1])
            self.register_buffer("xy_dense",
                                 torch.tensor(xyd, dtype=torch.float32))
            self.sem_dense_q = nn.Linear(128, 128)
            self.sem_dense_k = nn.Linear(128, 128)
            self.sem_dense_v = nn.Linear(128, 128)
            self.sem_dense_out = nn.Linear(128, 128)
''')

# --- factor semantic cam feat + content + dense + global methods ---
# Insert helper methods before branch_tokens
rep('''        def branch_tokens(self, bt):
''',
'''        def _sem_cam_feat(self, bt):
            """semantic_completed + uncertainty -> B,4,128,8,14."""
            import torch.nn.functional as F
            b = bt["sem"].shape[0]
            sem = bt["sem"].long().clamp(0, 63)  # B,4,72,128
            known = (sem > 0).float()
            emb = self.sem_embed(sem)
            emb = emb.permute(0, 1, 4, 2, 3).reshape(b * 4, 128, 72, 128)
            kn = known.reshape(b * 4, 1, 72, 128)
            def _blur(x):
                return F.avg_pool2d(
                    F.pad(x, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
            completed = _blur(emb * kn) / _blur(kn).clamp_min(1e-4)
            emb_c = emb * kn + completed * (1 - kn)
            unc = 1.0 - _blur(kn)
            sem_f = self.sem_cnn(torch.cat([emb_c, unc], dim=1))
            sem_f = F.adaptive_avg_pool2d(sem_f, (POOL_H, POOL_W))
            return sem_f.reshape(b, 4, 128, POOL_H, POOL_W)

        def semantic_content_pre(self, bt):
            """Centered LayerNorm semantic content, before pos-mean."""
            sem_f = self._sem_cam_feat(bt)
            sem_tok = self.cam_tokens(sem_f, bt, 5, content_only=True)
            sem_tok = self.sem_norm(sem_tok)
            return sem_tok - sem_tok.mean(dim=1, keepdim=True)

        def semantic_content(self, bt):
            """Pos-mean centred semantic content (collapse fix)."""
            c = self.semantic_content_pre(bt)
            if float(self.sem_pos_mean_ready) > 0.5:
                c = self.sem_norm2(c - self.sem_pos_mean)
                c = c - c.mean(dim=1, keepdim=True)
            return c

        def semantic_dense(self, bt):
            """Dense semantic map B,1296,128 on output token grid.

            Learned spatial resampler (queries carry output-grid xy)
            over pos-mean-centred camera semantic tokens (keys carry
            camera xy/pose). Separate from geometry dense; position
            is preserved through query xy + per-token FiLM injection,
            not through cross-attention token pooling alone.
            """
            import torch.nn.functional as F
            c = self.semantic_content(bt)
            keys = c + 0.1 * self.cam_embed(bt, 5)
            q = self.sem_dense_query + self.xy_mlp(self.xy_dense)[None]
            att = F.scaled_dot_product_attention(
                self.sem_dense_q(q), self.sem_dense_k(keys),
                self.sem_dense_v(keys))
            dense = self.sem_dense_out(att) + q
            return self.sem_film_norm(dense)

        def semantic_global(self, bt):
            """Global semantic embedding for far-scene InfoNCE."""
            import torch.nn.functional as F
            sem = bt["sem"].long().clamp(0, 63)
            known = (sem > 0).float()
            emb = self.sem_embed(sem)  # B,4,72,128,128
            w = known[..., None]
            pooled = (emb * w).sum(dim=(1, 2, 3)) / w.sum(
                dim=(1, 2, 3)).clamp_min(1.0)
            return F.normalize(self.sem_global(pooled), dim=-1)

        def branch_tokens(self, bt):
''')

# Replace semantic block inside branch_tokens with factored version
old_sem = '''            # Semantic: semantic_completed (unknown/void pixels filled
            # by masked local propagation of known class embeddings)
            # + uncertainty channel (1 - local known fraction).
            sem = bt["sem"].long().clamp(0, 63)  # B,4,72,128
            known = (sem > 0).float()
            emb = self.sem_embed(sem)  # B,4,72,128,128
            emb = emb.permute(0, 1, 4, 2, 3).reshape(b * 4, 128, 72, 128)
            kn = known.reshape(b * 4, 1, 72, 128)
            def _blur(x):
                return F.avg_pool2d(
                    F.pad(x, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
            completed = _blur(emb * kn) / _blur(kn).clamp_min(1e-4)
            emb_c = emb * kn + completed * (1 - kn)
            unc = 1.0 - _blur(kn)
            sem_f = self.sem_cnn(torch.cat([emb_c, unc], dim=1))
            sem_f = F.adaptive_avg_pool2d(sem_f, (POOL_H, POOL_W))
            sem_f = sem_f.reshape(b, 4, 128, POOL_H, POOL_W)
            sem_tok = self.cam_tokens(sem_f, bt, 5, content_only=True)
            sem_tok = self.sem_norm(sem_tok)
            sem_tok = sem_tok - sem_tok.mean(dim=1, keepdim=True)
            out["semantic"] = sem_tok + self.xy_mlp(
                self.xy_cam.repeat(4, 1))[None] \\
                + 0.1 * (self.modality[5] + self.time_embed)
'''
new_sem = '''            # Semantic: semantic_completed + uncertainty, dedicated
            # encoder, pos-mean centering collapse fix (see init).
            out["semantic"] = self.semantic_content(bt) + self.xy_mlp(
                self.xy_cam.repeat(4, 1))[None] \\
                + 0.1 * (self.modality[5] + self.time_embed)
'''
rep(old_sem,new_sem)

# --- AdapterState sem_film ---
rep('        self.film = None        # dense geometry tokens B,1296,128\n',
    '        self.film = None        # dense geometry tokens B,1296,128\n        self.sem_film = None    # dense semantic tokens B,1296,128\n')

# CrossInject cap parameterised + post ratio
rep('''                self.last_rms_ratio = float(
                    (d_rms / (x_rms + 1e-6)).mean())
                scale = (0.15 * x_rms / (d_rms + 1e-6)).clamp(max=1.0)''',
'''                self.last_rms_ratio = float(
                    (d_rms / (x_rms + 1e-6)).mean())
                scale = (ATTN_RMS_CAP * x_rms / (d_rms + 1e-6)).clamp(max=1.0)
                self.last_rms_ratio_post = float(
                    (d_rms * scale / (x_rms + 1e-6)).mean())''')

# Adapter sem_film head + film_delta cap + sem_film_delta
rep('''            self.film = nn.Linear(128, 2 * flux_dim)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
''',
'''            self.film = nn.Linear(128, 2 * flux_dim)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
            # Dense semantic FiLM: SEPARATE head from geometry film,
            # zero-init, own RMS cap (sweep axis), middle sites.
            self.sem_film = nn.Linear(128, 2 * flux_dim)
            nn.init.zeros_(self.sem_film.weight)
            nn.init.zeros_(self.sem_film.bias)
            self.last_sem_rms_ratio_by_site = {}
            self.last_sem_rms_ratio_post_by_site = {}
''')

rep('''        def film_delta(self, hid, film_tok):
            dtype = hid.dtype
            ss = self.film(film_tok.float())
            scale, shift = ss.chunk(2, dim=-1)
            delta = shift + torch.tanh(scale) * 0.1 * hid.float()
            with torch.no_grad():
                d_rms = delta.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                x_rms = hid.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                self.last_film_rms_ratio = float((d_rms / (x_rms + 1e-6)).mean())
                cap = (0.15 * x_rms / (d_rms + 1e-6)).clamp(max=1.0)
            return (delta * cap).to(dtype)
''',
'''        def _film_delta(self, hid, film_tok, head, cap_value):
            dtype = hid.dtype
            ss = head(film_tok.float())
            scale, shift = ss.chunk(2, dim=-1)
            delta = shift + torch.tanh(scale) * 0.1 * hid.float()
            with torch.no_grad():
                d_rms = delta.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                x_rms = hid.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                ratio = float((d_rms / (x_rms + 1e-6)).mean())
                cap = (cap_value * x_rms / (d_rms + 1e-6)).clamp(max=1.0)
                ratio_post = float((d_rms * cap / (x_rms + 1e-6)).mean())
            return (delta * cap).to(dtype), ratio, ratio_post

        def film_delta(self, hid, film_tok):
            delta, ratio, ratio_post = self._film_delta(
                hid, film_tok, self.film, GEOM_RMS_CAP)
            self.last_film_rms_ratio = ratio
            self.last_film_rms_ratio_post = ratio_post
            return delta

        def sem_film_delta(self, hid, sem_tok, site_idx):
            delta, ratio, ratio_post = self._film_delta(
                hid, sem_tok, self.sem_film, SEM_RMS_CAP)
            self.last_sem_rms_ratio_by_site[site_idx] = ratio
            self.last_sem_rms_ratio_post_by_site[site_idx] = ratio_post
            self.last_sem_film_rms_ratio = ratio
            self.last_sem_film_rms_ratio_post = ratio_post
            return delta
''')

# Hooks: add sem term (hid variant x2, img variant x2)
old_hid = '(adapter.film_delta(hid, state.film) if (state.film is not None and site_idx in (1, 4)) else 0)'
new_hid = old_hid + ' + (adapter.sem_film_delta(hid, state.sem_film, site_idx) if (state.sem_film is not None and site_idx in (1, 4)) else 0)'
assert s.count(old_hid)==2, s.count(old_hid)
s=s.replace(old_hid,new_hid)
old_img = '(adapter.film_delta(img, state.film) if (state.film is not None and site_idx in (1, 4)) else 0)'
new_img = old_img + ' + (adapter.sem_film_delta(img, state.sem_film, site_idx) if (state.sem_film is not None and site_idx in (1, 4)) else 0)'
assert s.count(old_img)==2, s.count(old_img)
s=s.replace(old_img,new_img)

# assemble_sites: return sem_film too, sem_dense_mode
rep('''def assemble_sites(branch_model, adapter, bt, drop=(), override=None,
                   drop_mask=None):''',
'''def assemble_sites(branch_model, adapter, bt, drop=(), override=None,
                   drop_mask=None, sem_dense_mode="on"):''')
rep('''    full = assemble_tokens(branch_model, adapter, bt, drop=drop,
                           override=override, drop_mask=drop_mask)
    # Dense geometry FiLM tokens; geometry remove/drop closes it,
    # geometry shuffle is handled by caller via film_override.
    film = branch_model.geometry_dense(bt) * GEOM_WEIGHT
    if "geometry" in drop:
        film = film * 0.0
    elif drop_mask is not None and "geometry" in drop_mask:
        film = film * (1 - drop_mask["geometry"].float().view(-1, 1, 1))
    if PARTS_MODE not in ("condsep", "both"):
        return full, [full] * 6, film''',
'''    # sem_dense_mode: on = token+dense, off = token only (dense
    # zeroed), only = dense only (semantic tokens nulled).
    drop_tokens = tuple(drop) + (("semantic",)
        if sem_dense_mode == "only" and "semantic" not in drop else ())
    full = assemble_tokens(branch_model, adapter, bt, drop=drop_tokens,
                           override=override, drop_mask=drop_mask)
    # Dense geometry FiLM tokens; geometry remove/drop closes it,
    # geometry shuffle is handled by caller via film_override.
    film = branch_model.geometry_dense(bt) * GEOM_WEIGHT
    if "geometry" in drop:
        film = film * 0.0
    elif drop_mask is not None and "geometry" in drop_mask:
        film = film * (1 - drop_mask["geometry"].float().view(-1, 1, 1))
    # Dense semantic FiLM tokens (separate head/cap); semantic
    # remove/drop closes it, shuffle handled by caller override.
    sem_film = branch_model.semantic_dense(bt) * SEM_DENSE_WEIGHT
    if sem_dense_mode == "off" or "semantic" in drop:
        sem_film = sem_film * 0.0
    elif drop_mask is not None and "semantic" in drop_mask:
        sem_film = sem_film * (1 - drop_mask["semantic"].float().view(-1, 1, 1))
    if PARTS_MODE not in ("condsep", "both"):
        return full, [full] * 6, film, sem_film''')
rep('    return full, sites, film\n','    return full, sites, film, sem_film\n')

p.write_text(s)
print("PATCH1_OK len",len(s))

