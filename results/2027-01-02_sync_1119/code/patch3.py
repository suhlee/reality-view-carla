import pathlib
p = pathlib.Path.home()/"suhlee/o2-sem-dense-20270102/o2_sem_dense.py"
s = p.read_text()
def rep(old,new,cnt=1):
    global s
    assert s.count(old)>=cnt, f"NOT FOUND: {old[:140]!r} count={s.count(old)}"
    s=s.replace(old,new,cnt)

rep('''            self.sem_dense_out = nn.Linear(128, 128)
''',
'''            self.sem_dense_out = nn.Linear(128, 128)
            # Dense-map collapse fix (measured 2027-01-02): uniform
            # resampler attention at init (entropy 6.104/6.105) made
            # dense cosine 0.9999. Diagnostics scale q/k x10
            # (entropy 2.62, cosine 0.805) then subtract dense
            # position-mean from 64 scenes (cosine ~0.42).
            self.sem_dense_norm2 = nn.LayerNorm(128)
            self.register_buffer("sem_dense_pos_mean",
                                 torch.zeros(1, 27 * 48, 128))
            self.register_buffer("sem_dense_pos_mean_ready",
                                 torch.zeros(1))
''')

rep('''            att = F.scaled_dot_product_attention(
                self.sem_dense_q(q), self.sem_dense_k(keys),
                self.sem_dense_v(keys))
            dense = self.sem_dense_out(att) + q
            return self.sem_film_norm(dense)''',
'''            att = F.scaled_dot_product_attention(
                self.sem_dense_q(q), self.sem_dense_k(keys),
                self.sem_dense_v(keys))
            dense = self.sem_film_norm(self.sem_dense_out(att) + 0.1 * q)
            if float(self.sem_dense_pos_mean_ready) > 0.5:
                dense = self.sem_dense_norm2(
                    dense - self.sem_dense_pos_mean)
            return dense''')

rep('''        print("SEM_COSINE_ATTEMPTS", sem_attempts, flush=True)
    toks = branch_model.branch_tokens(bt)''',
'''        print("SEM_COSINE_ATTEMPTS", sem_attempts, flush=True)
    # Dense-map collapse remediation: sharpen resampler attention,
    # then dense position-mean centering.
    sem_dense_attempts = []
    with torch.no_grad():
        def _dense_cos():
            a = branch_model.semantic_dense(bt).float()
            b = branch_model.semantic_dense(bt_far).float()
            return float(F.cosine_similarity(a, b, dim=-1).mean())
        sem_dense_attempts.append(
            {"attempt": 0, "cosine_semantic_dense": _dense_cos(),
             "fix": "none"})
        if sem_dense_attempts[-1]["cosine_semantic_dense"] > 0.95:
            branch_model.sem_dense_q.weight.mul_(10.0)
            branch_model.sem_dense_k.weight.mul_(10.0)
            sem_dense_attempts.append(
                {"attempt": 1, "cosine_semantic_dense": _dense_cos(),
                 "fix": "resampler q/k weight x10 (attention sharpening)"})
        if float(branch_model.sem_dense_pos_mean_ready) < 0.5:
            ds = []
            for s0 in range(0, 64, 8):
                b64 = batch_tensors(torch, mm, dino_tok,
                                    train_idx[s0:s0 + 8])
                ds.append(branch_model.semantic_dense(b64).float())
            branch_model.sem_dense_pos_mean.copy_(
                torch.cat(ds, 0).mean(0, keepdim=True))
            branch_model.sem_dense_pos_mean_ready.fill_(1.0)
            sem_dense_attempts.append(
                {"attempt": 2, "cosine_semantic_dense": _dense_cos(),
                 "fix": "dense position-mean centering from 64 train "
                        "scenes + LayerNorm"})
        print("SEM_DENSE_COSINE_ATTEMPTS", sem_dense_attempts, flush=True)
    toks = branch_model.branch_tokens(bt)''')

rep('''            "semantic_cosine_attempts": sem_attempts,''',
'''            "semantic_cosine_attempts": sem_attempts,
            "semantic_dense_cosine_attempts": sem_dense_attempts,''')

rep('''        "grad_ratio_semantic_over_geometry_0.2_5": bool(
            diag.get("grad_ratio_semantic_over_geometry") is not None
            and 0.2 <= diag["grad_ratio_semantic_over_geometry"] <= 5.0),
    }''',
'''        "grad_ratio_semantic_over_geometry_0.2_5": bool(
            diag.get("grad_ratio_semantic_over_geometry") is not None
            and 0.2 <= diag["grad_ratio_semantic_over_geometry"] <= 5.0),
        "cosine_semantic_dense_le_0.95": bool(
            diag.get("cosine_semantic_dense", 9) <= 0.95),
        "adapter_output_cosine_semantic_le_0.95": bool(
            diag.get("adapter_output_cosine_semantic", 9) <= 0.95),
        "grad_note": "gradient ratios from token-MSE diagnostic loss, "
                     "not training loss; recorded gate, only "
                     "cosine>=0.99 bans main training",
    }''')

p.write_text(s)
print("PATCH3_OK len",len(s))

