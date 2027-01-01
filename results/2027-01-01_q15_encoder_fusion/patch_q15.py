import pathlib
p = pathlib.Path("/mnt/hdd/suhlee/o2-flux-queue-20261230/code/q15_encoder_fusion.py")
s = p.read_text()
orig = s

def rep(old, new):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new, 1)

# 1) stage a arms: add centered + layer-injection OFF arms (original 4 unchanged)
rep('''def stage_arms(stage):
    if stage == "a":
        return ("channel", "fusion", "fusion_remove", "fusion_shuffle")''',
'''def stage_arms(stage):
    if stage == "a":
        # Original 4 arms unchanged (Q14 comparability). Added 2027-01-01:
        # fusion_centered = branch feats spatial-mean centered before FiLM
        # (geometry centering check), fusion_off = FiLM layer injection OFF
        # (capacity / layer on-off control, semantic branch unused).
        return ("channel", "fusion", "fusion_remove", "fusion_shuffle",
                "fusion_centered", "fusion_off")''')

# 2) fusion model: center / film_on options
rep("def build_fusion_model(torch, widths, base=32):",
    "def build_fusion_model(torch, widths, base=32, center=False, film_on=True):")
rep('''        def _fuse(self, feat, branch_feats, stage):
            for name in self.branch_names:
                scale, shift = self.film[name][stage](
                    branch_feats[name][stage]).chunk(2, dim=1)''',
'''        def _fuse(self, feat, branch_feats, stage):
            if not film_on:
                return feat
            for name in self.branch_names:
                bf = branch_feats[name][stage]
                if center:
                    # token-centering analogue for dense feats: remove the
                    # per-sample spatial common mode before FiLM.
                    bf = bf - bf.mean(dim=(2, 3), keepdim=True)
                scale, shift = self.film[name][stage](bf).chunk(2, dim=1)''')
rep('''def build_arm_model(torch, stage, arm, widths):
    if arm == "channel":
        return Q5.build_model(torch, 16)
    return build_fusion_model(torch, widths)''',
'''def build_arm_model(torch, stage, arm, widths):
    if arm == "channel":
        return Q5.build_model(torch, 16)
    return build_fusion_model(torch, widths,
                              center=(arm == "fusion_centered"),
                              film_on=(arm != "fusion_off"))''')

# 3) torch VRAM guard (nvidia-smi NVML mismatch on sub2) + centering diagnostic
rep('''def train_arm(torch, stage, arm, seed, data, widths):
    torch.manual_seed(seed)''',
'''def guard_torch():
    # Q5.guard uses nvidia-smi, which fails on sub2 (NVML driver/library
    # mismatch, rc=18). Measure with torch instead; wait only our work.
    import torch as _t
    waited = 0
    while True:
        free, total = _t.cuda.mem_get_info()
        if free >= 6144 * 1048576:
            return
        print("GUARD_WAIT torch free<6144MiB", free // 1048576, waited,
              flush=True)
        time.sleep(60); waited += 60
        if waited > 3600:
            raise SystemExit(124)


Q5.guard = guard_torch


def centering_diag(torch, model, data):
    """Correct vs far-shuffle semantic-branch feat cosine, raw vs centered."""
    import torch.nn.functional as F
    model.eval()
    idx = list(range(0, min(len(data), 8 * 37), 37))[:8]
    def feats(i):
        item, _y, _m = data[i]
        _x, branches = item
        bp = np.pad(branches["semantic"], ((0, 0), (0, 16), (0, 0)),
                    mode="edge")
        with torch.no_grad():
            return model.branches["semantic"](
                torch.as_tensor(bp[None], device="cuda"))
    out = {}
    for st in range(4):
        raw, cen = [], []
        for i in idx:
            a = feats(i)[st].float()
            b = feats((i + 37 * 8) % len(data))[st].float()
            raw.append(float(F.cosine_similarity(
                a.flatten(1), b.flatten(1), dim=1).mean()))
            ac = a - a.mean(dim=(2, 3), keepdim=True)
            bc = b - b.mean(dim=(2, 3), keepdim=True)
            cen.append(float(F.cosine_similarity(
                ac.flatten(1), bc.flatten(1), dim=1).mean()))
        out[f"stage{st}"] = {"cosine_raw": round(float(np.mean(raw)), 5),
                             "cosine_centered": round(float(np.mean(cen)), 5)}
    print("Q15_CENTERING_DIAG", json.dumps(out), flush=True)
    model.train()
    return out


def train_arm(torch, stage, arm, seed, data, widths):
    torch.manual_seed(seed)''')

rep('''    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)''',
'''    if arm == "fusion" and seed == 0 and stage == "a":
        centering_diag(torch, model, data)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)''')

# 4) aggregate design note
rep('''                 "design": "one dedicated encoder per CARLA input type, "
                           "FiLM fusion at UNet e1..e4; remove/shuffle "
                           "only the newly added input"}''',
'''                 "design": "one dedicated encoder per CARLA input type, "
                           "FiLM fusion at UNet e1..e4; remove/shuffle "
                           "only the newly added input; stage a added arms "
                           "fusion_centered (branch spatial-mean centering "
                           "before FiLM) and fusion_off (FiLM layer "
                           "injection OFF) 2027-01-01; 768x432 cache, "
                           "native 1920 아님; diagnostic ceiling"}''')

assert s != orig
p.write_text(s)
print("PATCHED", len(orig), "->", len(s))
