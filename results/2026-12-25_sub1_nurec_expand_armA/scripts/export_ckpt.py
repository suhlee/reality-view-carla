#!/usr/bin/env python3
"""Export Lightning fine-tune checkpoint to pa-multiview .pth format:
start from base weights, overwrite keys present (shape-matched) in ckpt."""
import argparse, torch
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
base = torch.load(a.base, map_location="cpu", weights_only=False)
print("base type", type(base), "keys", len(base) if hasattr(base, "__len__") else "-")
if isinstance(base, dict) and "state_dict" in base and not any(
        torch.is_tensor(v) for v in base.values()):
    base_sd = base["state_dict"]; wrapper = "state_dict"
else:
    base_sd = base; wrapper = None
print("base_sd keys", len(base_sd), "sample", list(base_sd)[:5])
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
print("ckpt keys", list(ck)[:10] if isinstance(ck, dict) else type(ck))
sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
print("ckpt sd keys", len(sd), "sample", list(sd)[:5])
# try prefixes
for pref in ["", "model.", "system.model.", "module."]:
    hit = sum(1 for k in base_sd if pref + k in sd)
    print("prefix", repr(pref), "hits", hit, "/", len(base_sd))
best = max(["", "model.", "system.model.", "module."],
           key=lambda p: sum(1 for k in base_sd if p + k in sd))
merged, replaced, shape_bad, changed = dict(base_sd), 0, 0, 0
for k in base_sd:
    ck_k = best + k
    if ck_k in sd:
        if sd[ck_k].shape == base_sd[k].shape:
            if not torch.equal(sd[ck_k].float(), base_sd[k].float()):
                changed += 1
            merged[k] = sd[ck_k].to(base_sd[k].dtype); replaced += 1
        else:
            shape_bad += 1; print("shape mismatch", k, tuple(sd[ck_k].shape), tuple(base_sd[k].shape))
print(f"prefix={best!r} replaced={replaced} changed={changed} shape_bad={shape_bad} kept_base={len(base_sd)-replaced}")
extra = [k for k in sd if k.startswith(best) and k[len(best):] not in base_sd]
print("ckpt extra keys (not in base):", len(extra), extra[:10])
out = {"state_dict": merged} if wrapper else merged
torch.save(out, a.out)
print("EXPORT_OK", a.out)
