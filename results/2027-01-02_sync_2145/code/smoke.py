import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/home/suhlee/suhlee/aa-bev-query-20270102")
import aa_probe as A
pids, mm, dino, idx = A.load_pcache(A.PCACHE_DEFAULT)
bm = A.build_branch_model(torch)
bt = A.batch_tensors(torch, mm, dino, idx["train"][:8])
hard = A.hard_negative_map(mm, pids, idx["train"][:8], idx["train"])
btf = A.batch_tensors(torch, mm, dino, idx["train"][:8], src_idxs=[hard[i] for i in idx["train"][:8]])
t = bm.branch_tokens(bt); tf = bm.branch_tokens(btf)
for k in A.BRANCHES:
    cos = float(F.cosine_similarity(t[k].float(), tf[k].float(), dim=-1).mean())
    print(k, tuple(t[k].shape), "cos_far", round(cos,4), "gap", round(float((t[k]-tf[k]).abs().mean()),4))
print("bev_stats", bm.last_bev_stats)
bm.perturb_deg = 15.0
tp = bm.branch_tokens(bt)["bev"]; bm.perturb_deg = 0.0
print("perturb15 cos", round(float(F.cosine_similarity(t["bev"].float(), tp.float(), dim=-1).mean()),4),
      "gap", round(float((t["bev"]-tp).abs().mean()),4), bm.last_bev_stats)
loss = sum(v.float().pow(2).mean() for v in t.values()); loss.backward()
g = {n: float(p.grad.float().norm()) for n,p in bm.named_parameters() if "bev" in n and p.grad is not None}
print("bev grads", {k: round(v,5) for k,v in g.items()})
print("SMOKE_OK")
