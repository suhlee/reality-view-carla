#!/usr/bin/env python3
"""C 조건 강화 prep: 기존 c-direct-prep에 rich 채널 12개 추가.
- BEV RGB 3 (깊이 투영 BEV 색, b-depth-dataset-depth bev)
- 의미 의사라벨 8 (DINO PCA64 특징 BEV kmeans8, 시맨틱 GT 아님)
- 높이 기울기 1 (extra 높이 맵 gradient magnitude)
출력 /mnt/data/c-rich-prep (기존 memmap은 symlink, rich.f16 신규)"""
import json, os
import numpy as np
from PIL import Image

SRC = "/mnt/data/c-direct-prep"; DST = "/mnt/data/c-rich-prep"
DS = os.path.expanduser("~/carla-work/b-depth-dataset-depth")
os.makedirs(DST, exist_ok=True)
for f in os.listdir(SRC):
    dst = os.path.join(DST, f)
    if os.path.islink(dst) or os.path.exists(dst): os.remove(dst)
    os.symlink(os.path.join(SRC, f), dst)
meta = json.load(open(os.path.join(SRC, "prep_meta.json")))
pairs = meta["pairs"]; n = len(pairs)
manifest = {p["id"]: p for p in
            json.load(open(os.path.join(DS, "manifest.json")))["pairs"]}
feats = np.memmap(os.path.join(SRC, "bev_feat.f16"), dtype=np.float16,
                  mode="r", shape=(n, 120, 120, 64))
weights = np.memmap(os.path.join(SRC, "bev_weight.f16"), dtype=np.float16,
                    mode="r", shape=(n, 120, 120))
extra = np.memmap(os.path.join(SRC, "bev_extra.f16"), dtype=np.float16,
                  mode="r", shape=(n, 120, 120, 3))
# kmeans8 on train observed cells (seed0)
rng = np.random.default_rng(0); samples = []
for i, p in enumerate(pairs):
    if p["split"] != "train": continue
    w = np.asarray(weights[i], dtype=np.float32)
    cells = np.asarray(feats[i], dtype=np.float32)[w > 0.01]
    idx = rng.choice(len(cells), size=min(3000, len(cells)), replace=False)
    samples.append(cells[idx])
X = np.concatenate(samples, 0)
mu, sd = X.mean(0), X.std(0) + 1e-6; Xn = (X - mu) / sd
cent = Xn[rng.choice(len(Xn), 8, replace=False)]
for it in range(30):
    d = ((Xn[:, None, :] - cent[None]) ** 2).sum(-1)
    lab = d.argmin(1)
    for k in range(8):
        if (lab == k).any(): cent[k] = Xn[lab == k].mean(0)
print("kmeans sizes", np.bincount(lab, minlength=8), flush=True)
rich = np.memmap(os.path.join(DST, "rich.f16"), dtype=np.float16,
                 mode="w+", shape=(n, 120, 120, 12))
for i, p in enumerate(pairs):
    bev = np.asarray(Image.open(os.path.join(
        DS, manifest[p["id"]]["bev"])).convert("RGB")
        .resize((120, 120), Image.BILINEAR), dtype=np.float32) / 127.5 - 1
    f = (np.asarray(feats[i], dtype=np.float32) - mu) / sd
    d = ((f.reshape(-1, 1, 64) - cent[None]) ** 2).sum(-1)
    lab = d.argmin(1).reshape(120, 120)
    onehot = np.eye(8, dtype=np.float32)[lab] * 2 - 1
    w = np.asarray(weights[i], dtype=np.float32)
    onehot[w <= 0.01] = 0
    hgt = np.asarray(extra[i, :, :, 0], dtype=np.float32)
    gy, gx = np.gradient(hgt)
    grad = np.clip(np.sqrt(gx**2 + gy**2), 0, 2)[..., None] - 0.5
    rich[i] = np.concatenate([bev, onehot, grad], -1).astype(np.float16)
    if (i + 1) % 100 == 0: print(i + 1, flush=True)
rich.flush()
meta["cond_channels"] = 80
meta["rich_channels"] = "bev_rgb3 + dino_kmeans8_onehot + height_grad1"
os.remove(os.path.join(DST, "prep_meta.json"))
json.dump(meta, open(os.path.join(DST, "prep_meta.json"), "w"),
          ensure_ascii=False, indent=2)
# prep_meta symlink was replaced by real file above (remove first)
print("done", n)
