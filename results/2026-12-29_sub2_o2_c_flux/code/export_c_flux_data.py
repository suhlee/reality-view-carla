#!/usr/bin/env python3
"""Export C 68ch cond (68,72,128) + GT jpgs for sub2 C FLUX probe. Run on main."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/carla-work"))
from c_reverify import load_cond2

PREP = "/mnt/data/c-cam1920-prep"
DS = os.path.expanduser("~/carla-work/b-depth1920-dataset")
OUT = "/mnt/data/c-flux-export"
os.makedirs(os.path.join(OUT, "gt"), exist_ok=True)
meta = json.load(open(os.path.join(PREP, "prep_meta.json")))
pairs = meta["pairs"]
mean = np.array(meta["feat_mean"], dtype=np.float32)
std = np.array(meta["feat_std"], dtype=np.float32)
manifest = json.load(open(os.path.join(DS, "manifest.json")))
print("pairs", len(pairs), "manifest type", type(manifest))
# manifest: find gt path per id
gtmap = {}
def walk(o):
    if isinstance(o, dict):
        if "id" in o:
            for k, v in o.items():
                if isinstance(v, str) and v.endswith(".png"):
                    gtmap[o["id"]] = v
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
walk(manifest)
print("gtmap", len(gtmap))
conds = np.zeros((len(pairs), 68, 72, 128), dtype=np.float16)
from PIL import Image
rows = []
for i, p in enumerate(pairs):
    conds[i] = load_cond2(PREP, i, mean, std, len(pairs)).astype(np.float16)
    src = gtmap.get(p["id"])
    if src and not os.path.isabs(src):
        src = os.path.join(DS, src)
    ok = bool(src and os.path.exists(src))
    if ok:
        Image.open(src).convert("RGB").resize((768, 432)).save(
            os.path.join(OUT, "gt", p["id"] + ".jpg"), quality=92)
    rows.append({"id": p["id"], "split": p.get("split"), "prompt": p.get("prompt"), "gt_ok": ok})
    if i % 100 == 0: print(i, flush=True)
np.save(os.path.join(OUT, "cond68.npy"), conds)
json.dump(rows, open(os.path.join(OUT, "pairs.json"), "w"), ensure_ascii=False)
print("EXPORT_DONE", conds.shape, "gt_ok", sum(r["gt_ok"] for r in rows))
