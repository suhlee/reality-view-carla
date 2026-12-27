#!/usr/bin/env python3
"""1080 캐시 병렬 선구축 (학습과 같은 프레임 집합, 원자적 저장)."""
import os, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_fisheye1080 as F
import geo_depth_g_clear_sweep as S
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_head_div as DIV
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15

wid, nworkers = int(sys.argv[1]), int(sys.argv[2])
data = F.setup_res(1080)
from geo_gaussian_head2 import DinoFeaturizer
S.DINO = DinoFeaturizer(os.path.join(
    G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
from dinov2_lss import dino_features
from da3_depth import CAMERAS
pca_fit = {"on": False}


def patch_maps(run, index):
    if pca_fit["on"]:
        base = os.path.join(G_ROOT, run)
    else:
        base = os.path.join(data, os.path.basename(run))
    imgs = [np.asarray(Image.open(os.path.join(
        base, f"frame_{index:06d}", f"{cam}.png")).convert("RGB"))
        for cam in CAMERAS]
    return dino_features(S.DINO.model, imgs)


S.DINO.patch_maps = patch_maps
_all, _v, _p = DIV.train_frames()
pca_fit["on"] = True
S.DINO.fit_pca_from_runs("b-depth-data/town10_sunset",
                         [i for r, i in _all[:20]
                          if r == "town10_sunset"])
pca_fit["on"] = False

train_list, _val, _per = DIV.train_frames()
val_list = F.val_from720()
excl = {}
for r, i in EVAL15 + DISP:
    excl.setdefault(r, set()).add(i)


def leak(f):
    r, i = f
    return any(abs(p - e) <= 6 for p in GA.past_indices(r, i, 8)
               for e in excl.get(r, ()))


def in720(f):
    return os.path.isdir(os.path.join(F.DATA720, f[0],
                                      f"frame_{f[1]:06d}"))


pool_all = [f for f in train_list if not leak(f) and in720(f)]
pool_clear = [f for f in pool_all
              if "rain" not in f[0] and "sunset" not in f[0]]
disp_unused = [f for f in F.run_frames(data, "town10_disp")
               if not leak(f)]
big_new = [f for run in F.BIG_CLEAR for f in F.run_frames(data, run)]
more_new = [f for run in F.MORE_CLEAR for f in F.run_frames(data, run)]
pool = pool_clear + disp_unused + big_new + more_new

needed = set(pool)
for run, idx in pool:
    for pi in GA.past_indices(run, idx, 8):
        needed.add((run, pi))
for run, idx in EVAL15 + val_list + DISP:
    needed.add((run, idx))
    for pi in GA.past_indices(run, idx, 4):
        needed.add((run, pi))
needed = sorted(needed)
print(f"worker {wid}/{nworkers} needed total {len(needed)} pool {len(pool)}",
      flush=True)
mine = [f for k, f in enumerate(needed) if k % nworkers == wid]
built = skipped = 0
t0 = time.time()
for run, idx in mine:
    path = os.path.join(S.CACHE_DIR, f"{run}_{idx:06d}.npz")
    if os.path.exists(path):
        skipped += 1
        continue
    t = M.trim(H.collect([(run, idx)], S.DINO, "c")[0])
    tmp = path + f".tmp{wid}"
    np.savez(tmp, means=t["means"], colors_u8=t["colors_u8"],
             scale=t["scale"], feat_tail=t["feat_tail"], gt=t["gt"])
    os.rename(tmp + ".npz" if os.path.exists(tmp + ".npz") else tmp, path)
    built += 1
    if built % 25 == 0:
        print(f"worker {wid} built {built} skipped {skipped} "
              f"{round(time.time()-t0)}s", flush=True)
print(f"worker {wid} DONE built {built} skipped {skipped} "
      f"{round(time.time()-t0)}s", flush=True)
