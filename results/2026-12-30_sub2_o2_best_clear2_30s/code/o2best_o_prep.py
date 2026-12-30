#!/usr/bin/env python3
"""Build O input cache (base_pre) for new zones, CPU only.

Same construction as o-sdxl-repair prep_one:
render_features (mesh pixel trilinear) + hybrid_poisson(tri, hole, g)
where g is the g_ctrl_s0 final render. Saves cache/{pid}.npz with
tri/hole/lod/gt/g/base_pre.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from o2best_common import ROOT, DATA, RUNS, target_indices

CACHE = os.path.join(ROOT, "cache")
G_IMG = os.path.join(ROOT, "g_img")
for p in ["/mnt/hdd/suhlee/o-mesh-fill-20261228/code",
          "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          "/mnt/hdd/suhlee/o-hole-reduce-20261228/code",
          "/mnt/hdd/suhlee/o-pixel-texture-20261228/code",
          "/mnt/hdd/suhlee/o-neural-texture-20261228/code",
          os.path.expanduser("~/carla-work")]:
    sys.path.insert(0, p)
os.environ.setdefault("G_ROOT", "/mnt/hdd/suhlee/o-mesh-fill-20261228")

import numpy as np
from PIL import Image


def init_worker():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    # Redirect mesh data consumers to the new collection.
    import geo_depth_o_mesh as mesh_mod
    mesh_mod.DATA = DATA
    for mod in (mesh_mod.C, mesh_mod.GA):
        mod.DATA = DATA


def prep_one(job):
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    path = os.path.join(CACHE, pid + ".npz")
    if os.path.exists(path):
        return pid + " cached"
    from geo_depth_o_hole_reduce import hybrid_poisson
    from geo_depth_o_neural_texture import render_features
    gt = np.asarray(Image.open(os.path.join(
        DATA, run, f"frame_{idx:06d}", "gt.png")).convert("RGB")
        .resize((768, 432), Image.LANCZOS))
    g = np.asarray(Image.open(os.path.join(
        G_IMG, f"{pid}_g_ctrl_s0.png")).convert("RGB"))
    f = render_features(run, idx)
    hole = f["hole"]
    base_pre = hybrid_poisson(f["tri"], hole, g)
    np.savez_compressed(path, tri=f["tri"], hole=hole, lod=f["lod"],
                        gt=gt, g=g, base_pre=base_pre,
                        rain_spec=np.bool_(f["rain_spec"]))
    return f"{pid} hole={hole.mean():.3f}"


def main():
    os.makedirs(CACHE, exist_ok=True)
    jobs = [(r["run"], i) for r in RUNS for i in target_indices(r["run"])]
    print("jobs", len(jobs), flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    done = 0
    with Pool(12, initializer=init_worker) as pool:
        for msg in pool.imap_unordered(prep_one, jobs):
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print("prep", done, "/", len(jobs),
                      round(time.time() - t0), "s", msg, flush=True)
    print("O_PREP_DONE", len(jobs), round(time.time() - t0), "s",
          flush=True)


if __name__ == "__main__":
    main()
