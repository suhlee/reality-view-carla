#!/usr/bin/env python3
"""Render G fill images (g_ctrl_s0, past4) for new O2-best zones on sub2.

Reproduces exactly the G render that O input cache used:
l-plan geo_depth_l_bound_hires evaluate_l spec g_ctrl_s0=(past4,
k_r=1,k_t=1,scale None), render_gsplat(alpha_threshold=0.05,
normalize=True), finish_eval harmonic fill + Model3 ego composite.
Only DATA paths are redirected to the new collection; DINO PCA fit
reuses the same 720 town10_sunset frames as the original eval.
"""
import argparse, json, os, sys, time
os.environ.setdefault("G_ROOT", "/mnt/hdd/suhlee/l-plan-20261228")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from o2best_common import ROOT, DATA, RUNS, saved_indices, target_indices

G_ROOT = os.environ["G_ROOT"]
for p in [os.path.join(G_ROOT, "code"), os.path.expanduser("~/carla-work"),
          "/mnt/hdd/suhlee/o-mesh-fill-20261228/code"]:
    sys.path.insert(0, p)
os.chdir(G_ROOT)

import numpy as np
from PIL import Image
import geo_depth_l_bound_hires as L

# Redirect every data consumer to the new collection.
L.DATA = DATA
for mod in (L.C, L.H, L.GA):
    mod.DATA = DATA
L.S.CACHE_DIR = os.path.join(ROOT, "g_cache")
L.S.OUT = ROOT
L.S.IMG = os.path.join(ROOT, "g_img")
os.makedirs(L.S.CACHE_DIR, exist_ok=True)
os.makedirs(L.S.IMG, exist_ok=True)


def our_indices(run):
    return saved_indices(run)


L.GA.indices = our_indices  # undo 720-index restriction in L module


def setup_dino():
    from geo_gaussian_head2 import DinoFeaturizer
    from dinov2_lss import dino_features
    from da3_depth import CAMERAS
    L.S.DINO = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    pca = {"on": False}

    def patch_maps(run, index):
        if pca["on"]:
            base = os.path.join(G_ROOT, run)
        else:
            base = os.path.join(DATA, os.path.basename(run))
        imgs = [np.asarray(Image.open(os.path.join(
            base, f"frame_{index:06d}", f"{cam}.png")).convert("RGB"))
            for cam in CAMERAS]
        return dino_features(L.S.DINO.model, imgs)

    L.S.DINO.patch_maps = patch_maps
    train_list, _v, _p = L.DIV.train_frames()
    if L.S.DINO.ok:
        pca["on"] = True
        L.S.DINO.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
        pca["on"] = False
    print("dino ok", L.S.DINO.ok, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = args.run
    assert run in [r["run"] for r in RUNS]
    import torch
    print("gpu", torch.cuda.get_device_name(0), "run", run, flush=True)
    setup_dino()
    head = L.load36(torch, os.path.join(
        G_ROOT, "out_l_bound_hires", "g_ctrl_s0.pt"))
    targets = target_indices(run)
    # Cache every saved frame up to last target (past4 needs earlier ones).
    need = [i for i in saved_indices(run) if i <= targets[-1]]
    t0 = time.time()
    for n, idx in enumerate(need):
        L.load_frame_lru(run, idx)
        if (n + 1) % 50 == 0:
            print(run, "cache", n + 1, "/", len(need),
                  round(time.time() - t0), "s", flush=True)
    print(run, "cache done", len(need), round(time.time() - t0), "s",
          flush=True)
    rows = []
    for n, idx in enumerate(targets):
        pid = f"{run}_frame_{idx:06d}"
        out = os.path.join(L.S.IMG, f"{pid}_g_ctrl_s0.png")
        cur = L.load_frame_lru(run, idx)
        if os.path.exists(out):
            rows.append({"id": pid, "cached": True})
            continue
        item = L.S.merge_var(cur, L.S.past_list(run, idx, 4))
        g = L.head_gaussians_l(item, head, torch, 1.0, 1.0)
        raw, _h, _z, alpha = L.render_gsplat(
            g, alpha_threshold=0.05, normalize=True)
        final, m, c = L.finish_eval(raw, alpha < 0.05, cur["gt"])
        Image.fromarray(final).save(out)
        rows.append({"id": pid, "ssim": m.get("ssim_gt"),
                     "psnr": m.get("psnr_gt"), "edge": m.get("edge_f1_gt"),
                     "coverage": c, "pts": int(len(item["g"]["means"]))})
        if (n + 1) % 25 == 0:
            print(run, "render", n + 1, "/", len(targets),
                  round(time.time() - t0), "s", flush=True)
        del item, g
    ssims = [r["ssim"] for r in rows if isinstance(r.get("ssim"), float)]
    summary = {"run": run, "n": len(rows),
               "ssim_mean_rendered": round(float(np.mean(ssims)), 4)
               if ssims else None,
               "elapsed_s": round(time.time() - t0, 1), "rows": rows}
    with open(os.path.join(ROOT, f"g_summary_{run}.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("G_RENDER_DONE", run, summary["ssim_mean_rendered"],
          summary["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
