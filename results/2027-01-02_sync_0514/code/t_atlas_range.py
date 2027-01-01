#!/usr/bin/env python3
"""T atlas range/resolution separation (Lee 2026-12-31 01:06 KST).

Arms (same camera-semantic dedicated-encoder fusion, 1500 steps):
  base15_1536   +-15m, 1536x1536, cell 1.953cm (existing stage a)
  range20_2048  +-20m, 2048x2048, cell 1.953cm (range only)
  res15_2048    +-15m, 2048x2048, cell 1.465cm (resolution only)
Training crop keeps the same physical size (15m): 768px at 1.953cm,
1024px at 1.465cm. Render stays 1920x1080, rear8m/above5m.
"""
import argparse, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import t_cam_sem_diag as C
import t_dedicated_fusion as F
import t_stage1 as S
import t_stage3_unet as U

VARIANTS = {
    "range20_2048": {"half": 20.0, "res": 2048, "crop": 768},
    "res15_2048": {"half": 15.0, "res": 2048, "crop": 1024},
}


def apply_variant(name):
    v = VARIANTS[name]
    S.ATLAS_HALF = v["half"]
    C.RES = v["res"]
    C.CROP = v["crop"]
    C.EGO_M = C.ego_mask_res(v["res"])
    return v


def _init(cfg, variant):
    U._init(cfg)
    C.CFG.update(cfg)
    apply_variant(variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--sem-data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    v = apply_variant(args.variant)
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out),
           "median_out": "", "stage2_out": "",
           "ffmpeg": args.ffmpeg, "g_img": ""}
    U._init(cfg)
    C.CFG.update(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    jobs = U.select_frames()
    print("variant", args.variant, v,
          "cell_cm", round(2 * v["half"] / v["res"] * 100, 3),
          "crop_m", round(v["crop"] * 2 * v["half"] / v["res"], 2),
          "jobs", len(jobs), flush=True)
    import multiprocessing as mp
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(cfg, args.variant)) as pool:
        pool.map(C.prep_train_one, jobs)
    print("train prep done", flush=True)
    cfg_eval = dict(cfg)
    cfg_eval["data"] = os.path.abspath(args.eval_data)
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(cfg_eval, args.variant)) as pool:
        pool.map(C.prep_eval_one, S.EVAL15 + S.DISP)
    print("eval prep done", flush=True)
    U._init(cfg)
    C.CFG.update(cfg)
    apply_variant(args.variant)
    S._pose_cache.clear()
    train_jobs = [(s, r, i, args.data, args.sem_data, cfg["out"])
                  for s, r, i in jobs]
    eval_jobs = [("eval", r, i, args.eval_data, args.sem_data,
                  cfg["out"]) for r, i in S.EVAL15 + S.DISP]
    aligns = {}
    aligns.update(C.prep_channels(train_jobs, cfg["out"], args.workers))
    aligns.update(C.prep_channels(eval_jobs, cfg["out"], args.workers))
    bad = {k: val for k, val in aligns.items()
           if val.get("missing") or val.get("dist_max_m") is None
           or val.get("dist_max_m") > 0.1}
    print("alignment bad", len(bad), list(bad)[:20], flush=True)
    with open(os.path.join(cfg["out"], "alignment.json"), "w") as f:
        json.dump(aligns, f, ensure_ascii=False, indent=1)
    if args.prep_only:
        print("PREP_ONLY_DONE", flush=True)
        return
    import torch
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "used",
          (total - free) // 2**20, flush=True)
    if free < 0.30 * total:
        raise RuntimeError("VRAM start rule: free <30%")
    arm = "fusion_sem_" + args.variant
    C.build_model = lambda torch_, cin: F.build_fusion(torch_, "fusion")
    if args.eval_only:
        ckpt = torch.load(os.path.join(cfg["out"], arm + ".pt"),
                          map_location="cuda")
        model = F.build_fusion(torch, "fusion").cuda()
        model.load_state_dict(ckpt["model"])
        model.eval()
        hist = ckpt["hist"]
        skipped = []
    else:
        cache, used_jobs, skipped = C.load_train_cache(jobs, workers=2)
        print("cache", len(cache), "skipped", skipped, flush=True)
        model, hist = C.train_arm(torch, arm, used_jobs, cache,
                                  steps=args.steps)
        torch.save({"model": model.state_dict(), "arm": arm,
                    "variant": args.variant, "hist": hist},
                   os.path.join(cfg["out"], arm + ".pt"))
        del cache
    cfg["data"] = os.path.abspath(args.eval_data)
    U._init(cfg)
    C.CFG.update(cfg)
    apply_variant(args.variant)
    S._pose_cache.clear()
    rows, agg, finals, media, coverage = C.evaluate_all(
        {arm: model}, torch)
    media_files = C.make_media(finals, [arm])
    summary = {
        "experiment": "T atlas range/resolution separation",
        "variant": args.variant,
        "half_m": v["half"], "res": v["res"], "crop_px": v["crop"],
        "cell_cm": 2 * v["half"] / v["res"] * 100,
        "condition": "camera-semantic dedicated-encoder fusion, "
                     "1500 steps, render1920, diagnostic GT semantic",
        "arm": arm, "hist": hist, "final": hist[-1],
        "agg": agg, "media": media, "media_files": media_files,
        "coverage_eval": coverage, "alignment_bad": bad,
        "skipped_train": skipped, "rows": rows,
    }
    path = os.path.join(cfg["out"], f"summary_{args.variant}.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(arm, "eval15",
          agg["eval15"]["arms"][arm + "_unet_fixed_rainfb"],
          "disp50", agg["disp50"]["arms"][arm + "_unet_fixed_rainfb"],
          "base15", agg["eval15"]["arms"]["base_atlas1536_rainfb"],
          media[arm], flush=True)
    print("DONE", path, media_files, flush=True)


if __name__ == "__main__":
    main()
